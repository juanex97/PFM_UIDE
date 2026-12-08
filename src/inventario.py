"""
INVENTARIO DE DATASETS
======================

Responde, antes de comprometerte con una fuente, las tres preguntas que
importan:

    1. ¿Qué archivos hay publicados? (catálogo completo, con periodo y tamaño)
    2. ¿Cuántos registros tiene cada uno?
    3. ¿Qué columnas trae, y cuántos de esos registros son del ámbito que me
       interesa? (en este proyecto: el Distrito Metropolitano de Quito)

La tercera es la que decide la tesis. Un dataset nacional de 3 millones de
filas puede ser inútil si solo 40 corresponden a Quito, o si no trae ninguna
columna que permita saber dónde ocurrió el hecho.

Uso:
    python -m src.inventario                    # catálogo + muestras
    python -m src.inventario --solo-catalogo    # sin descargar nada
    python -m src.inventario --muestras 3       # cuántos archivos muestrear
    python -m src.inventario --filas 20000      # filas a leer por muestra

Salidas (en reports/):
    inventario_catalogo.csv    un archivo publicado por fila
    inventario_columnas.csv    una columna por fila, con calidad
    inventario.txt             informe legible
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

from . import config, ckan
from .normalizar import leer_tabla, sin_tildes

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("inventario")

DIR_MUESTRAS = config.DIR_INTERIM / "muestras"

# Pistas para reconocer columnas territoriales, aunque cambien de nombre
PISTAS_TERRITORIO = ("canton", "ciudad", "provincia", "parroquia", "zona",
                     "dpa", "ubicacion", "sector", "barrio", "distrito",
                     "circuito", "subcircuito", "lugar")
PISTAS_FECHA = ("fecha", "anio", "ano", "year", "mes", "hora", "periodo")
PISTAS_COORD = ("lat", "lon", "lng", "coord", "x", "y", "este", "norte")


# ===========================================================================
# 1. Catálogo
# ===========================================================================
def catalogo(sesion, solo: list[str] | None = None) -> pd.DataFrame:
    filas = []
    for clave, cfg in config.DATASETS.items():
        if solo and clave not in solo:
            continue
        log.info("Consultando %s ...", cfg["id"])
        try:
            recursos = ckan.listar_recursos(sesion, cfg["id"])
        except Exception as e:                                   # noqa: BLE001
            log.error("  no se pudo: %s", e)
            filas.append({"dataset": clave, "recurso": "(error)",
                          "error": str(e)[:300]})
            continue

        for r in recursos:
            mb = round(r.tamano_declarado / 1e6, 2) if r.tamano_declarado else None
            filas.append({
                "dataset": clave,
                "dataset_id": cfg["id"],
                "recurso": r.nombre,
                "formato": r.formato,
                "periodo": r.periodo or "",
                "mb_declarado": mb,
                "modificado": (r.modificado or "")[:10],
                "url": r.url,
                "recurso_id": r.recurso_id,
                "error": "",
            })
    return pd.DataFrame(filas)


# ===========================================================================
# 2. Conteo rápido de registros
# ===========================================================================
def contar_filas(ruta: Path) -> int | None:
    """Cuenta registros sin cargar el archivo entero en memoria."""
    ext = ruta.suffix.lower()
    try:
        if ext == ".csv":
            n = 0
            with ruta.open("rb") as f:
                for trozo in iter(lambda: f.read(1 << 22), b""):
                    n += trozo.count(b"\n")
            return max(n - 1, 0)                  # menos el encabezado
        if ext in (".xlsx", ".xlsm"):
            from openpyxl import load_workbook    # noqa: PLC0415
            wb = load_workbook(ruta, read_only=True)
            try:
                hoja = wb[wb.sheetnames[0]]
                return max((hoja.max_row or 1) - 1, 0)
            finally:
                wb.close()
    except Exception as e:                                       # noqa: BLE001
        log.warning("no se pudo contar filas de %s: %s", ruta.name, e)
    return None


# ===========================================================================
# 3. Cobertura del ámbito (Quito)
# ===========================================================================
def _patron_ambito() -> re.Pattern:
    piezas = [p for p in (config.FILTRO_CANTON, config.FILTRO_PROVINCIA)
              if p] or ["QUITO"]
    piezas = [sin_tildes(str(p)).upper() for p in piezas]
    if config.CODIGO_DPA_CANTON:
        piezas.append(str(config.CODIGO_DPA_CANTON))
    return re.compile("|".join(re.escape(p) for p in piezas))


def cobertura_ambito(df: pd.DataFrame) -> dict:
    """
    ¿Cuántos registros de la muestra corresponden al ámbito configurado?
    Busca en todas las columnas que parezcan territoriales.
    """
    patron = _patron_ambito()
    territoriales = [c for c in df.columns
                     if any(p in c for p in PISTAS_TERRITORIO)]
    if not territoriales:
        return {"columnas_territoriales": "", "filas_ambito": None,
                "pct_ambito": None, "columna_usada": ""}

    mejor_col, mejor_n = "", 0
    for c in territoriales:
        try:
            serie = df[c].astype("string").map(
                lambda x: sin_tildes(x).upper() if pd.notna(x) else "")
            n = int(serie.str.contains(patron, regex=True, na=False).sum())
        except Exception:                                        # noqa: BLE001
            continue
        if n > mejor_n:
            mejor_col, mejor_n = c, n

    return {
        "columnas_territoriales": ";".join(territoriales),
        "filas_ambito": mejor_n,
        "pct_ambito": round(100 * mejor_n / len(df), 2) if len(df) else 0.0,
        "columna_usada": mejor_col,
    }


def clasificar(col: str) -> str:
    if any(p in col for p in PISTAS_FECHA):
        return "temporal"
    if any(p in col for p in PISTAS_TERRITORIO):
        return "territorial"
    if any(col == p or col.startswith(p) for p in PISTAS_COORD):
        return "coordenada"
    return "atributo"


# ===========================================================================
# 4. Muestreo
# ===========================================================================
def _descomprimir_si_hace_falta(ruta: Path) -> Path:
    if ruta.suffix.lower() != ".zip":
        return ruta
    destino = ruta.with_suffix("")
    destino.mkdir(exist_ok=True)
    with zipfile.ZipFile(ruta) as z:
        z.extractall(destino)
    tablas = [p for p in destino.rglob("*")
              if p.suffix.lower() in {".csv", ".xlsx", ".xls"}]
    return tablas[0] if tablas else ruta


def muestrear(sesion, cat: pd.DataFrame, por_dataset: int,
              filas: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    DIR_MUESTRAS.mkdir(parents=True, exist_ok=True)
    resumen, columnas = [], []

    for clave, grupo in cat[cat["error"] == ""].groupby("dataset"):
        formatos = config.DATASETS[clave]["formatos"]
        elegibles = grupo[grupo["formato"].isin(formatos)]
        # muestreamos el más antiguo y el más reciente: así se ve la deriva
        elegibles = elegibles.sort_values("periodo")
        indices = list(dict.fromkeys(
            [0, len(elegibles) - 1] + list(range(1, por_dataset - 1))))
        elegidos = elegibles.iloc[[i for i in indices
                                   if 0 <= i < len(elegibles)]][:por_dataset]

        for _, fila in elegidos.iterrows():
            recurso = ckan.Recurso(
                dataset=fila["dataset_id"], recurso_id=fila["recurso_id"],
                nombre=fila["recurso"], formato=fila["formato"],
                url=fila["url"], periodo=fila["periodo"] or None)
            log.info("Muestreando %s ...", recurso.nombre)
            reg = ckan.descargar(sesion, recurso, DIR_MUESTRAS)
            if not reg["archivo"]:
                resumen.append({"dataset": clave, "recurso": recurso.nombre,
                                "estado": reg["estado"]})
                continue

            ruta = _descomprimir_si_hace_falta(config.RAIZ / reg["archivo"])
            total = contar_filas(ruta)
            try:
                df = leer_tabla(ruta, nrows=filas)
            except Exception as e:                               # noqa: BLE001
                resumen.append({"dataset": clave, "recurso": recurso.nombre,
                                "estado": f"ilegible: {e}"})
                continue

            cob = cobertura_ambito(df)
            resumen.append({
                "dataset": clave,
                "recurso": recurso.nombre,
                "periodo": fila["periodo"],
                "mb_real": round(ruta.stat().st_size / 1e6, 2),
                "filas_totales": total,
                "filas_leidas": len(df),
                "n_columnas": df.shape[1],
                **cob,
                "estado": "ok",
            })
            for c in df.columns:
                s = df[c]
                columnas.append({
                    "dataset": clave,
                    "recurso": recurso.nombre,
                    "columna": c,
                    "papel": clasificar(c),
                    "tipo": str(s.dtype),
                    "pct_nulos": round(100 * s.isna().mean(), 2),
                    "n_unicos": int(s.nunique(dropna=True)),
                    "ejemplos": " | ".join(s.dropna().astype(str).unique()[:3])[:180],
                })

    return pd.DataFrame(resumen), pd.DataFrame(columnas)


# ===========================================================================
# 5. Informe
# ===========================================================================
def informe(cat: pd.DataFrame, res: pd.DataFrame, cols: pd.DataFrame) -> str:
    ambito = config.FILTRO_CANTON or config.FILTRO_PROVINCIA or "(sin filtro)"
    L = ["=" * 78,
         "INVENTARIO DE DATASETS",
         f"Ámbito de la tesis: {ambito}",
         "=" * 78, ""]

    # -- catálogo ----------------------------------------------------------
    L += ["1. CATÁLOGO PUBLICADO", "-" * 78]
    for clave, g in cat.groupby("dataset"):
        errores = g[g["error"] != ""]
        if len(errores):
            L.append(f"  {clave}: NO SE PUDO CONSULTAR")
            L.append(f"     {errores.iloc[0]['error'][:150]}")
            continue
        periodos = sorted(p for p in g["periodo"].unique() if p)
        mb = g["mb_declarado"].sum(skipna=True)
        L += [f"  {clave}",
              f"     recursos      : {len(g)}",
              f"     formatos      : {', '.join(sorted(g['formato'].unique()))}",
              f"     periodo       : {periodos[0]} a {periodos[-1]}" if periodos
              else "     periodo       : no inferible del nombre",
              f"     peso total    : {mb:,.0f} MB".replace(",", ".") if mb else
              "     peso total    : no declarado",
              ""]

    if res.empty:
        L += ["", "2. MUESTREO", "-" * 78,
              "  No se muestreó ningún archivo.", ""]
        return "\n".join(L)

    # -- muestras ----------------------------------------------------------
    L += ["", "2. QUÉ HAY DENTRO (muestras descargadas)", "-" * 78]
    for _, r in res.iterrows():
        if r.get("estado") != "ok":
            L += [f"  {r['recurso']}: {r.get('estado')}", ""]
            continue
        total = r["filas_totales"]
        L += [f"  {r['recurso']}",
              f"     tamaño real   : {r['mb_real']} MB",
              f"     registros     : {int(total):,}".replace(",", ".") if total
              else "     registros     : no determinado",
              f"     columnas      : {int(r['n_columnas'])}"]
        if r.get("columna_usada"):
            L += [f"     col. de lugar : {r['columna_usada']}",
                  f"     % del ámbito  : {r['pct_ambito']}%  "
                  f"({int(r['filas_ambito'])} de {int(r['filas_leidas'])} leídas)"]
        else:
            L += ["     col. de lugar : NINGUNA — este archivo no dice dónde "
                  "ocurrió el hecho"]
        L.append("")

    # -- columnas por papel -------------------------------------------------
    L += ["", "3. COLUMNAS POR FUNCIÓN", "-" * 78]
    for clave, g in cols.groupby("dataset"):
        L.append(f"  {clave}")
        for papel in ("temporal", "territorial", "coordenada", "atributo"):
            nombres = sorted(g[g["papel"] == papel]["columna"].unique())
            if nombres:
                L.append(f"     {papel:<12}: {', '.join(nombres)}")
        L.append("")

    # -- veredicto ----------------------------------------------------------
    L += ["", "4. LECTURA PARA LA TESIS", "-" * 78]
    ok_ = res[res.get("estado") == "ok"] if "estado" in res else res
    for _, r in ok_.iterrows():
        pct = r.get("pct_ambito")
        if pct is None or not r.get("columna_usada"):
            v = "DESCARTAR para un estudio local: no permite ubicar el hecho."
        elif pct == 0:
            v = f"DESCARTAR: 0% de los registros son de {ambito}."
        elif pct < 5:
            v = (f"CUIDADO: solo {pct}% es de {ambito}. Vas a necesitar todos "
                 "los meses publicados para tener volumen suficiente.")
        else:
            v = f"SIRVE: {pct}% de los registros son de {ambito}."
        L.append(f"  {r['recurso']}\n     {v}")
    L += ["",
          "  Recuerda: dentro del DMQ el cantón es constante, así que la unidad",
          "  de análisis ya no puede ser el cantón. Busca en la lista de columnas",
          "  territoriales alguna de parroquia, zona, circuito o barrio, y ponla",
          "  como UNIDAD_TERRITORIAL en src/config.py. Si no existe ninguna, tu",
          "  única desagregación posible son las coordenadas.",
          ""]
    return "\n".join(L)


# ===========================================================================
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Inventario de datasets disponibles")
    p.add_argument("--solo-catalogo", action="store_true",
                   help="No descargar nada, solo listar lo publicado")
    p.add_argument("--muestras", type=int, default=2,
                   help="Archivos a muestrear por dataset (por defecto 2)")
    p.add_argument("--filas", type=int, default=50_000,
                   help="Filas a leer de cada muestra")
    p.add_argument("--dataset", action="append", choices=sorted(config.DATASETS))
    args = p.parse_args(argv)

    sesion = ckan.crear_sesion()
    cat = catalogo(sesion, args.dataset)
    if cat.empty:
        log.error("No se obtuvo ningún catálogo.")
        return 1
    cat.to_csv(config.DIR_REPORTES / "inventario_catalogo.csv", index=False)
    log.info("Catálogo: %d recursos", len(cat[cat["error"] == ""]))

    res = pd.DataFrame()
    cols = pd.DataFrame()
    if not args.solo_catalogo:
        res, cols = muestrear(sesion, cat, args.muestras, args.filas)
        if not res.empty:
            res.to_csv(config.DIR_REPORTES / "inventario_muestras.csv", index=False)
        if not cols.empty:
            cols.to_csv(config.DIR_REPORTES / "inventario_columnas.csv", index=False)

    texto = informe(cat, res, cols)
    (config.DIR_REPORTES / "inventario.txt").write_text(texto, encoding="utf-8")
    print("\n" + texto)
    print(f"\nCSV detallados en {config.DIR_REPORTES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
