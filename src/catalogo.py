"""
CATÁLOGO DE DATOS — el EDA de diagnóstico de los cinco datasets.

Responde tres preguntas, que son las que pide el capítulo de fuentes de una
tesis:

    1. ¿QUÉ hay?      inventario: archivos, filas, columnas, periodo cubierto
    2. ¿CÓMO está?    calidad: nulos, duplicados, cardinalidad, deriva de esquema
    3. ¿SIRVE junto?  cruzabilidad: qué columnas comparten los cinco datasets

Uso:
    python -m src.catalogo
    python -m src.catalogo --filas 0        # leer los archivos completos

Salidas (en reports/):
    catalogo.html                 informe completo, ábrelo en el navegador
    inventario_datasets.csv       una fila por dataset
    diccionario_datos.csv         una fila por columna: EL DICCIONARIO DE DATOS
    matriz_cruzabilidad.csv       columnas compartidas entre datasets
    figuras/cat_*.png             gráficos de diagnóstico
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config, viz
from .normalizar import leer_tabla, aplicar_mapeo

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("catalogo")

EXTENSIONES = {".csv", ".xlsx", ".xls", ".xlsm"}


# ===========================================================================
# 1. Lectura e inventario
# ===========================================================================
def archivos_de(clave: str) -> list[Path]:
    d = config.DIR_RAW / config.DATASETS[clave]["carpeta"]
    if not d.exists():
        return []
    return sorted(p for p in d.rglob("*")
                  if p.suffix.lower() in EXTENSIONES and not p.name.startswith("~$"))


def cargar(clave: str, filas: int | None) -> tuple[pd.DataFrame, list[dict]]:
    """Concatena los archivos de un dataset y devuelve también el detalle por archivo."""
    partes, detalle = [], []
    for ruta in archivos_de(clave):
        try:
            df = leer_tabla(ruta, nrows=filas)
        except Exception as e:                                   # noqa: BLE001
            log.error("  no se pudo leer %s: %s", ruta.name, e)
            detalle.append({"dataset": clave, "archivo": ruta.name,
                            "mb": round(ruta.stat().st_size / 1e6, 2),
                            "filas": 0, "columnas": 0, "error": str(e)[:200]})
            continue
        df["_archivo"] = ruta.name
        partes.append(df)
        detalle.append({"dataset": clave, "archivo": ruta.name,
                        "mb": round(ruta.stat().st_size / 1e6, 2),
                        "filas": len(df), "columnas": df.shape[1] - 1,
                        "error": ""})
        log.info("  %-52s %4d cols %8d filas", ruta.name, df.shape[1] - 1, len(df))

    if not partes:
        return pd.DataFrame(), detalle
    return pd.concat(partes, ignore_index=True, sort=False), detalle


# ===========================================================================
# 2. Perfil de columnas  ->  EL DICCIONARIO DE DATOS
# ===========================================================================
def tipo_semantico(s: pd.Series) -> str:
    """Etiqueta legible: qué parece contener esta columna."""
    sin_nulos = s.dropna()
    if sin_nulos.empty:
        return "vacía"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "fecha"
    if pd.api.types.is_numeric_dtype(s):
        return "numérica (continua)" if sin_nulos.nunique() > 30 else "numérica (discreta)"
    n_unicos = sin_nulos.nunique()
    if n_unicos <= 30:
        return "categórica"
    if n_unicos / len(sin_nulos) > 0.9:
        return "identificador / texto libre"
    return "categórica de alta cardinalidad"


def perfil_columnas(df: pd.DataFrame, clave: str) -> pd.DataFrame:
    filas = []
    archivos = df["_archivo"].nunique() if "_archivo" in df else 1
    for col in df.columns:
        if col == "_archivo":
            continue
        s = df[col]
        n = len(s)
        nulos = int(s.isna().sum())
        sin_nulos = s.dropna()
        presencia = (df.groupby("_archivo")[col].apply(lambda x: x.notna().any()).sum()
                     if "_archivo" in df else 1)
        fila = {
            "dataset": clave,
            "columna": col,
            "tipo_pandas": str(s.dtype),
            "tipo_semantico": tipo_semantico(s),
            "n_registros": n,
            "n_nulos": nulos,
            "pct_nulos": round(100 * nulos / n, 2) if n else 0.0,
            "n_unicos": int(sin_nulos.nunique()),
            "en_n_archivos": int(presencia),
            "de_n_archivos": int(archivos),
            "ejemplos": " | ".join(sin_nulos.astype(str).unique()[:3])[:180],
        }
        if pd.api.types.is_numeric_dtype(s) and not sin_nulos.empty:
            fila["min"] = float(sin_nulos.min())
            fila["max"] = float(sin_nulos.max())
            fila["media"] = round(float(sin_nulos.mean()), 2)
        filas.append(fila)
    return pd.DataFrame(filas)


# ===========================================================================
# 3. Cobertura temporal
# ===========================================================================
def cobertura_temporal(df: pd.DataFrame, clave: str) -> dict:
    """Busca la columna de fecha vía MAPEO y calcula el periodo cubierto."""
    mapeo = config.MAPEO.get(clave, {})
    tmp = aplicar_mapeo(df, {"fecha": mapeo.get("fecha")})
    if "fecha" not in tmp.columns:
        # último recurso: cualquier columna cuyo nombre contenga 'fecha'
        candidatas = [c for c in df.columns if "fecha" in c or "anio" in c]
        if not candidatas:
            return {"columna_fecha": None}
        tmp = df.rename(columns={candidatas[0]: "fecha"})

    fechas = pd.to_datetime(tmp["fecha"], errors="coerce", dayfirst=True)
    validas = fechas.dropna()
    if validas.empty:
        return {"columna_fecha": "no interpretable"}
    return {
        "columna_fecha": mapeo.get("fecha", [""])[0] if mapeo.get("fecha") else "auto",
        "desde": validas.min().date().isoformat(),
        "hasta": validas.max().date().isoformat(),
        "meses": int(validas.dt.to_period("M").nunique()),
        "pct_fecha_valida": round(100 * len(validas) / len(fechas), 2),
        "_serie": validas,
    }


# ===========================================================================
# 4. Cruzabilidad entre datasets
# ===========================================================================
def matriz_cruzabilidad(diccionario: pd.DataFrame) -> pd.DataFrame:
    """Matriz columna x dataset: 1 si esa columna existe en ese dataset."""
    m = (diccionario.assign(p=1)
         .pivot_table(index="columna", columns="dataset", values="p",
                      aggfunc="max", fill_value=0).astype(int))
    m["en_n_datasets"] = m.sum(axis=1)
    return m.sort_values(["en_n_datasets", "columna"], ascending=[False, True])


def claves_disponibles(clave: str, df: pd.DataFrame) -> dict:
    """¿Este dataset tiene las columnas que permiten cruzarlo con los otros?"""
    mapeo = config.MAPEO.get(clave, {})
    tmp = aplicar_mapeo(df, {k: mapeo.get(k) for k in config.CLAVES_DE_CRUCE})
    return {k: (k in tmp.columns) for k in config.CLAVES_DE_CRUCE}


# ===========================================================================
# 5. Figuras
# ===========================================================================
def fig_volumen(inventario: pd.DataFrame) -> Path:
    d = inventario.sort_values("filas")
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(d) + 1.8))
    ax.barh(d["etiqueta"], d["filas"], color=viz.SERIES[0], height=0.55)
    for y, v in enumerate(d["filas"]):
        ax.text(v, y, f"  {v:,.0f}".replace(",", "."), va="center",
                fontsize=9, color=viz.TINTA_2)
    ax.set_xlim(0, float(d["filas"].max()) * 1.16)
    viz.titular(ax, "Volumen de registros por dataset",
                "Cuántas filas aporta cada fuente al proyecto")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return viz.guardar(fig, config.DIR_FIGURAS / "cat_01_volumen.png",
                       "Fuente: Ministerio del Interior · elaboración propia")


def fig_completitud(diccionario: pd.DataFrame) -> Path:
    """Heatmap de % de datos presentes por columna y dataset."""
    tabla = (diccionario.assign(completo=100 - diccionario["pct_nulos"])
             .pivot_table(index="columna", columns="dataset",
                          values="completo", aggfunc="mean"))
    tabla = tabla.loc[tabla.notna().sum(axis=1).sort_values(ascending=False).index]

    alto = max(3.0, 0.26 * len(tabla) + 1.8)
    fig, ax = plt.subplots(figsize=(1.55 * len(tabla.columns) + 4.2, alto))
    im = ax.imshow(tabla.values, cmap=viz.CMAP_SEC, aspect="auto",
                   vmin=0, vmax=100, interpolation="nearest")
    ax.set_xticks(range(len(tabla.columns)), tabla.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(tabla)), tabla.index, fontsize=8)
    ax.grid(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_visible(False)

    for i in range(tabla.shape[0]):
        for j in range(tabla.shape[1]):
            v = tabla.values[i, j]
            if np.isnan(v):
                ax.text(j, i, "—", ha="center", va="center",
                        color=viz.TINTA_MUTED, fontsize=8)
            elif v < 99.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="#ffffff" if v > 55 else viz.TINTA_2)

    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.025)
    cb.set_label("% de datos presentes", color=viz.TINTA_2, fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=viz.TINTA_MUTED, labelsize=8)

    viz.titular(ax, "Completitud por columna y dataset",
                "Un guion (—) significa que esa columna no existe en ese dataset")
    return viz.guardar(fig, config.DIR_FIGURAS / "cat_02_completitud.png",
                       "Fuente: Ministerio del Interior · elaboración propia")


def fig_cobertura(series: dict[str, pd.Series]) -> Path | None:
    """Línea de tiempo: qué periodo cubre cada dataset. Clave para poder cruzarlos."""
    series = {k: v for k, v in series.items() if v is not None and len(v)}
    if not series:
        return None

    fig, ax = plt.subplots(figsize=(9.5, 0.55 * len(series) + 2.0))
    for i, (nombre, s) in enumerate(sorted(series.items())):
        ax.plot([s.min(), s.max()], [i, i], color=viz.SERIES[0], linewidth=7,
                alpha=0.85, solid_capstyle="round")
        ax.text(s.min(), i + 0.30, f"{s.min():%Y-%m}", fontsize=8,
                color=viz.TINTA_2, ha="left")
        ax.text(s.max(), i + 0.30, f"{s.max():%Y-%m}", fontsize=8,
                color=viz.TINTA_2, ha="right")

    ax.set_yticks(range(len(series)), sorted(series))
    ax.set_ylim(-0.7, len(series) - 0.1)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    viz.titular(ax, "Cobertura temporal de cada dataset",
                "El tramo donde TODAS las barras se solapan es tu ventana de análisis")
    return viz.guardar(fig, config.DIR_FIGURAS / "cat_03_cobertura.png",
                       "Fuente: Ministerio del Interior · elaboración propia")


def fig_series_mensuales(series: dict[str, pd.Series]) -> Path | None:
    """Un panel por dataset (small multiples): evita el error del eje doble."""
    series = {k: v for k, v in series.items() if v is not None and len(v) > 1}
    if not series:
        return None

    nombres = sorted(series)
    fig, ejes = plt.subplots(len(nombres), 1, figsize=(9.5, 1.6 * len(nombres) + 1.4),
                             sharex=True)
    if len(nombres) == 1:
        ejes = [ejes]

    for ax, nombre in zip(ejes, nombres):
        s = series[nombre].dt.to_period("M").value_counts().sort_index()
        x = s.index.to_timestamp()
        # con pocos meses se marcan los puntos: una recta entre dos observaciones
        # no es una tendencia, y conviene que se vea.
        ax.plot(x, s.values, color=viz.SERIES[0], linewidth=1.8,
                marker="o" if len(s) <= 6 else None, markersize=5)
        ax.fill_between(x, s.values, color=viz.SERIES[0], alpha=0.10)
        ax.text(0.006, 0.90, f"{nombre}  ({len(s)} meses)", transform=ax.transAxes,
                fontsize=9.5, fontweight="bold", color=viz.TINTA, va="top")
        ax.set_ylim(bottom=0, top=float(s.max()) * 1.42)
        ax.grid(axis="x", visible=False)
        ax.tick_params(labelsize=8)

    fig.align_ylabels(ejes)
    fig.subplots_adjust(top=0.925, hspace=0.30)
    fig.text(0.008, 0.995, "Registros por mes en cada dataset", fontsize=12.5,
             fontweight="bold", color=viz.TINTA, va="top")
    fig.text(0.008, 0.958,
             "Paneles separados y no un eje doble: las escalas no son comparables",
             fontsize=9, color=viz.TINTA_2, va="top")
    return viz.guardar(fig, config.DIR_FIGURAS / "cat_04_series_mensuales.png",
                       "Fuente: Ministerio del Interior · elaboración propia")


# ===========================================================================
# 6. Informe HTML
# ===========================================================================
CSS = """
:root{--sup:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--mut:#898781;
      --line:#e1e0d9;--azul:#16324f;--acento:#2a78d6;--alerta:#eb6834}
*{box-sizing:border-box}
body{margin:0;background:#f4f4f1;color:var(--ink);
     font:14px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1180px;margin:0 auto;padding:32px 22px 80px}
header{border-bottom:3px solid var(--azul);padding-bottom:16px;margin-bottom:26px}
h1{font-size:26px;margin:0 0 6px;color:var(--azul);line-height:1.25}
h2{font-size:19px;margin:38px 0 12px;color:var(--azul);
   border-bottom:1px solid var(--line);padding-bottom:7px}
h3{font-size:15px;margin:24px 0 8px;color:#1b4a72}
.sub{color:var(--ink2);font-size:14px}
.tarjetas{display:flex;flex-wrap:wrap;gap:12px;margin:18px 0}
.t{background:var(--sup);border:1px solid var(--line);border-radius:8px;
   padding:14px 18px;min-width:150px;flex:1}
.t .n{font-size:25px;font-weight:700;color:var(--azul);line-height:1.15}
.t .l{font-size:11.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.6px}
.card{background:var(--sup);border:1px solid var(--line);border-radius:8px;
      padding:18px 20px;margin:16px 0}
.rol{background:#fdf6e3;border-left:4px solid #d8a531;padding:10px 14px;
     border-radius:0 6px 6px 0;margin:10px 0;font-size:13.5px}
table{width:100%;border-collapse:collapse;font-size:12.5px;margin:12px 0}
th{background:var(--azul);color:#fff;text-align:left;padding:7px 9px;
   position:sticky;top:0}
td{padding:6px 9px;border-bottom:1px solid var(--line);vertical-align:top}
tr:nth-child(even) td{background:#f7f9fb}
.scroll{overflow-x:auto;max-height:520px;overflow-y:auto;border:1px solid var(--line);
        border-radius:6px}
.mal{color:#c0392b;font-weight:600}
.reg{color:#b8860b;font-weight:600}
.bien{color:#1e7a4a;font-weight:600}
code{background:#eef2f6;padding:1px 5px;border-radius:3px;font-size:12px}
img{max-width:100%;border:1px solid var(--line);border-radius:6px;background:#fff}
.nota{font-size:12.5px;color:var(--ink2);margin-top:6px}
footer{margin-top:50px;padding-top:16px;border-top:1px solid var(--line);
       color:var(--mut);font-size:12px}
"""


def _semaforo(pct: float) -> str:
    if pct >= 95:
        return f'<span class="bien">{pct:.1f}%</span>'
    if pct >= 70:
        return f'<span class="reg">{pct:.1f}%</span>'
    return f'<span class="mal">{pct:.1f}%</span>'


def _tabla_html(df: pd.DataFrame, scroll: bool = True) -> str:
    if df.empty:
        return "<p class='nota'>(sin datos)</p>"
    t = df.to_html(index=False, escape=False, border=0)
    return f'<div class="scroll">{t}</div>' if scroll else t


def informe_html(inventario: pd.DataFrame, diccionario: pd.DataFrame,
                 cruz: pd.DataFrame, fichas: pd.DataFrame | None,
                 figuras: list[Path]) -> Path:
    tot_filas = int(inventario["filas"].sum())
    tot_cols = int(diccionario["columna"].nunique())
    tot_arch = int(inventario["archivos"].sum())

    partes = [f"<style>{CSS}</style>", '<div class="wrap">', "<header>",
              "<h1>Catálogo de datos abiertos de seguridad — Ministerio del Interior</h1>",
              f'<div class="sub">Diagnóstico automático de {len(inventario)} datasets · '
              f'generado el {datetime.now():%d/%m/%Y %H:%M}</div>', "</header>"]

    # --- resumen ---
    partes += ['<div class="tarjetas">',
               f'<div class="t"><div class="n">{len(inventario)}</div><div class="l">Datasets</div></div>',
               f'<div class="t"><div class="n">{tot_arch}</div><div class="l">Archivos</div></div>',
               f'<div class="t"><div class="n">{tot_filas:,}</div><div class="l">Registros</div></div>'.replace(",", "."),
               f'<div class="t"><div class="n">{tot_cols}</div><div class="l">Columnas distintas</div></div>',
               "</div>"]

    # --- inventario ---
    partes.append("<h2>1. Inventario</h2>")
    inv = inventario.copy()
    inv["filas"] = inv["filas"].map(lambda v: f"{v:,}".replace(",", "."))
    partes.append(_tabla_html(inv[["dataset", "etiqueta", "archivos", "filas",
                                   "columnas", "mb", "desde", "hasta", "meses",
                                   "pct_fecha_valida", "duplicados"]], scroll=False))

    # --- figuras ---
    if figuras:
        partes.append("<h2>2. Diagnóstico visual</h2>")
        for f in figuras:
            partes.append(f'<div class="card"><img src="figuras/{f.name}" alt=""></div>')

    # --- fichas oficiales ---
    if fichas is not None and not fichas.empty:
        partes.append("<h2>3. Descripción oficial de cada dataset</h2>")
        partes.append('<p class="nota">Texto tomado de la ficha del portal '
                      '(CKAN <code>package_show</code>). No es una descripción '
                      'escrita por ti: es la del organismo publicador, y como tal '
                      'se cita.</p>')
        for _, r in fichas.iterrows():
            desc = html.escape(str(r.get("descripcion", "") or "(sin descripción publicada)"))
            partes.append(
                f'<div class="card"><h3>{html.escape(str(r["titulo"]))}</h3>'
                f'<p>{desc}</p>'
                f'<p class="nota"><b>Organización:</b> {html.escape(str(r["organizacion"]))} · '
                f'<b>Licencia:</b> {html.escape(str(r["licencia"]))} · '
                f'<b>Última modificación:</b> {r["modificado"]} · '
                f'<b>Recursos:</b> {r["n_recursos"]}<br>'
                f'<a href="{r["url"]}">{r["url"]}</a></p></div>')

    # --- diccionario ---
    partes.append("<h2>4. Diccionario de datos</h2>")
    partes.append('<p class="nota">Una fila por columna. La columna '
                  '<code>en_n_archivos</code> revela la deriva de esquema: si no '
                  'coincide con <code>de_n_archivos</code>, esa columna no está en '
                  'todos los archivos del dataset.</p>')
    for clave in inventario["dataset"]:
        sub = diccionario[diccionario["dataset"] == clave].copy()
        if sub.empty:
            continue
        etiqueta = inventario.loc[inventario["dataset"] == clave, "etiqueta"].iloc[0]
        sub["pct_nulos"] = sub["pct_nulos"].map(lambda v: _semaforo(100 - v))
        sub = sub.rename(columns={"pct_nulos": "completitud"})
        cols = ["columna", "tipo_semantico", "completitud", "n_unicos",
                "en_n_archivos", "de_n_archivos", "ejemplos"]
        partes.append(f"<h3>{html.escape(etiqueta)} <span class='sub'>"
                      f"({len(sub)} columnas)</span></h3>")
        partes.append(_tabla_html(sub[cols]))

    # --- cruzabilidad ---
    partes.append("<h2>5. ¿Se pueden cruzar entre sí?</h2>")
    partes.append('<p class="nota">Columnas ordenadas por en cuántos datasets '
                  'aparecen. Las de arriba son las candidatas a clave de cruce; '
                  'ojo, coincidir en el NOMBRE no garantiza que coincidan en el '
                  'CONTENIDO (mayúsculas, tildes, códigos distintos de cantón).</p>')
    c = cruz.reset_index()
    partes.append(_tabla_html(c.head(45)))

    partes += ["<footer>Generado por <code>src/catalogo.py</code> · "
               "Datos: Ministerio del Interior del Ecuador, portal de datos "
               "abiertos, licencia CC-BY · Verifica siempre la licencia vigente "
               "en la ficha de cada dataset.</footer>", "</div>"]

    ruta = config.DIR_REPORTES / "catalogo.html"
    ruta.write_text("<!doctype html><html lang='es'><head><meta charset='utf-8'>"
                    "<title>Catálogo de datos</title></head><body>"
                    + "\n".join(partes) + "</body></html>", encoding="utf-8")
    return ruta


# ===========================================================================
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Catálogo y diagnóstico de los datasets")
    p.add_argument("--filas", type=int, default=200_000,
                   help="Filas a leer por archivo (0 = todas). Por defecto 200000.")
    p.add_argument("--dataset", choices=sorted(config.DATASETS), action="append")
    args = p.parse_args(argv)

    filas = None if args.filas in (0, -1) else args.filas
    claves = args.dataset or list(config.DATASETS)
    viz.aplicar_estilo()

    inventario, diccionarios, detalles, series = [], [], [], {}

    for clave in claves:
        cfg = config.DATASETS[clave]
        log.info("=" * 72)
        log.info("%s", cfg["etiqueta"])
        log.info("=" * 72)

        archivos = archivos_de(clave)
        if not archivos:
            log.warning("  sin archivos en data/raw/%s/ — se omite", cfg["carpeta"])
            continue

        df, detalle = cargar(clave, filas)
        detalles += detalle
        if df.empty:
            continue

        dicc = perfil_columnas(df, clave)
        diccionarios.append(dicc)

        cob = cobertura_temporal(df, clave)
        series[cfg["etiqueta"]] = cob.pop("_serie", None)
        claves_ok = claves_disponibles(clave, df)

        inventario.append({
            "dataset": clave,
            "etiqueta": cfg["etiqueta"],
            "archivos": len(archivos),
            "filas": len(df),
            "columnas": df.shape[1] - 1,
            "mb": round(sum(a.stat().st_size for a in archivos) / 1e6, 1),
            "duplicados": int(df.drop(columns=["_archivo"]).duplicated().sum()),
            "desde": cob.get("desde", "—"),
            "hasta": cob.get("hasta", "—"),
            "meses": cob.get("meses", 0),
            "pct_fecha_valida": cob.get("pct_fecha_valida", 0),
            **{f"tiene_{k}": v for k, v in claves_ok.items()},
            "rol": cfg["rol"],
        })

    if not inventario:
        log.error("No hay ningún archivo en data/raw/. Ejecuta antes src.descargar")
        return 1

    inv = pd.DataFrame(inventario)
    dicc = pd.concat(diccionarios, ignore_index=True)
    det = pd.DataFrame(detalles)
    cruz = matriz_cruzabilidad(dicc)

    inv.to_csv(config.DIR_REPORTES / "inventario_datasets.csv", index=False)
    dicc.to_csv(config.DIR_REPORTES / "diccionario_datos.csv", index=False)
    det.to_csv(config.DIR_REPORTES / "detalle_archivos.csv", index=False)
    cruz.to_csv(config.DIR_REPORTES / "matriz_cruzabilidad.csv")

    figuras = [f for f in (fig_volumen(inv), fig_completitud(dicc),
                           fig_cobertura(series), fig_series_mensuales(series))
               if f is not None]

    ficha_csv = config.DIR_DOCS / "fichas_datasets.csv"
    fichas = pd.read_csv(ficha_csv) if ficha_csv.exists() else None

    ruta = informe_html(inv, dicc, cruz, fichas, figuras)

    # ---- resumen en consola ------------------------------------------------
    print("\n" + "=" * 78)
    print("  RESUMEN")
    print("=" * 78)
    print(inv[["etiqueta", "archivos", "filas", "columnas",
               "desde", "hasta", "duplicados"]].to_string(index=False))

    print("\n  COLUMNAS COMPARTIDAS (candidatas a clave de cruce)")
    print("  " + "-" * 74)
    for col, fila in cruz.head(12).iterrows():
        presentes = [c for c in cruz.columns[:-1] if fila[c] == 1]
        print(f"    {col:<32} {int(fila['en_n_datasets'])}/{len(cruz.columns)-1}"
              f"  {', '.join(presentes)}")

    sospechosas = dicc[dicc["pct_nulos"] > 40].sort_values("pct_nulos", ascending=False)
    if not sospechosas.empty:
        print("\n  COLUMNAS CON MÁS DEL 40% DE VACÍOS")
        print("  " + "-" * 74)
        for _, r in sospechosas.head(15).iterrows():
            print(f"    {r['dataset']:<14} {r['columna']:<32} {r['pct_nulos']:5.1f}% vacío")

    print(f"\n  INFORME COMPLETO:  {ruta}")
    print("  Ábrelo con doble clic. Además tienes en reports/:")
    print("     inventario_datasets.csv    diccionario_datos.csv")
    print("     matriz_cruzabilidad.csv    detalle_archivos.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
