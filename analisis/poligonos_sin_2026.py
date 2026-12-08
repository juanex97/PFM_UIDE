"""
Polígonos sin 2026: cuánto cambian los límites de los circuitos, sus vecinos y el
reparto del Censo 2022 si la reconstrucción cartográfica no usa las ubicaciones
de 2026 (marca [PENDIENTE] del apartado 3.2.3 de la Tesis v4; diseño en
docs/2026-12-06-poligonos-sin-2026-design.md).

No ejecuta modelos ni calcula homicidios ni resultados de 2026: los hechos de
2026 solo se usan para excluirlos. No modifica src/ ni data/processed/; las capas
sin 2026 se guardan en analisis/poligonos_hasta_2025/.

Uso (desde 04_Codigo, con ~/.venv-tesis313):
    python -B analisis/poligonos_sin_2026.py
La salida se guarda en analisis/poligonos_sin_2026_salida.txt, solo con cifras
agregadas (sin conteos por circuito).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from shapely.geometry import shape

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
sys.dont_write_bytecode = True
from src import circuitos, config, parroquias  # noqa: E402
from src import mapa_quito as MQ               # noqa: E402
from src import modelado as M                  # noqa: E402

CORTE = "2025-12-31"
DIR_SALIDA = Path(__file__).resolve().parent / "poligonos_hasta_2025"
SALIDA = Path(__file__).resolve().parent / "poligonos_sin_2026_salida.txt"
UMBRAL_AREA = 0.05


# ===========================================================================
# Funciones puras (probadas en tests/test_poligonos_sin_2026.py)
# ===========================================================================
def filtrar_hasta(p: pd.DataFrame, fin: str) -> pd.DataFrame:
    """Ubicaciones con fecha hasta el final del día `fin`; las sin fecha se excluyen."""
    limite = pd.Timestamp(fin) + pd.Timedelta(days=1)
    return p[p["fecha"].notna() & (p["fecha"] < limite)].reset_index(drop=True)


def cambio_area(viejos: dict, nuevos: dict) -> pd.Series:
    """Parte del área de cada polígono viejo que no queda en su polígono nuevo."""
    salida = {}
    for c, g in viejos.items():
        salida[c] = 1.0 if c not in nuevos else g.difference(nuevos[c]).area / g.area
    return pd.Series(salida, dtype=float)


def pares_vecinos(codigos: list, poligonos: dict) -> set:
    """Pares (a, b), a < b, de circuitos vecinos según modelado.vecindad."""
    codigos = sorted(codigos)
    W = M.vecindad(codigos, poligonos)
    return {(codigos[i], codigos[j]) for i in range(len(codigos))
            for j in range(i + 1, len(codigos)) if W[i, j] > 0}


def diferencias_censo(actual: pd.DataFrame, nuevo: pd.DataFrame) -> pd.DataFrame:
    """Por indicador: mayor diferencia absoluta y correlación de rangos de Spearman."""
    nuevo = nuevo.reindex(index=actual.index)
    filas = {}
    for col in actual.columns:
        a, b = actual[col].astype(float), nuevo[col].astype(float)
        ok = a.notna() & b.notna()
        filas[col] = {"max_dif_abs": float((a[ok] - b[ok]).abs().max()),
                      "spearman": float(spearmanr(a[ok], b[ok]).statistic)}
    return pd.DataFrame(filas).T


# ===========================================================================
# Reconstrucción (los mismos pasos de src/mapa_quito.main, sin escribir en data/)
# ===========================================================================
def cargar_puntos_con_fecha() -> pd.DataFrame:
    """Como mapa_quito.cargar_puntos, con la fecha del hecho."""
    partes = []
    for clave in MQ.FUENTES:
        cfg = config.DATASETS[clave]
        cols = [cfg["col_canton"], "codigo_subcircuito", cfg["col_lat"], cfg["col_lon"], cfg["col_fecha"]]
        for a in sorted(config.DIR_INTERIM.glob(f"{clave}__*.parquet")):
            df = MQ.leer_parquet(a, cols)
            df.columns = ["canton", "codigo", "lat", "lon", "fecha"]
            df["dataset"] = clave
            partes.append(df)
    p = pd.concat(partes, ignore_index=True)
    p = p[p["canton"].astype("string").str.strip().str.upper() == MQ.CANTON]
    p["codigo"] = p["codigo"].astype("string").str.strip()
    p = p[p["codigo"].str.match(circuitos.PATRON_CODIGO, na=False)]
    p["lat"] = pd.to_numeric(p["lat"], errors="coerce")
    p["lon"] = pd.to_numeric(p["lon"], errors="coerce")
    p = p[p["lat"].between(*MQ.CAJA_LAT) & p["lon"].between(*MQ.CAJA_LON)]
    p["fecha"] = pd.to_datetime(p["fecha"], errors="coerce")
    return p.reset_index(drop=True)


def reconstruir(puntos: pd.DataFrame, cat: pd.DataFrame, parr) -> tuple[dict, int, list]:
    """Capas GeoJSON, ubicaciones distintas usadas y subcircuitos sin trazar."""
    puntos = MQ.depurar(puntos)
    distritos_canton = sorted(puntos["codigo"].str[:5].unique())
    cat_q = cat[cat["codigo_distrito"].isin(distritos_canton)]
    puntos = puntos[puntos["codigo"].isin(cat_q.index)]
    codigos = sorted(puntos["codigo"].unique())
    r, id_parr, transform = MQ.rejilla(puntos, codigos, parr)
    r = MQ.absorber_fragmentos(r)
    geo_sub, en_parroquias = MQ.poligonos(r, id_parr, transform, codigos, parr)
    sin_mapa = list(cat_q.index.difference(list(geo_sub)))
    return MQ.capas(geo_sub, cat_q, puntos, en_parroquias, parr), len(puntos), sin_mapa


def _circuitos(fc: dict) -> dict:
    return {f["properties"]["codigo"]: shape(f["geometry"]) for f in fc["features"]}


def _censo_con(ruta_circuitos: Path) -> pd.DataFrame:
    from src import censo
    original = censo.GEO
    censo.GEO = ruta_circuitos
    try:
        return censo.construir()
    finally:
        censo.GEO = original


def comparar(nombre: str, en_uso: dict, otro: dict, censo_en_uso: pd.DataFrame,
             censo_otro: pd.DataFrame, lineas: list) -> None:
    from src import censo
    a_uso, a_otro = censo._a_utm(en_uso, "EPSG:4326"), censo._a_utm(otro, "EPSG:4326")
    cambio = cambio_area(a_uso, a_otro)
    v_uso, v_otro = pares_vecinos(list(en_uso), en_uso), pares_vecinos(list(otro), otro)
    cambian = {c for par in v_uso ^ v_otro for c in par}
    lineas += [f"\n== {nombre} frente a los polígonos en uso ==",
               f"Circuitos: {len(en_uso)} en uso; {len(otro)} en esta versión",
               f"Área que cambia de circuito: mediana {100 * cambio.median():.2f} %, "
               f"máximo {100 * cambio.max():.2f} %, circuitos por encima del "
               f"{100 * UMBRAL_AREA:.0f} %: {int((cambio > UMBRAL_AREA).sum())}",
               f"Pares de vecinos: {len(v_uso)} en uso; {len(v_otro & v_uso)} se mantienen, "
               f"{len(v_otro - v_uso)} aparecen, {len(v_uso - v_otro)} desaparecen; "
               f"circuitos con vecinos distintos: {len(cambian)}"]
    pob = censo_en_uso["poblacion"].astype(float)
    dif_pob = (censo_otro["poblacion"].reindex(pob.index).astype(float) - pob).abs() / pob
    lineas.append(f"Población asignada: mayor diferencia relativa {100 * dif_pob.max():.2f} %, "
                  f"mediana {100 * dif_pob.median():.2f} %")
    cols = [c for c in censo_en_uso.columns if c.startswith("cen_")]
    d = diferencias_censo(censo_en_uso[cols], censo_otro[cols])
    lineas.append("Indicadores del censo (mayor diferencia absoluta; Spearman):")
    lineas += [f"  {c:<24} {r.max_dif_abs:.4f}; {r.spearman:.4f}" for c, r in d.iterrows()]


def main() -> int:
    lineas = [f"Polígonos sin 2026 (corte {CORTE}); copia de datos {config.FECHA_COPIA}",
              "Sin modelos ni resultados de 2026; solo cifras agregadas."]
    datos = {k: circuitos.cargar(k) for k in circuitos.COLUMNAS}
    cat = circuitos.catalogo_subcircuitos(circuitos.asignar_codigos(datos))
    del datos
    parr = parroquias.cargar()
    puntos = cargar_puntos_con_fecha()
    hasta = filtrar_hasta(puntos, CORTE)
    lineas += [f"Ubicaciones con coordenadas válidas: {len(puntos)}; sin fecha válida: "
               f"{int(puntos['fecha'].isna().sum())}; posteriores al corte: "
               f"{int((puntos['fecha'] > pd.Timestamp(CORTE) + pd.Timedelta(days=1)).sum())}"]

    geo_todas, n_todas, sin_todas = reconstruir(puntos, cat, parr)
    geo_hasta, n_hasta, sin_hasta = reconstruir(hasta, cat, parr)
    lineas += [f"Ubicaciones distintas tras la depuración: {n_todas} con todas; {n_hasta} hasta "
               f"el corte ({100 * (1 - n_hasta / n_todas):.1f} % menos)",
               f"Subcircuitos sin trazar: {len(sin_todas)} con todas; {len(sin_hasta)} hasta el corte "
               f"{sorted(set(sin_hasta) - set(sin_todas))}"]

    DIR_SALIDA.mkdir(exist_ok=True)
    for nombre, fc in geo_hasta.items():
        if nombre != "parroquias":
            (DIR_SALIDA / f"quito_{nombre}.geojson").write_text(json.dumps(fc, ensure_ascii=False),
                                                                encoding="utf-8")
    ruta_todas = DIR_SALIDA / "control_circuitos_todas.geojson"
    ruta_todas.write_text(json.dumps(geo_todas["circuitos"], ensure_ascii=False), encoding="utf-8")

    en_uso = _circuitos(json.loads((config.DIR_PROCESSED / "quito_circuitos.geojson")
                                   .read_text(encoding="utf-8")))
    censo_uso = _censo_con(config.DIR_PROCESSED / "quito_circuitos.geojson")
    comparar("Control: reconstrucción con todas las ubicaciones", en_uso,
             _circuitos(geo_todas["circuitos"]), censo_uso, _censo_con(ruta_todas), lineas)
    comparar("Sin 2026: reconstrucción hasta el corte", en_uso,
             _circuitos(geo_hasta["circuitos"]), censo_uso,
             _censo_con(DIR_SALIDA / "quito_circuitos.geojson"), lineas)

    texto = "\n".join(lineas) + "\n"
    SALIDA.write_text(texto, encoding="utf-8")
    print(texto)
    return 0


if __name__ == "__main__":
    sys.exit(main())
