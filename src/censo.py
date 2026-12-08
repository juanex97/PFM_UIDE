"""
Variables estructurales del Censo de Población y Vivienda 2022 (INEC) por circuito.

Fuentes (INEC, descargadas el 2026-11-29 a data/external/censo2022/, con SHA-256
en SHA256.txt):
  BDD_CPV2022_SECT_CSV.zip  base del censo a nivel de sector censal (personas,
                            hogares y viviendas), ecuadorencifras.gob.ec
  CapaSectores.zip          capa de sectores censales anonimizados del geoportal
                            (GeoPackage en UTM 17 S; se lee con sqlite3, sin GDAL)

Pasos
  1. Extraer: se leen del zip nacional solo las filas del cantón Quito (I01 = 17,
     I02 = 01) y las columnas necesarias; se guardan en Parquet locales.
  2. Contar por sector (clave de 12 dígitos: PARROQ + I04 zona + I05 sector).
     Solo se cuentan personas, hogares y viviendas: nada de personas sale de aquí.
  3. Interpolar a circuitos por superficie: cada sector reparte sus conteos entre
     los circuitos que lo cortan, en proporción al área compartida. En la zona
     urbana los sectores son pequeños (unas 150 viviendas), así que casi todos
     caen enteros en un circuito.
  4. Calcular los indicadores del circuito como cociente de conteos (no como
     promedio de porcentajes), así cada sector pesa según su población.

Indicadores (prefijo cen_, iguales en todos los meses)
  cen_log_poblacion      log de las personas empadronadas (exposición)
  cen_log_densidad       log de habitantes por km² del circuito
  cen_nbi                % de personas en hogares pobres por NBI (cálculo del INEC)
  cen_escolaridad        años promedio de escolaridad, 24 años y más
  cen_ninis              % de 15 a 24 años que no asisten a educación ni están ocupados
  cen_hombres_15_29      % de la población que son hombres de 15 a 29 años
  cen_hacinamiento       % de hogares hacinados (cálculo del INEC)
  cen_desempleo          desocupados / fuerza de trabajo
  cen_no_propia          % de hogares en vivienda arrendada, prestada o por servicios
  cen_deficit_servicios  % de viviendas ocupadas sin agua de red pública,
                         alcantarillado o recolección de basura (alguno de los tres)
  cen_desocupadas        % de viviendas particulares desocupadas
  cen_migracion          % de personas de 5 años y más que hace 5 años vivían en
                         otra ciudad o parroquia del país, o en otro país

No se usan etnia, nacionalidad ni discapacidad (salvaguarda de minimización).

Licencia del INEC: los microdatos no se redistribuyen; solo se publican
resultados agregados y se cita la fuente. Por eso data/external/censo2022/
queda fuera del control de versiones y lo único que sale de este módulo es la
tabla agregada por circuito.

Uso:
    python -m src.censo            extrae (si hace falta), interpola y guarda
    python -m src.censo --rehacer  vuelve a extraer desde el zip

Salida: data/processed/censo2022_circuitos.csv
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import sqlite3
import sys
import zipfile

import numpy as np
import pandas as pd
from pyproj import Transformer
from shapely import from_wkb, make_valid
from shapely import transform as shapely_transform
from shapely.geometry import shape
from shapely.strtree import STRtree

from . import config

log = logging.getLogger("censo")

DIR = config.RAIZ / "data" / "external" / "censo2022"
ZIP_BASE = DIR / "BDD_CPV2022_SECT_CSV.zip"
ZIP_CAPA = DIR / "CapaSectores.zip"
GPKG = "sectores_anonimizados.gpkg"  # dentro de CapaSectores.zip; EPSG:32717, código sec_anm
SALIDA = config.DIR_PROCESSED / "censo2022_circuitos.csv"
GEO = config.DIR_PROCESSED / "quito_circuitos.geojson"
CANTON = ("17", "01")
UTM = "EPSG:32717"                   # UTM 17 S, para medir áreas en metros

ID = ["I01", "I02", "PARROQ", "I04", "I05"]
COLUMNAS = {
    "Poblacion": ID + ["P02", "P03", "P09", "P15", "CONDACT1", "ESCOLA", "NBI"],
    "Hogar": ID + ["H09", "HAC", "NBI"],
    "Vivienda": ID + ["V0201R", "V09", "V10", "V11", "V14", "TOTPER"],
}

VARIABLES = ("cen_log_poblacion", "cen_log_densidad", "cen_nbi", "cen_escolaridad",
             "cen_ninis", "cen_hombres_15_29", "cen_hacinamiento", "cen_desempleo",
             "cen_no_propia", "cen_deficit_servicios", "cen_desocupadas", "cen_migracion")

DESCRIPCION = {
    "cen_log_poblacion": "log de la población empadronada",
    "cen_log_densidad": "log de habitantes por km²",
    "cen_nbi": "% de personas pobres por NBI",
    "cen_escolaridad": "años promedio de escolaridad (24 años y más)",
    "cen_ninis": "% de 15-24 años que no estudian ni están ocupados",
    "cen_hombres_15_29": "% de hombres de 15 a 29 años",
    "cen_hacinamiento": "% de hogares hacinados",
    "cen_desempleo": "desocupados / fuerza de trabajo",
    "cen_no_propia": "% de hogares en vivienda no propia",
    "cen_deficit_servicios": "% de viviendas sin agua de red, alcantarillado o recolección",
    "cen_desocupadas": "% de viviendas particulares desocupadas",
    "cen_migracion": "% que hace 5 años vivía en otro lugar",
}


# ---------------------------------------------------------------------------
# 1. Extracción de Quito
# ---------------------------------------------------------------------------
def _parquet(tabla: str):
    return DIR / f"quito_{tabla.lower()}.parquet"


def extraer(rehacer: bool = False) -> None:
    """Filas del cantón Quito de las tres tablas del censo, en Parquet locales."""
    if not ZIP_BASE.exists():
        raise SystemExit(f"Falta {ZIP_BASE.relative_to(config.RAIZ)} (ver el docstring)")
    with zipfile.ZipFile(ZIP_BASE) as z:
        for tabla, cols in COLUMNAS.items():
            destino = _parquet(tabla)
            if destino.exists() and not rehacer:
                continue
            miembro = next(i for i in z.infolist() if i.filename.endswith(f"_{tabla}_Sector.csv"))
            log.info("  extrayendo %s (%.0f MB sin comprimir)", tabla, miembro.file_size / 1e6)
            partes = []
            with z.open(miembro) as f:
                for trozo in pd.read_csv(io.TextIOWrapper(f, encoding="latin-1"), sep=";",
                                         usecols=cols, dtype=str, chunksize=1_000_000):
                    trozo = trozo[(trozo["I01"] == CANTON[0]) & (trozo["I02"] == CANTON[1])]
                    partes.append(trozo)
            d = pd.concat(partes, ignore_index=True)
            d.insert(0, "sector", d["PARROQ"] + d["I04"] + d["I05"])
            d = d.drop(columns=ID)
            d.to_parquet(destino, index=False)
            log.info("    %s filas de Quito", f"{len(d):,}".replace(",", "."))


# ---------------------------------------------------------------------------
# 2. Conteos por sector
# ---------------------------------------------------------------------------
def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def conteos_por_sector() -> pd.DataFrame:
    p = pd.read_parquet(_parquet("Poblacion"))
    h = pd.read_parquet(_parquet("Hogar"))
    v = pd.read_parquet(_parquet("Vivienda"))

    edad, sexo, act = _num(p["P03"]), _num(p["P02"]), _num(p["CONDACT1"])
    esc, asiste, antes = _num(p["ESCOLA"]), _num(p["P15"]), _num(p["P09"])
    nbi_p = _num(p["NBI"])
    jov = edad.between(15, 24)
    adulto = (edad >= 24) & esc.notna()
    P = pd.DataFrame({
        "sector": p["sector"],
        "personas": 1,
        "hombres_15_29": ((sexo == 1) & edad.between(15, 29)).astype(int),
        "jovenes_15_24": jov.astype(int),
        "ninis_15_24": (jov & (asiste == 2) & (act != 2)).astype(int),
        "adultos_24": adulto.astype(int),
        "escolaridad_suma": esc.where(adulto, 0),
        "fuerza_trabajo": act.isin([2, 3]).astype(int),
        "desocupados": (act == 3).astype(int),
        "residencia_5_base": antes.isin([1, 2, 3]).astype(int),
        "migrantes_5": antes.isin([2, 3]).astype(int),
        "nbi_base": nbi_p.isin([1, 2]).astype(int),
        "nbi_pobres": (nbi_p == 1).astype(int),
    }).groupby("sector").sum()

    tenencia, hac = _num(h["H09"]), _num(h["HAC"])
    H = pd.DataFrame({
        "sector": h["sector"],
        "hogares": 1,
        "tenencia_base": tenencia.notna().astype(int),
        "no_propia": tenencia.isin([4, 5, 6]).astype(int),
        "hac_base": hac.isin([1, 2]).astype(int),
        "hacinados": (hac == 1).astype(int),
    }).groupby("sector").sum()

    ocup = _num(v["V0201R"])
    agua, excretas, basura = _num(v["V10"]), _num(v["V11"]), _num(v["V14"])
    con_datos = agua.notna() & excretas.notna() & basura.notna()
    deficit = con_datos & ((agua != 1) | (excretas != 1) | ~basura.isin([1, 2]))
    V = pd.DataFrame({
        "sector": v["sector"],
        "viviendas_particulares": ocup.notna().astype(int),
        "desocupadas": (ocup == 3).astype(int),
        "servicios_base": con_datos.astype(int),
        "deficit_servicios": deficit.astype(int),
    }).groupby("sector").sum()

    return P.join(H, how="outer").join(V, how="outer").fillna(0)


# ---------------------------------------------------------------------------
# 3. Sectores censales y circuitos
# ---------------------------------------------------------------------------
def _wkb_de_gpkg(blob: bytes) -> bytes:
    """Quita la cabecera de GeoPackage (magic, versión, banderas, sobre) y deja el WKB."""
    if blob[:2] != b"GP":
        raise ValueError("geometría que no es GeoPackage")
    sobre = (blob[3] >> 1) & 0b111                 # 0 sin sobre; 1: 32 bytes; 2-3: 48; 4: 64
    return blob[8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[sobre]:]


def _leer_capa() -> tuple[dict, pd.Series]:
    """Polígonos (UTM 17 S) y población de los sectores de Quito, desde la GeoPackage del INEC."""
    gpkg = DIR / GPKG
    if not gpkg.exists():
        with zipfile.ZipFile(ZIP_CAPA) as z:
            z.extract(GPKG, DIR)
    con = sqlite3.connect(gpkg)
    tabla, srs = con.execute("select table_name, srs_id from gpkg_contents "
                             "where data_type = 'features'").fetchone()
    if srs != 32717:
        raise SystemExit(f"La capa de sectores está en EPSG:{srs}; se esperaba 32717 (UTM 17 S)")
    filas = con.execute(f"select sec_anm, pob_t, geom from '{tabla}' "
                        f"where canton = '{''.join(CANTON)}'").fetchall()
    con.close()
    sectores = {s: from_wkb(_wkb_de_gpkg(g)) for s, _, g in filas}
    pob_capa = pd.Series({s: p for s, p, _ in filas}, dtype=float)
    log.info("  capa: %d sectores de Quito (%s personas según la capa)", len(sectores),
             f"{int(pob_capa.sum()):,}".replace(",", "."))
    return sectores, pob_capa


def _a_utm(geoms: dict, origen: str) -> dict:
    t = Transformer.from_crs(origen, UTM, always_xy=True).transform
    mover = lambda xy: np.column_stack(t(xy[:, 0], xy[:, 1]))   # noqa: E731
    return {k: make_valid(shapely_transform(g, mover)) for k, g in geoms.items()}


def pesos_sector_circuito() -> tuple[pd.DataFrame, pd.Series]:
    """Proporción del área de cada sector que cae en cada circuito, y km² de cada circuito."""
    sectores, _ = _leer_capa()
    g = json.loads(GEO.read_text(encoding="utf-8"))
    circuitos = _a_utm({f["properties"]["codigo"]: shape(f["geometry"]) for f in g["features"]},
                       "EPSG:4326")
    codigos = list(circuitos)
    arbol = STRtree([circuitos[c] for c in codigos])
    filas = []
    for sector, geom in sectores.items():
        geom = geom if geom.is_valid else make_valid(geom)
        area = geom.area
        for j in arbol.query(geom):
            inter = geom.intersection(circuitos[codigos[j]]).area
            if inter > 0:
                filas.append((sector, codigos[j], inter / area))
    pesos = pd.DataFrame(filas, columns=["sector", "circuito", "peso"])
    # lo que queda fuera de todos los circuitos (bordes) se reparte entre los que sí lo cortan
    pesos["peso"] /= pesos.groupby("sector")["peso"].transform("sum")
    km2 = pd.Series({c: g.area / 1e6 for c, g in circuitos.items()})
    return pesos, km2


# ---------------------------------------------------------------------------
# 4. Indicadores por circuito
# ---------------------------------------------------------------------------
def construir(rehacer: bool = False) -> pd.DataFrame:
    extraer(rehacer)
    conteos = conteos_por_sector()
    pesos, km2 = pesos_sector_circuito()

    sin_capa = conteos.index.difference(pesos["sector"].unique())
    pob_sin = conteos.loc[sin_capa, "personas"].sum()
    log.info("  sectores con datos: %d; sin polígono: %d (%.2f %% de la población)",
             len(conteos), len(sin_capa), 100 * pob_sin / conteos["personas"].sum())

    m = pesos.merge(conteos, left_on="sector", right_index=True)
    c = m[conteos.columns].mul(m["peso"], axis=0).groupby(m["circuito"]).sum()

    def razon(a, b):
        return c[a] / c[b].where(c[b] > 0)

    t = pd.DataFrame(index=c.index)
    t["cen_log_poblacion"] = np.log1p(c["personas"])
    t["cen_log_densidad"] = np.log1p(c["personas"] / km2.reindex(c.index))
    t["cen_nbi"] = razon("nbi_pobres", "nbi_base")
    t["cen_escolaridad"] = razon("escolaridad_suma", "adultos_24")
    t["cen_ninis"] = razon("ninis_15_24", "jovenes_15_24")
    t["cen_hombres_15_29"] = razon("hombres_15_29", "personas")
    t["cen_hacinamiento"] = razon("hacinados", "hac_base")
    t["cen_desempleo"] = razon("desocupados", "fuerza_trabajo")
    t["cen_no_propia"] = razon("no_propia", "tenencia_base")
    t["cen_deficit_servicios"] = razon("deficit_servicios", "servicios_base")
    t["cen_desocupadas"] = razon("desocupadas", "viviendas_particulares")
    t["cen_migracion"] = razon("migrantes_5", "residencia_5_base")
    t.insert(0, "poblacion", c["personas"].round().astype(int))
    t.insert(1, "km2", km2.reindex(c.index).round(3))
    t.index.name = "circuito"
    return t.sort_index()


def cargar(codigos: list[str] | None = None) -> pd.DataFrame | None:
    """Tabla por circuito ya construida, o None si todavía no existe."""
    if not SALIDA.exists():
        return None
    t = pd.read_csv(SALIDA, dtype={"circuito": str}).set_index("circuito")
    if codigos is not None:
        faltan = set(codigos) - set(t.index)
        if faltan:
            raise SystemExit(f"El censo no cubre {len(faltan)} circuitos: {sorted(faltan)[:5]}")
        t = t.reindex(codigos)
    return t


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    ap = argparse.ArgumentParser(description="Censo 2022 por circuito")
    ap.add_argument("--rehacer", action="store_true", help="volver a extraer desde el zip")
    a = ap.parse_args(argv)
    t = construir(a.rehacer)
    t.to_csv(SALIDA, float_format="%.6f")
    log.info("  %d circuitos, %s personas en %s", len(t),
             f"{t['poblacion'].sum():,}".replace(",", "."), SALIDA.relative_to(config.RAIZ))
    print(t[list(VARIABLES)].describe().T.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
