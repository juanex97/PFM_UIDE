"""
Parroquias del cantón Quito según la División Político-Administrativa del INEC.

Uso:
    python -m src.parroquias            # descarga (una sola vez) y extrae Quito
    python -m src.parroquias --listar   # qué trae el ZIP, sin extraer nada

Salidas:
    data/raw/cartografia_inec/SHP_DPA_2012.zip
    data/raw/cartografia_inec/MANIFIESTO_SHA256.tsv
    data/processed/quito_parroquias.geojson

Fuente: INEC, Clasificador Geográfico Estadístico, DPA 2012. Es el último año
con shapefile nacional en el geoportal; desde 2015 los ZIP solo traen listados
de códigos, y la geodatabase de 2021 pesa 2,8 GB. Las parroquias del Distrito
Metropolitano no han cambiado de límites desde entonces.

En la DPA las 32 parroquias urbanas de Quito forman un solo polígono, la
cabecera cantonal (código 170150, "QUITO"); las rurales vienen una por una.

El ZIP no se descomprime: se leen en memoria solo los archivos de la capa de
parroquias. Si el SHA-256 deja de coincidir con el del manifiesto, se detiene.

Requiere además: pyshp, pyproj, shapely>=2.1.
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import requests
import shapefile
import shapely
from pyproj import CRS, Transformer
from shapely.geometry import mapping, shape

from . import config
from .ckan import sha256_archivo

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("parroquias")

URL = ("https://www.ecuadorencifras.gob.ec/documentos/web-inec/Cartografia/"
       "Clasificador_Geografico/2012/SHP.zip")
DIR_DESTINO = config.DIR_RAW / "cartografia_inec"
ZIP = DIR_DESTINO / "SHP_DPA_2012.zip"
MANIFIESTO = DIR_DESTINO / "MANIFIESTO_SHA256.tsv"
SALIDA = config.DIR_PROCESSED / "quito_parroquias.geojson"

CODIGO_CANTON = "1701"               # Quito (DPA: provincia 17, cantón 01)
CABECERA = "170150"                  # la parroquia urbana, ciudad de Quito
TOLERANCIA = 0.0002                  # grados (~20 m), sin abrir huecos entre vecinas


# ===========================================================================
# Descarga
# ===========================================================================
def descargar() -> Path:
    """Baja el ZIP si no está y lo verifica contra el manifiesto si ya está."""
    DIR_DESTINO.mkdir(parents=True, exist_ok=True)
    if ZIP.exists():
        if MANIFIESTO.exists():
            esperado = MANIFIESTO.read_text(encoding="utf-8").split("\t")[2]
            if sha256_archivo(ZIP) != esperado:
                raise SystemExit(f"{ZIP.name}: el SHA-256 no coincide con {MANIFIESTO.name}. "
                                 "Bórralo para volver a descargarlo.")
        log.info("  [ya descargado] %s", ZIP.name)
        return ZIP

    log.info("Descargando %s", URL)
    parcial = ZIP.with_suffix(".zip.parcial")
    with requests.get(URL, stream=True, timeout=config.TIMEOUT,
                      headers={"User-Agent": config.USER_AGENT}) as r:
        r.raise_for_status()
        with open(parcial, "wb") as f:
            for bloque in r.iter_content(1 << 20):
                f.write(bloque)
    if not zipfile.is_zipfile(parcial):
        parcial.unlink()
        raise SystemExit("Lo descargado no es un ZIP (¿el INEC cambió la dirección?)")
    parcial.replace(ZIP)
    sha = sha256_archivo(ZIP)
    MANIFIESTO.write_text(f"{ZIP.name}\t{ZIP.stat().st_size}\t{sha}\t{URL}\t"
                          f"{date.today().isoformat()}\n", encoding="utf-8")
    log.info("  %s (%.1f MB), SHA-256 %s", ZIP.name, ZIP.stat().st_size / 1e6, sha)
    return ZIP


# ===========================================================================
# Lectura
# ===========================================================================
def _capa_parroquias(z: zipfile.ZipFile) -> str:
    """Ruta dentro del ZIP del .shp de parroquias (sin extensión)."""
    candidatos = [n for n in z.namelist()
                  if n.lower().endswith(".shp") and "parroq" in Path(n).name.lower()]
    if len(candidatos) != 1:
        raise SystemExit(f"No encuentro una única capa de parroquias en el ZIP: {candidatos}")
    return candidatos[0][:-4]


def _campo(campos: list[str], registros: list[list], prueba) -> str:
    """Primer campo cuyos valores cumplen `prueba` en todos los registros."""
    for i, nombre in enumerate(campos):
        if all(prueba(str(r[i]).strip()) for r in registros):
            return nombre
    raise SystemExit(f"No reconozco los campos de la capa: {campos}")


def leer_quito(ruta_zip: Path) -> list[dict]:
    with zipfile.ZipFile(ruta_zip) as z:
        base = _capa_parroquias(z)
        nombres = {n.lower(): n for n in z.namelist()}
        partes = {ext: io.BytesIO(z.read(nombres[f"{base}.{ext}".lower()]))
                  for ext in ("shp", "shx", "dbf")}
        prj = z.read(nombres[f"{base}.prj".lower()]).decode("latin-1")
    log.info("  capa: %s", base)

    lector = shapefile.Reader(**partes, encoding="latin-1")
    campos = [f[0] for f in lector.fields[1:]]
    registros = [list(r) for r in lector.records()]
    f_codigo = _campo(campos, registros, lambda v: len(v) == 6 and v.isdigit())
    f_nombre = _campo(campos, registros,
                      lambda v: any(c.isalpha() for c in v) and not v.isdigit()
                      and len(v) > 2)
    i_cod, i_nom = campos.index(f_codigo), campos.index(f_nombre)
    log.info("  campos: código = %s, nombre = %s", f_codigo, f_nombre)

    a_wgs84 = Transformer.from_crs(CRS.from_wkt(prj), "EPSG:4326", always_xy=True)
    salida = []
    for forma, reg in zip(lector.shapes(), registros):
        codigo = str(reg[i_cod]).strip()
        if not codigo.startswith(CODIGO_CANTON):
            continue
        g = shapely.make_valid(shape(forma.__geo_interface__))
        g = shapely.transform(g, lambda xy: np.column_stack(a_wgs84.transform(xy[:, 0], xy[:, 1])))
        salida.append({"codigo": codigo, "nombre": str(reg[i_nom]).strip(),
                       "tipo": "urbana" if codigo == CABECERA else "rural",
                       "geometry": g})
    if not salida:
        raise SystemExit(f"La capa no trae parroquias del cantón {CODIGO_CANTON}")
    geoms = shapely.coverage_simplify([p["geometry"] for p in salida], TOLERANCIA)
    for p, g in zip(salida, geoms):
        p["geometry"] = g
    return sorted(salida, key=lambda p: p["codigo"])


def cargar() -> list[dict] | None:
    """Parroquias de Quito ya extraídas (None si aún no se ejecutó este módulo)."""
    if not SALIDA.exists():
        return None
    fc = json.loads(SALIDA.read_text(encoding="utf-8"))
    return [{**f["properties"], "geometry": shape(f["geometry"])} for f in fc["features"]]


# ===========================================================================
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Parroquias de Quito (INEC, DPA 2012)")
    p.add_argument("--listar", action="store_true", help="Mostrar el contenido del ZIP")
    args = p.parse_args(argv)

    ruta = descargar()
    if args.listar:
        with zipfile.ZipFile(ruta) as z:
            for info in z.infolist():
                print(f"  {info.file_size / 1e6:8.2f} MB  {info.filename}")
        return 0

    parroquias = leer_quito(ruta)
    fc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "geometry": mapping(p.pop("geometry")), "properties": p}
        for p in parroquias]}
    SALIDA.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
    rurales = sum(p["tipo"] == "rural" for p in parroquias)
    log.info("  %s: %d parroquias (1 urbana, %d rurales)", SALIDA.name,
             len(parroquias), rurales)
    return 0


if __name__ == "__main__":
    sys.exit(main())
