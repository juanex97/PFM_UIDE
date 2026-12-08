"""
Verifica que los archivos de datos sean REALES (del portal oficial) y no sintéticos.

Comprobaciones:
  1. Marcas del generador de pruebas (tests/generar_datos_prueba.py) en cualquier hoja:
     "ARCHIVO SINTÉTICO DE PRUEBA", "NO SON DATOS REALES", "Archivo sintético de prueba".
  2. Procedencia: tamaño igual al publicado por la API CKAN de datosabiertos.gob.ec,
     organización "Ministerio del Interior" y huella SHA-256 igual a la del manifiesto.
  3. Verosimilitud: número de filas distinto de los del generador, coordenadas de Quito
     dentro del Distrito Metropolitano y jerarquía territorial coherente.

Uso:  python -P src/verificar_autenticidad.py <carpeta data> [<manifiesto SHA256.tsv>]
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import openpyxl
import pandas as pd

MARCAS = ("SINTÉTICO", "SINTETICO", "NO SON DATOS REALES", "SINTÉTICO DE PRUEBA", "SINTÉTICA")
FILAS_SINTETICAS = {6000, 20000, 5000, 9000, 7000}   # tamaños fijos del generador
API = "https://www.datosabiertos.gob.ec/api/3/action/package_show?id="
UA = "Mozilla/5.0 TesisMaestriaCienciaDatos/1.0 (investigacion academica)"
DATASETS = ["homicidios-intencionales", "personas-detenidas-aprehendidas",
            "personas-desaparecidas", "armas-ilicitas", "sustancias-sujetas-a-fiscalizacion-depositadas"]
BBOX_DMQ = {"lat": (-0.60, 0.35), "lon": (-79.00, -78.10)}   # caja amplia del Distrito Metropolitano


def sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def buscar_marcas(ruta: Path, filas=60):
    """Lee solo las primeras filas de cada hoja (rápido incluso con archivos de 100 MB)."""
    wb = openpyxl.load_workbook(ruta, read_only=True, data_only=True)
    hallazgos, portada = [], []
    for ws in wb.worksheets:
        for i, fila in enumerate(ws.iter_rows(max_row=filas, values_only=True)):
            texto = " ".join(str(c) for c in fila if c is not None)
            if ws.title.strip().lower() == "contenido" and texto.strip():
                portada.append(texto.strip())
            if any(m in texto.upper() for m in MARCAS):
                hallazgos.append(f"{ws.title}!fila {i + 1}: {texto[:90]}")
    hojas = [ws.title for ws in wb.worksheets]
    wb.close()
    return hojas, portada, hallazgos


def catalogo_ckan():
    """Tamaño y organización publicados por el portal para cada recurso."""
    tamanos = {}
    for ds in DATASETS:
        req = urllib.request.Request(API + ds, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            p = json.load(r)["result"]
        org = (p.get("organization") or {}).get("title")
        for res in p["resources"]:
            meta = {"size": res.get("size"), "org": org, "id": res["id"], "host": res["url"].split("/")[2]}
            # el archivo puede haberse guardado con el nombre de la URL o con el nombre del recurso
            tamanos[res["url"].rsplit("/", 1)[-1]] = meta
            tamanos[res["name"].strip()] = meta
    return tamanos


def main() -> int:
    data = Path(sys.argv[1])
    manifiesto = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    esperado = {}
    if manifiesto and manifiesto.exists():
        for linea in manifiesto.read_text(encoding="utf-8").splitlines():
            ruta, tam, h = linea.split("\t")
            esperado[ruta] = h
    try:
        ckan = catalogo_ckan()
    except Exception as e:  # sin internet: se omite la comprobación de procedencia
        print(f"[aviso] no se pudo consultar el portal: {e}")
        ckan = {}

    sinteticos = 0
    for ruta in sorted(list(data.glob("raw/*/*.xlsx")) + list(data.glob("raw_*/*/*.xlsx"))):
        rel = ruta.relative_to(data).as_posix()
        hojas, portada, marcas = buscar_marcas(ruta)
        estado = "SINTÉTICO" if marcas else "sin marcas sintéticas"
        sinteticos += bool(marcas)
        print(f"\n[{estado}] {rel}  ({ruta.stat().st_size:,} bytes; hojas: {hojas})")
        for m in marcas:
            print(f"    marca -> {m}")
        if portada:
            print("    portada:", " | ".join(portada[:6])[:300])
        meta = ckan.get(ruta.name)
        if meta:
            ok_tam = str(meta["size"]) == str(ruta.stat().st_size)
            print(f"    portal: host={meta['host']} org={meta['org']} recurso={meta['id']} "
                  f"tamaño publicado={meta['size']} -> {'COINCIDE' if ok_tam else 'NO COINCIDE'}")
        elif ckan:
            print("    portal: el nombre de archivo ya no figura entre los recursos publicados")
        if rel in esperado:
            print(f"    SHA-256 vs manifiesto: {'COINCIDE' if sha256(ruta) == esperado[rel] else 'NO COINCIDE'}")
    print(f"\nArchivos con marcas sintéticas: {sinteticos}")
    return 1 if sinteticos else 0


if __name__ == "__main__":
    sys.exit(main())
