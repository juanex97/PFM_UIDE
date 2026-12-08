"""
Convierte a Parquet los XLSX de la copia congelada (o de data/raw/ si
config.USAR_COPIA_CONGELADA es False) y levanta el inventario.

Separa automáticamente los archivos de DATOS de los DICCIONARIOS DE DATOS,
porque son cosas distintas. Un archivo es de datos si tiene la hoja
"Contenido" (la portada del MDI); los diccionarios no la tienen.

Uso:
    python -m src.preparar
    python -m src.preparar --dataset homicidios

Salidas:
    data/interim_<fecha de la copia>/<dataset>__<archivo>.parquet
    reports/inventario_archivos.csv
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd
import pyarrow.parquet as pq

from . import config
from .ckan import sha256_archivo
from .lector import xlsx_a_parquet
from .diccionarios import es_diccionario, tiene_portada

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("preparar")

INVENTARIO = config.DIR_REPORTES / "inventario_archivos.csv"


def _encabezado_mal_leido(parquet) -> bool:
    """
    True si el Parquet salió de la versión anterior del lector, que no
    encontraba el encabezado fuera de A1 y nombraba las columnas col_0, col_1…
    (le pasaba al histórico de armas 2017-2025).
    """
    return "col_0" in pq.read_schema(parquet).names


def archivos_a_convertir(clave: str) -> list:
    """
    Con la copia congelada: los archivos de su manifiesto, cada uno con su
    SHA-256 comprobado (si falta uno o no coincide, la conversión se detiene).
    Sin ella: todo lo que haya en data/raw/<clave>/.
    """
    if not config.USAR_COPIA_CONGELADA:
        carpeta = config.DIR_RAW / clave
        if not carpeta.exists():
            log.warning("%s: no hay carpeta %s (¿descargaste?)", clave, carpeta)
            return []
        return sorted(carpeta.glob("*.xls*"))

    archivos = []
    for ruta, esperado in config.archivos_copia(clave):
        if not ruta.exists():
            raise SystemExit(f"Falta {ruta}, que está en el manifiesto de la copia "
                             f"congelada ({config.MANIFIESTO_COPIA.name})")
        if sha256_archivo(ruta) != esperado:
            raise SystemExit(f"{ruta.name}: el SHA-256 no coincide con el manifiesto. "
                             "El archivo cambió después de congelar la copia.")
        archivos.append(ruta)
    if archivos:
        log.info("%s: %d archivo(s) de la copia del %s, SHA-256 verificado",
                 clave, len(archivos), config.FECHA_COPIA)
    else:
        log.warning("%s: no está en la copia congelada del %s; se omite",
                    clave, config.FECHA_COPIA)
    return archivos


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="XLSX -> Parquet")
    p.add_argument("--dataset", choices=sorted(config.DATASETS), action="append")
    p.add_argument("--rehacer", action="store_true",
                   help="Reconvertir aunque el Parquet ya exista")
    args = p.parse_args(argv)

    claves = args.dataset or config.claves_disponibles()
    filas: list[dict] = []
    hubo_datos = False

    for clave in claves:
        cfg = config.DATASETS[clave]
        archivos = archivos_a_convertir(clave)
        if not archivos:
            continue

        log.info("=" * 72)
        log.info("%s — %d archivo(s)", cfg["titulo"], len(archivos))
        log.info("=" * 72)

        for ruta in archivos:
            mb = ruta.stat().st_size / 1e6
            # se clasifica por la portada, no por el tamaño: el dd_historica
            # de homicidios pesa 93 MB y es un diccionario (hoja DD_CATEGORIAS)
            portada = tiene_portada(ruta)
            if not portada:
                filas.append({"dataset": clave, "archivo": ruta.name, "mb": round(mb, 2),
                              "rol": "diccionario", "filas": None, "columnas": None,
                              "hoja": "", "nombres_columnas": "", "parquet": ""})
                log.info("  [diccionario] %s", ruta.name)
                continue

            rol = "datos"
            if es_diccionario(ruta):
                rol = "datos (etiquetado como diccionario)"
                log.warning("  %s se llama diccionario pero tiene la hoja "
                            "'Contenido' de los archivos de datos: se trata como "
                            "datos", ruta.name)

            destino = config.DIR_INTERIM / f"{clave}__{ruta.stem}.parquet"
            if destino.exists() and not args.rehacer and _encabezado_mal_leido(destino):
                log.warning("  %s se convirtió sin encabezado (columnas col_0, "
                            "col_1…): se vuelve a convertir", ruta.name)
            elif destino.exists() and not args.rehacer:
                meta = pq.read_metadata(destino)
                log.info("  [ya convertido] %s (%s filas)", ruta.name,
                         f"{meta.num_rows:,}".replace(",", "."))
                filas.append({"dataset": clave, "archivo": ruta.name, "mb": round(mb, 2),
                              "rol": rol, "filas": meta.num_rows,
                              "columnas": meta.num_columns, "hoja": "",
                              "nombres_columnas": ";".join(meta.schema.names),
                              "parquet": str(destino)})
                hubo_datos = True
                continue

            try:
                info = xlsx_a_parquet(ruta, destino, hoja=config.hojas_datos(clave))
            except Exception as e:                               # noqa: BLE001
                log.error("  ERROR en %s: %s", ruta.name, e)
                filas.append({"dataset": clave, "archivo": ruta.name, "mb": round(mb, 2),
                              "rol": rol, "filas": None, "columnas": None,
                              "hoja": "", "nombres_columnas": "", "parquet": "",
                              "error": str(e)})
                continue

            hubo_datos = True
            filas.append({"dataset": clave, "rol": rol, **info})

    if not filas:
        log.error("No se procesó ningún archivo.")
        return 1

    inv = pd.DataFrame(filas)
    inv.to_csv(INVENTARIO, index=False)

    print("\n" + "=" * 78)
    print("  INVENTARIO DE ARCHIVOS")
    print("=" * 78)
    datos = inv[inv["rol"].astype(str).str.startswith("datos")]
    for clave, g in datos.groupby("dataset"):
        total = int(g["filas"].fillna(0).sum())
        print(f"\n  {config.DATASETS[clave]['titulo']}")
        for _, r in g.iterrows():
            n = "-" if pd.isna(r["filas"]) else f"{int(r['filas']):,}".replace(",", ".")
            print(f"     {r['archivo'][:58]:<58} {n:>12} filas")
        print(f"     {'TOTAL':<58} {f'{total:,}'.replace(',', '.'):>12} registros")
    gran_total = int(datos["filas"].fillna(0).sum())
    print("\n" + "-" * 78)
    print(f"  REGISTROS TOTALES EN LOS {datos['dataset'].nunique()} DATASETS: "
          f"{f'{gran_total:,}'.replace(',', '.')}")
    print("-" * 78)
    print(f"\n  Inventario guardado en {INVENTARIO}")
    return 0 if hubo_datos else 1


if __name__ == "__main__":
    sys.exit(main())
