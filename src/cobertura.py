"""
Cobertura temporal de cada dataset frente al período de la investigación.

Responde a una pregunta que el resto del pipeline no se hace: ¿los archivos
convertidos cubren la ventana de antecedentes (enero 2020 a diciembre 2022) y
el período de estudio (enero 2023 a agosto 2026)? Así se vio que armas ilícitas
solo aportaba enero-agosto de 2026 mientras el histórico 2017-2025 no se leía.

También avisa cuando un mismo mes aparece en más de un archivo, por ejemplo
enero-julio y enero-agosto de 2026, que son dos versiones del mismo recurso:
sumarlas contaría dos veces los mismos registros.

Uso:
    python -m src.cobertura
    python -m src.cobertura --dataset armas

Salida: reports/cobertura_temporal.csv
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd
import pyarrow.parquet as pq

from . import config
from .lector import leer_parquet

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("cobertura")

SALIDA = config.DIR_REPORTES / "cobertura_temporal.csv"


def _meses_por_archivo(clave: str, col: str) -> dict[str, pd.Series]:
    """Registros por mes de cada Parquet del dataset, dentro del período."""
    desde = pd.Timestamp(config.INICIO_ANTECEDENTES)
    hasta = pd.Timestamp(config.FIN_ESTUDIO)
    salida = {}
    for ruta in sorted(config.DIR_INTERIM.glob(f"{clave}__*.parquet")):
        nombre = ruta.stem.split("__", 1)[1]
        if col not in pq.read_schema(ruta).names:
            log.warning("  %s: no tiene la columna '%s' (¿encabezado mal "
                        "leído o es un diccionario?)", nombre, col)
            continue
        fechas = leer_parquet(ruta, [col])[col].dropna()
        fechas = fechas[(fechas >= desde) & (fechas <= hasta)]
        if fechas.empty:
            log.info("  %s: sin registros entre %s y %s", nombre,
                     config.INICIO_ANTECEDENTES, config.FIN_ESTUDIO)
            continue
        salida[nombre] = fechas.dt.to_period("M").value_counts().sort_index()
    return salida


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Cobertura temporal por dataset")
    p.add_argument("--dataset", choices=sorted(config.DATASETS), action="append")
    args = p.parse_args(argv)

    periodo = pd.period_range(config.INICIO_ANTECEDENTES, config.FIN_ESTUDIO, freq="M")
    filas: list[dict] = []
    avisos: list[str] = []

    for clave in args.dataset or config.claves_disponibles():
        cfg = config.DATASETS[clave]
        col = cfg.get("col_fecha")
        if not col:
            continue
        meses = _meses_por_archivo(clave, col)
        for nombre, s in meses.items():
            filas.append({"dataset": clave, "archivo": nombre,
                          "desde": str(s.index.min()), "hasta": str(s.index.max()),
                          "meses": len(s), "registros": int(s.sum())})

        cubiertos = set().union(*(s.index for s in meses.values())) if meses else set()
        faltan = [m for m in periodo if m not in cubiertos]
        if faltan:
            avisos.append(f"{cfg['titulo']}: faltan {len(faltan)} de {len(periodo)} "
                          f"meses ({faltan[0]} a {faltan[-1]}). Revisa que el "
                          f"histórico esté descargado y bien leído "
                          f"({config.url_dataset(clave)}).")

        conteo = pd.concat([s.index.to_series() for s in meses.values()]).value_counts() \
            if meses else pd.Series(dtype=int)
        dobles = sorted(conteo[conteo > 1].index)
        if dobles:
            avisos.append(f"{cfg['titulo']}: {len(dobles)} mes(es) aparecen en más "
                          f"de un archivo ({dobles[0]} a {dobles[-1]}). Si son "
                          f"versiones del mismo recurso (p. ej. enero-julio y "
                          f"enero-agosto), sumarlas cuenta dos veces esos meses.")

    if not filas:
        log.error("No hay Parquet con fechas. Ejecuta src.preparar primero.")
        return 1

    tabla = pd.DataFrame(filas)
    tabla.to_csv(SALIDA, index=False)

    print("\n" + "=" * 78)
    print(f"  COBERTURA TEMPORAL  ·  período {periodo[0]} a {periodo[-1]} "
          f"({len(periodo)} meses)")
    print("=" * 78)
    for clave, g in tabla.groupby("dataset", sort=False):
        print(f"\n  {config.DATASETS[clave]['titulo']}")
        for _, r in g.iterrows():
            n = f"{r['registros']:,}".replace(",", ".")
            print(f"     {r['archivo'][:50]:<50} {r['desde']} a {r['hasta']} "
                  f"{n:>10}")
    print()
    if avisos:
        for a in avisos:
            log.warning(a)
    else:
        log.info("Todos los datasets cubren el período sin meses repetidos.")
    print(f"\n  Detalle guardado en {SALIDA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
