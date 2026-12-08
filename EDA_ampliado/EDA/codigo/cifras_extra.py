"""Cifras del 3.2.4 que no están en otra tabla: se guardan para poder cotejarlas.

Ejecutar desde Descargas/EDA/codigo:
    python -B cifras_extra.py
Escribe salidas/tablas/homicidios_cifras_extra.csv (no escribe en la carpeta compartida).
"""
import sys

sys.dont_write_bytecode = True

import pandas as pd  # noqa: E402

from src import config  # noqa: E402
from src import eda_circuitos as ec  # noqa: E402

cod, _, _ = ec.universo()
regs, _ = ec.registros_quito(cod)
p = ec.paneles(regs, cod, ec.INICIO, ec.FIN)["homicidios"]
desde_2023 = p.loc[:, p.columns >= pd.Period("2023-01", "M")]
total = p.sum(axis=1)

cifras = {
    "homicidios_por_circuito_media_2020_2026": round(total.mean(), 1),
    "homicidios_por_circuito_mediana_2020_2026": round(total.median(), 1),
    "circuitos_mes_2020_2026": int(p.size),
    "pct_circuitos_mes_sin_homicidio_2020_2026": round(100 * (p == 0).values.mean(), 1),
    "pct_circuitos_mes_sin_homicidio_2023_2026": round(100 * (desde_2023 == 0).values.mean(), 1),
    "pct_homicidios_en_circuito_mes_con_un_caso": round(
        100 * p.values[p.values == 1].sum() / p.values.sum(), 1),
}
salida = config.DIR_TABLAS / "homicidios_cifras_extra.csv"
pd.Series(cifras, name="valor").to_csv(salida, encoding="utf-8")
print(pd.Series(cifras).to_string())
