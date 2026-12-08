"""Comprobación permanente con los datos reales de 2025 (tramo de validación).

Solo toca 2025 y ningún modelo: la persistencia (h_36) debe captar 48 de los
194 homicidios con K = 9. No calcula ni muestra nada de 2026.

Ejecutar desde la carpeta del proyecto:  python -m pytest tests/test_datos_reales.py
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, contraste, modelado  # noqa: E402

# se salta si no está la copia congelada
pytestmark = pytest.mark.skipif(not config.DIR_INTERIM.exists(), reason="sin copia congelada")


def test_la_persistencia_en_2025_acierta_48_de_194():
    codigos, poligonos, _, _ = modelado.universo()
    P = modelado.paneles(codigos)
    W = modelado.vecindad(codigos, poligonos)
    t = modelado.tabla_modelo(P, W, pd.Series(0, index=codigos))
    v = modelado.tramo(t, "validacion")
    positivos = v["y"] == 1
    assert positivos.sum() == 194
    assert contraste.captados(v, "h_36")[positivos].sum() == 48
