"""Pruebas de analisis/situacion_desaparecidas.py, solo con datos sintéticos.

Comprueban que el resumen filtra por cantón y por período (con el último día
incluido aunque tenga hora) y que normaliza la situación antes de contar.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_situacion_desaparecidas.py
"""
import importlib.util
from pathlib import Path

import pandas as pd

RUTA = Path(__file__).resolve().parents[1] / "analisis" / "situacion_desaparecidas.py"
spec = importlib.util.spec_from_file_location("situacion_desaparecidas", RUTA)
SD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SD)


def _datos():
    return pd.DataFrame({
        "fecha": pd.to_datetime(["2019-12-31 00:00", "2020-01-01 00:00", "2021-05-10 00:00",
                                 "2023-03-03 00:00", "2026-08-31 23:10", "2026-09-01 00:00",
                                 "2022-02-02 00:00"]),
        "canton": ["QUITO", "Quito ", "QUITO", "QUITO", "QUITO", "QUITO", "GUAYAQUIL"],
        "situacion": ["ENCONTRADO", "encontrado", "FALLECIDO", "ENCONTRADO", " DESAPARECIDO",
                      "ENCONTRADO", "ENCONTRADO"],
    })


def test_resumen_filtra_canton_y_periodo():
    r = SD.resumen_situacion(_datos(), "QUITO", "2020-01-01", "2026-08-31")
    assert r["n"] == 4
    assert r["conteos"] == {"ENCONTRADO": 2, "FALLECIDO": 1, "DESAPARECIDO": 1}


def test_resumen_calcula_porcentajes():
    r = SD.resumen_situacion(_datos(), "QUITO", "2020-01-01", "2026-08-31")
    assert r["pct"]["ENCONTRADO"] == 50.0
    assert r["pct"]["FALLECIDO"] == 25.0


def test_resumen_sin_canton_cuenta_todo_el_pais():
    r = SD.resumen_situacion(_datos(), None, "2020-01-01", "2026-08-31")
    assert r["n"] == 5
