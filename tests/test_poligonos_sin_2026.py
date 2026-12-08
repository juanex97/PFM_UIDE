"""Pruebas de analisis/poligonos_sin_2026.py, solo con datos sintéticos.

Comprueban el corte de fechas (nada de 2026 ni sin fecha), el cambio de área,
los pares de vecinos y las diferencias del censo.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_poligonos_sin_2026.py
"""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from shapely.geometry import box

RUTA = Path(__file__).resolve().parents[1] / "analisis" / "poligonos_sin_2026.py"
spec = importlib.util.spec_from_file_location("poligonos_sin_2026", RUTA)
PS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PS)


def test_filtrar_hasta_excluye_2026_y_sin_fecha():
    p = pd.DataFrame({"codigo": ["a", "b", "c", "d"],
                      "fecha": [pd.Timestamp("2025-12-31 23:00"), pd.Timestamp("2026-01-01 00:00"),
                                pd.NaT, pd.Timestamp("2014-03-02")]})
    r = PS.filtrar_hasta(p, "2025-12-31")
    assert list(r["codigo"]) == ["a", "d"]


def test_cambio_area():
    viejos = {"x": box(0, 0, 2, 2), "y": box(10, 10, 12, 12), "z": box(20, 20, 21, 21)}
    nuevos = {"x": box(1, 0, 3, 2), "y": box(10, 10, 12, 12)}
    c = PS.cambio_area(viejos, nuevos)
    assert c["x"] == pytest.approx(0.5)
    assert c["y"] == pytest.approx(0.0)
    assert c["z"] == pytest.approx(1.0)


def test_pares_vecinos():
    a, b = box(0, 0, 0.01, 0.01), box(0.01, 0, 0.02, 0.01)
    lejos, pegado = box(0.5, 0.5, 0.51, 0.51), box(0.02, 0, 0.03, 0.01)
    assert PS.pares_vecinos(["A", "B", "C"], {"A": a, "B": b, "C": lejos}) == {("A", "B")}
    assert PS.pares_vecinos(["A", "B", "C"], {"A": a, "B": b, "C": pegado}) == {("A", "B"), ("B", "C")}


def test_diferencias_censo():
    idx = [f"c{i}" for i in range(5)]
    actual = pd.DataFrame({"u": [1.0, 2, 3, 4, 5], "v": [0.1, 0.2, 0.3, 0.4, 0.5]}, index=idx)
    nuevo = actual.copy()
    nuevo.loc["c4", "v"] = 0.45
    d = PS.diferencias_censo(actual, nuevo)
    assert d.loc["u", "max_dif_abs"] == pytest.approx(0.0)
    assert d.loc["u", "spearman"] == pytest.approx(1.0)
    assert d.loc["v", "max_dif_abs"] == pytest.approx(0.05)
    assert d.loc["v", "spearman"] == pytest.approx(1.0)
