"""Pruebas de analisis/mapa_distritos.py, solo con geometrías sintéticas.

Comprueban el conteo de circuitos y subcircuitos por distrito, que dos distritos
vecinos nunca comparten color, los nombres legibles y que la figura se crea.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_mapa_distritos.py
"""
import importlib.util
from pathlib import Path

import pytest
from shapely.geometry import box

RUTA = Path(__file__).resolve().parents[1] / "analisis" / "mapa_distritos.py"
spec = importlib.util.spec_from_file_location("mapa_distritos", RUTA)
MD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MD)


def test_resumen_distritos_cuenta_circuitos_y_subcircuitos():
    subcircuitos = ["17D01C01S01", "17D01C01S02", "17D01C02S01", "17D02C01S01"]
    r = MD.resumen_distritos(subcircuitos)
    assert list(r.index) == ["17D01", "17D02"]
    assert r.loc["17D01", "circuitos"] == 2
    assert r.loc["17D01", "subcircuitos"] == 3
    assert r.loc["17D02", "circuitos"] == 1
    assert r.loc["17D02", "subcircuitos"] == 1


def test_colores_vecinos_distintos():
    # A | B | C en fila, D debajo de A y B: A-B, B-C, A-D y B-D se tocan
    geoms = {"A": box(0, 1, 1, 2), "B": box(1, 1, 2, 2), "C": box(2, 1, 3, 2), "D": box(0, 0, 2, 1)}
    colores = MD.colorear(geoms)
    assert set(colores) == set(geoms)
    for x, y in (("A", "B"), ("B", "C"), ("A", "D"), ("B", "D")):
        assert colores[x] != colores[y]


def test_colorear_no_usa_mas_colores_de_los_disponibles():
    geoms = {f"G{i}": box(i, 0, i + 1, 1) for i in range(9)}
    colores = MD.colorear(geoms)
    assert set(colores.values()) <= set(MD.PALETA)


@pytest.mark.parametrize("crudo, legible", [
    ("LA DELICIA", "La Delicia"),
    ("ELOY ALFARO - DMQ", "Eloy Alfaro - DMQ"),
    ("MANUELA SÁENZ", "Manuela Sáenz"),
])
def test_nombre_legible(crudo, legible):
    assert MD.nombre_legible(crudo) == legible


def test_figura_crea_png(tmp_path):
    distritos = {"17D01": {"geom": box(0, 0, 1, 1), "nombre": "Norte", "lx": 0.5, "ly": 0.5},
                 "17D02": {"geom": box(1, 0, 2, 1), "nombre": "Sur", "lx": 1.5, "ly": 0.5}}
    circuitos = {"17D01C01": box(0, 0, 1, 0.5), "17D01C02": box(0, 0.5, 1, 1), "17D02C01": box(1, 0, 2, 1)}
    resumen = MD.resumen_distritos(["17D01C01S01", "17D01C02S01", "17D02C01S01"])
    r = MD.figura_distritos(distritos, circuitos, resumen, tmp_path / "mapa.png")
    assert r.exists() and r.stat().st_size > 0
