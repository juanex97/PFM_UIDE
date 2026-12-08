"""Pruebas de analisis/contraste_predictores.py, solo con una tabla sintética.

Comprueban que el contraste de predictores usa solo las ventanas de entrenamiento
(objetivo desde enero de 2020 y fin a más tardar en diciembre de 2024), sin 2025 ni 2026.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_contraste_predictores.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RUTA = Path(__file__).resolve().parents[1] / "analisis" / "contraste_predictores.py"
spec = importlib.util.spec_from_file_location("contraste_predictores", RUTA)
CP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CP)

P = lambda s: pd.Period(s, "M")  # noqa: E731
CIRCUITOS = [f"c{i:02d}" for i in range(12)]


def tabla_sintetica() -> pd.DataFrame:
    """Circuito × mes de origen de 2019-06 a 2026-05; después de 2024-12, x vale 1000."""
    rng = np.random.default_rng(1)
    filas = []
    for origen in pd.period_range("2019-06", "2026-05", freq="M"):
        fin = origen + 3
        y = (rng.random(len(CIRCUITOS)) < 0.4).astype(float)
        filas.append(pd.DataFrame({
            "circuito": CIRCUITOS, "origen": origen, "objetivo": origen + 1, "objetivo_fin": fin,
            "x": np.where(fin > P("2024-12"), 1000.0, y * 2.0),
            "cluster": [1 + i % 3 for i in range(len(CIRCUITOS))],
            "y": y}))
    return pd.concat(filas, ignore_index=True)


def test_entrenamiento_solo_hasta_2024():
    d = CP.entrenamiento(tabla_sintetica())
    assert d["objetivo"].min() == P("2020-01")
    assert d["objetivo_fin"].max() == P("2024-12")


def test_contraste_no_usa_ventanas_posteriores():
    r = CP.contraste(CP.entrenamiento(tabla_sintetica()), ["x"])
    assert r.loc["x", "media si hubo homicidio"] == pytest.approx(2.0)
    assert r.loc["x", "media si no hubo"] == pytest.approx(0.0)


def test_por_grupo_cuenta_circuitos_y_proporcion():
    t = tabla_sintetica()
    d = CP.entrenamiento(t)
    g = CP.por_grupo(d)
    assert list(g.index) == [1, 2, 3]
    assert (g["circuitos"] == 4).all()
    assert g["filas"].sum() == len(d)
    esperado = d.groupby("cluster")["y"].mean() * 100
    assert np.allclose(g["% con homicidio"], esperado)


def test_verificar_tope_rechaza_2025():
    with pytest.raises(ValueError, match="2024"):
        CP.verificar_tope(pd.DataFrame({"objetivo_fin": [P("2024-12"), P("2025-01")]}))
