"""Pruebas de analisis/con_sin_segmentacion.py, solo con una tabla sintética.

Comprueban que la comparación con y sin el grupo de segmentación no predice ni
evalúa ninguna ventana que termine después de diciembre de 2025.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_con_sin_segmentacion.py
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RUTA = Path(__file__).resolve().parents[1] / "analisis" / "con_sin_segmentacion.py"
spec = importlib.util.spec_from_file_location("con_sin_segmentacion", RUTA)
CS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CS)

P = lambda s: pd.Period(s, "M")  # noqa: E731
CIRCUITOS = [f"c{i:02d}" for i in range(30)]
KM2 = pd.Series(1.0, index=CIRCUITOS)
MODELOS = {"poisson": ("poisson", [dict(a=1), dict(a=2)], ["x", "cluster"]),
           "logit": ("logit", [dict(a=1)], ["x", "cluster", "z"])}


def tabla_sintetica() -> pd.DataFrame:
    """Circuito × mes de origen de 2019-12 a 2026-05, horizonte de 3 meses."""
    rng = np.random.default_rng(0)
    filas = []
    for origen in pd.period_range("2019-12", "2026-05", freq="M"):
        n = rng.poisson(0.6, len(CIRCUITOS)).astype(float)
        fin = origen + 3
        filas.append(pd.DataFrame({
            "circuito": CIRCUITOS, "origen": origen, "objetivo": origen + 1, "objetivo_fin": fin,
            "x": rng.random(len(CIRCUITOS)), "z": rng.random(len(CIRCUITOS)),
            "cluster": [1 + i % 3 for i in range(len(CIRCUITOS))],
            "homicidios_objetivo": n if fin <= P("2026-08") else np.nan}))
    t = pd.concat(filas, ignore_index=True)
    t["y"] = (t["homicidios_objetivo"] > 0).astype(float).where(t["homicidios_objetivo"].notna())
    return t


@pytest.fixture
def registro(monkeypatch):
    """Sustituye ajustar y predecir: registran las filas que reciben."""
    llamadas = []

    def ajustar(tipo, params, d, cols):
        llamadas.append(("ajustar", d["objetivo_fin"].max(), list(cols)))
        return params

    def predecir(tipo, modelo, d, cols):
        llamadas.append(("predecir", d["objetivo"].min(), d["objetivo_fin"].max()))
        return d["x"].to_numpy()

    monkeypatch.setattr(CS.T, "ajustar", ajustar)
    monkeypatch.setattr(CS.T, "predecir", predecir)
    return llamadas


def test_especificaciones_quitan_solo_cluster():
    e = CS.especificaciones(MODELOS)
    assert set(e) == {"poisson", "poisson_sin", "logit", "logit_sin"}
    for nombre, (tipo, grilla, cols) in MODELOS.items():
        assert e[nombre] == (tipo, grilla, cols)
        assert e[f"{nombre}_sin"] == (tipo, grilla, [c for c in cols if c != "cluster"])


def test_verificar_tope_rechaza_2026():
    with pytest.raises(ValueError, match="2025"):
        CS.verificar_tope(pd.DataFrame({"objetivo_fin": [P("2025-12"), P("2026-01")]}))
    CS.verificar_tope(pd.DataFrame({"objetivo_fin": [P("2025-11"), P("2025-12")]}))


def test_validacion_usa_solo_2025(registro):
    t = tabla_sintetica()
    e = CS.especificaciones(MODELOS)
    elegidos = CS.elegir(t, e, KM2)
    mensual, prauc = CS.validacion(t, e, elegidos, KM2)
    esperado = [str(m) for m in pd.period_range("2025-01", "2025-10", freq="M")]
    for nombre in e:
        assert sorted(mensual.loc[mensual.modelo == nombre, "objetivo"]) == esperado
        assert 0 <= prauc[nombre] <= 1
    assert max(c[2] for c in registro if c[0] == "predecir") <= P("2025-12")


def test_origen_movil_no_predice_despues_del_tope(registro):
    t = tabla_sintetica()
    e = CS.especificaciones(MODELOS)
    elegidos = {n: g[0] for n, (_, g, _) in e.items()}
    mensual, _ = CS.origen_movil(t, e, elegidos, KM2)
    esperado = [str(m) for m in pd.period_range("2023-01", "2025-10", freq="M")]
    assert len(esperado) == 34
    for nombre in e:
        assert sorted(mensual.loc[mensual.modelo == nombre, "objetivo"]) == esperado
    assert max(c[2] for c in registro if c[0] == "predecir") <= P("2025-12")


def test_origen_movil_entrena_solo_con_ventanas_previas(registro):
    t = tabla_sintetica()
    e = CS.especificaciones(MODELOS)
    elegidos = {n: g[0] for n, (_, g, _) in e.items()}
    CS.origen_movil(t, e, elegidos, KM2)
    pares = list(zip(registro, registro[1:]))
    ajustes = [(a, b) for a, b in pares if a[0] == "ajustar" and b[0] == "predecir"]
    assert len(ajustes) == 34 * len(e)
    for (_, fin_entrenamiento, _), (_, objetivo_predicho, _) in ajustes:
        assert fin_entrenamiento < objetivo_predicho
