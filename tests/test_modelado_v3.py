"""Pruebas de src/modelado_v3.py (tabla, tramo, segmentar y evaluar) con un mundo sintético.

Comprueban que no hay fuga de información: las variables de cada fila usan solo
meses hasta su origen, la segmentación usa solo 2017-2019, el censo es constante y
ningún modelo se entrena con ventanas que se solapan con lo que predice.
No leen datos reales ni ajustan modelos reales. Diseño en
docs/2026-12-06-pruebas-modelado-v3-design.md.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_modelado_v3.py
"""
import numpy as np
import pandas as pd
import pytest

from src import modelado as M
from src import modelado_v2 as V
from src import modelado_v3 as T

CIRCUITOS = [f"17D{i:02d}C01" for i in range(1, 13)]
MESES = pd.period_range("2014-01", M.M_FIN, freq="M")
CLAVES = ("homicidios", "desaparecidas", "fuego", "delincuencia", "intrafamiliar")


def paneles(semilla: int = 0) -> dict:
    rng = np.random.default_rng(semilla)
    P = {}
    for i, c in enumerate(CLAVES):
        lam = 0.6 if c == "homicidios" else 0.3
        P[c] = pd.DataFrame(rng.poisson(lam, (len(CIRCUITOS), len(MESES))),
                            index=CIRCUITOS, columns=MESES)
    return P


def alterar(P: dict, conservar, semilla: int = 99) -> dict:
    """Copia de P con valores nuevos en los meses que no cumplen `conservar(mes)`."""
    rng = np.random.default_rng(semilla)
    Q = {}
    for c, d in P.items():
        d = d.copy()
        cols = [m for m in d.columns if not conservar(m)]
        d[cols] = rng.poisson(2.0, (len(d), len(cols)))
        Q[c] = d
    return Q


def vecindad() -> np.ndarray:
    n = len(CIRCUITOS)
    W = np.zeros((n, n))
    for i in range(n):
        W[i, (i - 1) % n] = W[i, (i + 1) % n] = 0.5
    return W


def estructura() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    cols = [c for c in V.GRUPOS["censo"] if c != "cen_desventaja"] + list(V.DESVENTAJA)
    return pd.DataFrame(rng.normal(size=(len(CIRCUITOS), len(cols))), index=CIRCUITOS, columns=cols)


GRUPO = pd.Series([1, 2, 3] * 4, index=CIRCUITOS)


def tabla(P, horizonte=3):
    return T.tabla(P, vecindad(), GRUPO, estructura(), horizonte=horizonte)


@pytest.fixture(scope="module")
def base():
    P = paneles()
    return P, tabla(P)


@pytest.mark.parametrize("corte", ["2019-12", "2024-12", "2025-12"])
def test_las_variables_no_usan_meses_posteriores_al_origen(base, corte):
    P, t = base
    corte = pd.Period(corte, "M")
    t2 = tabla(alterar(P, lambda m: m <= corte))
    a = t[t["origen"] <= corte].set_index(["circuito", "origen"])[T.VARS_V3]
    b = t2[t2["origen"] <= corte].set_index(["circuito", "origen"])[T.VARS_V3]
    assert len(a) > 0
    pd.testing.assert_frame_equal(a, b)
    # y la alteración sí cambia algo después del corte (la prueba no es trivial)
    assert not t[t["origen"] > corte]["h_1"].equals(t2[t2["origen"] > corte]["h_1"])


def test_objetivo_es_la_suma_de_los_tres_meses_siguientes(base):
    P, t = base
    H = P["homicidios"]
    for (c, o) in [(CIRCUITOS[0], pd.Period("2020-03", "M")), (CIRCUITOS[5], pd.Period("2025-11", "M"))]:
        fila = t[(t["circuito"] == c) & (t["origen"] == o)].iloc[0]
        esperado = H.loc[c, [o + 1, o + 2, o + 3]].sum()
        assert fila["homicidios_objetivo"] == esperado
        assert fila["y"] == float(esperado > 0)
        assert fila["objetivo"] == o + 1 and fila["objetivo_fin"] == o + 3
    sin_ventana = t[t["objetivo_fin"] > M.M_FIN]
    assert len(sin_ventana) > 0
    assert sin_ventana["y"].isna().all() and sin_ventana["homicidios_objetivo"].isna().all()
    assert t[t["objetivo_fin"] <= M.M_FIN]["y"].notna().all()


def test_tramo_solo_devuelve_ventanas_completas(base):
    _, t = base
    a, b = pd.Period("2025-01", "M"), pd.Period("2025-12", "M")
    r = T.tramo(t, a, b)
    assert len(r) > 0
    assert (r["objetivo"] >= a).all() and (r["objetivo_fin"] <= b).all()
    # las ventanas que empiezan en noviembre o diciembre de 2025 quedan fuera
    assert not ((r["objetivo"] > b - 2)).any()


def test_ningun_modelo_predice_con_ventanas_que_se_solapan(base, monkeypatch):
    _, t = base
    llamadas = []

    def ajustar(tipo, params, d, columnas):
        return {"fin": d["objetivo_fin"].max(), "filas": len(d)}

    def predecir(tipo, modelo, d, columnas):
        llamadas.append((modelo["fin"], d["objetivo"].min(), modelo["filas"]))
        return np.random.default_rng(len(llamadas)).random(len(d))

    monkeypatch.setattr(T, "ajustar", ajustar)
    monkeypatch.setattr(T, "predecir", predecir)
    km2 = pd.Series(1.0, index=CIRCUITOS)
    specs = {"x": ("logit", [dict(a=1), dict(a=2)], ["h_1"])}
    T.evaluar(t, specs, km2, T.INICIO_LARGO, movil_desde=pd.Period("2023-01", "M"))
    assert len(llamadas) > 30
    for fin, primero, filas in llamadas:
        assert filas > 0
        assert fin < primero, (fin, primero)


def test_la_segmentacion_solo_usa_2017_a_2019():
    P = paneles()
    a, b = T.VENTANA_CLUSTER["larga"]
    assert (a, b) == (pd.Period("2017-01", "M"), pd.Period("2019-12", "M"))
    g1, _ = T.segmentar(P, "larga")
    g2, _ = T.segmentar(alterar(P, lambda m: a <= m <= b), "larga")
    pd.testing.assert_series_equal(g1, g2)
    # alterar dentro de la ventana sí puede cambiar los grupos (la prueba no es trivial)
    g3, _ = T.segmentar(alterar(P, lambda m: not (a <= m <= b), semilla=5), "larga")
    assert not g1.equals(g3)


def test_el_censo_es_constante_por_circuito(base):
    _, t = base
    cen = [c for c in T.VARS_V3 if c.startswith("cen_")]
    assert len(cen) == 6
    assert (t.groupby("circuito")[cen].nunique() == 1).all().all()
