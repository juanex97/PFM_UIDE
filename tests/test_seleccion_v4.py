"""Pruebas de src/seleccion_v4.py (tarea 4 del plan ejecutable de la v4) con datos sintéticos.

La selección de la v4 (apartado 3.1.6) tiene dos pasos y solo puede usar ventanas que
terminan a más tardar en diciembre de 2025. No se leen datos reales ni se calcula 2026.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_seleccion_v4.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import modelado as M  # noqa: E402
from src import modelado_v3 as T  # noqa: E402
from src import seleccion_v4 as S  # noqa: E402
from tests.test_modelado_v3 import CIRCUITOS, alterar, paneles, tabla  # noqa: E402

FIN_2025 = pd.Period("2025-12", "M")
KM2 = pd.Series(1.0, index=CIRCUITOS)
# rejillas pequeñas para que la prueba sea rápida; mismos tipos que la tesis
ESPECS_MIN = {
    "logit": ("logit", [dict(C=0.01, class_weight=None), dict(C=1.0, class_weight=None)], ["h_1", "h_12", "h_36"]),
    "poisson": ("poisson", [dict(alpha=0.01), dict(alpha=1.0)], ["h_1", "h_12", "h_36"]),
}


@pytest.fixture(scope="module")
def base():
    P = paneles()
    return P, tabla(P)


@pytest.fixture(scope="module")
def eleccion(base):
    _, t = base
    elegidos, tabla_hp = S.elegir_hiperparametros(t, ESPECS_MIN, KM2)
    elegido, tabla_movil = S.elegir_modelo(t, ESPECS_MIN, elegidos, KM2)
    return elegidos, tabla_hp, elegido, tabla_movil


def test_especs_tiene_los_seis_modelos_de_la_tabla_5():
    assert list(S.ESPECS) == ["logit", "poisson", "poisson_tasa", "lgbm", "mlp", "bym"]
    configuraciones = sum(len(g) for _, g, _ in S.ESPECS.values())
    assert configuraciones == 43


def test_hasta_2025_quita_toda_ventana_que_toca_2026(base):
    _, t = base
    r = S.hasta_2025(t)
    assert (r["objetivo_fin"] <= FIN_2025).all()
    assert len(r) == (t["objetivo_fin"] <= FIN_2025).sum()


def test_alterar_2026_no_cambia_la_seleccion(base, eleccion):
    P, _ = base
    t2 = tabla(alterar(P, lambda m: m <= FIN_2025))
    elegidos2, hp2 = S.elegir_hiperparametros(t2, ESPECS_MIN, KM2)
    elegido2, movil2 = S.elegir_modelo(t2, ESPECS_MIN, elegidos2, KM2)
    elegidos, hp, elegido, movil = eleccion
    assert elegidos2 == elegidos and elegido2 == elegido
    pd.testing.assert_frame_equal(hp2, hp)
    pd.testing.assert_frame_equal(movil2, movil)


def test_ningun_ajuste_ni_prediccion_toca_2026(base, monkeypatch):
    _, t = base
    vistos = []

    def ajustar(tipo, params, d, columnas):
        vistos.append(d["objetivo_fin"].max())
        return None

    def predecir(tipo, modelo, d, columnas):
        vistos.append(d["objetivo_fin"].max())
        return np.random.default_rng(len(vistos)).random(len(d))

    monkeypatch.setattr(T, "ajustar", ajustar)
    monkeypatch.setattr(T, "predecir", predecir)
    elegidos, _ = S.elegir_hiperparametros(t, ESPECS_MIN, KM2)
    S.elegir_modelo(t, ESPECS_MIN, elegidos, KM2)
    assert len(vistos) > 40
    assert max(vistos) <= FIN_2025


def test_paso_1_usa_58_ventanas_de_entrenamiento_y_10_de_validacion(base, monkeypatch):
    _, t = base
    tamanos = []

    def ajustar(tipo, params, d, columnas):
        tamanos.append(("ent", d["objetivo"].nunique(), d["objetivo"].min(), d["objetivo_fin"].max()))
        return None

    def predecir(tipo, modelo, d, columnas):
        tamanos.append(("val", d["objetivo"].nunique(), d["objetivo"].min(), d["objetivo_fin"].max()))
        return np.zeros(len(d))

    monkeypatch.setattr(T, "ajustar", ajustar)
    monkeypatch.setattr(T, "predecir", predecir)
    S.elegir_hiperparametros(t, ESPECS_MIN, KM2)
    ent = {x[1:] for x in tamanos if x[0] == "ent"}
    val = {x[1:] for x in tamanos if x[0] == "val"}
    assert ent == {(58, pd.Period("2020-01", "M"), pd.Period("2024-12", "M"))}
    assert val == {(10, pd.Period("2025-01", "M"), FIN_2025)}


def test_paso_2_usa_34_ventanas_y_cada_una_se_entrena_con_el_pasado(base, monkeypatch):
    _, t = base
    llamadas = []

    def ajustar(tipo, params, d, columnas):
        return {"fin": d["objetivo_fin"].max(), "params": params}

    def predecir(tipo, modelo, d, columnas):
        llamadas.append((modelo["fin"], d["objetivo"].min(), d["objetivo"].nunique(), modelo["params"]))
        return np.random.default_rng(len(llamadas)).random(len(d))

    monkeypatch.setattr(T, "ajustar", ajustar)
    monkeypatch.setattr(T, "predecir", predecir)
    elegidos = {"logit": dict(C=1.0, class_weight=None), "poisson": dict(alpha=0.01)}
    _, movil = S.elegir_modelo(t, ESPECS_MIN, elegidos, KM2)
    assert set(movil["ventanas"]) == {34}
    assert len(llamadas) == 34 * 2
    for fin, primero, n, params in llamadas:
        assert n == 1 and fin < primero
        assert params in elegidos.values()
    objetivos = sorted({x[1] for x in llamadas})
    assert objetivos[0] == pd.Period("2023-01", "M") and objetivos[-1] == pd.Period("2025-10", "M")


def test_gana_la_mayor_captura_y_el_empate_se_rompe_por_pr_auc(base, monkeypatch):
    _, t = base
    # captura y PR-AUC inventadas según los hiperparámetros: empate en captura entre a=2 y a=3
    puntos = {1: (0.30, 0.9), 2: (0.40, 0.2), 3: (0.40, 0.5)}

    monkeypatch.setattr(T, "ajustar", lambda tipo, params, d, columnas: params["a"])
    monkeypatch.setattr(T, "predecir", lambda tipo, modelo, d, columnas: np.full(len(d), float(modelo)))
    monkeypatch.setattr(M, "resumen_metricas",
                        lambda d, score, km2, probabilidad: dict(zip(("captura_top10", "pr_auc"),
                                                                     puntos[int(d[score].iloc[0])])))
    especs = {"x": ("logit", [dict(a=1), dict(a=2), dict(a=3)], ["h_1"])}
    elegidos, tabla_hp = S.elegir_hiperparametros(t, especs, KM2)
    assert elegidos == {"x": dict(a=3)}
    assert tabla_hp.loc[0, "captura_val"] == 0.40 and tabla_hp.loc[0, "pr_auc_val"] == 0.5


def test_dos_ejecuciones_dan_lo_mismo(base, eleccion):
    _, t = base
    elegidos, hp, elegido, movil = eleccion
    elegidos2, hp2 = S.elegir_hiperparametros(t, ESPECS_MIN, KM2)
    assert elegidos2 == elegidos
    pd.testing.assert_frame_equal(hp2, hp)


def test_el_modelo_elegido_es_el_de_mayor_captura_movil(eleccion):
    _, _, elegido, movil = eleccion
    assert elegido == movil.set_index("modelo")["captura_movil"].idxmax()


def test_tabla12_tiene_los_valores_de_la_v4():
    assert S.TABLA12["poisson"] == (dict(alpha=0.01), 32.7, 28.9)
    assert S.TABLA12["bym"] == (dict(tau=0.3, rho=0.5), 32.1, 27.5)
    assert set(S.TABLA12) == set(S.ESPECS)


def _tablas_como_la_12():
    hp = pd.DataFrame([{"modelo": m, "hiperparametros": p, "captura_val": v / 100}
                       for m, (p, v, _) in S.TABLA12.items()])
    movil = pd.DataFrame([{"modelo": m, "captura_movil": c / 100} for m, (_, _, c) in S.TABLA12.items()])
    return hp, movil


def test_diferencias_con_tabla12_vacia_si_coincide():
    hp, movil = _tablas_como_la_12()
    assert S.diferencias_con_tabla12(hp, movil) == []


def test_diferencias_con_tabla12_detecta_hiperparametro_y_captura():
    hp, movil = _tablas_como_la_12()
    hp.loc[hp["modelo"] == "poisson", "hiperparametros"] = [dict(alpha=1.0)]
    movil.loc[movil["modelo"] == "lgbm", "captura_movil"] = 0.300
    difs = S.diferencias_con_tabla12(hp, movil)
    assert len(difs) == 2
    assert any("poisson" in d for d in difs) and any("lgbm" in d for d in difs)


def test_diferencias_con_tabla12_tolera_el_redondeo_a_un_decimal():
    hp, movil = _tablas_como_la_12()
    movil.loc[movil["modelo"] == "poisson", "captura_movil"] = 0.28941   # 28,9 al redondear
    assert S.diferencias_con_tabla12(hp, movil) == []
