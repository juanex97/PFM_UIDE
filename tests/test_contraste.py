"""Pruebas del contraste de la hipótesis aprobada (src/contraste.py).

Ejecutar desde la carpeta del proyecto:  python -m pytest tests/test_contraste.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, contraste  # noqa: E402


def mes(objetivo: str, y: dict, modelo: dict, base: dict) -> pd.DataFrame:
    """Un mes de la tabla: un diccionario por columna, con el circuito como clave."""
    c = list(y)
    return pd.DataFrame({"circuito": c, "objetivo": objetivo,
                         "y": [y[x] for x in c],
                         "modelo": [modelo[x] for x in c],
                         "h_36": [base[x] for x in c]})


# ---------------------------------------------------------------- captados
def test_prioriza_los_k_primeros_de_cada_mes_por_separado():
    d = pd.concat([
        mes("2025-01", {"A": 1, "B": 1, "C": 1}, {"A": 9, "B": 5, "C": 1}, {"A": 0, "B": 0, "C": 0}),
        mes("2025-02", {"A": 1, "B": 1, "C": 1}, {"A": 1, "B": 5, "C": 9}, {"A": 0, "B": 0, "C": 0}),
    ], ignore_index=True)
    assert contraste.captados(d, "modelo", k=1).tolist() == [True, False, False, False, False, True]


def test_los_empates_se_resuelven_por_codigo_de_circuito():
    d = mes("2025-01", {"C": 1, "A": 1, "B": 1}, {"C": 5, "A": 5, "B": 5}, {"C": 0, "A": 0, "B": 0})
    assert d.loc[contraste.captados(d, "modelo", k=2), "circuito"].tolist() == ["A", "B"]


def test_el_resultado_queda_alineado_con_las_filas_de_entrada():
    d = mes("2025-01", {"A": 1, "B": 1, "C": 1}, {"A": 1, "B": 9, "C": 5}, {"A": 0, "B": 0, "C": 0})
    revuelto = d.iloc[[2, 0, 1]]
    marca = contraste.captados(revuelto, "modelo", k=1)
    assert marca.index.tolist() == revuelto.index.tolist()
    assert revuelto.loc[marca, "circuito"].tolist() == ["B"]


def test_rechaza_puntajes_vacios():
    d = mes("2025-01", {"A": 1, "B": 0}, {"A": np.nan, "B": 1}, {"A": 0, "B": 0})
    with pytest.raises(ValueError, match="vacío"):
        contraste.captados(d, "modelo", k=1)


def test_rechaza_circuitos_repetidos_en_un_mes():
    d = mes("2025-01", {"A": 1, "B": 0}, {"A": 2, "B": 1}, {"A": 0, "B": 0})
    with pytest.raises(ValueError, match="repetido"):
        contraste.captados(pd.concat([d, d], ignore_index=True), "modelo", k=1)


# ---------------------------------------------------------------- McNemar
def casos(b: int, c: int, ambos: int = 0, ninguno: int = 0):
    modelo = [True] * b + [False] * c + [True] * ambos + [False] * ninguno
    base = [False] * b + [True] * c + [True] * ambos + [False] * ninguno
    return np.array(modelo), np.array(base)


def test_mcnemar_exacta_con_todos_los_discordantes_a_favor_del_modelo():
    r = contraste.mcnemar_exacta(*casos(b=5, c=0))
    assert (r["b"], r["c"]) == (5, 0)
    assert r["p"] == pytest.approx(0.5 ** 5)


def test_mcnemar_solo_cuenta_los_pares_discordantes():
    r = contraste.mcnemar_exacta(*casos(b=3, c=1, ambos=40, ninguno=60))
    assert (r["b"], r["c"]) == (3, 1)
    assert r["p"] == pytest.approx(5 / 16)          # P(X >= 3), X ~ Bin(4, 0,5)


def test_mcnemar_es_unilateral():
    assert contraste.mcnemar_exacta(*casos(b=0, c=5))["p"] == pytest.approx(1.0)


def test_mcnemar_sin_discordantes_no_aporta_evidencia():
    assert contraste.mcnemar_exacta(*casos(b=0, c=0, ambos=4))["p"] == 1.0


# ---------------------------------------------------------------- contraste
def seis_meses() -> pd.DataFrame:
    """Cada mes: el modelo capta el circuito con homicidio (A) y la base no."""
    return pd.concat([
        mes(f"2025-0{i}", {"A": 1, "B": 0, "C": 0}, {"A": 9, "B": 5, "C": 1},
            {"A": 1, "B": 9, "C": 5})
        for i in range(1, 7)
    ], ignore_index=True)


def test_el_contraste_cuenta_solo_circuitos_mes_con_homicidio():
    r = contraste.contrastar(seis_meses(), "modelo", k=1)
    assert r["positivos"] == 6
    assert (r["aciertos_modelo"], r["aciertos_base"]) == (6, 0)
    assert (r["tasa_modelo"], r["tasa_base"]) == (1.0, 0.0)
    assert (r["b"], r["c"]) == (6, 0)
    assert r["p"] == pytest.approx(0.5 ** 6)
    assert r["rechaza_h0"] is True


def test_el_intervalo_remuestrea_meses_completos():
    # la diferencia es igual en todos los meses: remuestrear meses no la cambia
    r = contraste.contrastar(seis_meses(), "modelo", k=1)
    assert r["diferencia"] == 1.0
    assert r["ic95"] == (1.0, 1.0)


def test_el_intervalo_es_reproducible_y_contiene_la_diferencia():
    d = seis_meses()
    d.loc[d["objetivo"] >= "2025-04", "modelo"] = d.loc[d["objetivo"] >= "2025-04", "h_36"]
    r1 = contraste.contrastar(d, "modelo", k=1)
    r2 = contraste.contrastar(d, "modelo", k=1)
    assert r1["ic95"] == r2["ic95"]
    assert r1["ic95"][0] < r1["diferencia"] < r1["ic95"][1]


def test_rechaza_meses_sin_resultado_observado():
    d = seis_meses().astype({"y": float})
    d.loc[0, "y"] = np.nan
    with pytest.raises(ValueError, match="sin resultado"):
        contraste.contrastar(d, "modelo", k=1)


# ---------------------------------------------------------------- datos reales
@pytest.mark.skipif(not list(config.DIR_INTERIM.glob("homicidios__*.parquet")),
                    reason="no está la copia congelada en Parquet")
def test_la_persistencia_en_validacion_reproduce_la_cifra_del_anteproyecto():
    """48 de 194 en 2025. Usa solo validación: el período de prueba no se toca."""
    from src import evidencia_periodo as E
    datos = {k: E.cargar(k) for k in E.OPERACIONES}
    circuitos, _, _ = E.universo(datos)
    M = E.panel(E.homicidios_quito(datos), "circ", circuitos, "M", E.ANT, pd.Timestamp("2025-12-31"))
    d = pd.concat([
        pd.DataFrame({"circuito": M.index, "objetivo": str(t),
                      "y": (M[t] > 0).astype(int).to_numpy(),
                      "h_36": M[[t - i for i in range(1, 37)]].sum(axis=1).to_numpy()})
        for t in pd.period_range("2025-01", "2025-12", freq="M")
    ], ignore_index=True)
    marca = contraste.captados(d, "h_36")
    assert int(d["y"].sum()) == 194
    assert int((marca & (d["y"] == 1)).sum()) == 48
