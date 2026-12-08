import sys; sys.dont_write_bytecode = True
import numpy as np, pandas as pd, pytest
from src.eda_circuitos import (suprimir, parte_top, top_k, lorenz, gini,
                               repeticion_top, spearman_entre_anios, ceros)


def test_suprimir_basico():
    t = pd.DataFrame({"2024": [0, 2, 5, 9]}, index=list("abcd"))
    s = suprimir(t)
    assert list(s["2024"]) == ["<3", "<3", 5, 9]


def test_suprimir_complementaria():
    t = pd.DataFrame({"2024": [1, 5, 7, 9]}, index=list("abcd"))
    assert list(suprimir(t)["2024"]) == ["<3", "Reservado", 7, 9]


def test_suprimir_columna_toda_baja():
    t = pd.DataFrame({"2024": [0, 1, 2]}, index=list("abc"))
    assert list(suprimir(t)["2024"]) == ["<3", "<3", "<3"]


def test_parte_top_y_top_k():
    s = pd.Series({"c3": 10, "c1": 5, "c2": 5, "c4": 0})
    assert parte_top(s, 1) == pytest.approx(0.5)


def test_top_k_desempate_por_codigo():
    s = pd.Series({"c3": 10, "c2": 5, "c1": 5, "c4": 0})
    assert top_k(s, 2) == ["c3", "c1"]


def test_gini_extremos():
    assert gini(pd.Series([4, 4, 4, 4])) == pytest.approx(0.0)
    assert gini(pd.Series([0, 0, 0, 8])) == pytest.approx(0.75)


def test_lorenz_empieza_en_cero_y_termina_en_uno():
    x, y = lorenz(pd.Series([0, 1, 3]))
    assert x[0] == y[0] == 0 and x[-1] == pytest.approx(1) and y[-1] == pytest.approx(1)


def test_repeticion_top_y_spearman():
    a = pd.DataFrame({2020: [9, 8, 1], 2021: [9, 1, 8]}, index=["a", "b", "c"])
    assert repeticion_top(a, 2).loc["2020→2021"] == 1
    assert spearman_entre_anios(a).loc["2020→2021"] == pytest.approx(0.5)


def test_ceros():
    meses = pd.period_range("2020-01", "2020-02", freq="M")
    p = pd.DataFrame([[0, 0], [1, 5]], index=["a", "b"], columns=meses)
    r = ceros(p)
    assert r["pct_meses_cero"] == pytest.approx(0.5)
    assert r["circuitos_sin_por_anio"].loc[2020] == 1


# --- Tarea 3: carga ---------------------------------------------------------
from src.eda_circuitos import resumen_asignacion, paneles, universo, registros_quito


def test_resumen_asignacion():
    r = resumen_asignacion(pd.Series({"homicidios": 100}), pd.Series({"homicidios": 97}))
    assert r.loc["homicidios", "pct_asignado"] == pytest.approx(97.0)
    assert r.loc["homicidios", "quito_total"] == 100


def test_paneles_rellena_ceros():
    regs = pd.DataFrame({"dataset": ["homicidios"], "codigo_circuito": ["17D01C01"],
                         "fecha": pd.to_datetime(["2020-02-10"])})
    p = paneles(regs, ["17D01C01", "17D01C02"], "2020-01", "2020-03")["homicidios"]
    assert p.shape == (2, 3) and p.values.sum() == 1 and p.loc["17D01C02"].sum() == 0


@pytest.mark.datos_reales
def test_cifras_nota_05():
    codigos, _, _ = universo()
    regs, _ = registros_quito(codigos)
    p = paneles(regs, codigos, "2020-01", "2025-12")["homicidios"]
    assert len(codigos) == 92
    for a, b, total, sin, pct9 in [("2020", "2022", 490, 14, 31.0), ("2023", "2025", 814, 9, 33.8)]:
        t = p.loc[:, pd.Period(f"{a}-01", "M"):pd.Period(f"{b}-12", "M")].sum(axis=1)
        assert t.sum() == total and (t == 0).sum() == sin
        assert round(parte_top(t, 9) * 100, 1) == pct9


# --- Tarea 4: tablas guardadas ----------------------------------------------
import re  # noqa: E402

PATRON_CIRCUITO = re.compile(r"^\d{2}D\d{2}C\d{2}$")


@pytest.mark.datos_reales
def test_tablas_por_circuito_sin_conteos_bajos():
    from src import config
    esperadas = ["asignacion", "concentracion_fuentes", "homicidios_anual_suprimido",
                 "homicidios_concentracion_anual", "homicidios_persistencia"]
    for nombre in esperadas:
        assert (config.DIR_TABLAS / f"{nombre}.csv").exists(), nombre
    revisadas = 0
    for ruta in config.DIR_TABLAS.glob("*.csv"):
        t = pd.read_csv(ruta, index_col=0, dtype=str)
        if not t.index.astype(str).str.match(PATRON_CIRCUITO).all():
            continue
        revisadas += 1
        for col in t.columns:
            num = pd.to_numeric(t[col], errors="coerce")
            texto = t[col][num.isna()].dropna()
            if num.notna().any():
                assert (num.dropna() >= 3).all(), (ruta.name, col)
                assert set(texto) <= {"<3", "Reservado"}, (ruta.name, col, set(texto))
    assert revisadas >= 1
