"""Pruebas de analisis/descriptivo_quito.py, solo con datos sintéticos.

Comprueban los cortes de fecha, los ceros por escala, la persistencia, los
circuitos con homicidio por período, la concentración, la estacionalidad, las
categorías del mapa (sin conteos menores de 3) y la supresión «<3».

Ejecutar desde 04_Codigo:  python -m pytest tests/test_descriptivo_quito.py
"""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from shapely.geometry import box

RUTA = Path(__file__).resolve().parents[1] / "analisis" / "descriptivo_quito.py"
spec = importlib.util.spec_from_file_location("descriptivo_quito", RUTA)
DQ = importlib.util.module_from_spec(spec)
spec.loader.exec_module(DQ)


def panel_de(valores, desde="2020-01", indice=("C1",)):
    meses = pd.period_range(desde, periods=len(valores[0]), freq="M")
    return pd.DataFrame(valores, index=list(indice), columns=meses)


# --- Cortes de fecha -------------------------------------------------------
def test_contar_cortes_bordes():
    fechas = pd.Series([pd.Timestamp(x) for x in (
        "2016-12-31", "2017-01-01", "2019-12-31 23:00", "2020-01-01",
        "2026-08-31 23:00", "2026-09-01")])
    quito = pd.Series([True] * 6)
    r = DQ.contar_cortes(fechas, quito)
    assert r == {"pais_estudio": 2, "quito_estudio": 2, "quito_antecedentes": 2}


def test_contar_cortes_fuera_de_quito():
    fechas = pd.Series(pd.to_datetime(["2020-05-01", "2021-05-01", "2018-01-01"]))
    quito = pd.Series([True, False, False])
    r = DQ.contar_cortes(fechas, quito)
    assert r == {"pais_estudio": 2, "quito_estudio": 1, "quito_antecedentes": 0}


# --- Ceros por escala --------------------------------------------------------
def test_pct_ceros_por_escala():
    p = panel_de([[1] + [0] * 11])
    assert DQ.pct_ceros(p, "M") == pytest.approx(100 * 11 / 12)
    assert DQ.pct_ceros(p, "V3") == pytest.approx(100 * 9 / 10)
    assert DQ.pct_ceros(p, "Q") == pytest.approx(75.0)
    assert DQ.pct_ceros(p, "Y") == pytest.approx(0.0)


def test_pct_ceros_anio_incompleto_no_cuenta():
    p = panel_de([[1] + [0] * 11 + [0] * 8])     # 2020 completo, 2021 con 8 meses
    assert DQ.pct_ceros(p, "Y") == pytest.approx(0.0)


# --- Persistencia ------------------------------------------------------------
def test_persistencia_mensual():
    p = panel_de([[1, 1, 0, 0, 1, 0]])
    r = DQ.persistencia(p, "M")
    assert r["p11"] == pytest.approx(1 / 3)
    assert r["p01"] == pytest.approx(1 / 2)
    assert r["razon"] == pytest.approx((1 / 3) / (1 / 2))


def test_persistencia_trimestral():
    # trimestres: 1, 0, 1, 1  -> transiciones 1->0, 0->1, 1->1
    p = panel_de([[1, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0, 0]])
    r = DQ.persistencia(p, "Q")
    assert r["p11"] == pytest.approx(1 / 2)
    assert r["p01"] == pytest.approx(1.0)


# --- Circuitos con homicidio por período -------------------------------------
def test_positivos_por_periodo():
    p = panel_de([[1, 0, 0, 0], [1, 1, 0, 0]], indice=("A", "B"))
    m = DQ.positivos_por_periodo(p, "M")
    assert (m["media"], m["min"], m["max"]) == (pytest.approx(0.75), 0, 2)
    v = DQ.positivos_por_periodo(p, "V3")      # ventanas ene-mar y feb-abr
    assert (v["media"], v["min"], v["max"]) == (pytest.approx(1.5), 1, 2)


# --- Concentración -----------------------------------------------------------
def test_concentracion():
    t = pd.Series([10, 50, 10, 30], index=list("abcd"))
    r = DQ.concentracion(t, ks=(1, 2))
    assert r["parte_1"] == pytest.approx(0.5)
    assert r["parte_2"] == pytest.approx(0.8)
    assert r["n_mitad"] == 1


# --- Estacionalidad ----------------------------------------------------------
def test_estacionalidad_ignora_anio_incompleto():
    meses = pd.period_range("2020-01", "2021-12", freq="M")
    s = pd.Series([10 if m.month == 1 else 5 for m in meses], index=meses, dtype=float)
    base = DQ.estacionalidad(s)
    extra = pd.Series([1000.0] * 3, index=pd.period_range("2022-01", "2022-03", freq="M"))
    con = DQ.estacionalidad(pd.concat([s, extra]))
    pd.testing.assert_series_equal(base, con)
    assert len(base) == 12
    assert base.loc[1] == pytest.approx(10 / (65 / 12))


# --- Categorías del mapa -----------------------------------------------------
def test_categorias_mapa_menos_de_3():
    t = pd.Series([0, 1, 2, 3, 5, 8, 13, 21, 34], index=list("abcdefghi"))
    cat, etiquetas = DQ.categorias_mapa(t)
    assert etiquetas[0] == "menos de 3"
    assert set(cat[["a", "b", "c"]]) == {"menos de 3"}
    for e in etiquetas[1:]:
        assert int(e.split(" a ")[0]) >= 3
    assert set(cat) <= set(etiquetas)


def test_categorias_mapa_sin_bordes_repetidos():
    t = pd.Series([4, 4, 4, 4, 4, 4, 9], index=list("abcdefg"))
    cat, etiquetas = DQ.categorias_mapa(t)
    assert len(etiquetas) == len(set(etiquetas))
    assert cat.notna().all()
    assert set(cat) <= set(etiquetas)


# --- Supresión ---------------------------------------------------------------
@pytest.mark.parametrize("n, texto", [(0, "<3"), (2, "<3"), (3, "3"), (1500, "1.500")])
def test_suprimir(n, texto):
    assert DQ.suprimir(n) == texto


# --- Figuras (humo) ----------------------------------------------------------
def test_figuras_crean_png(tmp_path):
    meses = pd.period_range("2020-01", "2020-06", freq="M")
    h = pd.Series([3, 4, 5, 6, 7, 8], index=meses)
    d = pd.Series([30, 40, 50, 60, 70, 80], index=meses)
    r1 = DQ.figura_serie(h, d, tmp_path / "serie.png")
    poligonos = {"A": box(0, 0, 1, 1), "B": box(1, 0, 2, 1)}
    cat = pd.Series({"A": "menos de 3", "B": "3 a 5"})
    r2 = DQ.figura_mapa(poligonos, cat, ["menos de 3", "3 a 5"], tmp_path / "mapa.png")
    assert r1.stat().st_size > 0 and r2.stat().st_size > 0
