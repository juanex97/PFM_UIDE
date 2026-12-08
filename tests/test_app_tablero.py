"""Pruebas de src/app_tablero.py: lo que ve el usuario, con priorizaciones sintéticas.

Se ejecuta la aplicación sin navegador (streamlit.testing.v1.AppTest). La priorización
es inventada sobre los 92 circuitos reales; no hay resultados del modelo.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_app_tablero.py
"""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import tablero as TB  # noqa: E402
from tests.test_tablero import prioridad_sintetica  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "src" / "app_tablero.py")
PROHIBIDAS = ("h_36", "rango", "persistencia", "probabilidad", "puesto_36m", "familias")


def correr(monkeypatch, ruta) -> AppTest:
    monkeypatch.setenv("TABLERO_PRIORIDAD", str(ruta))
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    return at


@pytest.fixture
def app(monkeypatch, tmp_path):
    p, _ = prioridad_sintetica(h36=[1] + [10 + i for i in range(91)])
    ruta = tmp_path / "prioridad.csv"
    p.to_csv(ruta, index=False)
    return correr(monkeypatch, ruta)


def texto_visible(at: AppTest) -> str:
    partes = []
    for lista in (at.title, at.header, at.subheader, at.markdown, at.caption, at.info, at.warning):
        partes += [str(e.value) for e in lista]
    return "\n".join(partes)


def test_la_aplicacion_no_muestra_conteos_menores_de_tres(app):
    principal = app.dataframe[0].value
    assert TB.COL_HOMICIDIOS in principal.columns
    assert not set(principal[TB.COL_HOMICIDIOS]) & {"0", "1", "2"}
    # una sola «<3» obliga a reservar otra
    assert (principal[TB.COL_HOMICIDIOS] == TB.RESERVADO).sum() == 1


def test_no_hay_selector_de_mes(app):
    assert len(app.selectbox) == 0 and len(app.radio) == 0 and len(app.slider) == 0


def test_pestanas(app):
    assert [t.label for t in app.tabs] == [TB.T3, TB.T10, TB.CURVA_PESTANA]


def test_los_textos_aprobados_aparecen_literalmente(app):
    visible = texto_visible(app)
    for texto in (TB.T1, TB.T8_MENOS_DE_3, TB.T8_RESERVADO, TB.T9, TB.T11):
        assert texto in visible


def test_los_textos_nuevos_de_la_pestana_principal_aparecen_literalmente(app):
    principal = app.tabs[0]
    visible = "\n".join(str(e.value) for lista in (principal.markdown, principal.info)
                        for e in lista)
    for texto in (TB.T4, TB.T5_ANTES, TB.T7, TB.DESAPARECIDAS):
        assert texto in visible


def test_con_resultados_la_pestana_principal_muestra_t5_con_su_tabla(monkeypatch, tmp_path):
    from tests.test_tablero import escribir_evaluacion
    p, _ = prioridad_sintetica(h36=[1] + [10 + i for i in range(91)])
    p.to_csv(tmp_path / "prioridad.csv", index=False)
    escribir_evaluacion(tmp_path)
    at = correr(monkeypatch, tmp_path / "prioridad.csv")
    principal = at.tabs[0]
    assert TB.T5_DESPUES in "\n".join(str(e.value) for e in principal.markdown)
    assert TB.T5_ANTES not in texto_visible(at)
    tablas = [d.value for d in principal.dataframe]
    assert any(list(t.columns) == TB.T5_COLUMNAS for t in tablas)


def test_con_resultados_la_pestana_de_la_curva_muestra_el_grafico_y_t17(monkeypatch, tmp_path):
    from tests.test_tablero import escribir_curva
    p, _ = prioridad_sintetica(h36=[1] + [10 + i for i in range(91)])
    p.to_csv(tmp_path / "prioridad.csv", index=False)
    escribir_curva(tmp_path, circuitos=(18, 36, 92))              # se unió el primer tramo
    at = correr(monkeypatch, tmp_path / "prioridad.csv")
    curva = at.tabs[2]
    visible = "\n".join(str(e.value) for lista in (curva.markdown, curva.info) for e in lista)
    assert TB.CURVA_TEXTO in visible and TB.texto_t17([18, 36, 92]) in visible
    assert TB.CURVA_ANTES not in visible
    assert len(curva.get("vega_lite_chart")) == 1                  # el gráfico de líneas


def test_la_pestana_de_la_curva_muestra_su_texto_y_el_aviso_de_pendiente(app):
    curva = app.tabs[2]
    visible = "\n".join(str(e.value) for lista in (curva.markdown, curva.info) for e in lista)
    assert TB.CURVA_TEXTO in visible and TB.CURVA_ANTES in visible


def test_la_pestana_de_comparacion_no_muestra_conteos(app):
    comparacion = app.tabs[1]
    tablas = [d.value for d in comparacion.dataframe]
    assert tablas, "la pestaña de comparación debe tener su tabla"
    assert all(TB.COL_HOMICIDIOS not in t.columns for t in tablas)
    assert any(list(t.columns) == TB.COLUMNAS_COMPARACION for t in tablas)
    assert TB.T12.split("{x}")[0] in " ".join(m.value for m in comparacion.markdown)


def test_ninguna_columna_usa_nombres_internos_ni_probabilidades(app):
    for d in app.dataframe:
        cols = " ".join(d.value.columns).lower()
        assert not any(p in cols for p in PROHIBIDAS)


def test_sin_resultados_no_muestra_tablas(monkeypatch, tmp_path):
    at = correr(monkeypatch, tmp_path / "no_existe.csv")
    assert len(at.dataframe) == 0
    assert TB.T1 in texto_visible(at)
