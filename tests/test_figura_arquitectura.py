"""Pruebas de analisis/figura_arquitectura.py (Figura 6, apartado 3.2.8).

Comprueban que las cajas y sus textos son los aprobados el 07/12/2026, que la
figura no lleva título dentro de la imagen y que el PNG se crea. No usan datos.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_figura_arquitectura.py
"""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUTA = Path(__file__).resolve().parents[1] / "analisis" / "figura_arquitectura.py"
spec = importlib.util.spec_from_file_location("figura_arquitectura", RUTA)
FA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FA)

APROBADAS = [
    ("Copia de datos", "con huellas SHA-256, hasta agosto de 2026"),
    ("Ejecución única", "reentrena el modelo y ordena los 92 circuitos"),
    ("Archivos", "lista de circuitos, métricas y contraste, curva ya suprimida"),
    ("Preparación", "oculta conteos <3, arma tablas y dibuja el mapa"),
    ("Aplicación", "tres pestañas, solo en este computador"),
]


def _plano(texto: str) -> str:
    return " ".join(texto.split())


def test_cajas_aprobadas_en_orden():
    assert [(t, _plano(d)) for t, d in FA.CAJAS] == APROBADAS


def test_etiquetas_de_pruebas_y_servicio_externo():
    assert FA.PRUEBAS == "38 pruebas automáticas"
    assert _plano(FA.EXTERNO) == "OpenStreetMap y Leaflet solo el mapa de fondo"


def test_figura_muestra_todos_los_textos_y_sin_titulo():
    fig = FA.dibujar()
    textos = {_plano(t.get_text()) for ax in fig.axes for t in ax.texts}
    for titulo, detalle in APROBADAS:
        assert titulo in textos
        assert detalle in textos
    assert FA.PRUEBAS in textos
    assert _plano(FA.EXTERNO) in textos
    assert fig._suptitle is None
    assert all(ax.get_title() == "" for ax in fig.axes)
    plt.close(fig)


def test_figura_crea_png(tmp_path):
    r = FA.figura_arquitectura(tmp_path / "arq.png")
    assert r.exists() and r.stat().st_size > 0
