"""Pruebas de analisis/figura_curva_cobertura.py (Figura 9, apartado 4.6).

Comprueban que la figura dibuja las cuatro líneas aprobadas con los valores de
reports/tesis_v4/curva_cobertura.csv (sin suprimir puntos), que marca los 9
circuitos de la hipótesis, que no lleva título dentro de la imagen y que el PNG
se crea. Usan un CSV sintético: no leen datos reales.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_figura_curva_cobertura.py
"""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402
import pytest                    # noqa: E402

RUTA = Path(__file__).resolve().parents[1] / "analisis" / "figura_curva_cobertura.py"
spec = importlib.util.spec_from_file_location("figura_curva_cobertura", RUTA)
FC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FC)

LEYENDA = ["Regresión de Poisson", "Base de 36 meses", "Lista fija ideal", "Oráculo"]


@pytest.fixture
def csv_sintetico(tmp_path):
    k = np.arange(1, 93)
    d = pd.DataFrame({"circuitos": k, "porcentaje": k / 92,
                      "poisson": np.minimum(1, k / 60), "base_36m": np.minimum(1, k / 65),
                      "oraculo": np.minimum(1, k / 40), "lista_fija_ideal": np.minimum(1, k / 50)})
    ruta = tmp_path / "curva.csv"
    d.to_csv(ruta, index=False)
    return ruta, d


def test_columnas_y_leyenda_aprobadas():
    assert list(FC.LINEAS) == ["poisson", "base_36m", "lista_fija_ideal", "oraculo"]
    assert list(FC.LINEAS.values()) == LEYENDA
    assert FC.K_HIPOTESIS == 9


def test_lineas_con_todos_los_puntos_en_porcentaje(csv_sintetico):
    ruta, d = csv_sintetico
    fig = FC.dibujar(FC.leer(ruta))
    ax = fig.axes[0]
    lineas = {l.get_label(): l for l in ax.get_lines()}
    for col, rotulo in FC.LINEAS.items():
        x, y = lineas[rotulo].get_data()
        assert list(x) == list(d["circuitos"])          # 92 puntos, ninguno suprimido
        assert np.allclose(y, d[col] * 100)
    plt.close(fig)


def test_marca_de_9_circuitos_y_sin_titulo(csv_sintetico):
    ruta, _ = csv_sintetico
    fig = FC.dibujar(FC.leer(ruta))
    ax = fig.axes[0]
    verticales = [l for l in ax.get_lines() if l.get_label().startswith("_")
                  and np.allclose(l.get_xdata(), FC.K_HIPOTESIS)]
    assert verticales, "falta la línea vertical en 9 circuitos"
    assert fig._suptitle is None and ax.get_title() == ""
    assert ax.get_xlim()[0] <= 1 and ax.get_xlim()[1] >= 92
    plt.close(fig)


def test_leer_rechaza_columnas_faltantes(tmp_path):
    ruta = tmp_path / "malo.csv"
    pd.DataFrame({"circuitos": [1], "poisson": [0.1]}).to_csv(ruta, index=False)
    with pytest.raises(ValueError):
        FC.leer(ruta)


def test_figura_crea_png(csv_sintetico, tmp_path):
    ruta, _ = csv_sintetico
    r = FC.figura_curva_cobertura(ruta, tmp_path / "curva.png")
    assert r.exists() and r.stat().st_size > 0
