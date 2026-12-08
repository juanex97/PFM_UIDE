"""Pruebas de la selección con la validación de 2025 (src/seleccion.py), solo con datos sintéticos.

Ejecutar desde la carpeta del proyecto:  python -m pytest tests/test_seleccion.py
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import contraste  # noqa: E402
from src.modelado import tramo  # noqa: E402
from src.seleccion import (  # noqa: E402
    GRILLAS, mejor, sensibilidad_ponderacion, seleccionar, seleccionar_todo, tasa_acierto)
from src.variables import AMPLIADO, BASE, SIN_CLUSTER, construir, hasta  # noqa: E402
from tests.sinteticos import paneles_sinteticos, vecindad_anillo  # noqa: E402


@pytest.fixture(scope="module")
def t_completa():
    """Tabla sintética con k = 3, construida una sola vez (es lenta)."""
    return construir(paneles_sinteticos(), vecindad_anillo(30), k=3)[0]


@pytest.fixture(scope="module")
def t(t_completa):
    return hasta(t_completa, "2025-12")


@pytest.fixture(scope="module")
def todo(t):
    return seleccionar_todo(t, k=3)


def test_se_niega_si_la_tabla_incluye_2026(t_completa):
    with pytest.raises(ValueError, match="2026"):
        seleccionar(t_completa, BASE, ("logit",))


def test_las_rejillas_no_tienen_ponderacion_de_clases():
    assert all(p.get("class_weight") is None for g in GRILLAS.values() for p in g)


def test_mejor_desempata_por_aciertos_pr_auc_tipo_y_grilla():
    tabla = pd.DataFrame({"tipo": ["lgbm", "logit", "logit", "poisson"],
                          "orden_grilla": [0, 1, 0, 0],
                          "aciertos": [10, 12, 12, 12], "pr_auc": [0.9, 0.3, 0.3, 0.3]})
    assert mejor(tabla) == 2


def test_tasa_acierto_coincide_con_contraste(t):
    v = tramo(t, "validacion")
    r = tasa_acierto(v, "h_36")
    assert r["aciertos"] == contraste.captados(v, "h_36")[v["y"] == 1].sum()


def test_dos_ejecuciones_dan_lo_mismo(t):
    assert (seleccionar(t, BASE, ("logit", "poisson"))["params"]
            == seleccionar(t, BASE, ("logit", "poisson"))["params"])


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_el_ampliado_usa_el_tipo_del_base(todo):
    r = todo
    assert r["ampliado"]["tipo"] == r["base"]["tipo"] == r["sin_cluster"]["tipo"]
    assert r["ampliado"]["columnas"] == AMPLIADO and r["sin_cluster"]["columnas"] == SIN_CLUSTER


def test_la_sensibilidad_no_cambia_la_eleccion(t):
    e = seleccionar(t, BASE, ("logit",))
    antes = dict(e["params"])
    sensibilidad_ponderacion(t, e, BASE)
    assert e["params"] == antes
