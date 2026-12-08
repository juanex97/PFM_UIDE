"""Pruebas de las variables base y ampliado (src/variables.py), solo con datos sintéticos.

Ejecutar desde la carpeta del proyecto:  python -m pytest tests/test_variables.py
"""
import sys
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.segmentacion import ORIGEN_K, elegir_k, perfil, segmentar_movil  # noqa: E402
from src.variables import (  # noqa: E402
    AMPLIADO, BASE, DICCIONARIO, construir, exportar_diccionario, hasta)
from tests.sinteticos import paneles_sinteticos, vecindad_anillo  # noqa: E402

P = paneles_sinteticos()
W = vecindad_anillo(30)
ORIGEN = pd.Period("2024-06", "M")


@pytest.fixture(scope="module")
def construido_k3():
    """Construcción con k = 3, una sola vez por módulo (la segmentación móvil es lenta)."""
    return construir(P, W, k=3)


def test_base_solo_tiene_ocurrencia_de_homicidios_y_contexto():
    assert not [v for v in BASE if v.startswith(("des_", "det_", "arm_", "cen_"))]
    assert set(AMPLIADO) - set(BASE) == {"des_3", "des_12", "det_3", "det_12", "arm_3", "arm_12"}


def test_no_hay_fuga_en_ninguna_variable(construido_k3):
    t1, _ = construido_k3
    P2 = {c: p.copy() for c, p in P.items()}
    for p in P2.values():
        p.loc[:, p.columns > ORIGEN] = 99
    t2, _ = construir(P2, W, k=3)
    filas = lambda t: t[t["origen"] <= ORIGEN].reset_index(drop=True)  # noqa: E731
    assert_frame_equal(filas(t1)[AMPLIADO], filas(t2)[AMPLIADO])


def test_el_cluster_es_el_del_segmento_movil_de_su_origen(construido_k3):
    """El segmento se recalcula en cada origen (D3): se comprueban dos orígenes distantes."""
    t, _ = construido_k3
    origenes = [ORIGEN_K, pd.Period("2025-06", "M")]
    seg = segmentar_movil(P["homicidios"], origenes, k=3)[0]
    esperado = {o: seg[seg["origen"] == o].set_index("circuito")["cluster"] for o in origenes}
    # condición previa: los grupos esperados difieren entre ambos orígenes; si no, la prueba no prueba nada
    a, b = esperado.values()
    assert (a != b.reindex(a.index)).any()
    for o, exp in esperado.items():
        fila = t[t["origen"] == o].set_index("circuito")["cluster"]
        assert (fila.loc[exp.index].to_numpy() == exp.to_numpy()).all()


def test_sin_k_lo_elige_con_el_perfil_de_2022():
    _, info = construir(P, W)
    assert info["k"] == elegir_k(perfil(P["homicidios"], ORIGEN_K))[0]
    assert "eleccion_k" in info


def test_con_k_dado_no_hay_eleccion_k(construido_k3):
    _, info = construido_k3
    assert info["k"] == 3 and "eleccion_k" not in info
    assert {"calidad", "estabilidad"} <= set(info)


def test_hasta_corta_por_objetivo(construido_k3):
    t, _ = construido_k3
    assert hasta(t, "2025-12")["objetivo"].max() == pd.Period("2025-12", "M")


def test_toda_variable_esta_en_el_diccionario(tmp_path):
    assert set(AMPLIADO) <= set(DICCIONARIO)
    assert len(pd.read_csv(exportar_diccionario(tmp_path / "d.csv"))) == len(DICCIONARIO)
