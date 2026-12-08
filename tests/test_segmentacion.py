"""Pruebas de la segmentación móvil (src/segmentacion.py), solo con datos sintéticos.

Ejecutar desde la carpeta del proyecto:  python -m pytest tests/test_segmentacion.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import segmentacion  # noqa: E402
from src.segmentacion import (  # noqa: E402
    ORIGEN_K, elegir_k, perfil, resumen_estabilidad, segmentar_movil)
from tests.sinteticos import paneles_sinteticos  # noqa: E402

P = paneles_sinteticos()
h = P["homicidios"]
ORIGEN = pd.Period("2024-06", "M")


def test_cambiar_el_futuro_no_cambia_el_segmento():
    antes = segmentar_movil(h, [ORIGEN], k=3)[0]
    h2 = h.copy()
    h2.loc[:, h2.columns > ORIGEN] = 99
    assert_frame_equal(antes, segmentar_movil(h2, [ORIGEN], k=3)[0])


def test_el_grupo_1_es_el_menos_violento():
    seg = segmentar_movil(h, [ORIGEN], k=3)[0].set_index("circuito")
    medias = perfil(h, ORIGEN).join(seg["cluster"]).groupby("cluster")["log_total"].mean()
    assert list(medias.index) == [1, 2, 3] and medias.is_monotonic_increasing


def test_el_reetiquetado_ordena_aunque_las_etiquetas_crudas_vengan_invertidas(monkeypatch):
    k = 3

    def invertido(x, k_):
        # Etiqueta cruda 0 = los más violentos (log_total estandarizado es la columna 0).
        orden = np.argsort(-x[:, 0], kind="stable")
        crudas = np.empty(len(x), dtype=int)
        for etiqueta, trozo in enumerate(np.array_split(orden, k_)):
            crudas[trozo] = etiqueta
        return crudas

    monkeypatch.setattr(segmentacion, "_ajustar", invertido)
    seg = segmentar_movil(h, [ORIGEN], k=k)[0].set_index("circuito")
    medias = perfil(h, ORIGEN).join(seg["cluster"]).groupby("cluster")["log_total"].mean()
    assert list(medias.index) == [1, 2, 3] and medias.is_monotonic_increasing


def test_limite_de_36_meses():
    assert len(perfil(h, h.columns[35])) == h.shape[0]
    with pytest.raises(ValueError, match="36"):
        perfil(h, h.columns[34])


def test_exige_36_meses_de_historia():
    with pytest.raises(ValueError, match="36"):
        perfil(h, h.columns[19])


def test_elegir_k_prueba_de_3_a_8_y_guarda_davies_bouldin():
    k, tabla = elegir_k(perfil(h, ORIGEN_K))
    assert list(tabla["k"]) == list(range(3, 9))
    assert {"silueta", "davies_bouldin"} <= set(tabla.columns)
    assert k == tabla.loc[tabla["silueta"].idxmax(), "k"]


def test_resumen_estabilidad_cuenta_los_cambios():
    seg = pd.DataFrame({"circuito": ["A", "B", "C"] * 2,
                        "origen": [ORIGEN] * 3 + [ORIGEN + 1] * 3,
                        "cluster": [1, 2, 3, 1, 3, 2]})
    assert resumen_estabilidad(seg)["cambian"].tolist() == [2]


def test_falla_si_un_grupo_queda_vacio():          # punto de revisión 4
    h0 = h.copy()
    h0.loc[:, :] = 0
    h0.iloc[:2, :] = 1
    with pytest.raises(ValueError, match="grupo vacío"):
        segmentar_movil(h0, [ORIGEN], k=3)
