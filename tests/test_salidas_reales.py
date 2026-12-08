"""
Comprobación de las salidas reales de la ejecución única (tarea 7 del plan de la v4).

Se saltan mientras `reports/tesis_v4/` no exista. Revisan lo que el plan exige antes de
abrir el tablero y redactar: curva del tablero suprimida, priorización completa, ninguna
cifra visible menor de 3, nunca una sola celda oculta y ningún dato por circuito que no
deba estar en los archivos.
"""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
from src import config                    # noqa: E402
from src import tablero as TB             # noqa: E402

SALIDAS = config.DIR_REPORTES / "tesis_v4"
pytestmark = pytest.mark.skipif(not (SALIDAS / "resumen.json").exists(),
                                reason="la ejecución única aún no se ha hecho")
OCULTOS = {"<3", "Reservado"}
PROHIBIDAS = {"y", "homicidios_objetivo", "prob", "probabilidad", "puntaje"}


def leer(nombre: str) -> pd.DataFrame:
    return pd.read_csv(SALIDAS / nombre, dtype={"circuito": str})


def test_curva_del_tablero_suprimida():
    c = leer("curva_tablero.csv")
    assert "circuito" not in c.columns
    assert set(c["circuitos"]) <= {9, 18, 36, 92}
    assert c["circuitos"].iloc[-1] == 92
    ultimo = c.drop(columns="circuitos").iloc[-1]
    assert (ultimo.round(9) == 1.0).all()


def test_priorizacion_completa():
    p = leer("prioridad_2026-09_11.csv")
    assert list(p.columns) == ["circuito", "puesto", "categoria", "h_36", "puesto_36m", "familias"]
    assert len(p) == 92 and p["circuito"].is_unique
    assert sorted(p["puesto"]) == list(range(1, 93))
    assert p["categoria"].value_counts().to_dict() == {"Bajo": 56, "Medio": 18, "Muy alto": 9, "Alto": 9}


def _sin_menores_de_3(valores: pd.Series):
    visibles = valores[~valores.astype(str).isin(OCULTOS)].dropna().astype(float)
    assert (visibles >= 3).all()
    ocultos = valores.astype(str).isin(OCULTOS).sum()
    assert ocultos != 1, "una sola celda oculta se podría deducir"


def test_tabla_del_tablero_sin_conteos_menores_de_3():
    geo = __import__("json").loads((config.DIR_PROCESSED / "quito_circuitos.geojson").read_text(encoding="utf-8"))
    nombres = pd.Series({f["properties"]["codigo"]: f["properties"]["nombre"] for f in geo["features"]})
    visible = TB.tabla_visible(leer("prioridad_2026-09_11.csv"), nombres)
    assert len(visible) == 92
    _sin_menores_de_3(visible[TB.COL_HOMICIDIOS])


@pytest.mark.parametrize("archivo,conteos", [("errores_por_grupo.csv", ["homicidios", "fuera"]),
                                             ("captura_por_grupo.csv", ["homicidios", "captados"])])
def test_tablas_por_grupo_suprimidas(archivo, conteos):
    t = leer(archivo)
    for _, g in t.groupby("corte"):
        for c in conteos:
            _sin_menores_de_3(g[c])


def test_ningun_archivo_guarda_datos_prohibidos_por_circuito():
    for f in SALIDAS.glob("*.csv"):
        cols = set(pd.read_csv(f, nrows=0).columns)
        assert not (cols & PROHIBIDAS), f"{f.name}: {cols & PROHIBIDAS}"
        if "circuito" in cols:
            assert f.name == "prioridad_2026-09_11.csv", f"{f.name} tiene datos por circuito"


def test_la_aplicacion_abre_con_los_datos_reales():
    from streamlit.testing.v1 import AppTest
    os.environ["TABLERO_PRIORIDAD"] = str(SALIDAS / "prioridad_2026-09_11.csv")
    try:
        at = AppTest.from_file(str(RAIZ_APP / "src" / "app_tablero.py"), default_timeout=60).run()
        assert not at.exception
        assert len(at.tabs) >= 2
    finally:
        os.environ.pop("TABLERO_PRIORIDAD", None)
