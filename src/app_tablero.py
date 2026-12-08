"""
Tablero de la Tesis v4 (tarea 6 del plan ejecutable de la v4, decisión D7: Streamlit).

Solo muestra lo que calcula `src/tablero.py`; no entrena ni evalúa modelos. Lee la
priorización de septiembre a noviembre de 2026 que escribe la ejecución única (tarea 7).
Abrir desde 04_Codigo:

    ~/.venv-tesis313/Scripts/python.exe -m streamlit run src/app_tablero.py

Variables de entorno (para las pruebas): TABLERO_PRIORIDAD y TABLERO_GEO.
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src import tablero as TB  # noqa: E402

PRIORIDAD = Path(os.environ.get("TABLERO_PRIORIDAD",
                                config.DIR_REPORTES / "tesis_v4" / "prioridad_2026-09_11.csv"))
EVALUACION = PRIORIDAD.parent    # carpeta de la ejecución única: metricas.csv, contraste.csv, resumen.json
GEO = Path(os.environ.get("TABLERO_GEO", config.DIR_PROCESSED / "quito_circuitos.geojson"))

st.set_page_config(page_title=TB.T1, layout="wide")
st.title(TB.T1)

geo = json.loads(GEO.read_text(encoding="utf-8"))
nombres = pd.Series({f["properties"]["codigo"]: f["properties"]["nombre"] for f in geo["features"]})

if not PRIORIDAD.exists():
    st.info(TB.T5_ANTES)
    st.stop()

prioridad = pd.read_csv(PRIORIDAD, dtype={"circuito": str})
principal, comparacion, curva = st.tabs([TB.T3, TB.T10, TB.CURVA_PESTANA])

with principal:
    st.markdown(TB.T4)
    # Antes de la prueba única solo está «pendiente»; después, la tabla de los tres cortes.
    resultados = TB.tabla_t5(EVALUACION)
    if resultados is None:
        st.info(TB.T5_ANTES)
    else:
        st.markdown(TB.T5_DESPUES)
        st.dataframe(resultados, hide_index=True, width="stretch")
    st.iframe(TB.mapa_html(geo, prioridad.set_index("circuito")["categoria"]), height=520)
    st.markdown(TB.T9)
    st.dataframe(TB.tabla_visible(prioridad, nombres), hide_index=True, width="stretch")
    st.markdown(TB.T7)
    st.markdown(TB.T8_MENOS_DE_3)
    st.markdown(TB.T8_RESERVADO)
    st.markdown(TB.DESAPARECIDAS)

with comparacion:
    tabla, coinciden, solo_sistema, solo_regla = TB.tabla_comparacion(prioridad, nombres)
    st.markdown(TB.T11)
    st.markdown(TB.texto_t12(coinciden))
    for titulo, lista in ((TB.T13_SOLO_SISTEMA, solo_sistema), (TB.T13_SOLO_REGLA, solo_regla)):
        st.subheader(titulo)
        if lista.empty:
            st.markdown(TB.T13_VACIA)
        else:
            st.dataframe(lista, hide_index=True)
    st.dataframe(tabla, hide_index=True, width="stretch")

with curva:
    st.markdown(TB.CURVA_TEXTO)
    datos_curva = TB.curva_visible(EVALUACION)
    if datos_curva is None:
        st.info(TB.CURVA_ANTES)
    else:
        st.line_chart(datos_curva, x_label=TB.CURVA_EJE_X, y_label=TB.CURVA_EJE_Y)
        st.markdown(TB.texto_t17(list(datos_curva.index)))
