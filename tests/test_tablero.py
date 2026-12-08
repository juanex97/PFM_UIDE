"""Pruebas de src/tablero.py (tarea 6 del plan ejecutable de la v4).

Lógica del tablero sin Streamlit: supresión de conteos, tabla visible, comparación con
la regla de los últimos 3 años, familias de variables y mapa. Usa el archivo real de
límites de los circuitos (no son microdatos) con priorizaciones sintéticas.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_tablero.py
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src import tablero as TB  # noqa: E402

GEO = config.DIR_PROCESSED / "quito_circuitos.geojson"


def prioridad_sintetica(semilla: int = 0, h36=None) -> tuple[pd.DataFrame, pd.Series]:
    """92 circuitos reales con puestos y conteos inventados (no son resultados)."""
    geo = json.loads(GEO.read_text(encoding="utf-8"))
    codigos = sorted(f["properties"]["codigo"] for f in geo["features"])
    nombres = pd.Series({f["properties"]["codigo"]: f["properties"]["nombre"] for f in geo["features"]})
    rng = np.random.default_rng(semilla)
    puesto = rng.permutation(len(codigos)) + 1
    h = rng.integers(0, 40, len(codigos)) if h36 is None else np.asarray(h36)
    p36 = pd.Series(h, index=codigos).rank(ascending=False, method="first").astype(int)
    fams = ["historia;espacial;censo", "desaparecidas", "", "grupo;historia"]
    d = pd.DataFrame({"circuito": codigos, "puesto": puesto, "h_36": h,
                      "puesto_36m": p36.to_numpy(),
                      "familias": [fams[i % 4] for i in range(len(codigos))]})
    d["categoria"] = TB.categoria(d["puesto"])
    return d, nombres


def servidores_externos(html: str) -> set[str]:
    return set(re.findall(r"https?://([a-zA-Z0-9.-]+)", html))


# --------------------------------------------------------------------- supresión
def test_suprime_cero_uno_y_dos():
    assert [TB.suprimir(n) for n in (0, 1, 2, 3, 27)] == ["<3", "<3", "<3", "3", "27"]


def test_la_tabla_visible_no_tiene_conteos_menores_de_tres():
    p, nombres = prioridad_sintetica()
    t = TB.tabla_visible(p, nombres)
    assert not set(t[TB.COL_HOMICIDIOS]) & {"0", "1", "2"}


def test_nunca_queda_una_sola_celda_suprimida():
    h = [10 + i for i in range(92)]
    h[5] = 1                       # una sola celda «<3»
    p, nombres = prioridad_sintetica(h36=h)
    t = TB.tabla_visible(p, nombres)
    ocultas = t[TB.COL_HOMICIDIOS].isin(["<3", TB.RESERVADO])
    assert ocultas.sum() == 2
    assert (t[TB.COL_HOMICIDIOS] == "<3").sum() == 1
    # la reservada es la más baja de las que tienen 3 o más (10)
    fila = t[t[TB.COL_HOMICIDIOS] == TB.RESERVADO]
    assert p.set_index("circuito").loc[fila[TB.COL_CODIGO].iloc[0], "h_36"] == 10


def test_con_dos_o_mas_celdas_suprimidas_no_se_reserva_nada():
    h = [10 + i for i in range(92)]
    h[5], h[6] = 1, 0
    p, nombres = prioridad_sintetica(h36=h)
    t = TB.tabla_visible(p, nombres)
    assert (t[TB.COL_HOMICIDIOS] == TB.RESERVADO).sum() == 0


# ------------------------------------------------------------------ tabla visible
def test_estan_los_92_circuitos_y_nueve_muy_altos():
    p, nombres = prioridad_sintetica()
    t = TB.tabla_visible(p, nombres)
    assert len(t) == 92 and (t[TB.COL_NIVEL] == "Muy alto").sum() == 9
    assert list(t[TB.COL_PUESTO]) == list(range(1, 93))


def test_columnas_son_las_aprobadas_y_sin_nombres_internos():
    p, nombres = prioridad_sintetica()
    cols = list(TB.tabla_visible(p, nombres).columns)
    assert cols == [*TB.T6_COLUMNAS, TB.COLUMNA_FAMILIAS]
    texto = " ".join(cols).lower()
    assert not any(x in texto for x in ("h_36", "rango", "persistencia", "probabilidad"))


def test_familias_con_nombres_literales_y_texto_si_no_hay():
    p, nombres = prioridad_sintetica()
    t = TB.tabla_visible(p, nombres).set_index(TB.COL_CODIGO)
    fila = p.set_index("circuito")
    ejemplo = fila.index[fila["familias"] == "historia;espacial;censo"][0]
    assert t.loc[ejemplo, TB.COLUMNA_FAMILIAS] == "; ".join(
        TB.NOMBRES_FAMILIAS[f] for f in ("historia", "espacial", "censo"))
    vacio = fila.index[fila["familias"].fillna("") == ""][0]
    assert t.loc[vacio, TB.COLUMNA_FAMILIAS] == TB.NINGUNA_FAMILIA


def test_familias_vacias_leidas_de_csv_como_nan(tmp_path):
    p, nombres = prioridad_sintetica()
    ruta = tmp_path / "p.csv"
    p.to_csv(ruta, index=False)
    t = TB.tabla_visible(pd.read_csv(ruta), nombres)
    assert TB.NINGUNA_FAMILIA in set(t[TB.COLUMNA_FAMILIAS])


# ------------------------------------------------------------------- comparación
def test_comparacion_coincidencias_y_listas():
    p, nombres = prioridad_sintetica()
    tabla, x, solo_sis, solo_regla = TB.tabla_comparacion(p, nombres)
    top_sis = set(p.loc[p["puesto"] <= 9, "circuito"])
    top_reg = set(p.loc[p["puesto_36m"] <= 9, "circuito"])
    assert x == len(top_sis & top_reg)
    assert set(solo_sis[TB.COL_CODIGO]) == top_sis - top_reg
    assert set(solo_regla[TB.COL_CODIGO]) == top_reg - top_sis
    assert list(tabla.columns) == TB.COLUMNAS_COMPARACION
    assert list(tabla[TB.COLUMNAS_COMPARACION[2]]) == list(range(1, 93))
    # sin conteos de homicidios en esta pestaña
    assert TB.COL_HOMICIDIOS not in tabla.columns


def test_comparacion_cuando_coinciden_los_nueve():
    p, nombres = prioridad_sintetica()
    p["puesto_36m"] = p["puesto"]
    _, x, solo_sis, solo_regla = TB.tabla_comparacion(p, nombres)
    assert x == 9 and solo_sis.empty and solo_regla.empty
    assert TB.texto_t13(solo_sis) == TB.T13_VACIA


def test_t12_con_el_numero():
    assert TB.texto_t12(4) == ("De los 9 circuitos de mayor riesgo del sistema, 4 están también "
                               "entre los 9 primeros de la regla de los últimos 3 años.")


# ------------------------------------------------------------------------- mapa
def test_el_mapa_solo_usa_openstreetmap_y_cdnjs_y_lo_atribuye():
    p, _ = prioridad_sintetica()
    geo = json.loads(GEO.read_text(encoding="utf-8"))
    html = TB.mapa_html(geo, p.set_index("circuito")["categoria"])
    assert servidores_externos(html) <= {"tile.openstreetmap.org", "cdnjs.cloudflare.com",
                                         "www.openstreetmap.org"}
    assert "colaboradores de OpenStreetMap" in html
    assert "/*DATOS*/" not in html


def test_el_mapa_lleva_la_categoria_de_cada_circuito():
    p, _ = prioridad_sintetica()
    geo = json.loads(GEO.read_text(encoding="utf-8"))
    html = TB.mapa_html(geo, p.set_index("circuito")["categoria"])
    datos = json.loads(html.split("const D = ", 1)[1].split(";\n", 1)[0])
    cats = {f["properties"]["codigo"]: f["properties"]["categoria"] for f in datos["geo"]["features"]}
    assert cats == p.set_index("circuito")["categoria"].to_dict()
    # el mapa no lleva conteos ni puestos de la regla
    props = set().union(*(f["properties"] for f in datos["geo"]["features"]))
    assert not props & {"h_36", "puesto_36m", "familias"}


# ------------------------------------------------------------------------ textos
def test_textos_aprobados_literales():
    assert TB.T1 == "Prioridad de circuitos por riesgo de homicidio · Quito"
    assert TB.T10 == "Comparación con la regla de los últimos 3 años"
    assert TB.T6_COLUMNAS == ["Puesto (1 = mayor riesgo)", "Código del circuito", "Circuito",
                              "Nivel de riesgo", "Puesto si solo se miran los últimos 3 años",
                              "Homicidios en los últimos 3 años"]
    assert TB.COLUMNA_FAMILIAS == "Lo que más eleva su riesgo según el sistema"
    assert TB.NINGUNA_FAMILIA == "Ninguno: el circuito no supera al promedio en ninguno de estos datos"
    assert TB.T13_VACIA == "Ninguno: las dos listas coinciden en los 9 primeros"
    assert "© colaboradores de OpenStreetMap" in TB.T9


def test_textos_decididos_el_7_dic_2026_literales():
    """T3, T4, T5, T7 y desaparecidas (nota 08, «Textos T3, T4, T5 y T7 para la Tesis v4»)."""
    assert TB.T3 == "Prioridad de septiembre a noviembre de 2026"
    assert TB.T4 == ("Esta lista ayuda a planificar. No reemplaza el conocimiento de quienes trabajan "
                     "en el territorio ni decide por sí sola dónde enviar personal. Se calcula con la "
                     "información registrada hasta agosto de 2026.")
    assert TB.T5_ANTES == "Evaluación del sistema: pendiente."
    assert TB.T5_DESPUES == (
        "**Evaluación exploratoria.** Para cada período de tres meses se comparó qué parte de los "
        "homicidios ocurrió en los 9 circuitos que el sistema ponía primero y qué parte en los 9 que "
        "ponía primero la regla de los últimos 3 años. La tabla muestra el promedio de esos períodos. "
        "Entre paréntesis va el margen de incertidumbre de la diferencia: cuanto más ancho, menos "
        "seguro es el resultado. Son cifras de referencia sobre lo ocurrido; no prueban que el sistema acierte más "
        "ni menos que la regla. Los datos de 2026 se examinaron durante el desarrollo, así que la "
        "última fila no es una prueba a ciegas.")
    assert TB.T5_COLUMNAS == ["Período evaluado", "El sistema", "Regla de los últimos 3 años",
                              "Diferencia (sistema menos regla)"]
    assert TB.T5_FILAS == ["Enero de 2023 a agosto de 2026 (42 períodos)",
                           "Enero de 2025 a agosto de 2026 (18 períodos)",
                           "Enero a agosto de 2026 (6 períodos)"]
    assert TB.T7 == (
        "- **Puesto:** orden de los 92 circuitos según el riesgo de que ocurra al menos un homicidio "
        "entre septiembre y noviembre de 2026. El 1 es el de mayor riesgo.\n"
        "- **Nivel de riesgo:** Muy alto, puestos 1 a 9; Alto, 10 a 18; Medio, 19 a 36; Bajo, 37 a 92. "
        "Indica qué circuitos atender primero en esos meses comparados con los demás. No dice cuántos "
        "homicidios habrá.\n"
        "- **Puesto si solo se miran los últimos 3 años:** el orden que saldría de contar únicamente "
        "los homicidios de cada circuito en los últimos 3 años. Si es distinto del puesto del sistema, "
        "es porque el sistema también toma en cuenta lo ocurrido en los últimos meses, lo que pasa en "
        "los circuitos vecinos, la época del año y las características de la población de cada "
        "circuito.\n"
        "- **Lo que más eleva su riesgo según el sistema:** hasta tres grupos de datos que, según el "
        "sistema, ponen al circuito por encima de un circuito con valores promedio. Es una asociación "
        "que calcula el sistema, no una causa.")
    assert TB.DESAPARECIDAS == (
        "**Denuncias de personas desaparecidas:** el sistema las usa como un dato más, junto con los "
        "homicidios. Son avisos de los ciudadanos; no registran dónde actuó la Policía. No son "
        "homicidios ni indican por sí solas que en el circuito haya más delitos: de enero de 2020 a "
        "agosto de 2026, unas 94 de cada 100 denuncias en Quito terminaron con la persona encontrada.")


def test_textos_de_la_pestana_de_la_curva_literales():
    """T14 a T18 y la leyenda (nota 08, «Curva de cobertura en la Tesis v4»)."""
    assert TB.CURVA_PESTANA == "Cuánto habría captado el sistema en 2026"
    assert TB.CURVA_TEXTO == (
        "Esta pestaña muestra qué parte de los homicidios de 2026 habría ocurrido en los circuitos "
        "atendidos primero, según cuántos circuitos se atiendan. Se calcula para cada período de tres "
        "meses, de enero-marzo a junio-agosto de 2026, y se muestra el promedio. La lista del sistema "
        "se calculó con un modelo entrenado solo con datos hasta diciembre de 2025. Se compara con la "
        "regla de los últimos 3 años y con lo máximo posible, que solo se alcanzaría si se hubiera "
        "sabido de antemano dónde ocurrirían los homicidios. Estos resultados sirven de referencia y "
        "no garantizan lo que ocurrirá en los próximos meses.")
    assert TB.CURVA_EJE_X == "Circuitos atendidos, desde el de mayor riesgo"
    assert TB.CURVA_EJE_Y == "Parte de los homicidios ocurridos en esos circuitos (%)"
    assert TB.CURVA_LEYENDA == ["El sistema", "Regla de los últimos 3 años",
                                "Lo máximo posible (si se hubiera sabido de antemano dónde ocurrirían)"]
    assert TB.CURVA_ANTES == ("Esta comparación se mostrará cuando se complete la prueba con los "
                              "datos de enero a agosto de 2026.")


def test_t17_sin_uniones_es_el_texto_aprobado():
    esperado = ("Solo se muestran los puntos de 9, 18, 36 y 92 circuitos, los mismos cortes de las "
                "categorías de riesgo, para no revelar cuántos homicidios hubo en un circuito en "
                "particular.")
    assert TB.T17_SIN_UNIONES == esperado
    assert TB.texto_t17([9, 18, 36, 92]) == esperado


def test_t17_con_uniones_nombra_los_puntos_mostrados_y_omitidos():
    assert TB.texto_t17([9, 18, 92]) == (
        "Solo se muestran los puntos de 9, 18 y 92 circuitos, algunos de los cortes de las categorías "
        "de riesgo. Se omitieron los de 36 porque algún grupo de circuitos entre dos puntos tuvo menos "
        "de 3 homicidios; mostrarlos podría revelar cuántos hubo en un circuito en particular.")
    assert TB.texto_t17([18, 92]) == (
        "Solo se muestran los puntos de 18 y 92 circuitos, algunos de los cortes de las categorías de "
        "riesgo. Se omitieron los de 9 y 36 porque algún grupo de circuitos entre dos puntos tuvo menos "
        "de 3 homicidios; mostrarlos podría revelar cuántos hubo en un circuito en particular.")


def test_no_quedan_textos_pendientes():
    assert TB.pendientes() == []


# ------------------------------------------------------------------- curva de cobertura
def escribir_curva(carpeta: Path, circuitos=(9, 18, 36, 92), modelo="poisson") -> Path:
    """`curva_tablero.csv` como lo escribe la ejecución única, con cifras inventadas."""
    n = len(circuitos)
    pd.DataFrame({"circuitos": circuitos,
                  modelo: np.linspace(0.3, 1.0, n), "base_36m": np.linspace(0.25, 1.0, n),
                  "oraculo": np.linspace(0.5, 1.0, n)}).to_csv(carpeta / "curva_tablero.csv",
                                                               index=False)
    (carpeta / "resumen.json").write_text(json.dumps({"modelo_elegido": modelo}), encoding="utf-8")
    return carpeta


def test_la_curva_visible_usa_la_leyenda_aprobada_y_porcentajes(tmp_path):
    c = TB.curva_visible(escribir_curva(tmp_path))
    assert list(c.columns) == TB.CURVA_LEYENDA
    assert list(c.index) == [9, 18, 36, 92]
    assert c.iloc[-1].tolist() == pytest.approx([100.0, 100.0, 100.0])
    assert c.iloc[0].tolist() == pytest.approx([30.0, 25.0, 50.0])      # sistema, regla, máximo


def test_la_curva_visible_con_modelo_distinto_usa_su_columna(tmp_path):
    c = TB.curva_visible(escribir_curva(tmp_path, circuitos=(18, 92), modelo="lgbm"))
    assert list(c.index) == [18, 92] and list(c.columns) == TB.CURVA_LEYENDA


def test_la_curva_visible_no_existe_antes_de_la_prueba(tmp_path):
    assert TB.curva_visible(tmp_path) is None


# ------------------------------------------------------------- tabla de resultados (T5)
CORTES_T5 = ("2023-2026", "2025-2026", "prueba_2026")


def escribir_evaluacion(carpeta: Path, ventanas=(42, 18, 6), modelo="poisson") -> Path:
    """Archivos como los de la ejecución única, con cifras inventadas (no son resultados)."""
    filas = []
    for corte, sis, base in zip(CORTES_T5, (0.273, 0.31, 0.2999), (0.252, 0.3149, 0.25)):
        for m, c in ((modelo, sis), ("base_36m", base), ("logistica", 0.2)):
            filas.append({"corte": corte, "modelo": m, "captura": c, "pr_auc": 0.5})
    pd.DataFrame(filas).to_csv(carpeta / "metricas.csv", index=False)
    pd.DataFrame({"corte": CORTES_T5, "modelo": modelo, "bloque": 3, "ventanas": ventanas,
                  "diferencia_media_pp": [2.1, -0.04, 4.99],
                  "ic95_inf_pp": [-1.3, -3.04, 0.01], "ic95_sup_pp": [5.4, 2.0, 9.96],
                  "ventanas_ganadas": [25, 8, 5]}).to_csv(carpeta / "contraste.csv", index=False)
    (carpeta / "resumen.json").write_text(json.dumps({"modelo_elegido": modelo}), encoding="utf-8")
    return carpeta


def test_la_tabla_de_t5_tiene_las_columnas_y_filas_aprobadas(tmp_path):
    t = TB.tabla_t5(escribir_evaluacion(tmp_path))
    assert list(t.columns) == TB.T5_COLUMNAS
    assert list(t[TB.T5_COLUMNAS[0]]) == TB.T5_FILAS


def test_la_tabla_de_t5_da_porcentajes_con_coma_y_margen_solo_en_la_diferencia(tmp_path):
    t = TB.tabla_t5(escribir_evaluacion(tmp_path))
    assert list(t[TB.T5_COLUMNAS[1]]) == ["27,3 %", "31,0 %", "30,0 %"]
    assert list(t[TB.T5_COLUMNAS[2]]) == ["25,2 %", "31,5 %", "25,0 %"]
    assert list(t[TB.T5_COLUMNAS[3]]) == [
        "+2,1 puntos (entre −1,3 y +5,4)",
        "0,0 puntos (entre −3,0 y +2,0)",       # −0,04 se redondea a cero: sin signo
        "+5,0 puntos (entre 0,0 y +10,0)"]      # 4,99 y 9,96 suben a 5,0 y 10,0; 0,01 es 0,0


def test_la_tabla_de_t5_usa_las_filas_del_modelo_elegido(tmp_path):
    t = TB.tabla_t5(escribir_evaluacion(tmp_path, modelo="lgbm"))
    assert list(t[TB.T5_COLUMNAS[1]])[0] == "27,3 %"


def test_la_tabla_de_t5_no_existe_antes_de_la_prueba(tmp_path):
    assert TB.tabla_t5(tmp_path) is None
    (tmp_path / "metricas.csv").write_text("corte,modelo,captura\n", encoding="utf-8")
    assert TB.tabla_t5(tmp_path) is None            # faltan contraste.csv y resumen.json


def test_la_tabla_de_t5_se_niega_si_las_ventanas_no_son_las_declaradas(tmp_path):
    escribir_evaluacion(tmp_path, ventanas=(42, 18, 5))
    with pytest.raises(ValueError, match="ventanas"):
        TB.tabla_t5(tmp_path)
