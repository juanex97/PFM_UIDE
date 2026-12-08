"""
Lógica del tablero de la Tesis v4 (tarea 6 del plan ejecutable de la v4), sin Streamlit.

Una sola lista para la ventana de septiembre a noviembre de 2026 (sin selector), la
pestaña de comparación con la regla de los últimos 3 años y el mapa sobre OpenStreetMap.
Los textos visibles son los aprobados en la nota 08 y se usan literalmente. Los que
siguen por decidir quedan marcados como PENDIENTE y `pendientes()` los lista.

Supresión (D7.2, apartado 3.1.8): los homicidios por circuito menores de 3 se muestran
como «<3»; si queda una sola celda así, se reserva también el conteo más bajo siguiente.
No se muestran probabilidades ni totales por grupo.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .prueba_v4 import categoria  # noqa: F401  (mismas categorías que la priorización)

PLANTILLA_MAPA = Path(__file__).with_name("tablero_mapa.html")
RESERVADO = "Reservado"
PENDIENTE = "PENDIENTE"

# --------------------------------------------------------------- textos aprobados
T1 = "Prioridad de circuitos por riesgo de homicidio · Quito"
T6_COLUMNAS = ["Puesto (1 = mayor riesgo)", "Código del circuito", "Circuito", "Nivel de riesgo",
               "Puesto si solo se miran los últimos 3 años", "Homicidios en los últimos 3 años"]
COL_PUESTO, COL_CODIGO, COL_CIRCUITO, COL_NIVEL, COL_PUESTO_36, COL_HOMICIDIOS = T6_COLUMNAS
COLUMNA_FAMILIAS = "Lo que más eleva su riesgo según el sistema"
NOMBRES_FAMILIAS = {
    "historia": "Homicidios en el propio circuito en los últimos 3 años",
    "espacial": "Homicidios en los circuitos vecinos",
    "desaparecidas": "Denuncias de personas desaparecidas en el circuito",
    "censo": "Características de la población y las viviendas del circuito (Censo 2022)",
    "grupo": "Lo ocurrido en el circuito entre 2017 y 2019 (homicidios y desapariciones)",
}
NINGUNA_FAMILIA = "Ninguno: el circuito no supera al promedio en ninguno de estos datos"

T8_MENOS_DE_3 = (
    "**«<3»:** hubo menos de 3 homicidios, o ninguno. El número exacto se oculta por dos razones:\n\n"
    "1. **Para que no se pueda reconocer a una persona.** Cuando en un circuito hubo uno o dos "
    "homicidios, basta cruzar ese número con una noticia para saber de qué caso se trata y quién fue "
    "la víctima. Ocultarlo protege a las víctimas y a sus familias.\n"
    "2. **Porque un número tan pequeño engaña.** Que un circuito tenga 0, 1 o 2 homicidios suele "
    "depender del azar: un circuito con 0 no es necesariamente seguro.")
T8_RESERVADO = (
    "**«Reservado»:** este número es de 3 o más, pero también se oculta. Si se mostrara, bastaría "
    "restarlo del total de homicidios de Quito, que es público, para calcular el número escondido "
    "como «<3».")
T9 = (
    "**Los límites de los circuitos son aproximados.** No provienen de un mapa oficial de circuitos: "
    "se trazaron a partir de los lugares donde ocurrieron los hechos registrados (homicidios, "
    "detenciones y armas incautadas). Cada zona de la ciudad se asignó al circuito al que pertenecen "
    "los hechos registrados más cerca de ella.\n\n"
    "Por eso, la precisión de un límite depende de cuántos hechos hay a su alrededor. **En la "
    "ciudad**, con miles de registros, los límites son bastante fieles. **En las parroquias "
    "rurales**, con pocos registros, la división entre circuitos solo sirve como orientación.\n\n"
    "El borde del cantón y los límites de las parroquias sí son los oficiales del INEC.\n\n"
    "En la esquina del mapa: © colaboradores de OpenStreetMap")
ATRIBUCION = ('© <a href="https://www.openstreetmap.org/copyright">colaboradores de '
              'OpenStreetMap</a>')

T10 = "Comparación con la regla de los últimos 3 años"
T11 = ("Esta pestaña compara la lista del sistema con la que saldría de una regla simple: ordenar "
       "los circuitos solo por cuántos homicidios tuvieron en los últimos 3 años. Sirve para ver en "
       "qué circuitos el sistema cambia el orden. Las diferencias se deben a que el sistema también "
       "toma en cuenta lo ocurrido en los últimos meses, lo que pasa en los circuitos vecinos, la "
       "época del año y las características de la población de cada circuito. La lista para "
       "planificar es la de la pestaña principal.")
T12 = ("De los 9 circuitos de mayor riesgo del sistema, {x} están también entre los 9 primeros de "
       "la regla de los últimos 3 años.")
T13_SOLO_SISTEMA = "Circuitos que solo el sistema pone entre los 9 primeros"
T13_SOLO_REGLA = "Circuitos que solo la regla pone entre los 9 primeros"
T13_VACIA = "Ninguno: las dos listas coinciden en los 9 primeros"
COLUMNAS_COMPARACION = ["Código del circuito", "Circuito", "Puesto en la lista del sistema",
                        "Puesto si solo se miran los últimos 3 años"]

# ------------------------------------- textos decididos el 07/12/2026 (nota 08, Tesis v4)
T3 = "Prioridad de septiembre a noviembre de 2026"
T4 = ("Esta lista ayuda a planificar. No reemplaza el conocimiento de quienes trabajan en el "
      "territorio ni decide por sí sola dónde enviar personal. Se calcula con la información "
      "registrada hasta agosto de 2026.")
T5_ANTES = "Evaluación del sistema: pendiente."
T5_DESPUES = (
    "**Evaluación exploratoria.** Para cada período de tres meses se comparó qué parte de los "
    "homicidios ocurrió en los 9 circuitos que el sistema ponía primero y qué parte en los 9 que "
    "ponía primero la regla de los últimos 3 años. La tabla muestra el promedio de esos períodos. "
    "Entre paréntesis va el margen de incertidumbre de la diferencia: cuanto más ancho, menos "
    "seguro es el resultado. Son cifras de referencia sobre lo ocurrido; no prueban que el sistema acierte más "
    "ni menos que la regla. Los datos de 2026 se examinaron durante el desarrollo, así que la "
    "última fila no es una prueba a ciegas.")
T5_COLUMNAS = ["Período evaluado", "El sistema", "Regla de los últimos 3 años",
               "Diferencia (sistema menos regla)"]
T5_FILAS = ["Enero de 2023 a agosto de 2026 (42 períodos)",
            "Enero de 2025 a agosto de 2026 (18 períodos)",
            "Enero a agosto de 2026 (6 períodos)"]
T7 = (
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
DESAPARECIDAS = (
    "**Denuncias de personas desaparecidas:** el sistema las usa como un dato más, junto con los "
    "homicidios. Son avisos de los ciudadanos; no registran dónde actuó la Policía. No son "
    "homicidios ni indican por sí solas que en el circuito haya más delitos: de enero de 2020 a "
    "agosto de 2026, unas 94 de cada 100 denuncias en Quito terminaron con la persona encontrada.")

# Pestaña de la curva de cobertura (T14 a T18, aprobados el 07/12/2026)
CURVA_PESTANA = "Cuánto habría captado el sistema en 2026"
CURVA_TEXTO = (
    "Esta pestaña muestra qué parte de los homicidios de 2026 habría ocurrido en los circuitos "
    "atendidos primero, según cuántos circuitos se atiendan. Se calcula para cada período de tres "
    "meses, de enero-marzo a junio-agosto de 2026, y se muestra el promedio. La lista del sistema "
    "se calculó con un modelo entrenado solo con datos hasta diciembre de 2025. Se compara con la "
    "regla de los últimos 3 años y con lo máximo posible, que solo se alcanzaría si se hubiera "
    "sabido de antemano dónde ocurrirían los homicidios. Estos resultados sirven de referencia y "
    "no garantizan lo que ocurrirá en los próximos meses.")
CURVA_EJE_X = "Circuitos atendidos, desde el de mayor riesgo"
CURVA_EJE_Y = "Parte de los homicidios ocurridos en esos circuitos (%)"
CURVA_LEYENDA = ["El sistema", "Regla de los últimos 3 años",
                 "Lo máximo posible (si se hubiera sabido de antemano dónde ocurrirían)"]
CURVA_ANTES = ("Esta comparación se mostrará cuando se complete la prueba con los datos de enero "
               "a agosto de 2026.")
CORTES_CURVA = (9, 18, 36, 92)
T17_SIN_UNIONES = (
    "Solo se muestran los puntos de 9, 18, 36 y 92 circuitos, los mismos cortes de las categorías "
    "de riesgo, para no revelar cuántos homicidios hubo en un circuito en particular.")
T17_CON_UNIONES = (
    "Solo se muestran los puntos de {mostrados} circuitos, algunos de los cortes de las categorías "
    "de riesgo. Se omitieron los de {omitidos} porque algún grupo de circuitos entre dos puntos tuvo "
    "menos de 3 homicidios; mostrarlos podría revelar cuántos hubo en un circuito en particular.")

CORTES_T5 = ("2023-2026", "2025-2026", "prueba_2026")   # filas de T5_FILAS, en este orden
VENTANAS_T5 = (42, 18, 6)                                 # las que declara T5_FILAS

# --------------------------------------------------------------- textos por decidir


def pendientes() -> list[str]:
    """Nombres de los textos que siguen por decidir."""
    return [n for n, v in globals().items()
            if n.isupper() and isinstance(v, str) and v.startswith(PENDIENTE + ":")]


# ----------------------------------------------------------------------- lógica
def suprimir(n: float) -> str:
    return "<3" if n < 3 else str(int(n))


def _homicidios_visibles(h: pd.Series) -> pd.Series:
    texto = h.map(suprimir)
    if (h < 3).sum() == 1:
        resto = h[h >= 3]
        if len(resto):
            texto[resto.sort_values(kind="stable").index[0]] = RESERVADO
    return texto


def _familias(valor) -> str:
    claves = [] if pd.isna(valor) or str(valor) == "" else str(valor).split(";")
    return "; ".join(NOMBRES_FAMILIAS[c] for c in claves) if claves else NINGUNA_FAMILIA


def tabla_visible(prioridad: pd.DataFrame, nombres: pd.Series) -> pd.DataFrame:
    p = prioridad.sort_values("puesto").reset_index(drop=True)
    return pd.DataFrame({
        COL_PUESTO: p["puesto"].astype(int),
        COL_CODIGO: p["circuito"],
        COL_CIRCUITO: p["circuito"].map(nombres),
        COL_NIVEL: categoria(p["puesto"]),
        COL_PUESTO_36: p["puesto_36m"].astype(int),
        COL_HOMICIDIOS: _homicidios_visibles(p["h_36"]),
        COLUMNA_FAMILIAS: p["familias"].map(_familias),
    })


def tabla_comparacion(prioridad: pd.DataFrame, nombres: pd.Series
                      ) -> tuple[pd.DataFrame, int, pd.DataFrame, pd.DataFrame]:
    p = prioridad.sort_values("puesto").reset_index(drop=True)
    tabla = pd.DataFrame({COLUMNAS_COMPARACION[0]: p["circuito"],
                          COLUMNAS_COMPARACION[1]: p["circuito"].map(nombres),
                          COLUMNAS_COMPARACION[2]: p["puesto"].astype(int),
                          COLUMNAS_COMPARACION[3]: p["puesto_36m"].astype(int)})
    sis = set(p.loc[p["puesto"] <= 9, "circuito"])
    reg = set(p.loc[p["puesto_36m"] <= 9, "circuito"])

    def lista(codigos):
        c = sorted(codigos)
        return pd.DataFrame({COL_CODIGO: c, COL_CIRCUITO: [nombres.get(x) for x in c]})

    return tabla, len(sis & reg), lista(sis - reg), lista(reg - sis)


def texto_t12(x: int) -> str:
    return T12.format(x=x)


def texto_t13(lista: pd.DataFrame) -> str | None:
    return T13_VACIA if lista.empty else None


def _porcentaje(fraccion: float) -> str:
    """0,273 → «27,3 %»."""
    return f"{100 * fraccion:.1f}".replace(".", ",") + " %"


def _puntos(v: float) -> str:
    """Puntos con un decimal, coma decimal y signo; lo que se redondea a cero va sin signo."""
    texto = f"{v:.1f}"
    if float(texto) == 0:
        return "0,0"
    return ("+" if v > 0 else "−") + texto.lstrip("-").replace(".", ",")


def tabla_t5(carpeta: Path) -> pd.DataFrame | None:
    """
    Tabla de T5 con la captura del modelo elegido y de la base de 36 meses en los tres
    cortes y su diferencia con el IC 95 % (solo la diferencia lleva margen). Devuelve None
    si la ejecución única no ha escrito `metricas.csv`, `contraste.csv` y `resumen.json`.
    """
    carpeta = Path(carpeta)
    rutas = [carpeta / n for n in ("metricas.csv", "contraste.csv", "resumen.json")]
    if not all(r.exists() for r in rutas):
        return None
    modelo = json.loads(rutas[2].read_text(encoding="utf-8"))["modelo_elegido"]
    metricas = pd.read_csv(rutas[0]).set_index(["corte", "modelo"])["captura"]
    contraste = pd.read_csv(rutas[1]).set_index("corte")
    if tuple(int(contraste.loc[c, "ventanas"]) for c in CORTES_T5) != VENTANAS_T5:
        raise ValueError(f"Las ventanas de los cortes no son las declaradas en la tabla: "
                         f"{VENTANAS_T5}")
    filas = []
    for fila, corte in zip(T5_FILAS, CORTES_T5):
        c = contraste.loc[corte]
        filas.append({
            T5_COLUMNAS[0]: fila,
            T5_COLUMNAS[1]: _porcentaje(metricas[(corte, modelo)]),
            T5_COLUMNAS[2]: _porcentaje(metricas[(corte, "base_36m")]),
            T5_COLUMNAS[3]: (f"{_puntos(c['diferencia_media_pp'])} puntos (entre "
                             f"{_puntos(c['ic95_inf_pp'])} y {_puntos(c['ic95_sup_pp'])})")})
    return pd.DataFrame(filas)


def curva_visible(carpeta: Path) -> pd.DataFrame | None:
    """
    Curva de cobertura lista para el gráfico: índice = circuitos atendidos (solo los puntos
    que cumplen el mínimo de 3, ya elegidos en la ejecución única), columnas = leyenda
    aprobada (el sistema, la regla de 36 meses, lo máximo posible), valores en %.
    Devuelve None si la ejecución única no ha escrito `curva_tablero.csv` y `resumen.json`.
    """
    carpeta = Path(carpeta)
    rutas = [carpeta / "curva_tablero.csv", carpeta / "resumen.json"]
    if not all(r.exists() for r in rutas):
        return None
    modelo = json.loads(rutas[1].read_text(encoding="utf-8"))["modelo_elegido"]
    c = pd.read_csv(rutas[0]).set_index("circuitos")
    visible = 100 * c[[modelo, "base_36m", "oraculo"]]
    visible.columns = CURVA_LEYENDA
    return visible


def _enumerar(numeros: list[int]) -> str:
    """«9», «9 y 18», «9, 18 y 36»."""
    t = [str(n) for n in numeros]
    return t[0] if len(t) == 1 else ", ".join(t[:-1]) + " y " + t[-1]


def texto_t17(mostrados: list[int]) -> str:
    """T17 sin uniones, o con los puntos mostrados y los omitidos de CORTES_CURVA."""
    omitidos = [c for c in CORTES_CURVA if c not in mostrados]
    if not omitidos:
        return T17_SIN_UNIONES
    return T17_CON_UNIONES.format(mostrados=_enumerar(sorted(mostrados)),
                                  omitidos=_enumerar(omitidos))


COLORES = {"Muy alto": "#a50f15", "Alto": "#de2d26", "Medio": "#fc9272", "Bajo": "#fee5d9"}


def mapa_html(geo: dict, categorias: pd.Series) -> str:
    """Rellena la plantilla Leaflet con los polígonos y la categoría de cada circuito."""
    feats = [{"type": "Feature", "geometry": f["geometry"],
              "properties": {"codigo": f["properties"]["codigo"],
                             "nombre": f["properties"]["nombre"],
                             "categoria": categorias.get(f["properties"]["codigo"])}}
             for f in geo["features"]]
    datos = {"geo": {"type": "FeatureCollection", "features": feats}, "colores": COLORES,
             "atribucion": ATRIBUCION}
    plantilla = PLANTILLA_MAPA.read_text(encoding="utf-8")
    return plantilla.replace("/*DATOS*/", json.dumps(datos, ensure_ascii=False))
