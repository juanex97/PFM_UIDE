"""
EDA por circuito de Quito (copia local, 6/12/2026).

Solo estadística descriptiva: cómo se reparten los registros entre los 92
circuitos y qué tan estable es ese reparto. No evalúa ningún modelo.

Regla de supresión (apartado 3.1.8 de la tesis): por circuito y período no se
muestra ningún conteo menor de 3, incluido el 0; aparece «<3». Si en una
columna queda una sola celda «<3», se oculta también el siguiente valor más
bajo («Reservado»), para que no pueda deducirse por diferencia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BAJO, RESERVADO = "<3", "Reservado"


# ===========================================================================
# Medidas (funciones puras)
# ===========================================================================
def suprimir(tabla: pd.DataFrame, umbral: int = 3) -> pd.DataFrame:
    """Copia de la tabla con «<3» y la supresión complementaria por columna."""
    salida = tabla.astype(object).copy()
    for col in tabla.columns:
        valores = pd.to_numeric(tabla[col], errors="coerce")
        bajos = valores < umbral
        salida.loc[bajos, col] = BAJO
        if int(bajos.sum()) == 1:
            visibles = valores[~bajos].dropna()
            if len(visibles):
                salida.loc[visibles.idxmin(), col] = RESERVADO
    return salida


def top_k(totales: pd.Series, k: int = 9) -> list[str]:
    """Los k códigos con más registros; en empate, por código ascendente."""
    orden = (totales.rename("v").reset_index().rename(columns={"index": "codigo"}))
    orden.columns = ["codigo", "v"]
    orden = orden.sort_values(["v", "codigo"], ascending=[False, True])
    return orden["codigo"].head(k).tolist()


def parte_top(totales: pd.Series, k: int) -> float:
    """Proporción del total que reúnen los k circuitos con más registros."""
    total = float(totales.sum())
    return float(totales.loc[top_k(totales, k)].sum()) / total if total else float("nan")


def lorenz(totales: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Curva de Lorenz: proporción acumulada de circuitos y de registros."""
    v = np.sort(np.asarray(totales, dtype=float))
    n = len(v)
    x = np.arange(n + 1) / n
    total = v.sum()
    y = np.concatenate([[0.0], np.cumsum(v) / total]) if total else np.zeros(n + 1)
    return x, y


def gini(totales: pd.Series) -> float:
    """Coeficiente de Gini (ceros incluidos): 1 − 2 · área bajo la curva de Lorenz."""
    if float(np.sum(totales)) == 0:
        return float("nan")
    x, y = lorenz(totales)
    area = float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))
    return 1 - 2 * area


def _pares(columnas) -> list[tuple]:
    cols = list(columnas)
    return list(zip(cols[:-1], cols[1:]))


def repeticion_top(anual: pd.DataFrame, k: int = 9) -> pd.Series:
    """Cuántos de los k primeros de un año siguen entre los k primeros del siguiente."""
    return pd.Series({f"{a}→{b}": len(set(top_k(anual[a], k)) & set(top_k(anual[b], k)))
                      for a, b in _pares(anual.columns)}, dtype=int)


def spearman_entre_anios(anual: pd.DataFrame) -> pd.Series:
    """Correlación de Spearman de los conteos por circuito entre años consecutivos."""
    return pd.Series({f"{a}→{b}": anual[a].corr(anual[b], method="spearman")
                      for a, b in _pares(anual.columns)}, dtype=float)


def ceros(panel: pd.DataFrame) -> dict:
    """Meses sin registros, circuitos sin registros por año y reparto de conteos mensuales."""
    valores = panel.to_numpy()
    por_anio = panel.T.groupby(panel.columns.year).sum().T
    etiquetas = ["0", "1", "2", "3", "4 o más"]
    clases = pd.Series(np.minimum(valores.ravel(), 4)).map(dict(enumerate(etiquetas)))
    return {"pct_meses_cero": float((valores == 0).mean()),
            "circuitos_sin_por_anio": (por_anio == 0).sum(),
            "distribucion": clases.value_counts().reindex(etiquetas, fill_value=0)}


# ===========================================================================
# Carga desde la copia congelada (igual que src/modelado.py::paneles de la tesis)
# ===========================================================================
import json  # noqa: E402

from shapely.geometry import shape  # noqa: E402

from . import circuitos, config  # noqa: E402
from .lector import leer_parquet  # noqa: E402

FECHAS = {"homicidios": "fecha_infraccion", "detenidos": "fecha_detencion_aprehension",
          "desaparecidas": "fecha_desaparicion", "armas": "fecha_evento"}
CANTONES = {"homicidios": "canton", "detenidos": "nombre_canton",
            "desaparecidas": "canton", "armas": "nombre_canton"}
EXTRA = {"detenidos": ["presunta_infraccion"]}
INICIO_ANTECEDENTES, INICIO, FIN = "2017-01", "2020-01", "2026-08"


def universo() -> tuple[list[str], pd.Series, dict]:
    """Los 92 circuitos de la cartografía reconstruida: códigos, nombres y polígonos."""
    g = json.loads((config.DIR_PROCESSED / "quito_circuitos.geojson").read_text(encoding="utf-8"))
    poligonos = {f["properties"]["codigo"]: shape(f["geometry"]) for f in g["features"]}
    nombres = pd.Series({f["properties"]["codigo"]: f["properties"]["nombre"]
                         for f in g["features"]})
    return sorted(poligonos), nombres, poligonos


def resumen_asignacion(quito_total: pd.Series, asignados: pd.Series) -> pd.DataFrame:
    """Registros de Quito y cuántos quedan en uno de los 92 circuitos."""
    r = pd.DataFrame({"quito_total": quito_total,
                      "asignados": asignados.reindex(quito_total.index, fill_value=0)})
    r["pct_asignado"] = r["asignados"] / r["quito_total"] * 100
    return r


def _en_rango(fechas: pd.Series, desde: str, hasta: str) -> pd.Series:
    d, h = pd.Period(desde, "M"), pd.Period(hasta, "M")
    return (fechas >= d.start_time) & (fechas <= h.end_time)


def registros_quito(codigos: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Registros de Quito con su circuito (2017-01 a 2026-08) y resumen de asignación."""
    datos, quito_total = {}, {}
    for clave in circuitos.COLUMNAS:
        territorio = circuitos.cargar(clave)
        cols = [FECHAS[clave], CANTONES[clave], *EXTRA.get(clave, [])]
        archivos = sorted(config.DIR_INTERIM.glob(f"{clave}__*.parquet"))
        extra = pd.concat([leer_parquet(a, cols) for a in archivos], ignore_index=True)
        territorio["fecha"] = extra[FECHAS[clave]].to_numpy()
        territorio["canton"] = extra[CANTONES[clave]].astype(str).str.strip().str.upper().to_numpy()
        territorio["presunta_infraccion"] = (extra["presunta_infraccion"].to_numpy()
                                             if clave in EXTRA else np.nan)
        quito_total[clave] = int(((territorio["canton"] == "QUITO")
                                  & _en_rango(territorio["fecha"], INICIO, FIN)).sum())
        datos[clave] = territorio
    todo = circuitos.asignar_codigos(datos)
    todo = todo[(todo["canton"] == "QUITO") & todo["codigo_circuito"].isin(codigos)
                & _en_rango(todo["fecha"], INICIO_ANTECEDENTES, FIN)]
    regs = todo[["dataset", "fecha", "codigo_circuito", "presunta_infraccion"]].reset_index(drop=True)
    asignados = regs[_en_rango(regs["fecha"], INICIO, FIN)].groupby("dataset").size()
    return regs, resumen_asignacion(pd.Series(quito_total), asignados)


def paneles(regs: pd.DataFrame, codigos: list[str], desde: str, hasta: str
            ) -> dict[str, pd.DataFrame]:
    """Circuitos × meses con el número de registros de cada operación (0 si no hay)."""
    meses = pd.period_range(desde, hasta, freq="M")
    d = regs[_en_rango(regs["fecha"], desde, hasta)]
    salida = {}
    for clave in regs["dataset"].unique():
        x = d[d["dataset"] == clave]
        salida[clave] = (pd.crosstab(x["codigo_circuito"], x["fecha"].dt.to_period("M"))
                         .reindex(index=codigos, columns=meses, fill_value=0))
    return salida


def anual(panel: pd.DataFrame) -> pd.DataFrame:
    """Circuitos × año; el año 2026 (enero a agosto) se rotula como incompleto."""
    a = panel.T.groupby(panel.columns.year).sum().T
    return a.rename(columns={2026: "2026 (ene-ago)"})


# ===========================================================================
# Figuras y tablas (todo se guarda en Descargas\EDA\salidas)
# ===========================================================================
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

COMA = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from . import viz  # noqa: E402

FUENTE = "Fuente: Ministerio del Interior, datosabiertos.gob.ec (copia del 11/10/2026). Elaboración propia."
GRIS_BAJO = "#e7e6e1"
NOMBRES = {"homicidios": "Homicidios intencionales", "detenidos": "Personas detenidas y aprehendidas",
           "desaparecidas": "Personas desaparecidas", "armas": "Armas ilícitas"}
ORDEN = ["homicidios", "detenidos", "desaparecidas", "armas"]
MAPA_RANGOS = [(3, 10, "3 a 9"), (10, 20, "10 a 19"), (20, 40, "20 a 39"), (40, 10**9, "40 o más")]


def _miles(x) -> str:
    return f"{int(round(x)):,}".replace(",", ".")


def _ruta(nombre: str):
    return config.DIR_FIGURAS / f"{nombre}.png"


def guardar_tabla(tabla: pd.DataFrame, nombre: str):
    ruta = config.DIR_TABLAS / f"{nombre}.csv"
    tabla.to_csv(ruta, encoding="utf-8")
    return ruta


# --- Parte 2: cuatro fuentes -------------------------------------------------
def tabla_concentracion_fuentes(P: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Por fuente: registros, % en el 10 % de circuitos con más casos, Gini y circuitos sin registros."""
    filas = {}
    for k in ORDEN:
        t = P[k].sum(axis=1)
        filas[NOMBRES[k]] = {"registros": int(t.sum()),
                             "pct_10pct_circuitos": round(parte_top(t, 9) * 100, 1),
                             "gini": round(gini(t), 3),
                             "circuitos_sin_registros": int((t == 0).sum())}
    return pd.DataFrame(filas).T.astype({"registros": int, "circuitos_sin_registros": int})


def fig_series_fuentes(P: dict[str, pd.DataFrame]):
    fig, ejes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for ax, k, color in zip(ejes.ravel(), ORDEN, viz.SERIES):
        s = P[k].sum()
        x = s.index.to_timestamp()
        ax.plot(x, s.values, color=color, linewidth=1.4)
        ax.plot(x, s.rolling(12, center=True).mean().values, color=viz.TINTA_2,
                linestyle="--", linewidth=1.2)
        ax.set_title(f"{NOMBRES[k]} ({_miles(s.sum())})", fontsize=10, loc="left")
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
    fig.suptitle("Quito: registros por mes de las cuatro fuentes, enero 2020 a agosto 2026",
                 x=0.01, y=0.995, ha="left", fontweight="bold")
    fig.text(0.01, 0.925, "Línea continua: registros del mes · línea discontinua: media móvil de 12 meses",
             fontsize=9, color=viz.TINTA_2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return viz.guardar(fig, _ruta("circ_01_series_cuatro_fuentes"), FUENTE)


def fig_lorenz_fuentes(P: dict[str, pd.DataFrame]):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], color=viz.EJE, linewidth=1, label="Reparto igual")
    for k, color in zip(ORDEN, viz.SERIES):
        t = P[k].sum(axis=1)
        x, y = lorenz(t)
        ax.plot(x, y, color=color, label=f"{NOMBRES[k]} (Gini {gini(t):.2f})".replace(".", ","))
    ax.set_xlabel("Proporción acumulada de circuitos (de menos a más registros)")
    ax.set_ylabel("Proporción acumulada de registros")
    ax.xaxis.set_major_formatter(COMA); ax.yaxis.set_major_formatter(COMA)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(loc="upper left", fontsize=8)
    viz.titular(ax, "Concentración por circuito, cuatro fuentes",
                "Curva de Lorenz de los 92 circuitos de Quito, enero 2020 a agosto 2026")
    return viz.guardar(fig, _ruta("circ_02_lorenz_cuatro_fuentes"), FUENTE)


def tabla_spearman_fuentes(P: dict[str, pd.DataFrame]) -> pd.DataFrame:
    tot = pd.DataFrame({NOMBRES[k]: P[k].sum(axis=1) for k in ORDEN})
    return tot.corr(method="spearman").round(2)


def fig_spearman_fuentes(P: dict[str, pd.DataFrame]):
    m = tabla_spearman_fuentes(P)
    fig, ax = plt.subplots(figsize=(6.6, 5.2))
    ax.imshow(m.values, cmap=viz.CMAP_SEC, vmin=0, vmax=1)
    etiquetas = ["Homicidios", "Detenidos", "Desaparecidas", "Armas"]
    ax.set_xticks(range(4), etiquetas); ax.set_yticks(range(4), etiquetas)
    for i in range(4):
        for j in range(4):
            v = m.values[i, j]
            ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center",
                    color="white" if v > 0.6 else viz.TINTA, fontsize=10)
    ax.grid(False)
    viz.titular(ax, "¿Coinciden los circuitos con más registros?",
                "Correlación de Spearman entre los totales por circuito, 2020 a agosto 2026")
    return viz.guardar(fig, _ruta("circ_03_spearman_fuentes"), FUENTE)


def tabla_infracciones(regs: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    d = regs[(regs["dataset"] == "detenidos") & _en_rango(regs["fecha"], INICIO, FIN)]
    v = d["presunta_infraccion"].fillna("SIN DATO").value_counts()
    t = pd.DataFrame({"registros": v, "pct": (v / v.sum() * 100).round(1)})
    return t.head(n)


def fig_infracciones(regs: pd.DataFrame):
    t = tabla_infracciones(regs).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9.4, 4.8))
    etiquetas = [s.capitalize()[:70] for s in t.index]
    ax.barh(etiquetas, t["registros"], color=viz.SERIES[1], height=0.62)
    for y, (v, p) in enumerate(zip(t["registros"], t["pct"])):
        ax.text(v, y, f"  {_miles(v)} ({str(p).replace('.', ',')} %)", va="center",
                fontsize=8, color=viz.TINTA_2)
    ax.set_xlim(0, t["registros"].max() * 1.25)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0, labelsize=8)
    viz.titular(ax, "Quito: presunta infracción de las personas detenidas y aprehendidas",
                "Diez categorías más frecuentes, enero 2020 a agosto 2026 (total de Quito, sin desagregar)")
    return viz.guardar(fig, _ruta("circ_04_detenidos_infracciones"), FUENTE)


# --- Parte 3: homicidios -----------------------------------------------------
def fig_hom_serie(panel_largo: pd.DataFrame):
    s = panel_largo.sum()
    x = s.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axvspan(x[0], pd.Timestamp("2019-12-31"), color=GRIS_BAJO, zorder=0)
    ax.text(x[2], 0.97, "Antecedentes 2017-2019", transform=ax.get_xaxis_transform(),
            fontsize=8.5, color=viz.TINTA_2, va="top")
    ax.plot(x, s.values, color=viz.SERIES[0], linewidth=1.4, label="Homicidios del mes")
    ax.plot(x, s.rolling(12, center=True).mean().values, color=viz.SERIES[1],
            linestyle="--", linewidth=1.6, label="Media móvil de 12 meses")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Víctimas por mes")
    ax.legend(loc="upper left", bbox_to_anchor=(0.36, 1.0), ncols=2)
    ax.grid(axis="x", visible=False)
    viz.titular(ax, "Quito: homicidios intencionales por mes, enero 2017 a agosto 2026",
                f"Total de Quito, sin desagregar · {_miles(s.sum())} víctimas")
    return viz.guardar(fig, _ruta("circ_05_homicidios_serie_2017_2026"), FUENTE)


def tabla_hom_anual(anual_h: pd.DataFrame, nombres: pd.Series) -> pd.DataFrame:
    """Homicidios por circuito y año, ya suprimidos, ordenados por total 2020-2026."""
    orden = anual_h.sum(axis=1).sort_values(ascending=False).index
    t = suprimir(anual_h.loc[orden])
    t.insert(0, "circuito", nombres.reindex(orden).to_numpy())
    t.index.name = "codigo"
    return t


def fig_hom_calor(anual_h: pd.DataFrame, nombres: pd.Series):
    t = tabla_hom_anual(anual_h, nombres)
    valores = t.drop(columns="circuito")
    num = valores.apply(pd.to_numeric, errors="coerce")
    fig, ax = plt.subplots(figsize=(7.2, 14.5))
    vmax = float(np.nanmax(num.to_numpy()))
    ax.imshow(np.ma.masked_invalid(num.to_numpy(dtype=float)), cmap=viz.CMAP_SEC,
              vmin=0, vmax=vmax, aspect="auto")
    ax.imshow(np.where(num.isna().to_numpy(), 1.0, np.nan), cmap=ListedColormap([GRIS_BAJO]),
              aspect="auto")
    for i in range(len(t)):
        for j, col in enumerate(valores.columns):
            v = valores.iat[i, j]
            texto = "<3" if v == BAJO else ("R" if v == RESERVADO else str(int(v)))
            oscuro = isinstance(v, (int, np.integer, float)) and v > vmax * 0.55
            ax.text(j, i, texto, ha="center", va="center", fontsize=6.5,
                    color="white" if oscuro else viz.TINTA_2)
    ax.set_xticks(range(len(valores.columns)), [str(c).replace(" (ene-ago)", "\n(ene-ago)")
                                                for c in valores.columns], fontsize=8)
    ax.set_yticks(range(len(t)), [str(n).title()[:24] for n in t["circuito"]], fontsize=6.5)
    ax.xaxis.tick_top()
    ax.grid(False)
    for lado in ("left", "bottom", "top"):
        ax.spines[lado].set_visible(False)
    ax.set_title("Homicidios por circuito y año, 2020 a agosto 2026\n"
                 "Gris: menos de 3 (se oculta el valor) · R: valor reservado · orden: total del período",
                 fontsize=10, loc="left", pad=30)
    return viz.guardar(fig, _ruta("circ_06_homicidios_calor_circuito_anio"), FUENTE)


def tabla_hom_concentracion_anual(anual_h: pd.DataFrame) -> pd.DataFrame:
    filas = {}
    for col in anual_h.columns:
        t = anual_h[col]
        filas[str(col)] = {"homicidios": int(t.sum()), "gini": round(gini(t), 3),
                           "pct_9_primeros": round(parte_top(t, 9) * 100, 1),
                           "circuitos_sin_homicidios": int((t == 0).sum())}
    return pd.DataFrame(filas).T.astype({"homicidios": int, "circuitos_sin_homicidios": int})


def fig_hom_lorenz_anual(anual_h: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], color=viz.EJE, linewidth=1)
    tonos = plt.get_cmap("viridis")(np.linspace(0, 0.9, len(anual_h.columns)))
    for col, c in zip(anual_h.columns, tonos):
        x, y = lorenz(anual_h[col])
        ax.plot(x, y, color=c, linewidth=1.4,
                label=f"{col} (Gini {gini(anual_h[col]):.2f})".replace(".", ","))
    ax.xaxis.set_major_formatter(COMA); ax.yaxis.set_major_formatter(COMA)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Proporción acumulada de circuitos (de menos a más homicidios)")
    ax.set_ylabel("Proporción acumulada de homicidios")
    ax.legend(loc="upper left", fontsize=7.5)
    viz.titular(ax, "Concentración de los homicidios por año",
                "Curva de Lorenz de los 92 circuitos, una curva por año")
    return viz.guardar(fig, _ruta("circ_07_homicidios_lorenz_gini_anual"), FUENTE)


def clases_mapa(totales: pd.Series) -> pd.Series:
    """Rango de cada circuito para el mapa; el más bajo es «<3» (sin mostrar el conteo)."""
    def f(v):
        if v < 3:
            return BAJO
        return next(et for a, b, et in MAPA_RANGOS if a <= v < b)
    return totales.map(f)


def fig_hom_mapa(totales: pd.Series, poligonos: dict):
    etiquetas = [BAJO] + [et for _, _, et in MAPA_RANGOS]
    colores = dict(zip(etiquetas, [GRIS_BAJO, *viz.CMAP_SEC(np.linspace(0.15, 1, len(MAPA_RANGOS)))]))
    clase = clases_mapa(totales)
    fig, ax = plt.subplots(figsize=(6.4, 7.6))
    for cod, geom in poligonos.items():
        partes = getattr(geom, "geoms", [geom])
        for p in partes:
            xs, ys = p.exterior.xy
            ax.fill(xs, ys, facecolor=colores[clase.get(cod, BAJO)], edgecolor="white", linewidth=0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    n = clase.value_counts()
    ax.legend(handles=[Patch(color=colores[e], label=f"{e} ({n.get(e, 0)} circuitos)")
                       for e in etiquetas], loc="lower left", fontsize=8,
              title="Homicidios 2020 a agosto 2026", title_fontsize=8.5)
    viz.titular(ax, "Homicidios acumulados por circuito",
                "Rangos; los circuitos con menos de 3 no muestran su valor. Límites aproximados (no oficiales)")
    return viz.guardar(fig, _ruta("circ_08_homicidios_mapa_acumulado"), FUENTE)


def tabla_hom_persistencia(anual_h: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"repiten_en_9_primeros": repeticion_top(anual_h, 9),
                         "spearman": spearman_entre_anios(anual_h).round(2)})


def fig_hom_persistencia(anual_h: pd.DataFrame):
    t = tabla_hom_persistencia(anual_h)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.0))
    x = range(len(t))
    a1.bar(x, t["repiten_en_9_primeros"], color=viz.SERIES[0], width=0.6)
    for i, v in enumerate(t["repiten_en_9_primeros"]):
        a1.text(i, v + 0.15, f"{v} de 9", ha="center", fontsize=8.5, color=viz.TINTA_2)
    a1.set_ylim(0, 9.5)
    a1.set_title("Circuitos que siguen entre los 9 primeros", fontsize=10, loc="left")
    a2.plot(list(x), t["spearman"], marker="o", color=viz.SERIES[1])
    a2.set_ylim(0, 1)
    a2.yaxis.set_major_formatter(COMA)
    a2.set_title("Correlación de Spearman entre años consecutivos", fontsize=10, loc="left")
    for a in (a1, a2):
        a.set_xticks(list(x), [s.replace("→", "→\n").replace(" (ene-ago)", "*") for s in t.index],
                     fontsize=7.5)
        a.grid(axis="x", visible=False)
    fig.suptitle("Estabilidad del reparto de homicidios entre años", x=0.01, ha="left",
                 fontweight="bold")
    fig.text(0.01, 0.005, "* 2026: enero a agosto.", fontsize=7.5, color=viz.TINTA_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    return viz.guardar(fig, _ruta("circ_09_homicidios_persistencia"), FUENTE)


def fig_hom_ceros(panel_h: pd.DataFrame, anual_h: pd.DataFrame):
    z = ceros(panel_h)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.0))
    d = z["distribucion"]
    a1.bar(d.index, d.values, color=viz.SERIES[2], width=0.6)
    for i, v in enumerate(d.values):
        a1.text(i, v, f"{v / d.sum() * 100:.1f} %".replace(".", ","), ha="center",
                va="bottom", fontsize=8.5, color=viz.TINTA_2)
    a1.set_xlabel("Homicidios en el mes")
    a1.set_ylabel("Meses-circuito")
    a1.set_title("Meses-circuito según número de homicidios", fontsize=10, loc="left")
    sin = (anual_h == 0).sum()
    a2.bar([str(c).replace(" (ene-ago)", "*") for c in sin.index], sin.values,
           color=viz.SERIES[3], width=0.6)
    a2.set_ylim(0, 92)
    a2.set_title("Circuitos sin homicidios en el año (de 92)", fontsize=10, loc="left")
    for a in (a1, a2):
        a.grid(axis="x", visible=False)
    fig.suptitle("Los homicidios son raros en cada circuito y mes", x=0.01, ha="left",
                 fontweight="bold")
    fig.text(0.01, 0.005, "* 2026: enero a agosto.", fontsize=7.5, color=viz.TINTA_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    return viz.guardar(fig, _ruta("circ_10_homicidios_ceros"), FUENTE)
