"""
Circuitos y subcircuitos policiales presentes en los datasets.

Uso:
    python -m src.circuitos

Salidas:
    reports/figuras/00_circuitos_subcircuitos.png
    reports/catalogo_subcircuitos.csv

Cada unidad se identifica por su CÓDIGO, nunca por el nombre: en 09D07C07S02
el distrito es 09D07, el circuito 09D07C07 y el subcircuito S02. "CENTRO 1"
existe en decenas de distritos, así que contar nombres subestima el total.

Particularidades (verificadas en la copia congelada):
- Homicidios trae el código del subcircuito pero no el del circuito: se toma de
  sus 8 primeros caracteres (en detenidos y armas coincide en el 100 % de filas).
- Desaparecidas no trae códigos, solo nombres: se empareja por (distrito,
  subcircuito) normalizados contra el catálogo de los otros tres datasets.
- El código "0" es MAR TERRITORIAL (armas, detenidos): no es un subcircuito y
  se excluye.
- Sustancias no llega a nivel de circuito (solo coordinación zonal), así que
  no entra.
"""
from __future__ import annotations

import logging
import sys
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, viz
from .lector import leer_parquet

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("circuitos")

# Nombre de cada nivel territorial en cada dataset. codigo = código del
# subcircuito (None si el dataset no lo trae); subzona solo existe en dos.
COLUMNAS = {
    "homicidios": {"zona": "zona", "subzona": "subzona", "distrito": "distrito",
                   "circuito": "circuito", "subcircuito": "subcircuito",
                   "codigo": "codigo_subcircuito"},
    "detenidos": {"zona": "nombre_zona", "subzona": "nombre_subzona",
                  "distrito": "nombre_distrito", "circuito": "nombre_circuito",
                  "subcircuito": "nombre_subcircuito", "codigo": "codigo_subcircuito"},
    "desaparecidas": {"zona": "zona", "distrito": "distrito", "circuito": "circuito",
                      "subcircuito": "subcircuito", "codigo": None},
    "armas": {"zona": "zona", "distrito": "nombre_distrito",
              "circuito": "nombre_circuito", "subcircuito": "nombre_subcircuito",
              "codigo": "codigo_subcircuito"},
}
ETIQUETAS = {"homicidios": "Homicidios", "detenidos": "Detenidos y aprehendidos",
             "desaparecidas": "Personas desaparecidas", "armas": "Armas ilícitas"}
PATRON_CODIGO = r"^\d{2}D\d{2}C\d{2}S\d{2}$"
COLOR_CIRCUITO, COLOR_SUBCIRCUITO = viz.SERIES[0], viz.SERIES[1]
FUENTE = "Fuente: Ministerio del Interior · datosabiertos.gob.ec"


def _miles(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def _normalizar(s: pd.Series) -> pd.Series:
    """Mayúsculas, sin tildes y sin espacios repetidos, para emparejar nombres."""
    def f(t: str) -> str:
        t = unicodedata.normalize("NFKD", t.upper())
        return " ".join("".join(c for c in t if not unicodedata.combining(c)).split())
    return s.astype("string").map(f, na_action="ignore")


def _moda(df: pd.DataFrame, clave: str, col: str) -> pd.Series:
    """Valor más frecuente de col para cada clave."""
    n = df.dropna(subset=[col]).groupby([clave, col]).size().reset_index(name="n")
    return n.sort_values("n", ascending=False).drop_duplicates(clave).set_index(clave)[col]


def cargar(clave: str) -> pd.DataFrame:
    """Columnas territoriales de todos los Parquet del dataset, con nombres comunes."""
    archivos = sorted(config.DIR_INTERIM.glob(f"{clave}__*.parquet"))
    if not archivos:
        raise SystemExit(f"{clave}: no hay Parquet en {config.DIR_INTERIM}. "
                         "Ejecuta src.preparar")
    mapa = {orig: comun for comun, orig in COLUMNAS[clave].items() if orig}
    partes = [leer_parquet(a, list(mapa)).rename(columns=mapa) for a in archivos]
    df = pd.concat(partes, ignore_index=True)
    for col in ("subzona", "codigo"):
        if col not in df.columns:
            df[col] = pd.NA
    df["codigo"] = df["codigo"].astype("string").str.strip()
    df["dataset"] = clave
    return df


def asignar_codigos(datos: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Une los cuatro datasets con un código de subcircuito válido en cada fila.
    A desaparecidas se le asigna por (distrito, subcircuito) normalizados.
    """
    con_codigo = pd.concat([d for d in datos.values() if d["codigo"].notna().any()],
                           ignore_index=True)
    con_codigo = con_codigo[con_codigo["codigo"].str.match(PATRON_CODIGO, na=False)]
    con_codigo = con_codigo.assign(_d=_normalizar(con_codigo["distrito"]),
                                   _s=_normalizar(con_codigo["subcircuito"]))
    pares = con_codigo.groupby(["_d", "_s"])["codigo"].nunique()
    if (pares > 1).any():
        log.warning("%d pares (distrito, subcircuito) apuntan a más de un código; "
                    "se usa el más frecuente", int((pares > 1).sum()))
    catalogo = (con_codigo.groupby(["_d", "_s", "codigo"]).size()
                .reset_index(name="n").sort_values("n", ascending=False)
                .drop_duplicates(["_d", "_s"]).set_index(["_d", "_s"])["codigo"])

    partes = []
    for clave, d in datos.items():
        if d["codigo"].isna().all():
            claves = pd.MultiIndex.from_arrays([_normalizar(d["distrito"]),
                                                _normalizar(d["subcircuito"])])
            d = d.assign(codigo=catalogo.reindex(claves).to_numpy())
            log.info("  %s: código asignado por nombre en el %.1f %% de las filas",
                     clave, d["codigo"].notna().mean() * 100)
        validos = d["codigo"].str.match(PATRON_CODIGO, na=False)
        otros = d.loc[~validos, "codigo"].value_counts(dropna=False)
        if len(otros):
            log.info("  %s: %s filas sin subcircuito válido %s", clave,
                     _miles(otros.sum()), otros.head(3).to_dict())
        partes.append(d[validos])

    todo = pd.concat(partes, ignore_index=True)
    todo["codigo_circuito"] = todo["codigo"].str[:8]
    todo["codigo_distrito"] = todo["codigo"].str[:5]
    return todo


def catalogo_subcircuitos(todo: pd.DataFrame) -> pd.DataFrame:
    """Una fila por subcircuito: nombres, jerarquía y presencia en cada dataset."""
    cat = pd.DataFrame({
        "subcircuito": _moda(todo, "codigo", "subcircuito"),
        "codigo_circuito": todo.groupby("codigo")["codigo_circuito"].first(),
        "codigo_distrito": todo.groupby("codigo")["codigo_distrito"].first(),
    })
    cat.index.name = "codigo_subcircuito"
    cat["circuito"] = cat["codigo_circuito"].map(_moda(todo, "codigo_circuito", "circuito"))
    cat["distrito"] = cat["codigo_distrito"].map(_moda(todo, "codigo_distrito", "distrito"))
    cat["zona"] = cat["codigo_distrito"].map(_moda(todo, "codigo_distrito", "zona"))

    registros = todo.groupby(["codigo", "dataset"]).size().unstack(fill_value=0)
    registros = registros.reindex(columns=list(COLUMNAS), fill_value=0)
    for clave in COLUMNAS:
        cat[f"en_{clave}"] = registros[clave].reindex(cat.index, fill_value=0) > 0
    cat["n_datasets"] = cat[[f"en_{c}" for c in COLUMNAS]].sum(axis=1)
    for clave in COLUMNAS:
        cat[f"registros_{clave}"] = registros[clave].reindex(cat.index, fill_value=0)

    columnas = ["zona", "codigo_distrito", "distrito", "codigo_circuito", "circuito",
                "subcircuito"]
    return cat[columnas + [c for c in cat.columns if c not in columnas]].sort_index()


def _subzonas(todo: pd.DataFrame) -> dict[str, str]:
    """Etiqueta de cada zona con sus subzonas (provincias o D.M.), una por línea."""
    cortos = {"Sto Dgo De Los Tsáchilas": "Santo Domingo"}
    s = todo.dropna(subset=["subzona"])
    salida = {}
    for zona, g in s.groupby("zona"):
        nombres = g["subzona"].value_counts().index.str.title().str.replace("D.M. ", "DM ")
        salida[zona] = "\n".join(cortos.get(n, n) for n in nombres)
    return salida


def _porcentaje(parte: int, total: int) -> str:
    p = parte / total * 100
    return "<1 %" if 0 < p < 1 else f"{p:.0f} %"


# ===========================================================================
# Figura
# ===========================================================================
def _barras_agrupadas(ax, posiciones, circuitos, subcircuitos, ancho, horizontal):
    barra = ax.barh if horizontal else ax.bar
    desfase = ancho / 2 + 0.02
    for valores, signo, color, etiqueta in (
            (circuitos, -1, COLOR_CIRCUITO, "Circuitos"),
            (subcircuitos, 1, COLOR_SUBCIRCUITO, "Subcircuitos")):
        pos = np.asarray(posiciones) + signo * desfase
        barra(pos, valores, ancho, color=color, label=etiqueta, zorder=2)
        for p, v in zip(pos, valores):
            if horizontal:
                ax.text(v, p, f" {_miles(v)}", va="center", ha="left",
                        fontsize=8.5, color=viz.TINTA_2)
            else:
                ax.text(p, v, _miles(v), va="bottom", ha="center",
                        fontsize=7.5, color=viz.TINTA_2)


def figura(cat: pd.DataFrame, subzonas: dict[str, str]) -> Path:
    claves = list(COLUMNAS)
    n_sub = len(cat)
    n_circ = cat["codigo_circuito"].nunique()
    n_dist = cat["codigo_distrito"].nunique()
    n_zonas = cat["zona"].nunique()

    fig = plt.figure(figsize=(10.6, 10.0))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], height_ratios=[1, 1.1],
                          hspace=0.5, wspace=0.5, top=0.84)
    ax_ds = fig.add_subplot(gs[0, 0])
    ax_cob = fig.add_subplot(gs[0, 1])
    ax_zona = fig.add_subplot(gs[1, :])

    fig.text(0.125, 0.965, "Circuitos y subcircuitos en los datasets del Ministerio del Interior",
             fontsize=15, fontweight="bold", color=viz.TINTA, ha="left", va="top")
    fig.text(0.125, 0.933,
             f"{n_zonas} zonas · {_miles(n_dist)} distritos · {_miles(n_circ)} circuitos · "
             f"{_miles(n_sub)} subcircuitos distintos, contados por código, en la unión de "
             "homicidios, detenidos, desaparecidas y armas",
             fontsize=9.5, color=viz.TINTA_2, ha="left", va="top")

    # --- 1. Por dataset ---------------------------------------------------
    filas = [(ETIQUETAS[c], cat.loc[cat[f"en_{c}"], "codigo_circuito"].nunique(),
              int(cat[f"en_{c}"].sum())) for c in claves]
    filas.append(("Unión de los cuatro", n_circ, n_sub))
    y = np.array([0, 1, 2, 3, 4.35])
    _barras_agrupadas(ax_ds, y, [f[1] for f in filas], [f[2] for f in filas],
                      ancho=0.36, horizontal=True)
    ax_ds.set_yticks(y, [f[0] for f in filas])
    ax_ds.get_yticklabels()[-1].set_fontweight("bold")
    ax_ds.axhline(3.68, color=viz.EJE, linewidth=0.8)
    ax_ds.invert_yaxis()
    ax_ds.set_xlim(0, n_sub * 1.2)
    ax_ds.grid(axis="y", visible=False)
    ax_ds.spines["left"].set_visible(False)
    ax_ds.tick_params(axis="y", length=0)
    ax_ds.set_xlabel("Unidades distintas")
    ax_ds.legend(loc="lower center", bbox_to_anchor=(0.5, 1.13), ncols=2,
                 handlelength=1.2, columnspacing=1.6, borderaxespad=0)
    viz.titular(ax_ds, "Por dataset", "Cada dataset registra hechos en casi todo el territorio")

    # --- 2. Cobertura cruzada ---------------------------------------------
    conteo = cat["n_datasets"].value_counts().reindex([4, 3, 2, 1], fill_value=0)
    etiquetas = ["En los 4", "En 3", "En 2", "En 1"]
    ax_cob.barh(range(4), conteo.to_numpy(), 0.6, color=COLOR_SUBCIRCUITO, zorder=2)
    for i, v in enumerate(conteo.to_numpy()):
        ax_cob.text(v, i, f" {_miles(v)}  ({_porcentaje(v, n_sub)})",
                    va="center", ha="left", fontsize=8.5, color=viz.TINTA_2)
    ax_cob.set_yticks(range(4), etiquetas)
    ax_cob.invert_yaxis()
    ax_cob.set_xlim(0, n_sub * 1.35)
    ax_cob.grid(axis="y", visible=False)
    ax_cob.spines["left"].set_visible(False)
    ax_cob.tick_params(axis="y", length=0)
    ax_cob.set_xlabel("Subcircuitos")
    faltan = {ETIQUETAS[c]: int((~cat[f"en_{c}"]).sum()) for c in claves}
    peor = max(faltan, key=faltan.get)
    viz.titular(ax_cob, "¿En cuántos datasets aparece?",
                f"Subcircuitos; el que más falta: {peor} ({_miles(faltan[peor])})")

    # --- 3. Por zona ------------------------------------------------------
    por_zona = cat.groupby("zona").agg(distritos=("codigo_distrito", "nunique"),
                                       circuitos=("codigo_circuito", "nunique"),
                                       subcircuitos=("codigo_distrito", "size"))
    por_zona = por_zona.reindex(sorted(por_zona.index, key=lambda z: int(z.split()[-1])))
    x = np.arange(len(por_zona))
    _barras_agrupadas(ax_zona, x, por_zona["circuitos"], por_zona["subcircuitos"],
                      ancho=0.36, horizontal=False)
    ax_zona.set_xticks(x, [f"{z.title()}\n{d} distritos" for z, d
                           in zip(por_zona.index, por_zona["distritos"])],
                       fontsize=8.5)
    for xi, zona in zip(x, por_zona.index):
        ax_zona.text(xi, -0.2, subzonas.get(zona, ""), transform=ax_zona.get_xaxis_transform(),
                     ha="center", va="top", fontsize=7, color=viz.TINTA_MUTED,
                     linespacing=1.25)
    ax_zona.set_ylim(0, por_zona["subcircuitos"].max() * 1.12)
    ax_zona.set_ylabel("Unidades distintas")
    ax_zona.grid(axis="x", visible=False)
    ax_zona.tick_params(axis="x", length=0)
    viz.titular(ax_zona, "Por zona de planificación",
                "Unión de los cuatro datasets; debajo de cada zona, sus subzonas")

    return viz.guardar(
        fig, config.DIR_FIGURAS / "00_circuitos_subcircuitos.png",
        f"{FUENTE} · copia del {config.FECHA_COPIA}, todos los años de cada archivo.\n"
        "Desaparecidas no publica códigos: se emparejó por distrito y nombre de "
        "subcircuito. Se excluye el código 0 (Mar Territorial). Sustancias no llega "
        "a nivel de circuito.")


# ===========================================================================
def main(argv: list[str] | None = None) -> int:
    viz.aplicar_estilo()
    datos = {}
    for clave in COLUMNAS:
        try:
            datos[clave] = cargar(clave)
        except SystemExit as e:
            log.warning(str(e))
    if len(datos) < len(COLUMNAS):
        log.error("Faltan datasets; la figura compara los cuatro. Ejecuta src.preparar")
        return 1

    todo = asignar_codigos(datos)
    cat = catalogo_subcircuitos(todo)
    salida = config.DIR_REPORTES / "catalogo_subcircuitos.csv"
    cat.to_csv(salida)
    log.info("catálogo: %s (%s subcircuitos)", salida.name, _miles(len(cat)))
    log.info("figura: %s", figura(cat, _subzonas(todo)).name)

    print("\n" + "=" * 78)
    print("  CIRCUITOS Y SUBCIRCUITOS POR DATASET (por código)")
    print("=" * 78)
    print(f"  {'dataset':<30}{'distritos':>11}{'circuitos':>11}{'subcircuitos':>14}")
    for clave in COLUMNAS:
        c = cat[cat[f"en_{clave}"]]
        print(f"  {ETIQUETAS[clave]:<30}{c['codigo_distrito'].nunique():>11}"
              f"{c['codigo_circuito'].nunique():>11}{len(c):>14}")
    print("-" * 78)
    print(f"  {'Unión':<30}{cat['codigo_distrito'].nunique():>11}"
          f"{cat['codigo_circuito'].nunique():>11}{len(cat):>14}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
