"""
Mapa de la organización territorial policial de Quito para el apartado 1.2.1 de
la Tesis v4: los 9 distritos coloreados y los 92 circuitos delineados.
Decidido por el usuario el 06/12/2026 («Mapa nuevo de distritos»).

Solo geometría y conteos de unidades territoriales (distritos, circuitos y
subcircuitos); no usa registros de hechos ni ningún resultado de modelo. Los
límites son la reconstrucción aproximada del apartado 3.2.3.

Uso (desde 04_Codigo, con ~/.venv-tesis313):
    python -B analisis/mapa_distritos.py
Salidas: analisis/mapa_distritos_salida.txt y analisis/mapa_distritos/figura_distritos.png
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
import numpy as np                               # noqa: E402
import pandas as pd                              # noqa: E402
from matplotlib.colors import to_hex, to_rgb     # noqa: E402
from matplotlib.patches import Polygon as Parche  # noqa: E402

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
from src import viz                              # noqa: E402

DIR_FIG = Path(__file__).resolve().parent / "mapa_distritos"
SALIDA = Path(__file__).resolve().parent / "mapa_distritos_salida.txt"
FUENTE = ("Fuente: códigos territoriales del Ministerio del Interior (copia del 11/10/2026); "
          "límites reconstruidos (apartado 3.2.3). Elaboración propia.")


def _tinte(color: str, k: float = 0.55) -> str:
    r = np.array(to_rgb(color))
    return to_hex(r + (1 - r) * k)


# Tintes claros de la paleta categórica, para que se lean los bordes de circuito
PALETA = [_tinte(c) for c in viz.SERIES[:6]]


# ===========================================================================
# Funciones puras (probadas en tests/test_mapa_distritos.py)
# ===========================================================================
def resumen_distritos(subcircuitos: list[str]) -> pd.DataFrame:
    """Circuitos (8 primeros caracteres) y subcircuitos por distrito (5 primeros)."""
    s = pd.Series(sorted(set(subcircuitos)))
    return pd.DataFrame({
        "circuitos": s.str[:8].groupby(s.str[:5]).nunique(),
        "subcircuitos": s.groupby(s.str[:5]).nunique(),
    }).rename_axis("distrito")


def colorear(geoms: dict) -> dict:
    """Color de PALETA para cada geometría; dos geometrías que se tocan no lo comparten."""
    claves = list(geoms)
    ampl = {k: geoms[k].buffer(1e-9) for k in claves}
    vecinos = {k: {j for j in claves if j != k and ampl[k].intersects(ampl[j])} for k in claves}
    colores = {}
    for k in sorted(claves, key=lambda c: (-len(vecinos[c]), c)):
        usados = {colores[j] for j in vecinos[k] if j in colores}
        colores[k] = next(c for c in PALETA if c not in usados)
    return colores


def nombre_legible(crudo: str) -> str:
    return " ".join(p if p == "DMQ" else p.capitalize() for p in crudo.split(" "))


def _anillos(geom):
    return [np.asarray(p.exterior.coords) for p in getattr(geom, "geoms", [geom])]


def figura_distritos(distritos: dict, circuitos: dict, resumen: pd.DataFrame, ruta: Path) -> Path:
    """distritos: código -> {geom, nombre, lx, ly}; circuitos: código -> geom."""
    viz.aplicar_estilo()
    colores = colorear({k: v["geom"] for k, v in distritos.items()})
    fig, ax = plt.subplots(figsize=(6.2, 7.5))
    for codigo, geom in circuitos.items():
        for anillo in _anillos(geom):
            ax.add_patch(Parche(anillo, closed=True, facecolor=colores[codigo[:5]],
                                edgecolor="white", lw=0.6))
    for codigo, d in distritos.items():
        for anillo in _anillos(d["geom"]):
            ax.add_patch(Parche(anillo, closed=True, facecolor="none", edgecolor=viz.TINTA_2, lw=1.1))
        n = int(resumen.loc[codigo, "circuitos"])
        ax.text(d["lx"], d["ly"], f"{nombre_legible(d['nombre'])}\n{n} circuitos", ha="center",
                va="center", fontsize=7.5, color=viz.TINTA,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75))
    xmin, ymin, xmax, ymax = np.array([g.bounds for g in circuitos.values()]).T
    ax.set_xlim(xmin.min(), xmax.max())
    ax.set_ylim(ymin.min(), ymax.max())
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    return viz.guardar(fig, ruta, FUENTE)


# ===========================================================================
# Ejecución con la cartografía reconstruida
# ===========================================================================
def main() -> int:
    from shapely.geometry import shape
    from src import modelado as M

    codigos, poligonos, _, km2 = M.universo()
    g = json.loads((M.GEO / "quito_distritos.geojson").read_text(encoding="utf-8"))
    distritos = {f["properties"]["codigo"]: {"geom": shape(f["geometry"]), **f["properties"]}
                 for f in g["features"]}
    s = json.loads((M.GEO / "quito_subcircuitos.geojson").read_text(encoding="utf-8"))
    subcircuitos = [f["properties"]["codigo"] for f in s["features"]]
    resumen = resumen_distritos(subcircuitos)
    assert set(resumen.index) == set(distritos), "distritos de la capa y de los códigos no coinciden"
    assert int(resumen["circuitos"].sum()) == len(codigos)

    L = ["ORGANIZACIÓN TERRITORIAL POLICIAL DE QUITO · apartado 1.2.1 (Tesis v4)",
         "Solo unidades territoriales; sin registros de hechos ni modelos.", "",
         f"Distritos: {len(resumen)}; circuitos: {int(resumen['circuitos'].sum())}; "
         f"subcircuitos: {int(resumen['subcircuitos'].sum())}; superficie: {km2.sum():.1f} km²", "",
         "Código  Distrito                Circuitos  Subcircuitos  km²"]
    km2_d = km2.groupby(lambda c: c[:5]).sum()
    for cod, fila in resumen.iterrows():
        L.append(f"{cod}   {nombre_legible(distritos[cod]['nombre']):22} {fila['circuitos']:9d}  "
                 f"{fila['subcircuitos']:12d}  {km2_d[cod]:7.1f}")
    r = figura_distritos(distritos, {c: poligonos[c] for c in codigos}, resumen,
                         DIR_FIG / "figura_distritos.png")
    L += ["", f"Figura: {r.relative_to(RAIZ_APP)}"]
    texto = "\n".join(L) + "\n"
    SALIDA.write_text(texto, encoding="utf-8")
    sys.stdout.buffer.write(texto.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
