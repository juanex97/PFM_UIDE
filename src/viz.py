"""
Estilo visual único para todas las figuras del proyecto.

La paleta categórica está validada para daltonismo (deuteranopía/protanopía):
los colores se asignan SIEMPRE en este orden fijo, nunca ciclados al azar.
Para magnitud continua se usa una rampa de UN SOLO tono (azul), nunca arcoíris.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# --- Paleta categórica (orden fijo) ---------------------------------------
SERIES = [
    "#2a78d6",  # 1 azul
    "#eb6834",  # 2 naranja
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 amarillo
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 verde
    "#4a3aa7",  # 7 violeta
    "#e34948",  # 8 rojo
]

# --- Tinta y superficies ---------------------------------------------------
SUPERFICIE = "#fcfcfb"
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
TINTA_MUTED = "#898781"
REJILLA = "#e1e0d9"
EJE = "#c3c2b7"

# --- Rampa secuencial de un solo tono (azul) -------------------------------
_AZULES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP_SEC = LinearSegmentedColormap.from_list("azul_sec", _AZULES)


def aplicar_estilo() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SUPERFICIE,
        "axes.facecolor": SUPERFICIE,
        "savefig.facecolor": SUPERFICIE,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Carlito", "Arial"],
        "font.size": 9.5,
        "text.color": TINTA,
        "axes.labelcolor": TINTA_2,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": TINTA,
        "axes.titlelocation": "left",
        "axes.titlepad": 12,
        "axes.edgecolor": EJE,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": REJILLA,
        "grid.linewidth": 0.8,
        "xtick.color": TINTA_MUTED,
        "ytick.color": TINTA_MUTED,
        "xtick.labelcolor": TINTA_2,
        "ytick.labelcolor": TINTA_2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
    })


def titular(ax, titulo: str, subtitulo: str | None = None) -> None:
    """
    Título en negrita + subtítulo explicativo en tinta secundaria, apilados
    sobre el área de datos sin solaparse (no se usa ax.set_title para poder
    controlar el interlineado con precisión).
    """
    ax.set_title("")
    if subtitulo:
        ax.text(0, 1.015, subtitulo, transform=ax.transAxes,
                fontsize=9, color=TINTA_2, va="bottom", ha="left")
        y_titulo = 1.075
    else:
        y_titulo = 1.02
    ax.text(0, y_titulo, titulo, transform=ax.transAxes,
            fontsize=12.5, fontweight="bold", color=TINTA, va="bottom", ha="left")


def pie_de_figura(fig, texto: str) -> None:
    fig.text(0.005, -0.02, texto, fontsize=7.5, color=TINTA_MUTED, ha="left", va="top")


def guardar(fig, ruta: Path, fuente: str = "") -> Path:
    if fuente:
        pie_de_figura(fig, fuente)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta)
    plt.close(fig)
    return ruta
