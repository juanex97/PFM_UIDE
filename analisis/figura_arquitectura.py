"""
Figura de la arquitectura del prototipo para el apartado 3.2.8 de la Tesis v4
(Figura 6). Decidido por el usuario el 07/12/2026: «Una figura de la arquitectura
(Recomendado)», «Aprobar la figura» y «Script con prueba (Recomendado)».

Es un diagrama: no lee datos, ni registros, ni resultados de modelo. Cada texto
de la figura está en el texto aprobado del 3.2.8 o en el código del tablero
(src/prueba_v4.py, src/tablero.py, src/app_tablero.py). El título y la nota van
fuera de la imagen, en el documento.

Uso (desde 04_Codigo, con ~/.venv-tesis313):
    python -B analisis/figura_arquitectura.py
Salida: analisis/figura_arquitectura/figura_arquitectura.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                 # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
sys.dont_write_bytecode = True
from src import viz                                             # noqa: E402

SALIDA = Path(__file__).resolve().parent / "figura_arquitectura" / "figura_arquitectura.png"

# Cajas de izquierda a derecha: (título, detalle). Textos aprobados el 07/12/2026.
CAJAS = [
    ("Copia de datos", "con huellas SHA-256,\nhasta agosto\nde 2026"),
    ("Ejecución única", "reentrena el modelo\ny ordena los\n92 circuitos"),
    ("Archivos", "lista de circuitos,\nmétricas y contraste,\ncurva ya suprimida"),
    ("Preparación", "oculta conteos <3,\narma tablas\ny dibuja el mapa"),
    ("Aplicación", "tres pestañas,\nsolo en este\ncomputador"),
]
RELLENOS = ["#eeeeea", "#cde2fb", "white", "#9ec5f4", "#6da7ec"]
PRUEBAS = "38 pruebas automáticas"
EXTERNO = "OpenStreetMap y Leaflet\nsolo el mapa de fondo"

ANCHO, ALTO, Y, HUECO = 16.6, 15, 14, 4.25
PUNTEADO = (0, (3, 2))


def dibujar():
    """Devuelve la figura: cinco cajas con flechas, la llave de las pruebas y el servicio externo."""
    viz.aplicar_estilo()
    fig, ax = plt.subplots(figsize=(9.2, 2.95))
    ax.set_xlim(-1.5, 101.5)
    ax.set_ylim(0, 36)
    ax.axis("off")

    xs = [i * (ANCHO + HUECO) for i in range(len(CAJAS))]
    for x, (titulo, detalle), relleno in zip(xs, CAJAS, RELLENOS):
        ax.add_patch(FancyBboxPatch((x, Y), ANCHO, ALTO, boxstyle="round,pad=0.3,rounding_size=1.2",
                                    fc=relleno, ec=viz.TINTA_2, lw=0.8))
        ax.text(x + ANCHO / 2, Y + ALTO - 2.6, titulo, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=viz.TINTA)
        ax.text(x + ANCHO / 2, Y + ALTO / 2 - 2.0, detalle, ha="center", va="center",
                fontsize=7.3, color=viz.TINTA, linespacing=1.25)
    for a, b in zip(xs, xs[1:]):
        ax.add_patch(FancyArrowPatch((a + ANCHO + 0.45, Y + ALTO / 2), (b - 0.45, Y + ALTO / 2),
                                     arrowstyle="-|>", mutation_scale=11, color=viz.TINTA_2, lw=1.1))

    # Llave sobre Preparación y Aplicación: las piezas que cubren las pruebas
    x0, x1 = xs[3], xs[4] + ANCHO
    arriba = Y + ALTO
    ax.plot([x0, x0, x1, x1], [arriba + 1.4, arriba + 2.3, arriba + 2.3, arriba + 1.4],
            color=viz.TINTA_MUTED, lw=0.7)
    ax.text((x0 + x1) / 2, arriba + 4.4, PRUEBAS, ha="center", va="center",
            fontsize=7.2, color=viz.TINTA_MUTED, style="italic")

    # Servicio externo, bajo la Aplicación, con flecha punteada
    xe = xs[4]
    ax.add_patch(FancyBboxPatch((xe, 0.6), ANCHO, 7.6, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="white", ec=viz.TINTA_MUTED, lw=0.8, linestyle=PUNTEADO))
    ax.text(xe + ANCHO / 2, 4.4, EXTERNO, ha="center", va="center",
            fontsize=6.5, color=viz.TINTA_2, linespacing=1.25)
    ax.add_patch(FancyArrowPatch((xe + ANCHO / 2, 8.6), (xe + ANCHO / 2, Y - 0.6), arrowstyle="-|>",
                                 mutation_scale=9, color=viz.TINTA_MUTED, lw=0.8, linestyle=PUNTEADO))
    return fig


def figura_arquitectura(ruta: Path = SALIDA) -> Path:
    fig = dibujar()
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return ruta


def main() -> int:
    print(figura_arquitectura())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
