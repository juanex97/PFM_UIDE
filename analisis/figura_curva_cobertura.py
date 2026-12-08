"""
Curva de cobertura de la prueba de 2026 para el apartado 4.6 de la Tesis v4
(Figura 9). Decidido por el usuario el 07/12/2026: «Script con prueba
(Recomendado)», sin suprimir puntos (proporciones medias, no conteos); texto
del 4.6, con el título y la nota de la figura, aprobado («Aprobarlos»).

Solo lee reports/tesis_v4/curva_cobertura.csv, escrito por la ejecución única
(analisis/ejecucion_unica.py). No entrena ni evalúa modelos. El título y la nota
van fuera de la imagen, en el documento.

Uso (desde 04_Codigo, con ~/.venv-tesis313):
    python -B analisis/figura_curva_cobertura.py
Salida: analisis/figura_curva_cobertura/figura_curva_cobertura.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd              # noqa: E402

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
sys.dont_write_bytecode = True
from src import viz              # noqa: E402

ENTRADA = RAIZ_APP / "reports" / "tesis_v4" / "curva_cobertura.csv"
SALIDA = Path(__file__).resolve().parent / "figura_curva_cobertura" / "figura_curva_cobertura.png"

# Columna del CSV -> rótulo de la leyenda (nombres del texto aprobado del 4.6).
LINEAS = {
    "poisson": "Regresión de Poisson",
    "base_36m": "Base de 36 meses",
    "lista_fija_ideal": "Lista fija ideal",
    "oraculo": "Oráculo",
}
ESTILOS = {
    "poisson": dict(color=viz.SERIES[0], lw=1.8),
    "base_36m": dict(color=viz.SERIES[1], lw=1.8),
    "lista_fija_ideal": dict(color=viz.TINTA_2, lw=1.2, ls="--"),
    "oraculo": dict(color=viz.TINTA_MUTED, lw=1.2, ls=":"),
}
K_HIPOTESIS = 9


def leer(ruta: Path = ENTRADA) -> pd.DataFrame:
    d = pd.read_csv(ruta)
    faltan = {"circuitos", *LINEAS} - set(d.columns)
    if faltan:
        raise ValueError(f"faltan columnas en {ruta}: {sorted(faltan)}")
    return d.sort_values("circuitos")


def dibujar(d: pd.DataFrame):
    """Cuatro líneas de 1 a 92 circuitos, en %, con una línea vertical en 9."""
    viz.aplicar_estilo()
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    for col, rotulo in LINEAS.items():
        ax.plot(d["circuitos"].to_numpy(), d[col].to_numpy() * 100, label=rotulo, **ESTILOS[col])
    ax.axvline(K_HIPOTESIS, color=viz.EJE, lw=1, zorder=0)
    ax.text(K_HIPOTESIS + 1, 3, "9 circuitos", fontsize=8, color=viz.TINTA_2, va="bottom")
    n = int(d["circuitos"].max())
    ax.set_xlim(1, n)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Circuitos priorizados")
    ax.set_ylabel("Homicidios captados (%)")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    fig.tight_layout()
    return fig


def figura_curva_cobertura(entrada: Path = ENTRADA, ruta: Path = SALIDA) -> Path:
    fig = dibujar(leer(entrada))
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return ruta


def main() -> int:
    print(figura_curva_cobertura())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
