"""Paneles sintéticos para las pruebas (nunca datos reales).

Misma forma que los paneles reales de `modelado.paneles`: índice = códigos de
circuito, columnas = meses (`pd.PeriodIndex` de frecuencia "M"), conteos enteros.
"""
import numpy as np
import pandas as pd

MESES = pd.period_range("2020-01", "2026-08", freq="M")


def paneles_sinteticos(n: int = 30, semilla: int = 0) -> dict[str, pd.DataFrame]:
    """Cuatro paneles circuito-mes: homicidios, detenidos, armas, desaparecidas."""
    rng = np.random.default_rng(semilla)
    circuitos = [f"C{i:03d}" for i in range(1, n + 1)]
    forma = (n, len(MESES))
    # Tasa mensual heterogénea por circuito (de ~0.2 a ~5 homicidios al mes).
    tasa = np.exp(rng.normal(0.0, 0.9, size=(n, 1)))
    hom = rng.poisson(np.broadcast_to(tasa, forma))
    det = rng.poisson(0.8 * hom + 0.3)      # correlacionados con homicidios
    arm = rng.poisson(0.5 * hom + 0.2)
    des = rng.poisson(np.broadcast_to(0.4 * tasa, forma))

    def panel(a):
        return pd.DataFrame(a.astype(int), index=circuitos, columns=MESES)

    return {"homicidios": panel(hom), "detenidos": panel(det),
            "armas": panel(arm), "desaparecidas": panel(des)}


def vecindad_anillo(n: int) -> np.ndarray:
    """Matriz de vecindad en anillo (cada circuito con sus dos vecinos), normalizada por filas."""
    w = np.zeros((n, n))
    for i in range(n):
        w[i, (i - 1) % n] = 1.0
        w[i, (i + 1) % n] = 1.0
    return w / w.sum(axis=1, keepdims=True)
