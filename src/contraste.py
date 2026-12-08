"""
Contraste de la hipótesis aprobada en el anteproyecto.

Métrica: proporción de circuitos-mes con al menos un homicidio que quedaron entre
los K circuitos de mayor puntaje de su mes (el 10 % de 92). Los empates se
resuelven por código de circuito; con esa regla la persistencia trienal acierta
48 de 194 en la validación 2025, la cifra del anteproyecto.

Prueba: McNemar exacta unilateral (H1: el modelo acierta más que la base) e
intervalo del 95 % de la diferencia de tasas remuestreando meses completos.

Entrada: una fila por circuito y mes, con las columnas 'circuito', 'objetivo'
(mes que se predice), 'y' (1 si hubo homicidio), el puntaje del modelo y el de
la base ('h_36': homicidios de los 36 meses previos).

Este módulo no se ejecuta solo ni elige el período: la prueba de 2026 se corre
una sola vez, con el modelo ya elegido en validación.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

K = 9                   # circuitos priorizados cada mes
ALFA = 0.05
REMUESTRAS = 10_000


def captados(d: pd.DataFrame, puntaje: str, k: int = K) -> pd.Series:
    """Marca las filas que quedan entre las k de mayor puntaje de su mes."""
    if d[puntaje].isna().any():
        raise ValueError(f"'{puntaje}' tiene algún puntaje vacío")
    if d.duplicated(["objetivo", "circuito"]).any():
        raise ValueError("hay un circuito repetido dentro de un mes")
    orden = d.reset_index(drop=True).sort_values(["objetivo", puntaje, "circuito"],
                                                 ascending=[True, False, True])
    primeros = orden.groupby("objetivo").head(k).index
    marca = np.zeros(len(d), dtype=bool)
    marca[primeros] = True
    return pd.Series(marca, index=d.index)


def mcnemar_exacta(modelo: np.ndarray, base: np.ndarray) -> dict:
    """b: casos captados solo por el modelo; c: solo por la base."""
    modelo, base = np.asarray(modelo, bool), np.asarray(base, bool)
    b, c = int((modelo & ~base).sum()), int((~modelo & base).sum())
    p = float(binomtest(b, b + c, 0.5, alternative="greater").pvalue) if b + c else 1.0
    return {"b": b, "c": c, "p": p}


def _ic_por_meses(aciertos: pd.DataFrame, semilla: int = 0) -> tuple[float, float]:
    """IC95 de la diferencia de tasas; 'aciertos' trae objetivo, modelo y base."""
    por_mes = aciertos.groupby("objetivo").agg(modelo=("modelo", "sum"), base=("base", "sum"),
                                               n=("modelo", "size"))
    dif, n = (por_mes["modelo"] - por_mes["base"]).to_numpy(), por_mes["n"].to_numpy()
    i = np.random.default_rng(semilla).integers(len(n), size=(REMUESTRAS, len(n)))
    inf, sup = np.percentile(dif[i].sum(axis=1) / n[i].sum(axis=1), [2.5, 97.5])
    return float(inf), float(sup)


def contrastar(d: pd.DataFrame, modelo: str, base: str = "h_36", k: int = K,
               alfa: float = ALFA) -> dict:
    """Contraste completo del modelo frente a la base en los meses presentes en d."""
    if d["y"].isna().any():
        raise ValueError("hay filas sin resultado observado en 'y'")
    positivo = d["y"] == 1
    aciertos = pd.DataFrame({"objetivo": d["objetivo"],
                             "modelo": captados(d, modelo, k),
                             "base": captados(d, base, k)})[positivo]
    n = len(aciertos)
    en_modelo, en_base = int(aciertos["modelo"].sum()), int(aciertos["base"].sum())
    prueba = mcnemar_exacta(aciertos["modelo"], aciertos["base"])
    return {"positivos": n,
            "aciertos_modelo": en_modelo, "aciertos_base": en_base,
            "tasa_modelo": en_modelo / n, "tasa_base": en_base / n,
            "diferencia": (en_modelo - en_base) / n,
            "ic95": _ic_por_meses(aciertos),
            **prueba, "alfa": alfa, "rechaza_h0": bool(prueba["p"] < alfa)}
