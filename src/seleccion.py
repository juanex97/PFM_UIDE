"""
Selección del algoritmo y de los hiperparámetros con la validación de 2025 (D4, D5).

Cada configuración se ajusta con los objetivos 2023-2024 y se puntúa en 2025. Gana
la de más aciertos (circuitos-mes con homicidio captados entre los K = 9 de su
mes); los empates se resuelven por PR-AUC, luego por el orden de TIPOS y luego por
la posición en la rejilla. No se pondera por clase (D4) y nunca se mira 2026: si
la tabla incluye algún objetivo de 2026, las funciones de selección se niegan.

Este módulo no escribe archivos ni se ejecuta con datos reales por sí solo.
"""
from __future__ import annotations

import copy

import pandas as pd
from sklearn.metrics import average_precision_score

from . import contraste, modelado
from .variables import AMPLIADO, BASE, SIN_CLUSTER

TIPOS = ("logit", "poisson", "lgbm", "mlp")      # este orden es el desempate final
_PRIMER_2026 = pd.Period("2026-01", "M")

_RAW = {"logit": modelado.GRILLA_LOGIT, "poisson": modelado.GRILLA_POISSON,
        "lgbm": modelado.GRILLA_LGBM, "mlp": modelado.GRILLA_MLP}
# rejillas de modelado sin las configuraciones con class_weight="balanced" (D4)
GRILLAS: dict[str, list[dict]] = {
    tipo: [dict(p) for p in grilla if p.get("class_weight") is None]
    for tipo, grilla in _RAW.items()}


def tasa_acierto(d: pd.DataFrame, puntaje: str) -> dict:
    """Circuitos-mes con y == 1 que quedan entre los 9 de mayor puntaje de su mes."""
    positivo = d["y"] == 1
    aciertos = int(contraste.captados(d, puntaje)[positivo].sum())
    positivos = int(positivo.sum())
    return {"aciertos": aciertos, "positivos": positivos,
            "tasa": aciertos / positivos if positivos else float("nan")}


def evaluar(t: pd.DataFrame, tipo: str, params: dict, columnas: list[str]) -> dict:
    """Ajusta con el tramo de entrenamiento y puntúa el de validación (2025)."""
    ent, val = modelado.tramo(t, "entrenamiento"), modelado.tramo(t, "validacion")
    modelo = modelado.ajustar(tipo, dict(params), ent, list(columnas))
    v = val.assign(puntaje=modelado.predecir(tipo, modelo, val, list(columnas)))
    return {"tipo": tipo, "params": dict(params), **tasa_acierto(v, "puntaje"),
            "pr_auc": float(average_precision_score(v["y"], v["puntaje"]))}


def mejor(tabla: pd.DataFrame) -> int:
    """Índice de la fila ganadora: aciertos, PR-AUC, orden en TIPOS, orden en la rejilla."""
    d = tabla.assign(_tipo=tabla["tipo"].map(TIPOS.index))
    d = d.sort_values(["aciertos", "pr_auc", "_tipo", "orden_grilla"],
                      ascending=[False, False, True, True], kind="stable")
    return int(d.index[0])


def _sin_2026(t: pd.DataFrame) -> None:
    if (t["objetivo"] >= _PRIMER_2026).any():
        raise ValueError("la tabla incluye objetivos de 2026: la selección solo usa hasta 2025-12")


def seleccionar(t: pd.DataFrame, columnas: list[str], tipos: tuple[str, ...]) -> dict:
    """Busca en la rejilla de cada tipo y devuelve la mejor configuración y la tabla completa."""
    _sin_2026(t)
    filas = []
    for tipo in tipos:
        for orden, params in enumerate(GRILLAS[tipo]):
            r = evaluar(t, tipo, params, columnas)
            filas.append({"tipo": tipo, "orden_grilla": orden, "params": r["params"],
                          "aciertos": r["aciertos"], "positivos": r["positivos"],
                          "tasa": r["tasa"], "pr_auc": r["pr_auc"]})
    tabla = pd.DataFrame(filas)
    g = tabla.loc[mejor(tabla)]
    return {"tipo": g["tipo"], "params": copy.deepcopy(g["params"]),
            "aciertos": int(g["aciertos"]), "positivos": int(g["positivos"]),
            "tasa": float(g["tasa"]), "pr_auc": float(g["pr_auc"]), "tabla": tabla}


def sensibilidad_ponderacion(t: pd.DataFrame, eleccion: dict, columnas: list[str]) -> dict:
    """La configuración elegida con class_weight="balanced", evaluada en 2025 (solo logit y lgbm)."""
    tipo = eleccion["tipo"]
    if tipo not in ("logit", "lgbm"):
        return {"aplica": False}
    params = copy.deepcopy(eleccion["params"])
    params["class_weight"] = "balanced"
    r = evaluar(t, tipo, params, columnas)
    return {"aplica": True, "tipo": tipo, "params": r["params"], "aciertos": r["aciertos"],
            "positivos": r["positivos"], "tasa": r["tasa"], "pr_auc": r["pr_auc"]}


def _sin_tabla(r: dict, columnas: list[str]) -> dict:
    return {**{k: v for k, v in r.items() if k != "tabla"}, "columnas": list(columnas)}


def seleccionar_todo(t: pd.DataFrame, k: int) -> dict:
    """Base (cuatro tipos), ampliado y sin clúster (tipo del base, hiperparámetros propios)."""
    _sin_2026(t)
    base = seleccionar(t, BASE, TIPOS)
    ampliado = seleccionar(t, AMPLIADO, (base["tipo"],))
    sin_cluster = seleccionar(t, SIN_CLUSTER, (base["tipo"],))
    return {"k": k, "base": _sin_tabla(base, BASE), "ampliado": _sin_tabla(ampliado, AMPLIADO),
            "sin_cluster": _sin_tabla(sin_cluster, SIN_CLUSTER),
            "sensibilidad": sensibilidad_ponderacion(t, base, BASE)}
