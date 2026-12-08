"""Variables del modelo base y del modelo ampliado (OE2, OE4).

Base: ocurrencia de homicidios, contexto (vecindad, Quito, estacionalidad) y segmento móvil.
Ampliado: la base más desaparecidas, detenidos y armas incautadas.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src import modelado
from src.segmentacion import (ORIGEN_K, elegir_k, perfil, resumen_estabilidad,
                              segmentar_movil)

BASE = ["h_1", "h_3", "h_6", "h_12", "h_36", "meses_sin_homicidio",
        "vec_h_3", "vec_h_12", "quito_h_1", "quito_h_12", "mes_sen", "mes_cos", "cluster"]
AMPLIADO = BASE + ["des_3", "des_12", "det_3", "det_12", "arm_3", "arm_12"]
SIN_CLUSTER = [v for v in BASE if v != "cluster"]


def construir(P: dict[str, pd.DataFrame], W: np.ndarray,
              k: int | None = None) -> tuple[pd.DataFrame, dict]:
    """
    Tabla del modelo (una fila por circuito y mes de origen) con el segmento móvil.

    Si k es None se elige con el perfil a ORIGEN_K y la tabla de elección queda en
    info["eleccion_k"]; si k se da, info no trae la clave "eleccion_k".
    info trae además "k", "calidad" (segmentar_movil) y "estabilidad".
    """
    info: dict = {}
    if k is None:
        k, info["eleccion_k"] = elegir_k(perfil(P["homicidios"], ORIGEN_K))
    info["k"] = k

    # cluster provisional constante; se reemplaza por el segmento móvil de cada origen
    t = modelado.tabla_modelo(P, W, pd.Series(0, index=P["homicidios"].index))
    origenes = sorted(t["origen"].unique())
    seg, info["calidad"] = segmentar_movil(P["homicidios"], origenes, k)
    info["estabilidad"] = resumen_estabilidad(seg)

    cl = t[["circuito", "origen"]].merge(seg, on=["circuito", "origen"], how="left")["cluster"]
    if cl.isna().any():
        raise ValueError("Hay filas sin segmento móvil (circuito y origen sin cluster)")
    t["cluster"] = cl.to_numpy().astype(int)
    return t, info


def hasta(t: pd.DataFrame, ultimo_objetivo: str) -> pd.DataFrame:
    """Filas cuyo mes objetivo es igual o anterior a ultimo_objetivo (p. ej. «2025-12»)."""
    return t[t["objetivo"] <= pd.Period(ultimo_objetivo, "M")]


DICCIONARIO: dict[str, str] = {
    "h_1": "Homicidios del circuito en el mes de origen (el último mes con información).",
    "h_3": "Homicidios del circuito en los 3 meses que terminan en el mes de origen.",
    "h_6": "Homicidios del circuito en los 6 meses que terminan en el mes de origen.",
    "h_12": "Homicidios del circuito en los 12 meses que terminan en el mes de origen.",
    "h_36": "Homicidios del circuito en los 36 meses que terminan en el mes de origen.",
    "meses_sin_homicidio": "Meses transcurridos desde el último mes con homicidio en el "
                           "circuito, hasta el mes de origen (con tope de 36).",
    "vec_h_3": "Homicidios de los 3 meses que terminan en el origen en los circuitos "
               "vecinos (combinación ponderada por la matriz de vecindad).",
    "vec_h_12": "Homicidios de los 12 meses que terminan en el origen en los circuitos "
                "vecinos (combinación ponderada por la matriz de vecindad).",
    "quito_h_1": "Homicidios en todo Quito en el mes de origen.",
    "quito_h_12": "Homicidios en todo Quito en los 12 meses que terminan en el mes de origen.",
    "mes_sen": "Estacionalidad: seno del mes objetivo (la posición del mes en el año).",
    "mes_cos": "Estacionalidad: coseno del mes objetivo (la posición del mes en el año).",
    "cluster": "Grupo de la segmentación móvil del circuito, calculada solo con información "
               "hasta el mes de origen; 1 es el grupo menos violento.",
    "des_3": "Personas desaparecidas en el circuito en los 3 meses que terminan en el mes "
             "de origen.",
    "des_12": "Personas desaparecidas en el circuito en los 12 meses que terminan en el "
              "mes de origen.",
    "det_3": "Personas detenidas en el circuito en los 3 meses que terminan en el mes "
             "de origen.",
    "det_12": "Personas detenidas en el circuito en los 12 meses que terminan en el mes "
              "de origen.",
    "arm_3": "Armas incautadas en el circuito en los 3 meses que terminan en el mes "
             "de origen.",
    "arm_12": "Armas incautadas en el circuito en los 12 meses que terminan en el mes "
              "de origen.",
}


def exportar_diccionario(destino: Path) -> Path:
    """Escribe el diccionario como CSV UTF-8 (variable, descripcion) y devuelve la ruta."""
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"variable": list(DICCIONARIO), "descripcion": list(DICCIONARIO.values())}
                 ).to_csv(destino, index=False, encoding="utf-8")
    return destino
