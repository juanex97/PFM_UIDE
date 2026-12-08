"""Segmentación móvil de circuitos (D3, OE2): K-means solo con homicidios.

En cada origen el perfil usa únicamente los 36 meses que terminan en ese origen,
de modo que nada posterior al origen influye en el grupo asignado.
Grupos numerados 1..k por media creciente de `log_total` (1 = menos violento).
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ORIGEN_K = pd.Period("2022-12", "M")
KS = range(3, 9)
VENTANA = 36
COLUMNAS = ["log_total", "meses_con_homicidio", "tendencia"]


def perfil(h: pd.DataFrame, origen: pd.Period) -> pd.DataFrame:
    """Perfil por circuito con los 36 meses que terminan en `origen`."""
    cols = h.columns[h.columns <= origen]
    if len(cols) < VENTANA:
        raise ValueError(
            f"Se necesitan {VENTANA} meses hasta {origen}; hay {len(cols)}.")
    v = h[cols[-VENTANA:]].to_numpy(dtype=float)
    ultimos12 = v[:, -12:].sum(axis=1)
    previos24 = v[:, :24].sum(axis=1)
    return pd.DataFrame({
        "log_total": np.log1p(v.sum(axis=1)),
        "meses_con_homicidio": (v > 0).mean(axis=1),
        "tendencia": np.log((ultimos12 + 1) / (previos24 / 2 + 1)),
    }, index=h.index)


def _escalar(p: pd.DataFrame, k: int) -> np.ndarray:
    """Estandariza el perfil; falla si no hay al menos k perfiles distintos."""
    x = StandardScaler().fit_transform(p[COLUMNAS].to_numpy(dtype=float))
    if len(np.unique(x, axis=0)) < k:
        raise ValueError(
            f"grupo vacío: hay menos de {k} perfiles distintos entre los circuitos.")
    return x


def _ajustar(x: np.ndarray, k: int) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=50, random_state=0).fit_predict(x)


def elegir_k(p: pd.DataFrame) -> tuple[int, pd.DataFrame]:
    """k de mayor silueta entre `KS`; tabla con silueta y Davies-Bouldin de cada k."""
    filas = []
    for k in KS:
        x = _escalar(p, k)
        etiquetas = _ajustar(x, k)
        filas.append({"k": k,
                      "silueta": silhouette_score(x, etiquetas),
                      "davies_bouldin": davies_bouldin_score(x, etiquetas)})
    tabla = pd.DataFrame(filas)
    return int(tabla.loc[tabla["silueta"].idxmax(), "k"]), tabla


def segmentar_movil(h: pd.DataFrame, origenes: list[pd.Period],
                    k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ajusta K-means en cada origen.

    Devuelve (circuito, origen, cluster) con cluster 1..k (1 = menor media de
    `log_total`) y (origen, silueta, davies_bouldin) con una fila por origen.
    """
    asignaciones, calidad = [], []
    for origen in origenes:
        p = perfil(h, origen)
        x = _escalar(p, k)
        etiquetas = _ajustar(x, k)
        if len(np.unique(etiquetas)) < k:
            raise ValueError(f"grupo vacío en el origen {origen}.")
        medias = p["log_total"].groupby(etiquetas).mean().sort_values(kind="stable")
        rango = {viejo: nuevo for nuevo, viejo in enumerate(medias.index, start=1)}
        asignaciones.append(pd.DataFrame({
            "circuito": p.index, "origen": origen,
            "cluster": [rango[e] for e in etiquetas]}))
        calidad.append({"origen": origen,
                        "silueta": silhouette_score(x, etiquetas),
                        "davies_bouldin": davies_bouldin_score(x, etiquetas)})
    return (pd.concat(asignaciones, ignore_index=True),
            pd.DataFrame(calidad, columns=["origen", "silueta", "davies_bouldin"]))


def resumen_estabilidad(seg: pd.DataFrame) -> pd.DataFrame:
    """Circuitos con grupo distinto al del origen anterior (desde el segundo origen)."""
    ancho = seg.pivot(index="circuito", columns="origen", values="cluster")
    filas = [{"origen": o, "cambian": int((ancho[o] != ancho[a]).sum())}
             for a, o in zip(ancho.columns[:-1], ancho.columns[1:])]
    return pd.DataFrame(filas, columns=["origen", "cambian"])
