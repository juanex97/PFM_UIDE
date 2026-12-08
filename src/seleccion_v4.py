"""
Selección de la Tesis v4 solo con ventanas que terminan a más tardar en diciembre de 2025
(tarea 4 del plan ejecutable de la v4, decisión «Recalcular hasta 2025» del 07/12/2026).

Repite los dos pasos del apartado 3.1.6 sin tocar 2026:
  1. Hiperparámetros: cada configuración se ajusta con las 58 ventanas de entrenamiento
     (objetivo desde 2020-01, terminan a más tardar en 2024-12) y se evalúa en las 10 de
     validación de 2025. Gana la mayor captura@9 media; empate, mayor PR-AUC; empate
     completo, la primera configuración de la rejilla.
  2. Modelo: cada modelo, con sus hiperparámetros, se evalúa con origen móvil en las 34
     ventanas de 2023-01 a 2025-10; cada una se predice con un modelo entrenado solo con
     las ventanas que terminan antes de que ella empiece. Gana la mayor captura media.

No usa modelado_v3.evaluar, que en la misma llamada calcula 2026. Reutiliza, sin
modificarlas, las funciones de modelado_v3 y modelado.
"""
from __future__ import annotations

import pandas as pd

from . import modelado as M
from . import modelado_v3 as T

# Los seis modelos de la Tabla 5 de la v4 (copia de la celda 18 del cuaderno modelo_tesis_v2)
ESPECS = {
    "logit": ("logit", M.GRILLA_LOGIT, T.VARS_V2),
    "poisson": ("poisson", M.GRILLA_POISSON, T.VARS_V2),
    "poisson_tasa": ("poisson_tasa", T.GRILLA_TASA, T.VARS_V2_TASA),
    "lgbm": ("lgbm", M.GRILLA_LGBM, T.VARS_V2),
    "mlp": ("mlp", M.GRILLA_MLP, T.VARS_V2),
    "bym": ("bym", T.GRILLA_BYM, T.VARS_BYM_V2),
}

FIN_2025 = pd.Period("2025-12", "M")
INICIO_VALIDACION = pd.Period("2025-01", "M")
INICIO_MOVIL = pd.Period("2023-01", "M")

# Tabla 12 de la v4: hiperparámetros elegidos, captura@9 en la validación de 2025 y en el
# origen móvil de 2023 a 2025 (en %, con un decimal)
TABLA12 = {
    "logit": (dict(C=0.01, class_weight="balanced"), 31.7, 26.4),
    "poisson": (dict(alpha=0.01), 32.7, 28.9),
    "poisson_tasa": (dict(alpha=0.001), 31.5, 27.9),
    "lgbm": (dict(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=60,
                  class_weight=None), 29.0, 26.1),
    "mlp": (dict(capas=(16,), alpha=0.001), 24.7, 20.8),
    "bym": (dict(tau=0.3, rho=0.5), 32.1, 27.5),
}


def hasta_2025(t: pd.DataFrame) -> pd.DataFrame:
    """Filas cuya ventana termina a más tardar en diciembre de 2025."""
    return t[t["objetivo_fin"] <= FIN_2025]


def elegir_hiperparametros(t: pd.DataFrame, especs: dict, km2: pd.Series,
                           desde: pd.Period = T.INICIO_LARGO) -> tuple[dict, pd.DataFrame]:
    """Paso 1 de 3.1.6. Devuelve los hiperparámetros elegidos por modelo y su tabla."""
    t = hasta_2025(t)
    ent = T.tramo(t, desde, INICIO_VALIDACION - 1)
    val = T.tramo(t, INICIO_VALIDACION, FIN_2025)
    elegidos, filas = {}, []
    for nombre, (tipo, grilla, cols) in especs.items():
        mejor = None
        for params in grilla:
            modelo = T.ajustar(tipo, params, ent, cols)
            r = M.resumen_metricas(val.assign(p=T.predecir(tipo, modelo, val, cols)), "p", km2, True)
            clave = (r["captura_top10"], r["pr_auc"])
            if mejor is None or clave > mejor[0]:
                mejor = (clave, params)
        elegidos[nombre] = mejor[1]
        filas.append({"modelo": nombre, "hiperparametros": mejor[1],
                      "captura_val": mejor[0][0], "pr_auc_val": mejor[0][1]})
    return elegidos, pd.DataFrame(filas)


def elegir_modelo(t: pd.DataFrame, especs: dict, elegidos: dict, km2: pd.Series,
                  desde: pd.Period = T.INICIO_LARGO) -> tuple[str, pd.DataFrame]:
    """Paso 2 de 3.1.6. Devuelve el modelo elegido y la captura media de cada modelo."""
    etiquetadas = hasta_2025(t)
    etiquetadas = etiquetadas[etiquetadas["y"].notna()]
    meses = sorted(m for m in etiquetadas["objetivo"].unique() if m >= INICIO_MOVIL)
    partes = []
    for mes in meses:
        prueba = etiquetadas[etiquetadas["objetivo"] == mes].copy()
        entrenamiento = etiquetadas[(etiquetadas["objetivo"] >= desde)
                                    & (etiquetadas["objetivo_fin"] < mes)]
        for nombre, (tipo, _, cols) in especs.items():
            modelo = T.ajustar(tipo, elegidos[nombre], entrenamiento, cols)
            prueba[nombre] = T.predecir(tipo, modelo, prueba, cols)
        for nombre in especs:
            partes.append(M.metricas_mensuales(prueba, nombre, km2).assign(modelo=nombre))
    mensual = pd.concat(partes)
    tabla = (mensual.groupby("modelo", sort=False)
             .agg(captura_movil=("captura", "mean"), ventanas=("objetivo", "nunique"))
             .reindex(list(especs)).reset_index())
    elegido = tabla.loc[tabla["captura_movil"].idxmax(), "modelo"]
    return elegido, tabla


def diferencias_con_tabla12(tabla_hp: pd.DataFrame, tabla_movil: pd.DataFrame) -> list[str]:
    """Lo que no coincide con la Tabla 12 de la v4 (capturas redondeadas a un decimal)."""
    hp = tabla_hp.set_index("modelo")
    movil = tabla_movil.set_index("modelo")
    difs = []
    for nombre, (params, cap_val, cap_movil) in TABLA12.items():
        if nombre not in hp.index or nombre not in movil.index:
            difs.append(f"{nombre}: falta en el resultado")
            continue
        if hp.loc[nombre, "hiperparametros"] != params:
            difs.append(f"{nombre}: hiperparámetros {hp.loc[nombre, 'hiperparametros']} frente a {params}")
        if round(100 * hp.loc[nombre, "captura_val"], 1) != cap_val:
            difs.append(f"{nombre}: captura en 2025 {100 * hp.loc[nombre, 'captura_val']:.1f} frente a {cap_val}")
        if round(100 * movil.loc[nombre, "captura_movil"], 1) != cap_movil:
            difs.append(f"{nombre}: captura en el origen móvil "
                        f"{100 * movil.loc[nombre, 'captura_movil']:.1f} frente a {cap_movil}")
    return difs
