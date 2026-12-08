"""
Versión depurada (v2) del modelo de riesgo territorial (circuito × mes, Quito).

Reutiliza src.modelado (paneles, métricas, comparaciones) y cambia el conjunto
de variables según la revisión del 29 de noviembre de 2026:

  1. Sin actuación policial: fuera detenidos y armas (observación 2 de la tutora).
  2. Segmentación sin actuación: el clúster se calcula solo con homicidios y
     desaparecidas, para que la actuación no vuelva a entrar por 'cluster'.
  3. Historia en ventanas que no se solapan (mes t, meses 2-3, 4-12 y 13-36), en
     lugar de h_3 ⊂ h_6 ⊂ h_12 ⊂ h_36; los coeficientes se pueden interpretar.
  4. Vecindad de 36 meses (vec_h_36), la ventana que más predice.
  5. Censo reducido de 12 a 6 variables, con un índice de desventaja que resume
     NBI, déficit de servicios, hacinamiento y escolaridad (invertida).
  6. Poisson con la población como exposición (offset): modela la tasa de
     homicidios por habitante. Como PoissonRegressor de scikit-learn no admite
     offset, se ajusta la tasa y = homicidios / población con peso = población,
     que da la misma verosimilitud que el modelo con offset log(población). La
     población se expresa en unidades de 10.000 habitantes (ver _exposicion).

Las variables de contexto (homicidios de todo Quito y estacionalidad) se
mantienen: no cambian el ranking en los modelos lineales (valen lo mismo para
los 92 circuitos del mes), pero calibran la probabilidad.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import modelado as M

GRUPOS = {
    "historia": ["h_1", "h_2_3", "h_4_12", "h_13_36", "meses_sin_homicidio"],
    "espacial": ["vec_h_3", "vec_h_12", "vec_h_36"],
    "ocurrencia": ["des_3", "des_12"],
    "censo": ["cen_log_poblacion", "cen_log_densidad", "cen_no_propia", "cen_desocupadas",
              "cen_hombres_15_29", "cen_desventaja"],
    "contexto": ["quito_h_1", "quito_h_12", "mes_sen", "mes_cos"],
    "cluster": ["cluster"],
}
VARIABLES = [v for g in GRUPOS.values() for v in g]
# en el Poisson de tasas la población es la exposición, no una variable
VARIABLES_TASA = [v for v in VARIABLES if v != "cen_log_poblacion"]
CONTEXTO = GRUPOS["contexto"]

# componentes del índice de desventaja (signo: + = más desventaja)
DESVENTAJA = {"cen_nbi": 1, "cen_deficit_servicios": 1, "cen_hacinamiento": 1,
              "cen_escolaridad": -1}

DESCRIPCION = {
    "h_1": "homicidios en el mes t",
    "h_2_3": "homicidios en los meses t-1 y t-2",
    "h_4_12": "homicidios en los meses t-3 a t-11",
    "h_13_36": "homicidios en los meses t-12 a t-35",
    "meses_sin_homicidio": "meses desde el último homicidio (tope 36)",
    "vec_h_3": "promedio de homicidios de los vecinos, 3 meses",
    "vec_h_12": "promedio de homicidios de los vecinos, 12 meses",
    "vec_h_36": "promedio de homicidios de los vecinos, 36 meses",
    "des_3": "personas desaparecidas, 3 meses",
    "des_12": "personas desaparecidas, 12 meses",
    "cen_log_poblacion": "log de la población (exposición)",
    "cen_log_densidad": "log de habitantes por km²",
    "cen_no_propia": "% de hogares en vivienda no propia",
    "cen_desocupadas": "% de viviendas particulares desocupadas",
    "cen_hombres_15_29": "% de hombres de 15 a 29 años",
    "cen_desventaja": "índice de desventaja (NBI, servicios, hacinamiento, escolaridad)",
    "quito_h_1": "homicidios en todo Quito en el mes t",
    "quito_h_12": "homicidios en todo Quito, 12 meses",
    "mes_sen": "estacionalidad (seno del mes objetivo)",
    "mes_cos": "estacionalidad (coseno del mes objetivo)",
    "cluster": "clúster sin actuación policial (2020-2022)",
}

ESPECIFICACIONES = {
    "logit_v2": ("logit", M.GRILLA_LOGIT, VARIABLES),
    "poisson_v2": ("poisson", M.GRILLA_POISSON, VARIABLES),
    # su mejor alpha quedaba en el borde de la grilla de v1 (0,01): se agrega 0,001
    "poisson_tasa_v2": ("poisson_tasa", [dict(alpha=a) for a in (0.001, 0.01, 0.1, 1.0)],
                        VARIABLES_TASA),
    "lgbm_v2": ("lgbm", M.GRILLA_LGBM, VARIABLES),
    "mlp_v2": ("mlp", M.GRILLA_MLP, VARIABLES),
}
ETIQUETAS = {"logit_v2": "Logística v2", "poisson_v2": "Poisson v2",
             "poisson_tasa_v2": "Poisson de tasas v2 (offset)", "lgbm_v2": "LightGBM v2",
             "mlp_v2": "Red neuronal v2"}


# ---------------------------------------------------------------------------
def segmentar_sin_actuacion(P: dict[str, pd.DataFrame]):
    """K-means de la etapa 1 con el perfil 2020-2022 de homicidios y desaparecidas."""
    return M.segmentar({k: P[k] for k in ("homicidios", "desaparecidas")})


def indice_desventaja(estructura: pd.DataFrame) -> pd.Series:
    """Promedio de los z-scores de los componentes (entre los 92 circuitos)."""
    z = [(estructura[c] - estructura[c].mean()) / estructura[c].std() * signo
         for c, signo in DESVENTAJA.items()]
    return pd.concat(z, axis=1).mean(axis=1).rename("cen_desventaja")


def tabla_v2(P, W, cluster, estructura) -> pd.DataFrame:
    """Tabla de v1 (con censo) más las variables nuevas de v2."""
    t = M.tabla_modelo(P, W, cluster, estructura)
    t["h_2_3"] = t["h_3"] - t["h_1"]
    t["h_4_12"] = t["h_12"] - t["h_3"]
    t["h_13_36"] = t["h_36"] - t["h_12"]
    piv = t.pivot(index="circuito", columns="origen", values="h_36").reindex(P["homicidios"].index)
    vec = pd.DataFrame(W @ piv.values, index=piv.index, columns=piv.columns)
    t = t.join(vec.stack().rename("vec_h_36"), on=["circuito", "origen"])
    t = t.join(indice_desventaja(estructura), on="circuito")
    if t[VARIABLES].isna().any().any():
        raise SystemExit("Hay variables vacías en la tabla v2")
    return t


# ---------------------------------------------------------------------------
ESCALA_TASA = 10_000     # tasa por 10.000 habitantes


def _exposicion(d: pd.DataFrame) -> np.ndarray:
    """
    Población del circuito en unidades de 10.000 habitantes. La escala no cambia el
    modelo (solo el intercepto), pero sí el peso relativo de la penalización L2: con
    la tasa por persona (~1e-5) la devianza es tan pequeña que alpha anula todos los
    coeficientes. Con 10.000 habitantes la exposición media es ~3 y la penalización
    queda en la misma escala que en el Poisson de conteos.
    """
    return np.expm1(d["cen_log_poblacion"].to_numpy()) / ESCALA_TASA


def ajustar(tipo: str, params: dict, d: pd.DataFrame, columnas: list[str]):
    if tipo != "poisson_tasa":
        return M.ajustar(tipo, params, d, columnas)
    X = M._x_logit(d, columnas)
    expo = _exposicion(d)
    m = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=3000, **params))
    # tasa con peso = población: misma verosimilitud que el offset log(población)
    m.fit(X, d["homicidios_objetivo"].to_numpy() / expo, poissonregressor__sample_weight=expo)
    m.columnas_ = list(X.columns)
    return m


def predecir(tipo: str, modelo, d: pd.DataFrame, columnas: list[str]) -> np.ndarray:
    if tipo != "poisson_tasa":
        return M.predecir(tipo, modelo, d, columnas)
    X = M._x_logit(d, columnas).reindex(columns=modelo.columnas_, fill_value=0.0)
    return 1 - np.exp(-modelo.predict(X) * _exposicion(d))


def contribuciones(tipo: str, modelo, d: pd.DataFrame, columnas: list[str]):
    return M.contribuciones("poisson" if tipo == "poisson_tasa" else tipo, modelo, d, columnas)


def coeficientes(modelo) -> pd.DataFrame:
    """Coeficientes estandarizados de un modelo lineal: efecto de subir 1 desviación estándar."""
    coef = pd.Series(modelo[-1].coef_.ravel(), index=modelo.columnas_)
    return pd.DataFrame({"coeficiente": coef, "razón por 1 DE": np.exp(coef)}) \
             .sort_values("coeficiente", key=np.abs, ascending=False)


def grupo_de(variable: str) -> str:
    if variable.startswith("cl_"):
        return "cluster"
    return next(g for g, vs in GRUPOS.items() if variable in vs)
