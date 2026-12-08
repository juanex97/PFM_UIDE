"""
Versión v3 del modelo de riesgo territorial: cuatro mejoras sobre la v2, medidas
por separado (src/modelado_v2.py es la referencia).

  1. Horizonte de 3 meses (opción C del Paso 2): Y = 1 si hay al menos un
     homicidio en los meses t+1 a t+3. Reduce el azar mensual.
  2. Historia larga: los Parquet de la copia traen homicidios desde 2014 y
     desaparecidas desde 2017, con códigos de los 92 circuitos actuales en el
     100 % de los registros de Quito. El entrenamiento empieza con objetivos de
     enero de 2020 (en la v2, enero de 2023) y la segmentación usa 2017-2019,
     antes del primer mes de entrenamiento, para no filtrar información.
  3. Tipo de homicidio: conteos de homicidios con arma de fuego, por delincuencia
     común y por violencia intrafamiliar (campos 'arma' y 'presunta_motivacion').
     Entre 2017-2019 y 2025-2026 la proporción con arma de fuego pasó de ~10 % a
     ~60 %, y la de delincuencia común de ~30 % a ~78 %.
  4. Modelo jerárquico bayesiano espacial (BYM): Poisson de tasas con un efecto
     propio de cada circuito que se apoya en sus vecinos. Se estima por máximo a
     posteriori y aproximación de Laplace (intervalos para el efecto de cada
     circuito), con scipy; no hace falta PyMC ni INLA.

La partición y las métricas son las de la v1 y la v2: validación 2025, prueba
enero-agosto de 2026, origen móvil de 20 meses y captura@9.
"""
from __future__ import annotations

import logging

import lightgbm as lgb  # noqa: F401  (lo usa M.ajustar)
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from . import circuitos, config
from . import modelado as M
from . import modelado_v2 as V
from .lector import leer_parquet

log = logging.getLogger("modelado_v3")

INICIO_HISTORIA = pd.Period("2017-01", "M")     # desaparecidas empieza en 2017
INICIO_LARGO = pd.Period("2020-01", "M")        # primer mes objetivo del entrenamiento largo
VENTANA_CLUSTER = {"corta": (pd.Period("2020-01", "M"), pd.Period("2022-12", "M")),
                   "larga": (pd.Period("2017-01", "M"), pd.Period("2019-12", "M"))}
INICIO_MOVIL_AMPLIADO = pd.Period("2023-01", "M")

FUEGO = {"ARMA DE FUEGO"}
DELINCUENCIA = {"DELINCUENCIA COMÚN", "DELINCUENCIA COMUN", "TRANSNACIONAL"}
INTRAFAMILIAR = {"VIOLENCIA INTRAFAMILIAR"}

TIPO = ["fuego_12", "fuego_36", "delinc_12", "delinc_36", "intrafam_36"]
DESCRIPCION_TIPO = {
    "fuego_12": "homicidios con arma de fuego, 12 meses",
    "fuego_36": "homicidios con arma de fuego, 36 meses",
    "delinc_12": "homicidios por delincuencia común, 12 meses",
    "delinc_36": "homicidios por delincuencia común, 36 meses",
    "intrafam_36": "homicidios por violencia intrafamiliar, 36 meses",
}
VARS_V2 = list(V.VARIABLES)
VARS_V2_TASA = list(V.VARIABLES_TASA)
VARS_V3 = VARS_V2 + TIPO
VARS_V3_TASA = VARS_V2_TASA + TIPO
# en el BYM el efecto propio del circuito reemplaza al clúster, y la población es exposición
VARS_BYM_V2 = [v for v in VARS_V2_TASA if v != "cluster"]
VARS_BYM_V3 = VARS_BYM_V2 + TIPO

GRILLA_TASA = [dict(alpha=a) for a in (0.001, 0.01, 0.1, 1.0)]
GRILLA_BYM = [dict(tau=t, rho=r) for t in (0.3, 1.0, 3.0, 10.0) for r in (0.5, 0.9)]


# ===========================================================================
# Datos
# ===========================================================================
def paneles(codigos: list[str]) -> dict[str, pd.DataFrame]:
    """
    Registros por circuito y mes desde 2017-01: homicidios, desaparecidas y tres
    subconjuntos de homicidios (arma de fuego, delincuencia, intrafamiliar).
    Detenidos y armas se cargan solo para el catálogo que da el código a desaparecidas.
    """
    datos = {}
    for clave in circuitos.COLUMNAS:
        territorio = circuitos.cargar(clave)
        archivos = sorted(config.DIR_INTERIM.glob(f"{clave}__*.parquet"))
        extra_cols = [M.FECHAS[clave], M.CANTONES[clave]]
        if clave == "homicidios":
            extra_cols += ["arma", "presunta_motivacion"]
        extra = pd.concat([leer_parquet(a, extra_cols) for a in archivos], ignore_index=True)
        territorio["fecha"] = extra[M.FECHAS[clave]].to_numpy()
        territorio["canton"] = extra[M.CANTONES[clave]].astype(str).str.strip().str.upper().to_numpy()
        if clave == "homicidios":
            territorio["arma"] = extra["arma"].astype(str).str.strip().str.upper().to_numpy()
            territorio["motivo"] = extra["presunta_motivacion"].astype(str).str.strip().str.upper().to_numpy()
        datos[clave] = territorio
    todo = circuitos.asignar_codigos(datos)
    todo = todo[(todo["canton"] == "QUITO") & todo["codigo_circuito"].isin(codigos)]
    todo = todo[(todo["fecha"] >= INICIO_HISTORIA.start_time) & (todo["fecha"] <= M.M_FIN.end_time)]
    meses = pd.period_range(INICIO_HISTORIA, M.M_FIN, freq="M")

    def panel(d):
        return pd.crosstab(d["codigo_circuito"], d["fecha"].dt.to_period("M")) \
                 .reindex(index=codigos, columns=meses, fill_value=0)

    hom = todo[todo["dataset"] == "homicidios"]
    return {"homicidios": panel(hom),
            "desaparecidas": panel(todo[todo["dataset"] == "desaparecidas"]),
            "fuego": panel(hom[hom["arma"].isin(FUEGO)]),
            "delincuencia": panel(hom[hom["motivo"].isin(DELINCUENCIA)]),
            "intrafamiliar": panel(hom[hom["motivo"].isin(INTRAFAMILIAR)])}


def segmentar(P: dict[str, pd.DataFrame], ventana: str = "corta"):
    """K-means de la etapa 1 (homicidios y desaparecidas) sobre una ventana de 36 meses."""
    a, b = VENTANA_CLUSTER[ventana]
    meses = [m for m in P["homicidios"].columns if a <= m <= b]
    h = P["homicidios"][meses]
    perfil = pd.DataFrame({f"log_{c}": np.log1p(P[c][meses].sum(axis=1))
                           for c in ("homicidios", "desaparecidas")})
    perfil["meses_con_homicidio"] = (h > 0).mean(axis=1)
    ultimo = h[[m for m in meses if m.year == b.year]].sum(axis=1)
    previo = h[[m for m in meses if m.year < b.year]].sum(axis=1) / 2
    perfil["tendencia"] = np.log((ultimo + 1) / (previo + 1))
    X = StandardScaler().fit_transform(perfil)
    filas, mejor = [], None
    for k in range(3, 9):
        km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
        sil = silhouette_score(X, km.labels_)
        filas.append({"k": k, "silueta": round(sil, 4),
                      "davies_bouldin": round(davies_bouldin_score(X, km.labels_), 4)})
        if mejor is None or sil > mejor[0]:
            mejor = (sil, k, km.labels_)
    _, k, etiquetas = mejor
    orden = perfil.assign(c=etiquetas).groupby("c")["log_homicidios"].mean().rank().astype(int)
    return pd.Series(etiquetas, index=perfil.index).map(orden), \
        pd.DataFrame(filas).assign(elegido=lambda t: t["k"] == k)


def tabla(P, W, cluster, estructura, horizonte: int = 1) -> pd.DataFrame:
    """
    Una fila por circuito y mes de origen t (desde 2019-12), con variables hasta t.
    Objetivo: homicidios de t+1 a t+horizonte; y = 1 si hay al menos uno.
    """
    H = P["homicidios"]

    def suma(clave, k):
        return P[clave].T.rolling(k, min_periods=k).sum().T

    h = {k: suma("homicidios", k) for k in (1, 3, 12, 36)}
    des = {k: suma("desaparecidas", k) for k in (3, 12)}
    tipo = {"fuego_12": suma("fuego", 12), "fuego_36": suma("fuego", 36),
            "delinc_12": suma("delincuencia", 12), "delinc_36": suma("delincuencia", 36),
            "intrafam_36": suma("intrafamiliar", 36)}
    vec = {k: pd.DataFrame(W @ h[k].fillna(0).values, index=H.index, columns=H.columns)
           for k in (3, 12, 36)}
    quito1, quito12 = H.sum(axis=0), H.sum(axis=0).rolling(12).sum()
    futuro = H.T.rolling(horizonte, min_periods=horizonte).sum().T   # columna s = suma de s-h+1..s

    sin = np.zeros(H.shape)
    ultimo = np.full(H.shape[0], -10_000)
    for j in range(H.shape[1]):
        ultimo = np.where(H.values[:, j] > 0, j, ultimo)
        sin[:, j] = np.minimum(j - ultimo, 36)
    sin = pd.DataFrame(sin, index=H.index, columns=H.columns)

    desventaja = V.indice_desventaja(estructura)
    filas = []
    for t in [m for m in H.columns if INICIO_LARGO - 1 <= m <= M.M_FIN]:
        fin = t + horizonte
        hay = fin <= M.M_FIN
        d = pd.DataFrame({
            "circuito": H.index, "origen": t, "objetivo": t + 1, "objetivo_fin": fin,
            "h_1": h[1][t], "h_2_3": h[3][t] - h[1][t], "h_4_12": h[12][t] - h[3][t],
            "h_13_36": h[36][t] - h[12][t], "h_12": h[12][t], "h_36": h[36][t],
            "meses_sin_homicidio": sin[t],
            "vec_h_3": vec[3][t], "vec_h_12": vec[12][t], "vec_h_36": vec[36][t],
            "des_3": des[3][t], "des_12": des[12][t],
            **{v: tipo[v][t] for v in TIPO},
            "quito_h_1": quito1[t], "quito_h_12": quito12[t],
            # estacionalidad del primer mes objetivo
            "mes_sen": np.sin(2 * np.pi * (t + 1).month / 12),
            "mes_cos": np.cos(2 * np.pi * (t + 1).month / 12),
            "cluster": cluster.reindex(H.index).to_numpy(),
            "homicidios_objetivo": futuro[fin] if hay else np.nan,
        })
        filas.append(d)
    t = pd.concat(filas, ignore_index=True)
    t["y"] = (t["homicidios_objetivo"] > 0).astype(float).where(t["homicidios_objetivo"].notna())
    cen = estructura[[c for c in V.GRUPOS["censo"] if c != "cen_desventaja"]].join(desventaja)
    t = t.join(cen, on="circuito")
    if t[VARS_V3].isna().any().any():
        raise SystemExit("Hay variables vacías en la tabla v3")
    return t


def tramo(t: pd.DataFrame, a: pd.Period, b: pd.Period) -> pd.DataFrame:
    """Filas cuyo horizonte completo (objetivo a objetivo_fin) cae dentro de [a, b]."""
    return t[(t["objetivo"] >= a) & (t["objetivo_fin"] <= b)]


# ===========================================================================
# Modelo jerárquico bayesiano espacial (BYM)
# ===========================================================================
class PoissonBYM:
    """
    log λ_i = log(población_i / 10.000) + β0 + x_i·β + u_c(i)

    u ~ Normal(0, Q⁻¹), con Q = tau · [rho · L + (1 − rho) · I]
      L = D − A, el laplaciano del grafo de vecindad (componente espacial, ICAR)
      I = identidad (componente no estructurada)
    β ~ Normal(0, 1) sobre variables estandarizadas.

    Se estima el máximo a posteriori con L-BFGS. La aproximación de Laplace (inversa
    del hessiano en el óptimo) da la incertidumbre del efecto de cada circuito.
    tau alto = efectos más chicos y suaves; rho cerca de 1 = más peso a los vecinos.
    """

    def __init__(self, adyacencia: np.ndarray, codigos: list[str], tau: float = 1.0,
                 rho: float = 0.9, lam_beta: float = 1.0):
        A = (adyacencia > 0).astype(float)
        L = np.diag(A.sum(axis=1)) - A
        self.Q = tau * (rho * L + (1 - rho) * np.eye(len(A)))
        self.codigos = list(codigos)
        self.lam_beta = lam_beta

    def _partes(self, theta, p):
        return theta[0], theta[1:1 + p], theta[1 + p:]

    def fit(self, X: np.ndarray, y: np.ndarray, offset: np.ndarray, idx: np.ndarray):
        self.escala = StandardScaler().fit(X)
        Z = self.escala.transform(X)
        n, p = Z.shape
        k = len(self.codigos)

        def objetivo(theta):
            b0, b, u = self._partes(theta, p)
            eta = offset + b0 + Z @ b + u[idx]
            lam = np.exp(eta)
            g = lam - y
            f = (lam - y * eta).sum() + 0.5 * u @ self.Q @ u + 0.5 * self.lam_beta * b @ b
            grad = np.concatenate([[g.sum()], Z.T @ g + self.lam_beta * b,
                                   np.bincount(idx, weights=g, minlength=k) + self.Q @ u])
            return f, grad

        theta0 = np.zeros(1 + p + k)
        theta0[0] = np.log(max(y.sum(), 1) / np.exp(offset).sum())
        r = minimize(objetivo, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
        self.b0, self.beta, self.u = self._partes(r.x, p)
        # aproximación de Laplace: covarianza = inversa del hessiano en el óptimo
        lam = np.exp(offset + self.b0 + Z @ self.beta + self.u[idx])
        J = np.hstack([np.ones((n, 1)), Z, np.eye(k)[idx]])
        Hm = J.T @ (J * lam[:, None])
        Hm[1:1 + p, 1:1 + p] += self.lam_beta * np.eye(p)
        Hm[1 + p:, 1 + p:] += self.Q
        cov = np.linalg.pinv(Hm)
        self.sd_u = np.sqrt(np.clip(np.diag(cov)[1 + p:], 0, None))
        self.sd_beta = np.sqrt(np.clip(np.diag(cov)[1:1 + p], 0, None))
        return self

    def log_lambda(self, X, offset, idx) -> np.ndarray:
        return offset + self.b0 + self.escala.transform(X) @ self.beta + self.u[idx]

    def efectos_circuito(self) -> pd.DataFrame:
        """Efecto propio de cada circuito (escala log de la tasa) con intervalo del 95 %."""
        return pd.DataFrame({"efecto": self.u, "ic95_inf": self.u - 1.96 * self.sd_u,
                             "ic95_sup": self.u + 1.96 * self.sd_u,
                             "razón de tasas": np.exp(self.u)}, index=self.codigos)


class Contexto:
    """Lo que el BYM necesita y no viene en la tabla: vecindad y orden de los circuitos."""
    W: np.ndarray = None
    codigos: list[str] = None


def _x_bym(d: pd.DataFrame, columnas: list[str]):
    X = M._x_logit(d, columnas).to_numpy(dtype=float)
    offset = np.log(V._exposicion(d))
    idx = pd.Categorical(d["circuito"], categories=Contexto.codigos).codes
    return X, offset, idx


def ajustar(tipo: str, params: dict, d: pd.DataFrame, columnas: list[str]):
    if tipo != "bym":
        return V.ajustar(tipo, params, d, columnas)
    X, offset, idx = _x_bym(d, columnas)
    m = PoissonBYM(Contexto.W, Contexto.codigos, **params)
    return m.fit(X, d["homicidios_objetivo"].to_numpy(dtype=float), offset, idx)


def predecir(tipo: str, modelo, d: pd.DataFrame, columnas: list[str]) -> np.ndarray:
    if tipo != "bym":
        return V.predecir(tipo, modelo, d, columnas)
    X, offset, idx = _x_bym(d, columnas)
    return 1 - np.exp(-np.exp(modelo.log_lambda(X, offset, idx)))


def contribuciones(tipo: str, modelo, d: pd.DataFrame, columnas: list[str]):
    if tipo != "bym":
        return V.contribuciones(tipo, modelo, d, columnas)
    X, _, idx = _x_bym(d, columnas)
    Z = modelo.escala.transform(X)
    nombres = list(M._x_logit(d.head(1), columnas).columns) + ["efecto_circuito"]
    return np.column_stack([Z * modelo.beta, modelo.u[idx]]), nombres


# ===========================================================================
# Evaluación
# ===========================================================================
def evaluar(t: pd.DataFrame, specs: dict, km2: pd.Series, desde_entrenamiento: pd.Period,
            movil_desde: pd.Period = M.INICIO_MOVIL, rotulo: str = "") -> dict:
    """
    Selección con la validación 2025, prueba enero-agosto de 2026 (reentrenando con
    todo lo anterior) y origen móvil. Las filas de entrenamiento nunca se solapan con
    el mes (o la ventana) que se predice.
    """
    a_val, b_val = pd.Period("2025-01", "M"), pd.Period("2025-12", "M")
    a_pru = pd.Period("2026-01", "M")
    ent = tramo(t, desde_entrenamiento, a_val - 1)
    val = tramo(t, a_val, b_val)
    elegidos, sel = {}, []
    for nombre, (tipo, grilla, cols) in specs.items():
        mejor = None
        for params in grilla:
            m = ajustar(tipo, params, ent, cols)
            r = M.resumen_metricas(val.assign(p=predecir(tipo, m, val, cols)), "p", km2, True)
            if mejor is None or (r["captura_top10"], r["pr_auc"]) > mejor[0]:
                mejor = ((r["captura_top10"], r["pr_auc"]), params)
        elegidos[nombre] = mejor[1]
        sel.append({"experimento": rotulo, "modelo": nombre, "captura_val": mejor[0][0],
                    "hiperparámetros": mejor[1]})
        log.info("  %-8s %-14s validación %.1f %%", rotulo, nombre, 100 * mejor[0][0])

    pru = tramo(t, a_pru, M.M_FIN).copy()
    pru["base_36m"] = pru["h_36"]
    modelos = {}
    for nombre, (tipo, _, cols) in specs.items():
        modelos[nombre] = ajustar(tipo, elegidos[nombre], tramo(t, desde_entrenamiento, a_pru - 1), cols)
        pru[nombre] = predecir(tipo, modelos[nombre], pru, cols)
    mensual = pd.concat([M.metricas_mensuales(pru, c, km2).assign(modelo=c)
                         for c in ["base_36m", *specs]])

    etiquetados = t[t["y"].notna()]
    partes = []
    for mes in pd.period_range(movil_desde, M.M_FIN, freq="M"):
        te = etiquetados[etiquetados["objetivo"] == mes].copy()
        if te.empty:
            continue
        tr = etiquetados[(etiquetados["objetivo"] >= desde_entrenamiento)
                         & (etiquetados["objetivo_fin"] < mes)]
        te["base_36m"] = te["h_36"]
        for nombre, (tipo, _, cols) in specs.items():
            te[nombre] = predecir(tipo, ajustar(tipo, elegidos[nombre], tr, cols), te, cols)
        for c in ["base_36m", *specs]:
            partes.append(M.metricas_mensuales(te, c, km2).assign(modelo=c))
    movil = pd.concat(partes)
    return {"seleccion": pd.DataFrame(sel), "elegidos": elegidos, "modelos": modelos,
            "prueba": pru, "mensual_prueba": mensual, "movil": movil, "specs": specs}


def comparar_bloques(mensual: pd.DataFrame, modelo: str, base: str = "base_36m",
                     bloque: int = 3, n: int = 10_000) -> dict:
    """
    Diferencia de captura frente a la base con bootstrap de bloques móviles: con el
    horizonte de 3 meses las ventanas de meses vecinos se solapan y no son
    independientes, así que se remuestrean bloques de meses consecutivos.
    """
    a = mensual[mensual["modelo"] == modelo].set_index("objetivo")["captura"]
    b = mensual[mensual["modelo"] == base].set_index("objetivo")["captura"]
    dif = (a - b).dropna().sort_index().to_numpy()
    k = len(dif)
    rng = np.random.default_rng(0)
    inicios = np.arange(k - bloque + 1)
    reps = int(np.ceil(k / bloque))
    medias = [np.concatenate([dif[s:s + bloque] for s in rng.choice(inicios, reps)])[:k].mean()
              for _ in range(n)]
    return {"modelo": modelo, "meses": k, "diferencia_media_pp": 100 * dif.mean(),
            "ic95_inf_pp": 100 * np.percentile(medias, 2.5),
            "ic95_sup_pp": 100 * np.percentile(medias, 97.5),
            "meses_mejor": int((dif > 0).sum())}
