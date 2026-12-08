"""
Prototipo del modelo de riesgo territorial (circuito × mes, Quito).

Variable objetivo: Y(c, t+1) = 1 si el circuito c registra al menos un
homicidio intencional en el mes t+1 (opción A del Paso 2 del plan). Todas las
variables se calculan con información hasta el mes t.

Etapas
  0. Líneas base: azar, homicidios del mes anterior, de los últimos 12 y de los
     últimos 36 meses (la exigente, contra la que se formula la hipótesis).
  1. Segmentación: K-means sobre el perfil de cada circuito en la ventana de
     antecedentes 2020-2022 (no usa el período evaluado). El clúster entra
     como variable.
  2. Modelos: regresión logística regularizada, regresión de Poisson sobre el
     número de homicidios (P(al menos uno) = 1 - e^-lambda), LightGBM y una
     red neuronal (perceptrón multicapa, promedio de 5 semillas).
     LightGBM se entrena también sin las variables de actuación policial
     (detenidos y armas) para ver si el modelo depende de dónde actúa la
     Policía (observación 2). "Poisson + base 36 meses" promedia, dentro de
     cada mes, los rangos del Poisson y de la base, con peso 0,5 fijado de
     antemano.
  3. Evaluación: partición D1.c (entrenamiento con objetivos 2023-2024,
     selección de hiperparámetros con 2025, prueba enero-agosto de 2026, con
     el modelo reentrenado en 2023-2025) y origen móvil (cada mes de enero de
     2025 a agosto de 2026 se predice con un modelo entrenado solo con los
     meses anteriores).
  4. Priorización: ranking de circuitos para septiembre de 2026 con categorías
     de riesgo y las variables que más pesan en cada circuito.

Métrica principal: parte de los homicidios del mes que cae en los 9 circuitos
priorizados (10 % de 92), con los empates repartidos en proporción (la misma
regla que src.evidencia_periodo). También: precisión@9, PAI por área, PR-AUC,
ROC-AUC y Brier.

Limitaciones del prototipo:
  - Los hiperparámetros se eligen con 2025, así que los meses de 2025 del
    origen móvil no son del todo independientes; los de 2026 sí lo son.
  - La vecindad entre circuitos sale de los polígonos reconstruidos por
    src.mapa_quito (no hay cartografía oficial de circuitos).
  - Desaparecidas recibe el código de subcircuito por nombre (src.circuitos).

Uso:
    python -m src.modelado

Salidas: reports/modelo/
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon as Parche
from scipy.stats import wilcoxon
from shapely.geometry import shape
from sklearn.cluster import KMeans
from scipy.stats import rankdata
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             davies_bouldin_score, roc_auc_score, silhouette_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import censo, circuitos, config, viz
from .evidencia_periodo import pct
from .lector import leer_parquet

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("modelado")
warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
warnings.filterwarnings("ignore", category=ConvergenceWarning)

SALIDA = config.DIR_REPORTES / "modelo"
GEO = config.RAIZ / "data" / "processed"
FUENTE = "Fuente: Ministerio del Interior · datosabiertos.gob.ec · elaboración propia"

FECHAS = {"homicidios": "fecha_infraccion", "detenidos": "fecha_detencion_aprehension",
          "desaparecidas": "fecha_desaparicion", "armas": "fecha_evento"}
CANTONES = {"homicidios": "canton", "detenidos": "nombre_canton",
            "desaparecidas": "canton", "armas": "nombre_canton"}

M_ANT = pd.Period(config.INICIO_ANTECEDENTES, "M")
M_INI = pd.Period(config.INICIO_ESTUDIO, "M")
M_FIN = pd.Period(config.FIN_ESTUDIO, "M")
TRAMOS = {"entrenamiento": (M_INI, pd.Period("2024-12", "M")),
          "validacion": (pd.Period("2025-01", "M"), pd.Period("2025-12", "M")),
          "prueba": (pd.Period("2026-01", "M"), M_FIN)}
INICIO_MOVIL = pd.Period("2025-01", "M")
TOP = 0.10

GRUPOS = {
    "historia": ["h_1", "h_3", "h_6", "h_12", "h_36", "meses_sin_homicidio"],
    "espacial": ["vec_h_3", "vec_h_12"],
    "ocurrencia": ["des_3", "des_12"],
    "actuacion": ["det_3", "det_12", "arm_3", "arm_12"],
    "contexto": ["quito_h_1", "quito_h_12", "mes_sen", "mes_cos"],
    "cluster": ["cluster"],
}
TODAS = [v for g in GRUPOS.values() for v in g]
SIN_ACTUACION = [v for v in TODAS if v not in GRUPOS["actuacion"]]
# variables estructurales del Censo 2022 (src/censo.py): fijas en el tiempo,
# explican diferencias entre circuitos; entran en especificaciones aparte
GRUPOS["censo"] = list(censo.VARIABLES)
CENSO = GRUPOS["censo"]
CON_CENSO = TODAS + CENSO
CON_CENSO_SIN_ACTUACION = SIN_ACTUACION + CENSO

GRILLA_LGBM = [dict(n_estimators=n, learning_rate=0.03, num_leaves=hojas,
                    min_child_samples=mcs, class_weight=cw)
               for n in (200, 500) for hojas in (7, 15) for mcs in (20, 60)
               for cw in (None, "balanced")]
GRILLA_LOGIT = [dict(C=c, class_weight=cw) for c in (0.01, 0.1, 1.0)
                for cw in (None, "balanced")]
GRILLA_POISSON = [dict(alpha=a) for a in (0.01, 0.1, 1.0)]
GRILLA_MLP = [dict(capas=c, alpha=a) for c in ((16,), (32, 16)) for a in (0.001, 0.01, 0.1)]
SEMILLAS_MLP = 5        # la red se entrena con 5 semillas y se promedia
# misma red en PyTorch (src/red_gpu.py), para entrenarla en la GPU; alpha es el
# weight_decay de Adam, en otra escala que el alpha de scikit-learn
GRILLA_MLP_GPU = [dict(capas=c, alpha=a) for c in ((16,), (32, 16)) for a in (1e-5, 1e-4, 1e-3)]
PESO_COMBINADO = 0.5     # fijado de antemano, no se ajusta

# modelos que compiten por priorizar (las ablaciones solo sirven para comparar)
CANDIDATOS = ("logit", "poisson", "lgbm", "mlp",
              "logit_censo", "poisson_censo", "lgbm_censo", "mlp_censo")
ETIQUETAS = {"base_azar": "Al azar", "base_mes": "Base: mes anterior",
             "base_12m": "Base: 12 meses", "base_36m": "Base: 36 meses",
             "logit": "Regresión logística", "poisson": "Poisson (conteos)",
             "poisson_mas_base": "Poisson + base 36 meses",
             "lgbm": "LightGBM", "mlp": "Red neuronal (MLP)",
             "mlp_sin_actuacion": "Red neuronal sin actuación policial",
             "lgbm_sin_actuacion": "LightGBM sin actuación policial",
             "lgbm_solo_historia": "LightGBM solo historia",
             "logit_censo": "Logística + censo", "poisson_censo": "Poisson + censo",
             "lgbm_censo": "LightGBM + censo", "mlp_censo": "Red neuronal + censo",
             "poisson_censo_sin_actuacion": "Poisson + censo sin actuación",
             "poisson_solo_censo": "Poisson solo censo"}


def especificaciones_censo() -> dict[str, tuple]:
    """Los mismos modelos con las variables del censo, más dos ablaciones."""
    return {"logit_censo": ("logit", GRILLA_LOGIT, CON_CENSO),
            "poisson_censo": ("poisson", GRILLA_POISSON, CON_CENSO),
            "lgbm_censo": ("lgbm", GRILLA_LGBM, CON_CENSO),
            "mlp_censo": ("mlp", GRILLA_MLP, CON_CENSO),
            # ¿se sostiene sin saber dónde actúa la Policía? (observación 2)
            "poisson_censo_sin_actuacion": ("poisson", GRILLA_POISSON, CON_CENSO_SIN_ACTUACION),
            # solo estructura del territorio, sin historia (enfoque de Lamari et al., 2020)
            "poisson_solo_censo": ("poisson", GRILLA_POISSON, CENSO + ["mes_sen", "mes_cos"])}


# ===========================================================================
# Datos: paneles circuito × mes
# ===========================================================================
def universo() -> tuple[list[str], dict, pd.Series, pd.Series]:
    """Circuitos de la cartografía reconstruida, sus polígonos, nombres y km²."""
    g = json.loads((GEO / "quito_circuitos.geojson").read_text(encoding="utf-8"))
    poligonos = {f["properties"]["codigo"]: shape(f["geometry"]) for f in g["features"]}
    nombres = pd.Series({f["properties"]["codigo"]: f["properties"]["nombre"]
                         for f in g["features"]})
    s = json.loads((GEO / "quito_subcircuitos.geojson").read_text(encoding="utf-8"))
    km2 = (pd.Series({f["properties"]["codigo"]: f["properties"]["km2"] for f in s["features"]})
           .groupby(lambda c: c[:8]).sum())
    return sorted(poligonos), poligonos, nombres, km2


def vecindad(codigos: list[str], poligonos: dict) -> np.ndarray:
    """Matriz de vecinos normalizada por filas (comparten borde, con 50 m de tolerancia)."""
    n = len(codigos)
    W = np.zeros((n, n))
    geoms = [poligonos[c].buffer(0.0005) for c in codigos]
    for i in range(n):
        for j in range(i + 1, n):
            if geoms[i].intersects(geoms[j]):
                W[i, j] = W[j, i] = 1
    filas = W.sum(axis=1, keepdims=True)
    return np.divide(W, filas, out=np.zeros_like(W), where=filas > 0)


def paneles(codigos: list[str]) -> dict[str, pd.DataFrame]:
    """Registros por circuito y mes (2020-01 a 2026-08) de cada operación en Quito."""
    datos = {}
    for clave in circuitos.COLUMNAS:
        territorio = circuitos.cargar(clave)
        archivos = sorted(config.DIR_INTERIM.glob(f"{clave}__*.parquet"))
        extra = pd.concat([leer_parquet(a, [FECHAS[clave], CANTONES[clave]]) for a in archivos],
                          ignore_index=True)
        territorio["fecha"] = extra[FECHAS[clave]].to_numpy()
        territorio["canton"] = extra[CANTONES[clave]].astype(str).str.strip().str.upper().to_numpy()
        datos[clave] = territorio
    todo = circuitos.asignar_codigos(datos)
    todo = todo[(todo["canton"] == "QUITO") & todo["codigo_circuito"].isin(codigos)]
    meses = pd.period_range(M_ANT, M_FIN, freq="M")
    salida = {}
    for clave in circuitos.COLUMNAS:
        d = todo[todo["dataset"] == clave]
        d = d[(d["fecha"] >= M_ANT.start_time) & (d["fecha"] <= M_FIN.end_time)]
        salida[clave] = pd.crosstab(d["codigo_circuito"], d["fecha"].dt.to_period("M")) \
            .reindex(index=codigos, columns=meses, fill_value=0)
        log.info("  %-14s %s registros en Quito (2020-01 a %s)", clave,
                 f"{int(salida[clave].values.sum()):,}".replace(",", "."), M_FIN)
    return salida


# ===========================================================================
# Segmentación (etapa 1)
# ===========================================================================
def segmentar(P: dict[str, pd.DataFrame]) -> tuple[pd.Series, pd.DataFrame]:
    """K-means sobre el perfil 2020-2022 de cada circuito; k por silueta (3 a 8)."""
    ant = [m for m in P["homicidios"].columns if m < M_INI]
    h = P["homicidios"][ant]
    perfil = pd.DataFrame({
        f"log_{c}": np.log1p(P[c][ant].sum(axis=1)) for c in P
    })
    perfil["meses_con_homicidio"] = (h > 0).mean(axis=1)
    a2022 = h[[m for m in ant if m.year == 2022]].sum(axis=1)
    a2021 = h[[m for m in ant if m.year < 2022]].sum(axis=1) / 2
    perfil["tendencia_2022"] = np.log((a2022 + 1) / (a2021 + 1))
    X = StandardScaler().fit_transform(perfil)
    filas, mejor = [], None
    for k in range(3, 9):
        km = KMeans(n_clusters=k, n_init=50, random_state=0).fit(X)
        sil, db = silhouette_score(X, km.labels_), davies_bouldin_score(X, km.labels_)
        filas.append({"k": k, "silueta": round(sil, 4), "davies_bouldin": round(db, 4)})
        if mejor is None or sil > mejor[0]:
            mejor = (sil, k, km.labels_)
    _, k, etiquetas = mejor
    # numerar los clústeres de menor a mayor violencia homicida
    orden = perfil.assign(c=etiquetas).groupby("c")["log_homicidios"].mean().rank().astype(int)
    cluster = pd.Series(etiquetas, index=perfil.index).map(orden)
    log.info("  segmentación: k = %d (silueta %.3f)", k, mejor[0])
    return cluster, pd.DataFrame(filas).assign(elegido=lambda t: t["k"] == k)


# ===========================================================================
# Variables (etapa 2)
# ===========================================================================
def tabla_modelo(P: dict[str, pd.DataFrame], W: np.ndarray, cluster: pd.Series,
                 estructura: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Una fila por circuito y mes de origen t, con variables hasta t y objetivo en t+1.
    'estructura' (censo.cargar) agrega las variables del censo, iguales en todos los meses.
    """
    H = P["homicidios"]

    def suma(clave, k):
        return P[clave].T.rolling(k, min_periods=k).sum().T

    h = {k: suma("homicidios", k) for k in (1, 3, 6, 12, 36)}
    otros = {(c, k): suma(c, k) for c in ("desaparecidas", "detenidos", "armas") for k in (3, 12)}
    vec = {k: pd.DataFrame(W @ h[k].fillna(0).values, index=H.index, columns=H.columns)
           for k in (3, 12)}
    quito1, quito12 = H.sum(axis=0), H.sum(axis=0).rolling(12).sum()

    # meses desde el último homicidio (hasta t, con tope de 36)
    sin = np.zeros(H.shape)
    ultimo = np.full(H.shape[0], -10_000)
    for j in range(H.shape[1]):
        ultimo = np.where(H.values[:, j] > 0, j, ultimo)
        sin[:, j] = np.minimum(j - ultimo, 36)
    sin = pd.DataFrame(sin, index=H.index, columns=H.columns)

    origenes = [m for m in H.columns if M_INI - 1 <= m <= M_FIN]
    filas = []
    for t in origenes:
        objetivo = t + 1
        hay = objetivo <= M_FIN
        d = pd.DataFrame({
            "circuito": H.index, "origen": t, "objetivo": objetivo,
            "h_1": h[1][t], "h_3": h[3][t], "h_6": h[6][t], "h_12": h[12][t], "h_36": h[36][t],
            "meses_sin_homicidio": sin[t],
            "vec_h_3": vec[3][t], "vec_h_12": vec[12][t],
            "des_3": otros[("desaparecidas", 3)][t], "des_12": otros[("desaparecidas", 12)][t],
            "det_3": otros[("detenidos", 3)][t], "det_12": otros[("detenidos", 12)][t],
            "arm_3": otros[("armas", 3)][t], "arm_12": otros[("armas", 12)][t],
            "quito_h_1": quito1[t], "quito_h_12": quito12[t],
            "mes_sen": np.sin(2 * np.pi * objetivo.month / 12),
            "mes_cos": np.cos(2 * np.pi * objetivo.month / 12),
            "cluster": cluster.reindex(H.index).to_numpy(),
            "homicidios_objetivo": H[objetivo] if hay else np.nan,
        })
        filas.append(d)
    t = pd.concat(filas, ignore_index=True)
    t["y"] = (t["homicidios_objetivo"] > 0).astype(float).where(t["homicidios_objetivo"].notna())
    if t[TODAS].isna().any().any():
        raise SystemExit("Hay variables vacías: la ventana de antecedentes no alcanza")
    if estructura is not None:
        t = t.join(estructura[CENSO], on="circuito")
        if t[CENSO].isna().any().any():
            raise SystemExit("Hay circuitos sin variables del censo")
    return t


def tramo(t: pd.DataFrame, nombre: str) -> pd.DataFrame:
    a, b = TRAMOS[nombre]
    return t[(t["objetivo"] >= a) & (t["objetivo"] <= b)]


# ===========================================================================
# Modelos
# ===========================================================================
def _x_logit(d: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    X = d[[c for c in columnas if c != "cluster"]].copy()
    # el censo ya viene en proporciones o logaritmos (src/censo.py)
    conteos = [c for c in X.columns if not c.startswith(("mes_", "cen_"))]
    X[conteos] = np.log1p(X[conteos])
    if "cluster" in columnas:
        X = X.join(pd.get_dummies(d["cluster"], prefix="cl", dtype=float))
    return X


class RedNeuronal:
    """
    Perceptrón multicapa (sklearn) sobre las variables estandarizadas. Se
    entrenan varias redes con semillas distintas y se promedian sus
    probabilidades: con unas 3.000 filas, una sola red varía mucho según la
    inicialización. Sin early_stopping, porque su validación interna es un
    corte al azar que mezclaría meses del pasado con meses del futuro.
    """

    def __init__(self, capas=(16,), alpha=0.01, semillas: int = SEMILLAS_MLP):
        self.escala = StandardScaler()
        self.redes = [MLPClassifier(hidden_layer_sizes=capas, alpha=alpha, activation="relu",
                                    learning_rate_init=0.001, max_iter=400, random_state=s)
                      for s in range(semillas)]

    def fit(self, X, y):
        Z = self.escala.fit_transform(X)
        for red in self.redes:
            red.fit(Z, y)
        return self

    def proba_escalada(self, Z) -> np.ndarray:
        return np.mean([red.predict_proba(Z)[:, 1] for red in self.redes], axis=0)

    def predict_proba(self, X) -> np.ndarray:
        p = self.proba_escalada(self.escala.transform(X))
        return np.column_stack([1 - p, p])


def ajustar(tipo: str, params: dict, d: pd.DataFrame, columnas: list[str]):
    if tipo == "lgbm":
        m = lgb.LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               reg_lambda=1.0, random_state=0, deterministic=True,
                               n_jobs=1, verbose=-1, **params)
        return m.fit(d[columnas], d["y"].astype(int), categorical_feature=
                     ["cluster"] if "cluster" in columnas else "auto")
    X = _x_logit(d, columnas)
    if tipo in ("mlp", "mlp_gpu"):
        if tipo == "mlp_gpu":
            from .red_gpu import RedNeuronalTorch            # PyTorch es opcional
            m = RedNeuronalTorch(**params)
        else:
            m = RedNeuronal(**params)
        m.fit(X.to_numpy(), d["y"].astype(int).to_numpy())
        m.columnas_ = list(X.columns)
        return m
    if tipo == "poisson":
        # modela el número de homicidios; P(al menos uno) = 1 - exp(-lambda)
        m = make_pipeline(StandardScaler(), PoissonRegressor(max_iter=3000, **params))
        m.fit(X, d["homicidios_objetivo"])
    else:
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, **params))
        m.fit(X, d["y"].astype(int))
    m.columnas_ = list(X.columns)
    return m


def predecir(tipo: str, modelo, d: pd.DataFrame, columnas: list[str]) -> np.ndarray:
    if tipo == "lgbm":
        return modelo.predict_proba(d[columnas])[:, 1]
    X = _x_logit(d, columnas).reindex(columns=modelo.columnas_, fill_value=0.0)
    if tipo == "poisson":
        return 1 - np.exp(-modelo.predict(X))
    if tipo in ("mlp", "mlp_gpu"):
        return modelo.predict_proba(X.to_numpy())[:, 1]
    return modelo.predict_proba(X)[:, 1]


def contribuciones(tipo: str, modelo, d: pd.DataFrame, columnas: list[str]
                   ) -> tuple[np.ndarray, list[str]]:
    """Aporte de cada variable a la predicción de cada fila (escala log-odds o log-lambda)."""
    if tipo == "lgbm":
        return modelo.booster_.predict(d[columnas], pred_contrib=True)[:, :-1], list(columnas)
    X = _x_logit(d, columnas).reindex(columns=modelo.columnas_, fill_value=0.0)
    if tipo in ("mlp", "mlp_gpu"):
        # oclusión: cuánto baja el log-odds si la variable vuelve a su media
        Z = modelo.escala.transform(X.to_numpy())
        logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))  # noqa: E731
        base = logit(modelo.proba_escalada(Z))
        aportes = np.zeros_like(Z)
        for j in range(Z.shape[1]):
            Zj = Z.copy()
            Zj[:, j] = 0.0
            aportes[:, j] = base - logit(modelo.proba_escalada(Zj))
        return aportes, list(modelo.columnas_)
    z = modelo[0].transform(X)
    return z * modelo[-1].coef_.ravel(), list(modelo.columnas_)


def grupo_de(variable: str) -> str:
    if variable.startswith("cl_"):
        return "cluster"
    return next(g for g, vs in GRUPOS.items() if variable in vs)


def combinar(d: pd.DataFrame, col: str, peso: float = PESO_COMBINADO) -> np.ndarray:
    """Promedio de rangos, dentro de cada mes, entre un modelo y la base de 36 meses."""
    salida = np.zeros(len(d))
    for idx in d.groupby("objetivo").indices.values():
        a = rankdata(d[col].to_numpy()[idx]) / len(idx)
        b = rankdata(d["h_36"].to_numpy()[idx]) / len(idx)
        salida[idx] = peso * a + (1 - peso) * b
    return salida


# ===========================================================================
# Métricas
# ===========================================================================
def esperado_top(score: np.ndarray, valor: np.ndarray, k: int) -> float:
    """Suma esperada de 'valor' en los k primeros por score, empates al azar."""
    orden = np.sort(score)[::-1]
    umbral = orden[k - 1]
    arriba, empate = score > umbral, score == umbral
    huecos = k - arriba.sum()
    return float(valor[arriba].sum() + huecos / empate.sum() * valor[empate].sum())


def metricas_mensuales(d: pd.DataFrame, score: str, km2: pd.Series) -> pd.DataFrame:
    filas = []
    for objetivo, g in d.groupby("objetivo"):
        s, y, n = g[score].to_numpy(), g["y"].to_numpy(), g["homicidios_objetivo"].to_numpy()
        k = int(TOP * len(g))
        area = km2.reindex(g["circuito"]).to_numpy()
        captura = esperado_top(s, n, k) / n.sum() if n.sum() else np.nan
        filas.append({"objetivo": str(objetivo), "homicidios": int(n.sum()),
                      "captura": captura,
                      "precision_k": esperado_top(s, y, k) / k,
                      "pai_area": captura / (esperado_top(s, area, k) / area.sum())})
    return pd.DataFrame(filas)


def resumen_metricas(d: pd.DataFrame, score: str, km2: pd.Series, probabilidad: bool) -> dict:
    mm = metricas_mensuales(d, score, km2)
    r = {"captura_top10": mm["captura"].mean(), "precision_top10": mm["precision_k"].mean(),
         "pai_area": mm["pai_area"].mean(),
         "pr_auc": average_precision_score(d["y"], d[score]),
         "roc_auc": roc_auc_score(d["y"], d[score])}
    r["brier"] = brier_score_loss(d["y"], d[score]) if probabilidad else np.nan
    return r


def comparar(mensual: pd.DataFrame, modelo: str, base: str = "base_36m") -> dict:
    a = mensual[mensual["modelo"] == modelo].set_index("objetivo")["captura"]
    b = mensual[mensual["modelo"] == base].set_index("objetivo")["captura"]
    dif = (a - b).dropna().to_numpy()
    rng = np.random.default_rng(0)
    boot = rng.choice(dif, size=(10_000, len(dif)), replace=True).mean(axis=1)
    try:
        p = wilcoxon(dif, alternative="greater").pvalue if np.any(dif != 0) else np.nan
    except ValueError:
        p = np.nan
    return {"modelo": modelo, "frente_a": base, "meses": len(dif),
            "diferencia_media_pp": 100 * dif.mean(),
            "ic95_inf_pp": 100 * np.percentile(boot, 2.5),
            "ic95_sup_pp": 100 * np.percentile(boot, 97.5),
            "meses_mejor": int((dif > 0).sum()), "meses_peor": int((dif < 0).sum()),
            "p_wilcoxon_unilateral": p}


# ===========================================================================
# Figuras
# ===========================================================================
def figura_cobertura(d: pd.DataFrame, scores: dict[str, str]) -> None:
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    fracciones = np.arange(1, 101) / 100
    for (etiqueta, col), color in zip(scores.items(), viz.SERIES):
        curva = []
        for f in fracciones:
            k = max(1, int(round(f * 92)))
            caps = [esperado_top(g[col].to_numpy(), g["homicidios_objetivo"].to_numpy(), k)
                    / g["homicidios_objetivo"].sum() for _, g in d.groupby("objetivo")]
            curva.append(np.mean(caps))
        ax.plot(fracciones * 100, np.array(curva) * 100, label=etiqueta, color=color)
    ax.plot([0, 100], [0, 100], color=viz.TINTA_MUTED, linestyle=":", label="Al azar")
    ax.axvline(10, color=viz.TINTA_MUTED, linewidth=0.8)
    ax.set_xlabel("% de circuitos priorizados")
    ax.set_ylabel("% de homicidios del mes cubiertos")
    ax.set_xlim(0, 100), ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    viz.titular(ax, "Curva de cobertura en la prueba (enero-agosto de 2026)",
                "Promedio mensual; la línea vertical marca el 10 % (9 circuitos)")
    viz.guardar(fig, SALIDA / "curva_cobertura.png", FUENTE)


def figura_mapa(prioridad: pd.DataFrame, poligonos: dict, mes: str, modelo: str) -> None:
    colores = {"Muy alto": viz.SERIES[7], "Alto": viz.SERIES[3],
               "Medio": "#f3d9a4", "Bajo": "#e6e5df"}
    fig, ax = plt.subplots(figsize=(6.4, 8.4))
    for _, r in prioridad.iterrows():
        geom = poligonos[r["circuito"]]
        partes = getattr(geom, "geoms", [geom])
        for p in partes:
            ax.add_patch(Parche(np.asarray(p.exterior.coords), closed=True,
                                facecolor=colores[r["categoria"]], edgecolor="white",
                                linewidth=0.5))
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.axis("off")
    for nombre, color in colores.items():
        ax.scatter([], [], color=color, marker="s", s=80, label=nombre)
    ax.legend(loc="lower left", frameon=False, title="Riesgo")
    viz.titular(ax, f"Prioridad de circuitos para {mes}",
                f"Probabilidad de al menos un homicidio · {modelo} · límites reconstruidos")
    viz.guardar(fig, SALIDA / f"mapa_prioridad_{mes}.png", FUENTE)


# ===========================================================================
def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Prototipo del modelo de riesgo").parse_args(argv)
    SALIDA.mkdir(parents=True, exist_ok=True)
    viz.aplicar_estilo()

    log.info("Paneles circuito × mes")
    codigos, poligonos, nombres, km2 = universo()
    P = paneles(codigos)
    W = vecindad(codigos, poligonos)
    log.info("  %d circuitos, %.1f vecinos de media", len(codigos), (W > 0).sum(axis=1).mean())

    log.info("Etapa 1: segmentación con 2020-2022")
    cluster, sil = segmentar(P)
    sil.to_csv(SALIDA / "segmentacion_k.csv", index=False)

    estructura = censo.cargar(codigos)
    if estructura is None:
        log.warning("  sin variables del censo (falta %s; ver python -m src.censo)",
                    censo.SALIDA.relative_to(config.RAIZ))
    else:
        log.info("  censo 2022: %d variables estructurales por circuito", len(CENSO))
    tabla = tabla_modelo(P, W, cluster, estructura)
    ent, val, pru = (tramo(tabla, n) for n in TRAMOS)
    log.info("  filas: entrenamiento %d, validación %d, prueba %d", len(ent), len(val), len(pru))

    # ---- perfil de los clústeres ----------------------------------------
    hom = P["homicidios"]
    est = [m for m in hom.columns if m >= M_INI]
    perfil = pd.DataFrame({"cluster": cluster, "nombre": nombres.reindex(cluster.index),
                           "homicidios_2020_2022": hom[[m for m in hom.columns if m < M_INI]].sum(axis=1),
                           "homicidios_periodo": hom[est].sum(axis=1)})
    perfil.rename_axis("circuito").to_csv(SALIDA / "clusters_circuitos.csv")
    perfil_cl = perfil.groupby("cluster").agg(circuitos=("nombre", "size"),
                                              homicidios_2020_2022=("homicidios_2020_2022", "sum"),
                                              homicidios_periodo=("homicidios_periodo", "sum"))

    # ---- selección de hiperparámetros con 2025 ---------------------------
    log.info("Etapa 2: selección de hiperparámetros con 2025")
    especificaciones = {"logit": ("logit", GRILLA_LOGIT, TODAS),
                        "poisson": ("poisson", GRILLA_POISSON, TODAS),
                        "lgbm": ("lgbm", GRILLA_LGBM, TODAS),
                        "mlp": ("mlp", GRILLA_MLP, TODAS),
                        "mlp_sin_actuacion": ("mlp", GRILLA_MLP, SIN_ACTUACION),
                        "lgbm_sin_actuacion": ("lgbm", GRILLA_LGBM, SIN_ACTUACION),
                        "lgbm_solo_historia": ("lgbm", GRILLA_LGBM, GRUPOS["historia"])}
    especificaciones |= especificaciones_censo() if estructura is not None else {}
    elegidos, filas_sel = {}, []
    for nombre, (tipo, grilla, cols) in especificaciones.items():
        mejor = None
        for params in grilla:
            m = ajustar(tipo, params, ent, cols)
            v = val.assign(p=predecir(tipo, m, val, cols))
            r = resumen_metricas(v, "p", km2, True)
            filas_sel.append({"modelo": nombre, **{k: str(x) for k, x in params.items()}, **r})
            clave = (r["captura_top10"], r["pr_auc"])
            if mejor is None or clave > mejor[0]:
                mejor = (clave, params)
        elegidos[nombre] = mejor[1]
        log.info("  %-20s captura en validación %s  %s", nombre, pct(mejor[0][0]), mejor[1])
    pd.DataFrame(filas_sel).to_csv(SALIDA / "seleccion_hiperparametros.csv", index=False)
    # el modelo que prioriza es el de mayor captura en validación entre los que usan
    # todas las variables (las ablaciones solo sirven para comparar)
    validacion = {n: max(r["captura_top10"] for r in filas_sel if r["modelo"] == n)
                  for n in CANDIDATOS if n in especificaciones}
    elegido = max(validacion, key=validacion.get)
    log.info("  modelo elegido para priorizar: %s", elegido)

    # ---- prueba: reentrenar con 2023-2025 y predecir 2026 ----------------
    log.info("Etapa 3: prueba (enero-agosto de 2026)")
    ent_val = pd.concat([ent, val])
    pru = pru.copy()
    pru["base_azar"] = 0.0
    pru["base_mes"], pru["base_12m"], pru["base_36m"] = pru["h_1"], pru["h_12"], pru["h_36"]
    modelos = {}
    for nombre, (tipo, _, cols) in especificaciones.items():
        modelos[nombre] = ajustar(tipo, elegidos[nombre], ent_val, cols)
        pru[nombre] = predecir(tipo, modelos[nombre], pru, cols)
    pru["poisson_mas_base"] = combinar(pru, "poisson")

    etiquetas = {c: e for c, e in ETIQUETAS.items()
                 if c.startswith("base_") or c == "poisson_mas_base" or c in especificaciones}
    filas, mensual = [], []
    for col, etiqueta in etiquetas.items():
        prob = col in especificaciones
        r = resumen_metricas(pru, col, km2, prob)
        filas.append({"modelo": col, "descripcion": etiqueta, **r})
        mensual.append(metricas_mensuales(pru, col, km2).assign(modelo=col))
    prueba = pd.DataFrame(filas)
    mensual = pd.concat(mensual)
    prueba.to_csv(SALIDA / "metricas_prueba.csv", index=False)
    mensual.to_csv(SALIDA / "metricas_prueba_mensuales.csv", index=False)

    # ---- origen móvil ----------------------------------------------------
    log.info("Etapa 3b: origen móvil (enero de 2025 a %s)", M_FIN)
    datos_l = tabla[tabla["y"].notna()]
    movil = []
    for m in pd.period_range(INICIO_MOVIL, M_FIN, freq="M"):
        tr = datos_l[(datos_l["objetivo"] >= M_INI) & (datos_l["objetivo"] < m)]
        te = datos_l[datos_l["objetivo"] == m].copy()
        te["base_36m"], te["base_mes"] = te["h_36"], te["h_1"]
        moviles = [n for n in especificaciones if n != "lgbm_solo_historia"]
        for nombre in moviles:
            tipo, _, cols = especificaciones[nombre]
            te[nombre] = predecir(tipo, ajustar(tipo, elegidos[nombre], tr, cols), te, cols)
        te["poisson_mas_base"] = combinar(te, "poisson")
        for col in ["base_mes", "base_36m", "poisson_mas_base", *moviles]:
            movil.append(metricas_mensuales(te, col, km2).assign(modelo=col))
        log.info("  %s listo", m)
    movil = pd.concat(movil)
    movil.to_csv(SALIDA / "origen_movil_mensual.csv", index=False)
    resumen_movil = movil.groupby("modelo")[["captura", "precision_k", "pai_area"]].mean()

    COMPARADOS = ["poisson_mas_base", *moviles]
    comparaciones = pd.DataFrame(
        [comparar(mensual, m) | {"evaluacion": "prueba 2026"} for m in COMPARADOS]
        + [comparar(movil, m) | {"evaluacion": "origen móvil 2025-2026"} for m in COMPARADOS])
    comparaciones.to_csv(SALIDA / "comparacion_base_36m.csv", index=False)

    # ---- importancia de variables (modelo elegido) ------------------------
    tipo_final, _, cols_final = especificaciones[elegido]
    final = modelos[elegido]
    contrib, nombres_var = contribuciones(tipo_final, final, pru, cols_final)
    importancia = pd.DataFrame({"variable": nombres_var,
                                "grupo": [grupo_de(v) for v in nombres_var],
                                "contribucion_media_abs": np.abs(contrib).mean(axis=0)})
    importancia = importancia.sort_values("contribucion_media_abs", ascending=False)
    importancia.to_csv(SALIDA / "importancia_variables.csv", index=False)

    # ---- priorización para el mes siguiente al corte --------------------
    mes_sig = M_FIN + 1
    log.info("Etapa 4: priorización para %s", mes_sig)
    nuevo = tabla[tabla["objetivo"] == mes_sig].copy()
    nuevo["probabilidad"] = predecir(tipo_final, final, nuevo, cols_final)
    c_nuevo, _ = contribuciones(tipo_final, final, nuevo, cols_final)
    nuevo["rango"] = nuevo["probabilidad"].rank(ascending=False, method="first").astype(int)
    n = len(nuevo)
    nuevo["categoria"] = pd.cut(nuevo["rango"], [0, 0.1 * n, 0.2 * n, 0.4 * n, n],
                                labels=["Muy alto", "Alto", "Medio", "Bajo"]).astype(str)
    nuevo["variables_que_mas_suben"] = [
        ", ".join(np.array(nombres_var)[np.argsort(-fila)[:3]]) for fila in c_nuevo]
    prioridad = nuevo.assign(nombre=nuevo["circuito"].map(nombres)).sort_values("rango")[
        ["rango", "circuito", "nombre", "cluster", "probabilidad", "categoria",
         "h_1", "h_12", "h_36", "variables_que_mas_suben"]]
    prioridad.to_csv(SALIDA / f"prioridad_{mes_sig}.csv", index=False)

    figura_cobertura(pru, {"Poisson (conteos)": "poisson", "LightGBM": "lgbm",
                           "Red neuronal (MLP)": "mlp",
                           "Base: 36 meses": "base_36m", "Base: mes anterior": "base_mes"})
    figura_mapa(prioridad, poligonos, str(mes_sig), etiquetas[elegido])

    # ---- resumen ---------------------------------------------------------
    L = ["=" * 78, f"  PROTOTIPO DEL MODELO · circuito × mes · Quito · copia del {config.FECHA_COPIA}",
         "=" * 78, "",
         f"  Segmentación 2020-2022: k = {int(sil.loc[sil['elegido'], 'k'].iloc[0])} "
         f"(silueta {sil.loc[sil['elegido'], 'silueta'].iloc[0]:.3f})".replace(".", ",")]
    for c, r in perfil_cl.iterrows():
        L.append(f"    clúster {c}: {r['circuitos']:>2} circuitos · homicidios 2020-2022 "
                 f"{r['homicidios_2020_2022']:>4} · período {r['homicidios_periodo']:>4}")
    L += ["", "  PRUEBA (enero-agosto de 2026, modelo reentrenado con 2023-2025)",
          f"  {'modelo':<38}{'captura@9':>10}{'prec@9':>9}{'PAI':>6}{'PR-AUC':>8}{'ROC':>7}{'Brier':>7}"]
    for _, r in prueba.iterrows():
        brier = "" if np.isnan(r["brier"]) else f"{r['brier']:.3f}"
        L.append(f"  {r['descripcion']:<38}{pct(r['captura_top10']):>10}{pct(r['precision_top10']):>9}"
                 f"{r['pai_area']:>6.1f}{r['pr_auc']:>8.3f}{r['roc_auc']:>7.3f}{brier:>7}"
                 .replace(".", ","))
    L += ["", "  ORIGEN MÓVIL (20 meses, enero de 2025 a agosto de 2026): captura@9 media"]
    for m, r in resumen_movil.sort_values("captura", ascending=False).iterrows():
        L.append(f"  {etiquetas[m]:<38}{pct(r['captura']):>10}")
    L += ["", "  DIFERENCIA FRENTE A LA BASE DE 36 MESES (puntos porcentuales de captura)"]
    for _, r in comparaciones.iterrows():
        p = "—" if pd.isna(r["p_wilcoxon_unilateral"]) else f"{r['p_wilcoxon_unilateral']:.3f}"
        L.append(f"  {etiquetas[r['modelo']]:<38}{r['evaluacion']:<24}{r['diferencia_media_pp']:+6.1f} "
                 f"[IC95 {r['ic95_inf_pp']:+.1f}; {r['ic95_sup_pp']:+.1f}]  mejor {r['meses_mejor']}"
                 f"/{r['meses']} meses  p = {p}".replace(".", ","))
    if estructura is not None:
        L += ["", "  APORTE DEL CENSO 2022 (captura@9: sin censo -> con censo)",
              f"  {'modelo':<24}{'origen móvil':>26}{'prueba 2026':>26}"]
        for base in ("logit", "poisson", "lgbm", "mlp"):
            a, b = resumen_movil.loc[base, "captura"], resumen_movil.loc[f"{base}_censo", "captura"]
            pa = prueba.set_index("modelo").loc[base, "captura_top10"]
            pb = prueba.set_index("modelo").loc[f"{base}_censo", "captura_top10"]
            L.append(f"  {etiquetas[base]:<24}{pct(a):>8} -> {pct(b):>7} ({100 * (b - a):+.1f}){'':>2}"
                     f"{pct(pa):>8} -> {pct(pb):>7} ({100 * (pb - pa):+.1f})".replace(".", ","))
    L += ["", f"  VARIABLES MÁS INFLUYENTES ({etiquetas[elegido]}, |contribución| media en la prueba)"]
    for _, r in importancia.head(8).iterrows():
        L.append(f"  {r['variable']:<22}{r['grupo']:<12}{r['contribucion_media_abs']:.3f}".replace(".", ","))
    L += ["", f"  PRIORIDAD PARA {mes_sig} · {etiquetas[elegido]} (9 circuitos de riesgo muy alto)"]
    for _, r in prioridad.head(9).iterrows():
        L.append(f"  {r['rango']:>2}. {r['circuito']} {str(r['nombre'])[:26]:<27}"
                 f"{pct(r['probabilidad']):>8}  ({r['variables_que_mas_suben']})")
    texto = "\n".join(L)
    (SALIDA / "resumen.txt").write_text(texto, encoding="utf-8")
    print("\n" + texto)
    print(f"\n  Resultados en {SALIDA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
