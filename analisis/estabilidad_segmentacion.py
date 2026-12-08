"""
Estabilidad de la segmentación de circuitos (apartado 3.2.6 de la Tesis v4).

Solo usa el perfil de 2017 a 2019 (la ventana "larga" de src/modelado_v3.segmentar):
no usa ningún mes de 2020 en adelante ni el período de prueba (2026).
No modifica el código de la aplicación; importa sus funciones de lectura.

Dos medidas, ambas con k = 4 fijo (el elegido por la silueta):
  A. Remuestreo con reemplazo de los 92 circuitos (bootstrap). Para cada grupo
     original, el índice de Jaccard con el grupo más parecido del remuestreo,
     calculado sobre los circuitos distintos que entraron (Hennig, 2007).
     Se informa el promedio y la proporción de remuestreos en que el grupo se
     "recupera" (Jaccard > 0,5) o se "disuelve" (Jaccard <= 0,5).
  B. Submuestras sin reemplazo del 80 % de los circuitos. Índice de Rand
     ajustado entre la partición de la submuestra y la original restringida a
     esos circuitos (Hubert y Arabie, 1985).
Además, como control, la sensibilidad a la semilla con los 92 circuitos.

En cada réplica se repite todo el procedimiento: estandarizar el perfil con los
circuitos de la réplica y K-means con 50 inicializaciones.

Uso (desde 04_Codigo, con ~/.venv-tesis313):
    python -B analisis/estabilidad_segmentacion.py
La salida se guarda en analisis/estabilidad_segmentacion_salida.txt.
No imprime conteos por circuito.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
from src import modelado as M          # noqa: E402
from src import modelado_v3 as T       # noqa: E402

K = 4
REP = 200
FRACCION = 0.8
SEMILLA = 2026
N_INIT = 50
A, B = T.VENTANA_CLUSTER["larga"]      # 2017-01 a 2019-12


def perfil_2017_2019(P):
    """Mismo perfil que T.segmentar(P, "larga")."""
    meses = [m for m in P["homicidios"].columns if A <= m <= B]
    assert min(meses) == pd.Period("2017-01", "M") and max(meses) == pd.Period("2019-12", "M")
    h = P["homicidios"][meses]
    perfil = pd.DataFrame({f"log_{c}": np.log1p(P[c][meses].sum(axis=1))
                           for c in ("homicidios", "desaparecidas")})
    perfil["meses_con_homicidio"] = (h > 0).mean(axis=1)
    ultimo = h[[m for m in meses if m.year == B.year]].sum(axis=1)
    previo = h[[m for m in meses if m.year < B.year]].sum(axis=1) / 2
    perfil["tendencia"] = np.log((ultimo + 1) / (previo + 1))
    return perfil


def agrupar(X, semilla):
    Z = StandardScaler().fit_transform(X)
    return KMeans(n_clusters=K, n_init=N_INIT, random_state=semilla).fit(Z).labels_


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def main():
    codigos, _, _, _ = M.universo()
    P = T.paneles(codigos)
    perfil = perfil_2017_2019(P)
    X = perfil.to_numpy()
    n = len(X)

    # Partición original, idéntica a la del cuaderno final
    original, tabla_k = T.segmentar(P, "larga")
    assert int(tabla_k.loc[tabla_k.elegido, "k"].iloc[0]) == K
    original = original.reindex(perfil.index).to_numpy()
    assert adjusted_rand_score(original, agrupar(X, 0)) == 1.0, "no reproduce la partición"
    grupos = sorted(int(g) for g in set(original))
    miembros = {g: set(np.flatnonzero(original == g)) for g in grupos}

    rng = np.random.default_rng(SEMILLA)
    lineas = [f"Perfil 2017-2019 · {n} circuitos · k = {K} · {REP} réplicas · semilla {SEMILLA}",
              f"Tamaño de los grupos originales: { {g: len(miembros[g]) for g in grupos} }", ""]

    # A. Bootstrap + Jaccard por grupo
    jac = {g: [] for g in grupos}
    for r in range(REP):
        idx = rng.integers(0, n, n)
        lab = agrupar(X[idx], r)
        distintos = set(idx)
        clusters_b = [set(idx[lab == c]) for c in range(K)]
        for g in grupos:
            orig_g = miembros[g] & distintos
            if not orig_g:
                continue
            jac[g].append(max(jaccard(orig_g, cb) for cb in clusters_b))
    filas = []
    for g in grupos:
        v = np.array(jac[g])
        filas.append({"grupo": g, "circuitos": len(miembros[g]), "jaccard_medio": v.mean(),
                      "jaccard_mediana": np.median(v), "p10": np.percentile(v, 10),
                      "recuperado_%": 100 * (v > 0.5).mean(), "disuelto_%": 100 * (v <= 0.5).mean(),
                      ">=0,75_%": 100 * (v >= 0.75).mean()})
    tA = pd.DataFrame(filas).set_index("grupo")
    lineas += ["[A] Remuestreo con reemplazo + Jaccard por grupo (Hennig, 2007)",
               tA.round(3).to_string(), ""]

    # B. Submuestras 80 % + ARI
    m = int(round(FRACCION * n))
    ari = []
    for r in range(REP):
        idx = rng.choice(n, m, replace=False)
        ari.append(adjusted_rand_score(original[idx], agrupar(X[idx], r)))
    ari = np.array(ari)
    lineas += [f"[B] Submuestras sin reemplazo de {m} circuitos ({FRACCION:.0%}) + ARI (Hubert y Arabie, 1985)",
               f"ARI medio {ari.mean():.3f} · mediana {np.median(ari):.3f} · "
               f"percentiles 5-95: {np.percentile(ari, 5):.3f} a {np.percentile(ari, 95):.3f} · "
               f"ARI = 1 en el {100 * (ari == 1).mean():.1f} % de las submuestras", ""]

    # Control: semilla con los 92 circuitos
    ari_s = np.array([adjusted_rand_score(original, agrupar(X, s)) for s in range(1, 51)])
    lineas += ["[Control] 50 semillas distintas con los 92 circuitos",
               f"ARI mínimo {ari_s.min():.3f} · ARI = 1 en {int((ari_s == 1).sum())} de 50", ""]

    texto = "\n".join(lineas)
    print(texto)
    (Path(__file__).with_name("estabilidad_segmentacion_salida.txt")
     .write_text(texto + "\n", encoding="utf-8"))


if __name__ == "__main__":
    main()
