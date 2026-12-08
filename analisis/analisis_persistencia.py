"""
Persistencia de los homicidios por circuito en Quito (nota para decidir la hipótesis).

Solo usa registros HASTA DICIEMBRE DE 2025: no toca el período de prueba (2026).
No modifica el código de la aplicación; importa sus funciones de lectura.

Uso (desde esta carpeta, con un Python que tenga numpy, pandas, scipy y pyarrow):
    python -B analisis_persistencia.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
sys.dont_write_bytecode = True
from src import contraste, evidencia_periodo as E  # noqa: E402

CORTE = pd.Timestamp("2025-12-31")
K = 9
SEMILLA = 2026
REP = 5000
rng = np.random.default_rng(SEMILLA)


def cargar():
    datos = {c: E.cargar(c) for c in E.OPERACIONES}
    circs, _, _ = E.universo(datos)          # universo de 92 circuitos
    h = E.homicidios_quito(datos)
    nombres = (h.dropna(subset=["circuito"]).groupby("circ")["circuito"]
               .agg(lambda s: s.mode().iloc[0]))
    h = h[h["fecha"] <= CORTE]
    assert h["fecha"].max() <= CORTE
    M = E.panel(h, "circ", circs, "M", pd.Timestamp("2014-01-01"), CORTE)
    return M, nombres


def suma(M, a, b):
    return M.loc[:, pd.Period(a, "M"):pd.Period(b, "M")].sum(axis=1)


def primeros(x, k=K):
    """Los k circuitos con más homicidios; empates por código."""
    return set(x.sort_index().sort_values(ascending=False, kind="stable").head(k).index)


TRIENIOS = {f"{a}-{a + 2}": (f"{a}-01", f"{a + 2}-12") for a in (2014, 2017, 2020, 2023)}


def concentracion(M):
    print("\n[1] CONCENTRACIÓN POR TRIENIO")
    print("trienio    homicidios  circuitos_sin  %sin  %en_9_primeros  %en_18_primeros")
    for n, (a, b) in TRIENIOS.items():
        x = suma(M, a, b).sort_values(ascending=False)
        t = x.sum()
        print(f"{n}  {t:>10}  {(x == 0).sum():>13}  {100 * (x == 0).mean():4.1f}"
              f"  {100 * x.head(9).sum() / t:14.1f}  {100 * x.head(18).sum() / t:15.1f}")


def gamma_posterior(tot, T):
    """Parámetros a posteriori de la tasa de cada circuito (Gamma-Poisson, Bayes empírico)."""
    r = tot / T
    media, var = r.mean(), r.var(ddof=1)
    extra = max(var - media / T, 1e-9)                    # varianza real entre circuitos
    forma, tasa = media ** 2 / extra, media / extra
    return forma + tot, tasa + T


def referencia_sin_cambio(x1, x2):
    """Qué saldría si el reparto entre circuitos NO hubiera cambiado (solo azar)."""
    forma, tasa = gamma_posterior((x1 + x2).to_numpy(float), 1.0)
    p = rng.gamma(forma, 1 / tasa, size=(REP, len(x1)))
    p /= p.sum(axis=1, keepdims=True)
    a = np.array([rng.multinomial(int(x1.sum()), q) for q in p])
    b = np.array([rng.multinomial(int(x2.sum()), q) for q in p])
    rho = np.array([spearmanr(a[i], b[i]).statistic for i in range(REP)])
    idx = x1.index
    ov = np.array([len(primeros(pd.Series(a[i], idx)) & primeros(pd.Series(b[i], idx)))
                   for i in range(REP)])
    return rho, ov


def estabilidad(M):
    print("\n[2] ESTABILIDAD DEL ORDEN ENTRE PERÍODOS (observado frente a 'sin cambio real')")
    print("par                     spearman  sin_cambio[p5-p95]  top9_comunes  sin_cambio[p5-p95]  top18")
    pares = list(TRIENIOS.items())
    casos = [(pares[i][0], pares[i][1], pares[i + 1][0], pares[i + 1][1]) for i in range(len(pares) - 1)]
    casos += [(str(a), (f"{a}-01", f"{a}-12"), str(a + 1), (f"{a + 1}-01", f"{a + 1}-12"))
              for a in range(2020, 2025)]
    for n1, v1, n2, v2 in casos:
        x1, x2 = suma(M, *v1), suma(M, *v2)
        rho = spearmanr(x1, x2).statistic
        ov = len(primeros(x1) & primeros(x2))
        r, o = referencia_sin_cambio(x1, x2)
        print(f"{n1 + ' -> ' + n2:<23} {rho:8.2f}  {r.mean():.2f} [{np.percentile(r, 5):.2f}-{np.percentile(r, 95):.2f}]"
              f"  {ov:>12}  {o.mean():.1f} [{np.percentile(o, 5):.0f}-{np.percentile(o, 95):.0f}]"
              f"  {len(primeros(x1, 18) & primeros(x2, 18)):>5}")


def oculta(n):
    """Regla de la tesis: no mostrar conteos menores de 3 por circuito y período."""
    return "<3" if n < 3 else str(int(n))


def cambios(M, nombres):
    print("\n[3] CIRCUITOS QUE CAMBIARON SU PESO: 2020-2022 -> 2023-2025")
    x1, x2 = suma(M, "2020-01", "2022-12"), suma(M, "2023-01", "2025-12")
    p0 = x2.sum() / (x1.sum() + x2.sum())
    pv = pd.Series({c: binomtest(int(x2[c]), int(x1[c] + x2[c]), p0).pvalue
                    if x1[c] + x2[c] else 1.0 for c in M.index}).sort_values()
    m = len(pv)
    print(f"circuitos con p<0,05: {(pv < 0.05).sum()} de {m}; "
          f"esperables solo por azar con {m} pruebas: hasta {0.05 * m:.1f}")
    print("circuito  nombre                          2020-22  2023-25  p")
    for c in pv.index[:4]:
        print(f"{c}  {str(nombres.get(c, ''))[:30]:<30}  {oculta(x1[c]):>7}  {oculta(x2[c]):>7}  {pv[c]:.4f}")
    print("\n9 primeros 2023-2025 (homicidios 2020-22 | 2023-25 | puesto antes):")
    puesto = x1.rank(ascending=False, method="min")
    for c in x2.sort_index().sort_values(ascending=False, kind="stable").head(9).index:
        print(f"{c}  {str(nombres.get(c, ''))[:30]:<30}  {oculta(x1[c]):>4} | {oculta(x2[c]):>4} | {int(puesto[c]):>3}")


def dependencia_mensual(M):
    print("\n[4] ¿UN HOMICIDIO RECIENTE ANUNCIA OTRO? (circuito-mes, 2023-2025)")
    Y = (M.loc[:, pd.Period("2023-01", "M"):CORTE.to_period("M")].to_numpy() > 0).astype(int)

    def probs(Z):
        a, b = Z[:, :-1].ravel(), Z[:, 1:].ravel()
        return b[a == 1].mean(), b[a == 0].mean()

    p1, p0 = probs(Y)
    sim = np.array([probs(rng.permuted(Y, axis=1)) for _ in range(REP)])
    razon = sim[:, 0] / sim[:, 1]
    print(f"observado:  tras mes CON homicidio {100 * p1:.1f}% | tras mes SIN {100 * p0:.1f}% | razón {p1 / p0:.2f}")
    print(f"meses barajados dentro de cada circuito: {100 * sim[:, 0].mean():.1f}% | {100 * sim[:, 1].mean():.1f}% "
          f"| razón {razon.mean():.2f} [p2,5={np.percentile(razon, 2.5):.2f}; p97,5={np.percentile(razon, 97.5):.2f}]")
    print(f"proporción de barajados con razón >= observada: {(razon >= p1 / p0).mean():.3f}")


def validacion(M):
    print("\n[5] VALIDACIÓN 2025: REGLAS DE HISTORIAL CON DISTINTA VENTANA (métrica de la tesis)")
    meses = pd.period_range("2025-01", "2025-12", freq="M")
    pos = (M[meses] > 0)
    total = int(pos.to_numpy().sum())
    print(f"circuitos-mes con homicidio: {total}")
    print("ventana  aciertos(desempate_codigo)  tasa%  aciertos_esperados(azar)  %homicidios  "
          "circuitos_distintos_en_lista  cambios_por_mes  meses_con_empate")
    for v in (1, 3, 6, 12, 24, 36, 60):
        d, esperado, cap, listas, empates = [], 0.0, [], [], 0
        for m in meses:
            s = M[[m - i for i in range(1, v + 1)]].sum(axis=1)
            d.append(pd.DataFrame({"circuito": M.index, "objetivo": str(m),
                                   "y": pos[m].astype(int).to_numpy(), "s": s.to_numpy()}))
            esperado += E.captura_esperada(s, pos[m].astype(int), K) * pos[m].sum()
            cap.append(E.captura_esperada(s, M[m], K))
            listas.append(primeros(s))
            orden = s.sort_values(ascending=False)
            empates += int(orden.iloc[K - 1] == orden.iloc[K])
        d = pd.concat(d, ignore_index=True)
        ac = int((contraste.captados(d, "s") & (d["y"] == 1)).sum())
        camb = np.mean([K - len(listas[i] & listas[i - 1]) for i in range(1, len(listas))])
        print(f"{v:>5} m  {ac:>26}  {100 * ac / total:5.1f}  {esperado:24.1f}  {100 * np.mean(cap):11.1f}"
              f"  {len(set().union(*listas)):>28}  {camb:15.1f}  {empates:>16}")
    fija = pos.sum(axis=1).sort_values(ascending=False).head(K).sum()
    oraculo = int(np.minimum(pos.sum(axis=0), K).sum())
    print("\n[6] REFERENCIAS PARA 2025 (aciertos y tasa)")
    print(f"al azar: {100 * K / len(M):.1f}%")
    print(f"mejor lista fija mirando 2025 (inalcanzable): {fija} -> {100 * fija / total:.1f}%")
    print(f"oráculo mensual (inalcanzable): {oraculo} -> {100 * oraculo / total:.1f}%")


def mundo_estable(M):
    """Simulación: tasas fijas por circuito. Cuánto logran la persistencia y quien conociera las tasas."""
    print("\n[7] SIMULACIÓN: SI LAS TASAS DE CADA CIRCUITO FUERAN FIJAS")
    X = M.loc[:, pd.Period("2023-01", "M"):CORTE.to_period("M")]
    forma, tasa = gamma_posterior(X.sum(axis=1).to_numpy(float), X.shape[1])
    pers, ideal = [], []
    for _ in range(2000):
        lam = rng.gamma(forma, 1 / tasa)                  # un "mundo" posible de tasas fijas
        mejor = np.argsort(-lam)[:K]
        Z = rng.poisson(lam[:, None], size=(len(lam), 48))
        y = Z[:, 36:] > 0
        n = y.sum()
        ideal.append(y[mejor].sum() / n)
        h = 0
        for j in range(12):
            s_ = Z[:, j:j + 36].sum(axis=1)
            h += y[np.argsort(-(s_ + rng.random(len(s_)) * 1e-6))[:K], j].sum()
        pers.append(h / n)
    pers, ideal = np.array(pers), np.array(ideal)
    for nombre, v in (("persistencia 36 m", pers), ("conociendo las tasas reales", ideal),
                      ("diferencia", ideal - pers)):
        print(f"{nombre:<30} media {100 * v.mean():5.1f}%  [p5={100 * np.percentile(v, 5):.1f}; "
              f"p95={100 * np.percentile(v, 95):.1f}]")


def potencia():
    """McNemar exacta unilateral con los 122 circuitos-mes positivos ya reportados para la prueba."""
    print("\n[8] VENTAJA MÍNIMA Y POTENCIA (n = 122)")
    n = 122
    def critico(d):
        return next((b for b in range(d + 1) if binomtest(b, d, 0.5, "greater").pvalue < 0.05), None)
    for d in (10, 20, 30, 40, 50):
        b = critico(d)
        print(f"discrepantes {d}: {b} contra {d - b} -> {100 * (2 * b - d) / n:.1f} pp")
    from scipy.stats import binom
    crit = {d: critico(d) for d in range(n + 1)}
    for delta in (0.02, 0.04, 0.08):
        fila = []
        for q in (0.10, 0.20, 0.30):
            p = (q + delta) / (2 * q)
            fila.append(sum(binom.pmf(d, n, q) * binom.sf(crit[d] - 1, d, p)
                            for d in range(n + 1) if crit[d] is not None))
        print(f"ventaja real {100 * delta:.0f} pp: potencia con discrepantes 10/20/30 % = "
              + " / ".join(f"{100 * x:.0f}%" for x in fila))


if __name__ == "__main__":
    M, nombres = cargar()
    print(f"panel: {M.shape[0]} circuitos x {M.shape[1]} meses ({M.columns[0]} a {M.columns[-1]})")
    concentracion(M)
    estabilidad(M)
    cambios(M, nombres)
    dependencia_mensual(M)
    validacion(M)
    mundo_estable(M)
    potencia()
