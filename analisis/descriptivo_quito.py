"""
Cifras descriptivas de Quito para la Tesis v4: Tabla 2 (3.1.2), análisis
exploratorio (3.2.4) y caracterización espacial y temporal (4.1, OE1).
Diseño y plan en docs/2026-12-06-descriptivo-quito-*.md (aprobados el 06/12/2026).

Solo conteos, series y concentración de registros. No ajusta ni evalúa modelos,
no calcula capturas ni líneas base sobre 2026 y no ejecuta src.modelado. No
modifica src/ ni data/. La salida no lleva conteos por circuito y período; un
conteo mensual de Quito menor de 3 se escribe «<3».

Cortes: antecedentes del 01/01/2017 al 31/12/2019; estudio del 01/01/2020 al
31/08/2026, ambos inclusive.

Uso (desde 04_Codigo, con ~/.venv-tesis313):
    python -B analisis/descriptivo_quito.py
Salidas: analisis/descriptivo_quito_salida.txt y analisis/descriptivo_quito/*.png
"""
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                  # noqa: E402
import numpy as np                               # noqa: E402
import pandas as pd                              # noqa: E402
from matplotlib.patches import Patch             # noqa: E402
from matplotlib.patches import Polygon as Parche  # noqa: E402

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
from src import viz                              # noqa: E402

ANT_INI = pd.Timestamp("2017-01-01")
EST_INI = pd.Timestamp("2020-01-01")
EST_FIN_EXCL = pd.Timestamp("2026-09-01")        # 31/08/2026 inclusive, con hora
M_INI, M_FIN = pd.Period("2020-01", "M"), pd.Period("2026-08", "M")
TRAMO_A = (pd.Period("2020-01", "M"), pd.Period("2022-12", "M"))
TRAMO_B = (pd.Period("2023-01", "M"), pd.Period("2026-08", "M"))
DIR_FIG = Path(__file__).resolve().parent / "descriptivo_quito"
SALIDA = Path(__file__).resolve().parent / "descriptivo_quito_salida.txt"
FUENTE = "Fuente: Ministerio del Interior (copia del 11/10/2026). Elaboración propia."


# ===========================================================================
# Funciones puras (probadas en tests/test_descriptivo_quito.py)
# ===========================================================================
def contar_cortes(fechas: pd.Series, en_quito: pd.Series) -> dict:
    """Registros del país y de Quito en el estudio, y de Quito en los antecedentes."""
    f = pd.to_datetime(fechas).reset_index(drop=True)
    q = pd.Series(en_quito).reset_index(drop=True).astype(bool)
    est = (f >= EST_INI) & (f < EST_FIN_EXCL)
    ant = (f >= ANT_INI) & (f < EST_INI)
    return {"pais_estudio": int(est.sum()), "quito_estudio": int((est & q).sum()),
            "quito_antecedentes": int((ant & q).sum())}


def _agregar(panel: pd.DataFrame, freq: str) -> pd.DataFrame:
    """Conteos por período: M (mes), Q (trimestre), V3 (ventana de 3 meses que
    empieza en cada mes, solo completas) o Y (año, solo con 12 meses)."""
    if freq == "M":
        return panel
    if freq == "V3":
        v = panel.T.rolling(3).sum().shift(-2).dropna().T
        return v
    columnas = panel.columns
    clave = columnas.asfreq(freq)
    g = panel.T.groupby(clave)
    tam = g.size()
    completos = tam[tam == {"Q": 3, "Y": 12}[freq]].index
    return g.sum().loc[completos].T


def pct_ceros(panel: pd.DataFrame, freq: str) -> float:
    a = _agregar(panel, freq)
    return float(100 * (a.values == 0).mean())


def persistencia(panel: pd.DataFrame, freq: str) -> dict:
    """P(≥1 en t+1 | ≥1 en t) y P(≥1 en t+1 | 0 en t), sobre todos los circuitos."""
    pos = (_agregar(panel, freq) > 0).values
    a, b = pos[:, :-1].ravel(), pos[:, 1:].ravel()
    p11, p01 = float(b[a].mean()), float(b[~a].mean())
    return {"p11": p11, "p01": p01, "razon": p11 / p01}


def positivos_por_periodo(panel: pd.DataFrame, freq: str) -> dict:
    n = (_agregar(panel, freq) > 0).sum(axis=0)
    return {"media": float(n.mean()), "min": int(n.min()), "max": int(n.max())}


def concentracion(totales: pd.Series, ks=(9, 18)) -> dict:
    t = totales.sort_values(ascending=False).to_numpy(dtype=float)
    acum = np.cumsum(t) / t.sum()
    r = {f"parte_{k}": float(acum[k - 1]) for k in ks}
    r["n_mitad"] = int(np.argmax(acum >= 0.5) + 1)
    return r


def estacionalidad(serie_mensual: pd.Series) -> pd.Series:
    """Promedio de cada mes del calendario / promedio general, con años completos."""
    s = serie_mensual.astype(float)
    anios = pd.Series([p.year for p in s.index], index=s.index)
    completos = anios.value_counts()
    s = s[anios.isin(completos[completos == 12].index)]
    mes = pd.Index([p.month for p in s.index], name="mes")
    return s.groupby(mes).mean() / s.mean()


def categorias_mapa(totales: pd.Series) -> tuple[pd.Series, list[str]]:
    """'menos de 3' y hasta tres categorías por terciles entre los circuitos con 3 o más."""
    bajo = "menos de 3"
    t = totales.astype(int)
    altos = t[t >= 3]
    etiquetas, cat = [bajo], pd.Series(bajo, index=t.index, dtype=object)
    if altos.empty:
        return cat, etiquetas
    cortes = [3] + [int(np.ceil(q)) for q in np.quantile(altos, [1 / 3, 2 / 3])] + [int(altos.max()) + 1]
    bordes = sorted(set(cortes))
    for a, b in zip(bordes[:-1], bordes[1:]):
        en = (t >= a) & (t < b)
        if not en.any():
            continue
        etiqueta = f"{a} a {b - 1}" if b - 1 > a else f"{a} a {a}"
        etiquetas.append(etiqueta)
        cat[en] = etiqueta
    return cat, etiquetas


def suprimir(n: int) -> str:
    n = int(n)
    return "<3" if n < 3 else f"{n:,}".replace(",", ".")


# ===========================================================================
# Figuras
# ===========================================================================
def figura_serie(hom: pd.Series, desap: pd.Series, ruta: Path) -> Path:
    viz.aplicar_estilo()
    fig, ejes = plt.subplots(2, 1, figsize=(7.5, 5.2), sharex=True)
    x = [p.to_timestamp() for p in hom.index]
    for ax, s, nombre, color in ((ejes[0], hom, "Homicidios intencionales", viz.SERIES[0]),
                                 (ejes[1], desap, "Personas desaparecidas (denuncias)", viz.SERIES[1])):
        ax.plot(x, s.to_numpy(), color=color, lw=1.4)
        media = s.rolling(12, min_periods=12).mean()
        ax.plot(x, media.to_numpy(), color=viz.TINTA_2, lw=1.0, ls="--")
        ax.set_ylabel("Registros por mes")
        ax.set_ylim(bottom=0)
        ax.text(0.01, 0.95, nombre, transform=ax.transAxes, va="top", fontsize=9.5,
                fontweight="bold", color=viz.TINTA)
    ejes[1].text(0.99, 0.95, "Línea discontinua: media móvil de 12 meses (el mes y los 11 anteriores)",
                 transform=ejes[1].transAxes, va="top", ha="right", fontsize=8, color=viz.TINTA_2)
    fig.tight_layout()
    return viz.guardar(fig, ruta, FUENTE)


def _anillos(geom):
    partes = getattr(geom, "geoms", [geom])
    return [np.asarray(p.exterior.coords) for p in partes]


def figura_mapa(poligonos: dict, categoria: pd.Series, etiquetas: list[str], ruta: Path) -> Path:
    viz.aplicar_estilo()
    altas = etiquetas[1:]
    colores = {etiquetas[0]: "#e6e5df"}
    for i, e in enumerate(altas):
        colores[e] = viz.CMAP_SEC(0.3 + 0.7 * (i / max(len(altas) - 1, 1)))
    fig, ax = plt.subplots(figsize=(6.2, 7.5))
    for codigo, geom in poligonos.items():
        for anillo in _anillos(geom):
            ax.add_patch(Parche(anillo, closed=True, facecolor=colores[categoria[codigo]],
                                edgecolor="white", lw=0.5))
    xmin, ymin, xmax, ymax = np.array([g.bounds for g in poligonos.values()]).T
    ax.set_xlim(xmin.min(), xmax.max())
    ax.set_ylim(ymin.min(), ymax.max())
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(handles=[Patch(facecolor=colores[e], edgecolor=viz.EJE, label=e) for e in etiquetas],
              title="Homicidios, ene. 2020 a ago. 2026", loc="lower left", fontsize=8,
              title_fontsize=8.5, frameon=False)
    fig.tight_layout()
    return viz.guardar(fig, ruta, FUENTE)


# ===========================================================================
# Ejecución con datos reales
# ===========================================================================
def cargar_registros():
    from src import config
    from src import modelado as M
    from src.lector import leer_parquet
    datos = {}
    for clave in ("homicidios", "detenidos", "desaparecidas", "armas"):
        archivos = sorted(config.DIR_INTERIM.glob(f"{clave}__*.parquet"))
        cols = [M.FECHAS[clave], M.CANTONES[clave]]
        con_codigo = clave != "desaparecidas"
        if con_codigo:
            cols.append("codigo_subcircuito")
        d = pd.concat([leer_parquet(a, cols) for a in archivos], ignore_index=True)
        out = pd.DataFrame({"fecha": pd.to_datetime(d[M.FECHAS[clave]]),
                            "quito": d[M.CANTONES[clave]].astype(str).str.strip().str.upper() == "QUITO"})
        if con_codigo:
            out["sub"] = d["codigo_subcircuito"].astype(str).str.strip()
        datos[clave] = out
    return datos, config


def main() -> int:
    from scipy.stats import spearmanr
    from src import modelado as M
    from src import modelado_v3 as T

    datos, config = cargar_registros()
    codigos, poligonos, _, _ = M.universo()
    P = T.paneles(codigos)
    est = [m for m in P["homicidios"].columns if M_INI <= m <= M_FIN]
    H, D = P["homicidios"][est], P["desaparecidas"][est]
    L = []
    w = L.append
    w("CIFRAS DESCRIPTIVAS DE QUITO · Tabla 2, 3.2.4 y 4.1 (Tesis v4)")
    w("Estudio: 01/01/2020 a 31/08/2026; antecedentes: 01/01/2017 a 31/12/2019.")
    w("Solo registros: ningún modelo, ninguna captura ni línea base. Sin conteos por circuito.")
    w(f"Circuitos: {len(codigos)}")
    w("")

    # ---------------- Parte 1: Tabla 2 ----------------
    w("== PARTE 1. TABLA 2 ==")
    nombres = {"homicidios": "Homicidios intencionales", "detenidos": "Personas detenidas y aprehendidas",
               "desaparecidas": "Personas desaparecidas", "armas": "Armas ilícitas"}
    tabla = {}
    for clave, d in datos.items():
        r = contar_cortes(d["fecha"], d["quito"])
        quito_est = d["quito"] & (d["fecha"] >= EST_INI) & (d["fecha"] < EST_FIN_EXCL)
        if clave == "homicidios":
            circs = int((H.sum(axis=1) > 0).sum())
        elif clave == "desaparecidas":
            circs = int((D.sum(axis=1) > 0).sum())
        else:
            circs = len(set(d.loc[quito_est, "sub"].str[:8]) & set(codigos))
        r.update(circuitos=circs, inicio=str(d["fecha"].min().date()),
                 pct=100 * r["quito_estudio"] / r["pais_estudio"])
        # control con los cortes antiguos de la Tabla 2 (2023-2026 y 2020-2022)
        f, q = d["fecha"], d["quito"]
        r["ctrl_quito_2023_2026"] = int((q & (f >= "2023-01-01") & (f < EST_FIN_EXCL)).sum())
        r["ctrl_quito_2020_2022"] = int((q & (f >= EST_INI) & (f < "2023-01-01")).sum())
        r["inicio_antecedentes_real"] = str(d.loc[(f >= ANT_INI) & (f < EST_INI), "fecha"].min().date()) \
            if ((f >= ANT_INI) & (f < EST_INI)).any() else "sin registros"
        tabla[clave] = r
        w(f"{nombres[clave]}: país 2020-2026 = {r['pais_estudio']:,} · Quito 2020-2026 = "
          f"{r['quito_estudio']:,} ({r['pct']:.1f} %) · Quito 2017-2019 = {r['quito_antecedentes']:,} "
          f"(primer registro del tramo: {r['inicio_antecedentes_real']}) · circuitos con registros = "
          f"{circs} de {len(codigos)} · inicio de la serie = {r['inicio']}".replace(",", "."))
        w(f"   control con los cortes antiguos -> Quito 2023-2026 = {r['ctrl_quito_2023_2026']:,} · Quito 2020-2022 = "
          f"{r['ctrl_quito_2020_2022']:,}".replace(",", "."))
    w("Sustancias destruidas: no se cuenta (no forma parte de la copia de datos; decidido el 06/12/2026).")
    w(f"Coherencia: homicidios de Quito 2020-2026 en registros = {tabla['homicidios']['quito_estudio']} "
      f"y en el panel de 92 circuitos = {int(H.values.sum())} "
      f"(diferencia {tabla['homicidios']['quito_estudio'] - int(H.values.sum())}).")
    w(f"Desaparecidas de Quito 2020-2026 en registros = {tabla['desaparecidas']['quito_estudio']} "
      f"y en el panel = {int(D.values.sum())}.")
    w(f"Circuitos-mes con al menos un homicidio, 2020-01 a 2026-08: {100 - pct_ceros(H, 'M'):.1f} % "
      f"({H.size} circuitos-mes).")
    w("")

    # ---------------- Parte 2: 3.2.4 ----------------
    w("== PARTE 2. EXPLORACIÓN (3.2.4) ==")
    h = datos["homicidios"]
    h_est = h[h["quito"] & (h["fecha"] >= EST_INI) & (h["fecha"] < EST_FIN_EXCL)]
    subs = set()
    for clave in ("homicidios", "detenidos", "armas"):
        d = datos[clave]
        s = d.loc[d["quito"] & (d["fecha"] >= EST_INI) & (d["fecha"] < EST_FIN_EXCL), "sub"]
        s = s[(s.str.len() == 11) & s.str[:8].isin(codigos)]
        subs |= set(s)
    subs = sorted(subs)
    hs = h_est[h_est["sub"].isin(subs)]
    S = pd.crosstab(hs["sub"], hs["fecha"].dt.to_period("M")).reindex(
        index=subs, columns=pd.period_range(M_INI, M_FIN, freq="M"), fill_value=0)
    w(f"Subcircuitos en el universo: {len(subs)}; homicidios con subcircuito válido: {int(S.values.sum())}")
    w("Porcentaje de celdas sin homicidio:")
    for nombre, panel, freq in (("Subcircuito × mes", S, "M"), ("Subcircuito × trimestre", S, "Q"),
                                ("Circuito × mes", H, "M"), ("Circuito × ventana de 3 meses", H, "V3"),
                                ("Circuito × trimestre", H, "Q"), ("Circuito × año (2020-2025)", H, "Y")):
        w(f"   {nombre}: {pct_ceros(panel, freq):.1f} % de {_agregar(panel, freq).size} celdas")
    w("Persistencia (circuito):")
    for freq, nombre in (("M", "mes"), ("Q", "trimestre")):
        r = persistencia(H, freq)
        w(f"   {nombre}: P(≥1 | ≥1 antes) = {100 * r['p11']:.1f} %; P(≥1 | 0 antes) = "
          f"{100 * r['p01']:.1f} %; razón = {r['razon']:.2f}")
    w("Circuitos con al menos un homicidio por período (de 92):")
    for freq, nombre in (("M", "mes"), ("V3", "ventana de 3 meses")):
        r = positivos_por_periodo(H, freq)
        w(f"   {nombre}: media {r['media']:.1f}; mínimo {r['min']}; máximo {r['max']}")
    rho_c = spearmanr(H.sum(axis=1), D.sum(axis=1))
    rho_t = spearmanr(H.sum(axis=0), D.sum(axis=0))
    w(f"Spearman desaparecidas-homicidios: totales por circuito rho = {rho_c.statistic:.2f} "
      f"(p = {rho_c.pvalue:.3g}); series mensuales de Quito rho = {rho_t.statistic:.2f} (p = {rho_t.pvalue:.3g})")
    w("")

    # ---------------- Parte 3: 4.1 ----------------
    w("== PARTE 3. CARACTERIZACIÓN (4.1) ==")
    sh, sd = H.sum(axis=0), D.sum(axis=0)
    w("Totales por año en Quito (92 circuitos):")
    for anio in range(2020, 2027):
        cols = [m for m in est if m.year == anio]
        marca = " (ene-ago)" if anio == 2026 else ""
        w(f"   {anio}{marca}: homicidios {suprimir(sh[cols].sum())}; desaparecidas {suprimir(sd[cols].sum())}")
    w(f"Mes con menos y con más homicidios: {suprimir(sh.min())} y {suprimir(sh.max())}; "
      f"desaparecidas: {suprimir(sd.min())} y {suprimir(sd.max())}")
    for nombre, s in (("Homicidios", sh), ("Desaparecidas", sd)):
        a = s[[m for m in est if TRAMO_A[0] <= m <= TRAMO_A[1]]]
        b = s[[m for m in est if TRAMO_B[0] <= m <= TRAMO_B[1]]]
        w(f"{nombre}: promedio mensual 2020-2022 = {a.mean():.1f} ({len(a)} meses); 2023-2026 = "
          f"{b.mean():.1f} ({len(b)} meses); cambio = {100 * (b.mean() / a.mean() - 1):+.1f} %")
    for nombre, s in (("Homicidios", sh), ("Desaparecidas", sd)):
        e = estacionalidad(s)
        w(f"Estacionalidad {nombre.lower()} (2020-2025, índice por mes 1-12): "
          + ", ".join(f"{m}:{v:.2f}" for m, v in e.items()))
        w(f"   mes más alto {int(e.idxmax())} ({e.max():.2f}); mes más bajo {int(e.idxmin())} ({e.min():.2f})")
    for nombre, P_ in (("Homicidios", H), ("Desaparecidas", D)):
        c = concentracion(P_.sum(axis=1))
        sin = int((P_.sum(axis=1) == 0).sum())
        w(f"Concentración {nombre.lower()}: 9 circuitos (10 %) = {100 * c['parte_9']:.1f} %; 18 (20 %) = "
          f"{100 * c['parte_18']:.1f} %; la mitad se reúne en {c['n_mitad']} circuitos; circuitos sin "
          f"registros = {sin}")
    for nombre, P_ in (("Homicidios", H), ("Desaparecidas", D)):
        ta = P_[[m for m in est if TRAMO_A[0] <= m <= TRAMO_A[1]]].sum(axis=1)
        tb = P_[[m for m in est if TRAMO_B[0] <= m <= TRAMO_B[1]]].sum(axis=1)
        rho = spearmanr(ta, tb)
        top_a = set(ta.sort_values(ascending=False, kind="mergesort").index[:9])
        top_b = set(tb.sort_values(ascending=False, kind="mergesort").index[:9])
        w(f"Estabilidad {nombre.lower()}: Spearman 2020-2022 vs 2023-2026 = {rho.statistic:.2f}; "
          f"de los 9 primeros de 2020-2022, {len(top_a & top_b)} siguen entre los 9 primeros de 2023-2026 "
          "(empates en el puesto 9 resueltos por orden de código)")
    cat, etiquetas = categorias_mapa(H.sum(axis=1))
    w("Categorías del mapa (número de circuitos): "
      + "; ".join(f"{e}: {int((cat == e).sum())}" for e in etiquetas))
    r1 = figura_serie(sh, sd, DIR_FIG / "figura_serie.png")
    r2 = figura_mapa({c: poligonos[c] for c in codigos}, cat, etiquetas, DIR_FIG / "figura_mapa.png")
    w(f"Figuras: {r1.relative_to(RAIZ_APP)}; {r2.relative_to(RAIZ_APP)}")

    texto = "\n".join(L) + "\n"
    SALIDA.write_text(texto, encoding="utf-8")
    sys.stdout.buffer.write(texto.encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
