"""
Aporte del grupo de segmentación: cada modelo con y sin la variable `cluster`
(compromiso del apartado 2.2.1 de la Tesis v4; diseño en
docs/2026-12-06-con-sin-segmentacion-design.md).

Solo usa ventanas que terminan a más tardar en diciembre de 2025: la validación de
2025 y el origen móvil de 2023 a 2025. No predice ni evalúa ninguna ventana de
2026. No modifica el código de la aplicación; importa sus funciones.

Uso (desde 04_Codigo, con ~/.venv-tesis313):
    python -B analisis/con_sin_segmentacion.py
La salida se guarda en analisis/con_sin_segmentacion_salida.txt.
No imprime conteos por circuito.
"""
import sys
import warnings
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
from src import modelado as M          # noqa: E402
from src import modelado_v3 as T       # noqa: E402

TOPE = pd.Period("2025-12", "M")
VAL = (pd.Period("2025-01", "M"), pd.Period("2025-12", "M"))
MOVIL_DESDE = pd.Period("2023-01", "M")
MODELOS = {
    "logit": ("logit", M.GRILLA_LOGIT, T.VARS_V2),
    "poisson": ("poisson", M.GRILLA_POISSON, T.VARS_V2),
    "poisson_tasa": ("poisson_tasa", T.GRILLA_TASA, T.VARS_V2_TASA),
    "lgbm": ("lgbm", M.GRILLA_LGBM, T.VARS_V2),
    "mlp": ("mlp", M.GRILLA_MLP, T.VARS_V2),
}


def especificaciones(modelos: dict) -> dict:
    """Cada modelo con sus columnas y una versión `_sin` que solo quita `cluster`."""
    e = {}
    for nombre, (tipo, grilla, cols) in modelos.items():
        e[nombre] = (tipo, grilla, cols)
        e[f"{nombre}_sin"] = (tipo, grilla, [c for c in cols if c != "cluster"])
    return e


def verificar_tope(d: pd.DataFrame) -> None:
    if (d["objetivo_fin"] > TOPE).any():
        raise ValueError(f"Hay ventanas que terminan después de {TOPE} (diciembre de 2025)")


def _predecir(tipo, modelo, d, cols):
    verificar_tope(d)
    return T.predecir(tipo, modelo, d, cols)


def elegir(t: pd.DataFrame, especs: dict, km2: pd.Series) -> dict:
    """Hiperparámetros de cada especificación con la validación 2025 (como T.evaluar)."""
    ent = T.tramo(t, T.INICIO_LARGO, VAL[0] - 1)
    val = T.tramo(t, *VAL)
    elegidos = {}
    for nombre, (tipo, grilla, cols) in especs.items():
        mejor = None
        for params in grilla:
            m = T.ajustar(tipo, params, ent, cols)
            r = M.resumen_metricas(val.assign(p=_predecir(tipo, m, val, cols)), "p", km2, True)
            if mejor is None or (r["captura_top10"], r["pr_auc"]) > mejor[0]:
                mejor = ((r["captura_top10"], r["pr_auc"]), params)
        elegidos[nombre] = mejor[1]
    return elegidos


def validacion(t, especs, elegidos, km2):
    """Métricas mensuales y PR-AUC de cada especificación en las ventanas de 2025."""
    ent = T.tramo(t, T.INICIO_LARGO, VAL[0] - 1)
    val = T.tramo(t, *VAL).copy()
    partes, prauc = [], {}
    for nombre, (tipo, _, cols) in especs.items():
        val[nombre] = _predecir(tipo, T.ajustar(tipo, elegidos[nombre], ent, cols), val, cols)
        partes.append(M.metricas_mensuales(val, nombre, km2).assign(modelo=nombre))
        prauc[nombre] = average_precision_score(val["y"], val[nombre])
    return pd.concat(partes, ignore_index=True), prauc


def origen_movil(t, especs, elegidos, km2, desde: pd.Period = MOVIL_DESDE):
    """Cada ventana desde `desde` hasta el tope, con un modelo reentrenado solo con ventanas previas."""
    etiquetados = t[t["y"].notna()]
    partes, todas = [], []
    for mes in pd.period_range(desde, TOPE, freq="M"):
        te = etiquetados[(etiquetados["objetivo"] == mes) & (etiquetados["objetivo_fin"] <= TOPE)].copy()
        if te.empty:
            continue
        tr = etiquetados[(etiquetados["objetivo"] >= T.INICIO_LARGO) & (etiquetados["objetivo_fin"] < mes)]
        for nombre, (tipo, _, cols) in especs.items():
            te[nombre] = _predecir(tipo, T.ajustar(tipo, elegidos[nombre], tr, cols), te, cols)
            partes.append(M.metricas_mensuales(te, nombre, km2).assign(modelo=nombre))
        todas.append(te)
    todas = pd.concat(todas, ignore_index=True)
    prauc = {n: average_precision_score(todas["y"], todas[n]) for n in especs}
    return pd.concat(partes, ignore_index=True), prauc


NOMBRE = {"logit": "Regresión logística", "poisson": "Poisson (conteos)", "poisson_tasa": "Poisson de tasas",
          "lgbm": "LightGBM", "mlp": "Red neuronal (MLP)"}


def resumen(mensual: pd.DataFrame, prauc: dict, elegidos: dict) -> pd.DataFrame:
    filas = []
    for nombre in MODELOS:
        sin = f"{nombre}_sin"
        a = mensual[mensual.modelo == nombre].set_index("objetivo")["captura"]
        b = mensual[mensual.modelo == sin].set_index("objetivo")["captura"]
        dif = (a - b).dropna()
        c = T.comparar_bloques(mensual, modelo=nombre, base=sin, bloque=3, n=10_000)
        filas.append({
            "modelo": NOMBRE[nombre], "ventanas": len(dif),
            "captura@9 con": f"{100 * a.mean():.1f} %", "captura@9 sin": f"{100 * b.mean():.1f} %",
            "con − sin (pp)": f"{c['diferencia_media_pp']:+.1f}",
            "IC 95 % (pp)": f"{c['ic95_inf_pp']:+.1f} a {c['ic95_sup_pp']:+.1f}",
            "gana con / sin / empate": f"{int((dif > 0).sum())} / {int((dif < 0).sum())} / {int((dif == 0).sum())}",
            "PR-AUC con": f"{prauc[nombre]:.3f}", "PR-AUC sin": f"{prauc[sin]:.3f}",
            "hiperparámetros con": elegidos[nombre], "hiperparámetros sin": elegidos[sin]})
    return pd.DataFrame(filas).set_index("modelo")


def main():
    from src import censo
    codigos, poligonos, _, km2 = M.universo()
    W = M.vecindad(codigos, poligonos)
    estructura = censo.cargar(codigos)
    P = T.paneles(codigos)
    T.Contexto.W, T.Contexto.codigos = W, codigos
    cluster, _ = T.segmentar(P, "larga")
    t = T.tabla(P, W, cluster, estructura, 3)
    t = t[t["objetivo_fin"] <= TOPE]                 # nada de 2026 a partir de aquí
    verificar_tope(t)

    especs = especificaciones(MODELOS)
    elegidos = elegir(t, especs, km2)
    m_val, p_val = validacion(t, especs, elegidos, km2)
    m_mov, p_mov = origen_movil(t, especs, elegidos, km2)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    texto = "\n".join([
        "Modelo con y sin el grupo de segmentación (variable `cluster`), horizonte de 3 meses.",
        f"Solo ventanas que terminan a más tardar en {TOPE}. Hiperparámetros elegidos por separado",
        "para cada versión con la validación 2025 (mayor captura@9; desempate por PR-AUC).",
        "IC 95 %: bootstrap de bloques de 3 ventanas, 10.000 repeticiones, semilla 0.",
        "", "[1] Validación 2025 (10 ventanas)", resumen(m_val, p_val, elegidos).to_string(),
        "", "[2] Origen móvil 2023-2025 (34 ventanas)", resumen(m_mov, p_mov, elegidos).to_string(), ""])
    print(texto)
    Path(__file__).with_name("con_sin_segmentacion_salida.txt").write_text(texto + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
