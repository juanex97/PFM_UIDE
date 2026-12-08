"""
Ejecución única de la Tesis v4 (tarea 5 del plan ejecutable de la v4).

Con los hiperparámetros del protocolo congelado (nunca se vuelven a elegir) calcula:
  - los modelos en los tres cortes del apartado 3.1.7: origen móvil 2023-2026 (42
    ventanas), 2025-2026 (18) y la prueba de 2026 (6, con un modelo reentrenado una vez
    con las 70 ventanas que terminan antes de 2026);
  - las líneas base (al azar, mes anterior, 12 y 36 meses), el oráculo y la lista fija
    ideal, esta con los homicidios de cada corte (decisión del 07/12/2026);
  - el contraste exploratorio del modelo elegido frente a la base de 36 meses (bootstrap
    de bloques de 3 ventanas, sin valor p);
  - los análisis del apartado 4.8 (decididos el 07/12/2026): coeficientes e importancias,
    errores y captura por grupo de segmentación, y sensibilidad;
  - la priorización de septiembre a noviembre de 2026, con hasta tres familias de
    variables que más elevan el riesgo de cada circuito (decisión «Sumar por familia»).

Ningún archivo guarda si hubo homicidio por circuito y ventana, ni probabilidades.
Toda cifra por grupo menor de 3 se oculta («<3»); si en una columna queda una sola, se
reserva también la siguiente más baja (apartado 3.1.8).

`ejecutar` solo debe llamarse en la tarea 7, con autorización expresa del usuario.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import modelado as M
from . import modelado_v2 as V
from . import modelado_v3 as T
from . import protocolo_v4 as PR
from . import seleccion_v4 as S

INICIO_MOVIL = pd.Period("2023-01", "M")
INICIO_PRUEBA = pd.Period("2026-01", "M")
CORTES = ("2023-2026", "2025-2026", "prueba_2026")
BASES = ("base_azar", "base_mes", "base_12m", "base_36m")
REFERENCIAS = ("oraculo", "lista_fija_ideal")
RESERVADO = "Reservado"
CATEGORIAS = [(9, "Muy alto"), (18, "Alto"), (36, "Medio"), (10_000, "Bajo")]
CORTES_CURVA = (9, 18, 36, 92)       # límites de los tramos de la curva del tablero
# familias de variables que distinguen a un circuito de otro (se excluye el contexto de Quito)
FAMILIAS = {"historia": V.GRUPOS["historia"], "espacial": V.GRUPOS["espacial"],
            "desaparecidas": V.GRUPOS["ocurrencia"], "censo": V.GRUPOS["censo"]}


# ---------------------------------------------------------------------------
# Predicciones
# ---------------------------------------------------------------------------
def puntajes_base(d: pd.DataFrame) -> pd.DataFrame:
    return d.assign(base_azar=0.0, base_mes=d["h_1"], base_12m=d["h_12"], base_36m=d["h_36"])


def _etiquetadas(t: pd.DataFrame) -> pd.DataFrame:
    return t[t["y"].notna()]


def origen_movil(t: pd.DataFrame, especs: dict, elegidos: dict,
                 desde: pd.Period = INICIO_MOVIL) -> pd.DataFrame:
    """Cada ventana desde `desde` se predice con un modelo entrenado solo con las anteriores."""
    etiq = _etiquetadas(t)
    partes = []
    for mes in sorted(m for m in etiq["objetivo"].unique() if m >= desde):
        prueba = etiq[etiq["objetivo"] == mes].copy()
        ent = etiq[(etiq["objetivo"] >= T.INICIO_LARGO) & (etiq["objetivo_fin"] < mes)]
        for nombre, (tipo, _, cols) in especs.items():
            prueba[nombre] = T.predecir(tipo, T.ajustar(tipo, elegidos[nombre], ent, cols), prueba, cols)
        partes.append(prueba)
    return puntajes_base(pd.concat(partes))


def prueba_2026(t: pd.DataFrame, especs: dict, elegidos: dict) -> pd.DataFrame:
    """Reentrena una vez con las ventanas que terminan antes de 2026 y predice las 6 de la prueba."""
    ent = T.tramo(t, T.INICIO_LARGO, INICIO_PRUEBA - 1)
    prueba = T.tramo(t, INICIO_PRUEBA, M.M_FIN).copy()
    for nombre, (tipo, _, cols) in especs.items():
        prueba[nombre] = T.predecir(tipo, T.ajustar(tipo, elegidos[nombre], ent, cols), prueba, cols)
    return puntajes_base(prueba)


def referencias(d: pd.DataFrame) -> pd.DataFrame:
    """Oráculo (lo que ocurrió en cada ventana) y lista fija ideal (los homicidios del corte)."""
    total = d.groupby("circuito")["homicidios_objetivo"].sum()
    return d.assign(oraculo=d["homicidios_objetivo"], lista_fija_ideal=d["circuito"].map(total))


def por_corte(movil: pd.DataFrame, prueba: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"2023-2026": referencias(movil),
            "2025-2026": referencias(movil[movil["objetivo"] >= pd.Period("2025-01", "M")]),
            "prueba_2026": referencias(prueba)}


# ---------------------------------------------------------------------------
# Métricas y contraste
# ---------------------------------------------------------------------------
def k_de(fraccion: float, n: int) -> int:
    """Circuitos priorizados: la parte entera, como 9 = int(0,10 × 92); al menos 1."""
    return max(1, int(fraccion * n))


def mensual(d: pd.DataFrame, km2: pd.Series, columnas: list[str]) -> pd.DataFrame:
    return pd.concat([M.metricas_mensuales(d, c, km2).assign(modelo=c) for c in columnas])


def _columnas(d: pd.DataFrame, modelos: list[str]) -> list[str]:
    return [*modelos, *BASES, *REFERENCIAS]


def metricas(cortes: dict, km2: pd.Series, modelos: list[str]) -> pd.DataFrame:
    filas = []
    for corte, d in cortes.items():
        caps = {}
        for c in _columnas(d, modelos):
            r = M.resumen_metricas(d, c, km2, c in modelos)
            caps[c] = r["captura_top10"]
            filas.append({"corte": corte, "modelo": c, "ventanas": d["objetivo"].nunique(),
                          "captura": r["captura_top10"], "precision": r["precision_top10"],
                          "pai": r["pai_area"], "pr_auc": r["pr_auc"], "roc_auc": r["roc_auc"],
                          "brier": r["brier"]})
        for f in filas:
            if f["corte"] == corte:
                f["prop_oraculo"] = f["captura"] / caps["oraculo"]
                f["prop_lista_fija_ideal"] = f["captura"] / caps["lista_fija_ideal"]
    return pd.DataFrame(filas)


def contraste(cortes: dict, km2: pd.Series, modelo: str = "poisson", bloque: int = 3) -> pd.DataFrame:
    filas = []
    for corte, d in cortes.items():
        r = T.comparar_bloques(mensual(d, km2, [modelo, "base_36m"]), modelo, bloque=bloque)
        filas.append({"corte": corte, "modelo": modelo, "bloque": bloque, "ventanas": r["meses"],
                      "diferencia_media_pp": r["diferencia_media_pp"], "ic95_inf_pp": r["ic95_inf_pp"],
                      "ic95_sup_pp": r["ic95_sup_pp"], "ventanas_ganadas": r["meses_mejor"]})
    return pd.DataFrame(filas)


def _captura_k(d: pd.DataFrame, score: str, k: int) -> float:
    caps = [M.esperado_top(g[score].to_numpy(), g["homicidios_objetivo"].to_numpy(), k)
            / g["homicidios_objetivo"].sum()
            for _, g in d.groupby("objetivo") if g["homicidios_objetivo"].sum() > 0]
    return float(np.mean(caps))


def curva_cobertura(d: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """Captura media por ventana según cuántos circuitos se prioricen (1 a todos)."""
    n = d.groupby("objetivo").size().max()
    filas = [{"circuitos": k, "porcentaje": k / n, **{c: _captura_k(d, c, k) for c in columnas}}
             for k in range(1, n + 1)]
    return pd.DataFrame(filas)


def _cuentas_por_tramo(d: pd.DataFrame, linea: str, panel: pd.DataFrame,
                       fronteras: list[int]) -> list[int]:
    """
    Homicidios distintos de cada tramo (puestos entre dos fronteras) para una línea.

    Decidido el 07/12/2026 (nota 08): un circuito cuenta para un tramo en una ventana solo
    si queda dentro con cualquier desempate; sus homicidios se toman del panel mensual en
    los meses de las ventanas donde cuenta, cada uno una sola vez aunque las ventanas se
    solapen.
    """
    limites = [0, *fronteras]
    meses = [{} for _ in fronteras]            # tramo -> circuito -> meses cubiertos
    for _, g in d.groupby("objetivo"):
        puntaje = g[linea].to_numpy(dtype=float)
        mayor = (puntaje[None, :] > puntaje[:, None]).sum(axis=1)
        igual = (puntaje[None, :] == puntaje[:, None]).sum(axis=1)
        cubiertos = set(pd.period_range(g["objetivo"].iloc[0], g["objetivo_fin"].iloc[0], freq="M"))
        for j, (lo, hi) in enumerate(zip(limites[:-1], limites[1:])):
            seguro = (mayor >= lo) & (mayor + igual <= hi)
            for c in g["circuito"].to_numpy()[seguro]:
                meses[j].setdefault(c, set()).update(cubiertos)
    return [int(sum(panel.loc[c, sorted(ms)].sum() for c, ms in tramo.items())) for tramo in meses]


def puntos_curva(d: pd.DataFrame, columnas: list[str], panel: pd.DataFrame,
                 cortes: tuple = CORTES_CURVA, minimo: int = 3) -> list[int]:
    """
    Puntos de la curva que se pueden mostrar: si un tramo tiene menos de `minimo` homicidios
    distintos en cualquiera de las líneas, se une con el siguiente (el último, con el
    anterior) en todas las líneas, y se repite hasta que todos cumplan.
    """
    n = d.groupby("objetivo").size().max()
    if cortes[-1] != n:
        raise ValueError(f"El último corte ({cortes[-1]}) debe ser el número de circuitos ({n})")
    fronteras = list(cortes)
    while len(fronteras) > 1:
        cuentas = [_cuentas_por_tramo(d, c, panel, fronteras) for c in columnas]
        falla = [j for j in range(len(fronteras)) if any(cu[j] < minimo for cu in cuentas)]
        if not falla:
            break
        j = falla[0]
        fronteras.remove(fronteras[j] if j < len(fronteras) - 1 else fronteras[j - 1])
    return fronteras


def curva_tablero(d: pd.DataFrame, columnas: list[str], panel: pd.DataFrame,
                  cortes: tuple = CORTES_CURVA) -> pd.DataFrame:
    """Captura media por ventana solo en los puntos que cumplen el mínimo de 3 (para el tablero)."""
    puntos = puntos_curva(d, columnas, panel, cortes)
    return pd.DataFrame({"circuitos": puntos,
                         **{c: [_captura_k(d, c, k) for k in puntos] for c in columnas}})


# ---------------------------------------------------------------------------
# Apartado 4.8
# ---------------------------------------------------------------------------
def coeficientes(modelo) -> pd.DataFrame:
    """Coeficientes del modelo lineal sobre variables estandarizadas (efecto de 1 DE)."""
    c = V.coeficientes(modelo)
    return pd.DataFrame({"variable": c.index, "coeficiente": c["coeficiente"].to_numpy(),
                         "razon_por_1_de": c["razón por 1 DE"].to_numpy()})


def importancias_lgbm(modelo, columnas: list[str]) -> pd.DataFrame:
    g = modelo.booster_.feature_importance(importance_type="gain")
    return pd.DataFrame({"variable": list(columnas), "ganancia": g, "proporcion": g / g.sum()}) \
        .sort_values("ganancia", ascending=False, ignore_index=True)


def _pesos_top(score: np.ndarray, k: int) -> np.ndarray:
    """Peso de cada circuito en los k primeros; los empatados en el corte comparten los lugares."""
    umbral = np.sort(score)[::-1][k - 1]
    arriba, empate = score > umbral, score == umbral
    return np.where(arriba, 1.0, np.where(empate, (k - arriba.sum()) / empate.sum(), 0.0))


def _suprimir_columna(valores: pd.Series) -> pd.Series:
    """«<3» si es menor de 3; si queda una sola, se reserva también la siguiente más baja."""
    texto = valores.map(lambda v: "<3" if v < 3 else f"{v:.1f}".rstrip("0").rstrip("."))
    if (valores < 3).sum() == 1:
        resto = valores[valores >= 3]
        if len(resto):
            texto[resto.idxmin()] = RESERVADO
    return texto


def _por_grupo(cortes: dict, modelo: str) -> pd.DataFrame:
    filas = []
    for corte, d in cortes.items():
        partes = []
        for _, g in d.groupby("objetivo"):
            w = _pesos_top(g[modelo].to_numpy(), k_de(0.10, len(g)))
            partes.append(pd.DataFrame({"grupo": g["cluster"].to_numpy(),
                                        "n": g["homicidios_objetivo"].to_numpy(),
                                        "captados": w * g["homicidios_objetivo"].to_numpy()}))
        a = pd.concat(partes).groupby("grupo").sum()
        for grupo, r in a.iterrows():
            filas.append({"corte": corte, "grupo": grupo, "homicidios": r["n"],
                          "captados": r["captados"], "fuera": r["n"] - r["captados"]})
    return pd.DataFrame(filas)


def _ocultar(tabla: pd.DataFrame, conteos: list[str], proporciones: list[str]) -> pd.DataFrame:
    out = tabla.copy()
    for corte, idx in tabla.groupby("corte").groups.items():
        for c in conteos:
            out.loc[idx, c] = _suprimir_columna(tabla.loc[idx, c].astype(float))
    oculta = out[conteos].isin(["<3", RESERVADO]).any(axis=1)
    out.loc[oculta, proporciones] = np.nan
    return out


def errores_por_grupo(cortes: dict, modelo: str = "poisson", suprimir: bool = True) -> pd.DataFrame:
    a = _por_grupo(cortes, modelo)
    a["proporcion_fuera"] = a["fuera"] / a["homicidios"]
    a = a[["corte", "grupo", "homicidios", "fuera", "proporcion_fuera"]]
    return _ocultar(a.astype({"homicidios": object, "fuera": object}), ["homicidios", "fuera"],
                    ["proporcion_fuera"]) if suprimir else a


def captura_por_grupo(cortes: dict, modelo: str = "poisson", suprimir: bool = True) -> pd.DataFrame:
    a = _por_grupo(cortes, modelo)
    a["captura"] = a["captados"] / a["homicidios"]
    a = a[["corte", "grupo", "homicidios", "captados", "captura"]]
    return _ocultar(a.astype({"homicidios": object, "captados": object}), ["homicidios", "captados"],
                    ["captura"]) if suprimir else a


def sensibilidad(cortes: dict, km2: pd.Series, modelo: str = "poisson") -> pd.DataFrame:
    filas = []
    for bloque in (2, 4):
        c = contraste(cortes, km2, modelo, bloque=bloque)
        for r in c.to_dict("records"):
            filas.append({"corte": r["corte"], "analisis": f"bloques de {bloque}",
                          **{k: r[k] for k in ("diferencia_media_pp", "ic95_inf_pp", "ic95_sup_pp",
                                               "ventanas_ganadas")}})
    for fraccion, rotulo in ((0.05, "5 % de los circuitos"), (0.20, "20 % de los circuitos")):
        for corte, d in cortes.items():
            k = k_de(fraccion, d.groupby("objetivo").size().max())
            filas.append({"corte": corte, "analisis": rotulo, "circuitos": k,
                          "captura_modelo": _captura_k(d, modelo, k),
                          "captura_base": _captura_k(d, "base_36m", k)})
    return pd.DataFrame(filas)


# ---------------------------------------------------------------------------
# Priorización de septiembre a noviembre de 2026
# ---------------------------------------------------------------------------
def puestos(p: pd.Series) -> pd.Series:
    """Puesto 1 = mayor valor; empates por código de circuito (índice)."""
    orden = sorted(p.index, key=lambda c: (-p[c], c))
    return pd.Series(range(1, len(orden) + 1), index=orden)


def categoria(puesto: pd.Series) -> pd.Series:
    return puesto.map(lambda x: next(nombre for tope, nombre in CATEGORIAS if x <= tope))


def _familia(variable: str) -> str | None:
    if variable == "cluster" or variable.startswith("cl_"):
        return "grupo"
    return next((f for f, vs in FAMILIAS.items() if variable in vs), None)


def familias_que_suben(aportes: np.ndarray, nombres: list[str], maximo: int = 3) -> list[list[str]]:
    """Por fila, las familias con suma de aportes positiva, de mayor a menor, hasta `maximo`."""
    fam = [_familia(n) for n in nombres]
    salida = []
    for fila in np.atleast_2d(aportes):
        suma = {}
        for f, v in zip(fam, fila):
            if f is not None:
                suma[f] = suma.get(f, 0.0) + float(v)
        positivas = sorted((f for f in suma if suma[f] > 0), key=lambda f: -suma[f])
        salida.append(positivas[:maximo])
    return salida


def modelo_final(t: pd.DataFrame, especs: dict, nombre: str, params: dict):
    """Reentrena con todas las ventanas con resultado, hasta la de junio a agosto de 2026."""
    tipo, _, cols = especs[nombre]
    etiq = _etiquetadas(t)
    return T.ajustar(tipo, params, etiq[etiq["objetivo"] >= T.INICIO_LARGO], cols)


def priorizar(t: pd.DataFrame, especs: dict, elegido: str, params: dict) -> pd.DataFrame:
    tipo, _, cols = especs[elegido]
    modelo = modelo_final(t, especs, elegido, params)
    nuevo = t[t["objetivo"] == M.M_FIN + 1].copy()
    prob = pd.Series(T.predecir(tipo, modelo, nuevo, cols), index=nuevo["circuito"].to_numpy())
    aportes, nombres = T.contribuciones(tipo, modelo, nuevo, cols)
    fam = dict(zip(nuevo["circuito"], familias_que_suben(aportes, nombres)))
    p, p36 = puestos(prob), puestos(nuevo.set_index("circuito")["h_36"])
    salida = pd.DataFrame({"circuito": p.index, "puesto": p.to_numpy()})
    salida["categoria"] = categoria(salida["puesto"]).to_numpy()
    salida["h_36"] = salida["circuito"].map(nuevo.set_index("circuito")["h_36"]).to_numpy()
    salida["puesto_36m"] = salida["circuito"].map(p36).to_numpy()
    salida["familias"] = salida["circuito"].map(lambda c: ";".join(fam[c]))
    return salida


# ---------------------------------------------------------------------------
# Ejecución única
# ---------------------------------------------------------------------------
def _tuplas(params: dict) -> dict:
    """El JSON guarda las tuplas como listas (capas de la red)."""
    return {k: tuple(v) if isinstance(v, list) else v for k, v in params.items()}


def ejecutar(t: pd.DataFrame, ruta_protocolo: Path, destino: Path, km2: pd.Series,
             homicidios_mensuales: pd.DataFrame, especs: dict | None = None,
             raiz: Path = config.RAIZ, cortes_curva: tuple = CORTES_CURVA) -> dict:
    """
    Verifica el protocolo, calcula todo una sola vez y lo guarda en `destino`.

    `homicidios_mensuales`: homicidios por circuito (filas) y mes (columnas, Period); con
    él se comprueba el mínimo de 3 homicidios distintos de cada tramo de la curva del tablero.
    """
    especs = S.ESPECS if especs is None else especs
    protocolo = PR.verificar(ruta_protocolo, raiz)
    destino = Path(destino)
    if destino.exists() and any(destino.iterdir()):
        raise FileExistsError(f"Ya hay resultados en {destino}: la ejecución no se repite")
    if "bym" in especs and T.Contexto.W is None:
        raise ValueError("El BYM necesita modelado_v3.Contexto (vecindad y códigos) antes de ejecutar")
    elegidos = {n: _tuplas(protocolo["hiperparametros"][n]) for n in especs}
    elegido = protocolo["modelo_elegido"]
    modelos = list(especs)

    cortes = por_corte(origen_movil(t, especs, elegidos), prueba_2026(t, especs, elegidos))
    salidas = {
        "metricas.csv": metricas(cortes, km2, modelos),
        "mensual.csv": pd.concat([mensual(d, km2, _columnas(d, modelos)).assign(corte=c)
                                  for c, d in cortes.items()]),
        "contraste.csv": contraste(cortes, km2, elegido),
        "sensibilidad.csv": sensibilidad(cortes, km2, elegido),
        "errores_por_grupo.csv": errores_por_grupo(cortes, elegido),
        "captura_por_grupo.csv": captura_por_grupo(cortes, elegido),
        "coeficientes.csv": coeficientes(modelo_final(t, especs, elegido, elegidos[elegido])),
        "curva_cobertura.csv": curva_cobertura(cortes["prueba_2026"],
                                               [elegido, "base_36m", *REFERENCIAS]),
        "curva_tablero.csv": curva_tablero(cortes["prueba_2026"], [elegido, "base_36m", "oraculo"],
                                           homicidios_mensuales, cortes_curva),
        "prioridad_2026-09_11.csv": priorizar(t, especs, elegido, elegidos[elegido]),
    }
    if "lgbm" in especs:
        salidas["importancias_lgbm.csv"] = importancias_lgbm(
            modelo_final(t, especs, "lgbm", elegidos["lgbm"]), especs["lgbm"][2])

    destino.mkdir(parents=True, exist_ok=True)
    for nombre, tabla in salidas.items():
        tabla.to_csv(destino / nombre, index=False, encoding="utf-8")
    resumen = {"fecha": datetime.now().isoformat(timespec="seconds"), "modelo_elegido": elegido,
               "protocolo": str(ruta_protocolo),
               "ventanas": {c: int(d["objetivo"].nunique()) for c, d in cortes.items()},
               "archivos": sorted(salidas)}
    (destino / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    return resumen
