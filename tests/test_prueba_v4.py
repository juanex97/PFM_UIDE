"""Pruebas de src/prueba_v4.py (tarea 5 del plan ejecutable de la v4), solo con datos sintéticos.

La ejecución única de la v4 calcula los seis modelos en los tres cortes (3.1.7), con las
líneas base, el oráculo, la lista fija ideal por corte, el contraste con bootstrap de
bloques, los análisis del 4.8 y la priorización de septiembre a noviembre de 2026.
Aquí todo corre sobre el mundo sintético de tests/test_modelado_v3.py: no hay datos
reales ni resultados de 2026.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_prueba_v4.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import modelado as M  # noqa: E402
from src import modelado_v3 as T  # noqa: E402
from src import protocolo_v4 as PR  # noqa: E402
from src import prueba_v4 as R  # noqa: E402
from tests.test_modelado_v3 import CIRCUITOS, paneles, tabla  # noqa: E402

KM2 = pd.Series(np.linspace(1, 3, len(CIRCUITOS)), index=CIRCUITOS)
PANEL = paneles()["homicidios"]                     # homicidios por circuito y mes (sintético)
CORTES_SINTETICOS = (3, 6, 9, 12)                   # los 12 circuitos sintéticos, no 9/18/36/92
COLS = ["h_1", "h_2_3", "h_4_12", "h_13_36", "vec_h_12", "des_12", "cen_desventaja",
        "quito_h_12", "mes_sen", "cluster"]
ESPECS_MIN = {"logit": ("logit", [dict(C=1.0, class_weight=None)], COLS),
              "poisson": ("poisson", [dict(alpha=0.01)], COLS),
              "lgbm": ("lgbm", [dict(n_estimators=20, learning_rate=0.03, num_leaves=7,
                                     min_child_samples=20, class_weight=None)], COLS)}
ELEGIDOS = {"logit": dict(C=1.0, class_weight=None), "poisson": dict(alpha=0.01),
            "lgbm": dict(n_estimators=20, learning_rate=0.03, num_leaves=7,
                         min_child_samples=20, class_weight=None)}


@pytest.fixture(scope="module")
def t():
    return tabla(paneles())


@pytest.fixture(scope="module")
def res(t):
    movil = R.origen_movil(t, ESPECS_MIN, ELEGIDOS)
    prueba = R.prueba_2026(t, ESPECS_MIN, ELEGIDOS)
    return R.por_corte(movil, prueba)


# --------------------------------------------------------------------------- cortes
def test_cortes_tienen_42_18_y_6_ventanas(res):
    assert list(res) == ["2023-2026", "2025-2026", "prueba_2026"]
    assert [res[c]["objetivo"].nunique() for c in res] == [42, 18, 6]
    assert res["2023-2026"]["objetivo"].min() == pd.Period("2023-01", "M")
    assert res["2023-2026"]["objetivo"].max() == pd.Period("2026-06", "M")
    assert res["2025-2026"]["objetivo"].min() == pd.Period("2025-01", "M")


def test_cada_corte_trae_modelos_bases_y_referencias(res):
    esperadas = {*ESPECS_MIN, "base_azar", "base_mes", "base_12m", "base_36m",
                 "oraculo", "lista_fija_ideal"}
    for d in res.values():
        assert esperadas <= set(d.columns)


def test_puntajes_base(t):
    d = R.puntajes_base(t.head(30))
    assert (d["base_azar"] == 0).all()
    assert (d["base_mes"] == d["h_1"]).all() and (d["base_12m"] == d["h_12"]).all()
    assert (d["base_36m"] == d["h_36"]).all()


def test_origen_movil_entrena_solo_con_el_pasado(t, monkeypatch):
    llamadas = []

    def ajustar(tipo, params, d, columnas):
        return {"fin": d["objetivo_fin"].max(), "inicio": d["objetivo"].min()}

    def predecir(tipo, modelo, d, columnas):
        llamadas.append((modelo["fin"], modelo["inicio"], d["objetivo"].min(), d["objetivo"].nunique()))
        return np.zeros(len(d))

    monkeypatch.setattr(T, "ajustar", ajustar)
    monkeypatch.setattr(T, "predecir", predecir)
    R.origen_movil(t, ESPECS_MIN, ELEGIDOS)
    assert len(llamadas) == 42 * len(ESPECS_MIN)
    for fin, inicio, primero, n in llamadas:
        assert n == 1 and fin < primero and inicio == T.INICIO_LARGO


def test_prueba_2026_reentrena_una_vez_con_70_ventanas(t, monkeypatch):
    entrenos, predichos = [], []

    def ajustar(tipo, params, d, columnas):
        entrenos.append((d["objetivo"].nunique(), d["objetivo"].min(), d["objetivo_fin"].max()))
        return None

    def predecir(tipo, modelo, d, columnas):
        predichos.append((d["objetivo"].nunique(), d["objetivo"].min(), d["objetivo_fin"].max()))
        return np.zeros(len(d))

    monkeypatch.setattr(T, "ajustar", ajustar)
    monkeypatch.setattr(T, "predecir", predecir)
    R.prueba_2026(t, ESPECS_MIN, ELEGIDOS)
    assert set(entrenos) == {(70, pd.Period("2020-01", "M"), pd.Period("2025-12", "M"))}
    assert len(entrenos) == len(ESPECS_MIN)
    assert set(predichos) == {(6, pd.Period("2026-01", "M"), pd.Period("2026-08", "M"))}


# --------------------------------------------------------------------- referencias
def test_lista_fija_ideal_cambia_con_el_corte(res):
    for d in res.values():
        suma = d.groupby("circuito")["homicidios_objetivo"].sum()
        assert (d["lista_fija_ideal"] == d["circuito"].map(suma)).all()
    a = res["2023-2026"].groupby("circuito")["lista_fija_ideal"].first()
    b = res["prueba_2026"].groupby("circuito")["lista_fija_ideal"].first()
    assert not a.equals(b)


def test_oraculo_es_el_maximo_en_cada_ventana(res):
    for d in res.values():
        m = R.mensual(d, KM2, [*ESPECS_MIN, "base_36m", "lista_fija_ideal", "oraculo"])
        cap = m.pivot(index="objetivo", columns="modelo", values="captura")
        otras = cap.drop(columns="oraculo")
        assert (cap["oraculo"] >= otras.max(axis=1) - 1e-12).all()


# ------------------------------------------------------------------------ métricas
def test_metricas_por_modelo_y_corte(res):
    m = R.metricas(res, KM2, list(ESPECS_MIN))
    assert set(m["corte"]) == set(res)
    assert {"captura", "precision", "pai", "pr_auc", "roc_auc", "brier",
            "prop_oraculo", "prop_lista_fija_ideal"} <= set(m.columns)
    modelos = m[m["modelo"].isin(ESPECS_MIN)]
    assert modelos["brier"].notna().all()
    assert m[m["modelo"].str.startswith("base_")]["brier"].isna().all()
    oraculo = m[m["modelo"] == "oraculo"]
    assert np.allclose(oraculo["prop_oraculo"], 1.0)


def test_contraste_tiene_tres_cortes_y_no_tiene_valor_p(res):
    c = R.contraste(res, KM2, modelo="poisson")
    assert list(c["corte"]) == ["2023-2026", "2025-2026", "prueba_2026"]
    assert list(c["ventanas"]) == [42, 18, 6]
    assert {"diferencia_media_pp", "ic95_inf_pp", "ic95_sup_pp", "ventanas_ganadas"} <= set(c.columns)
    assert not {"p", "valor_p", "p_valor"} & set(c.columns)
    assert (c["ic95_inf_pp"] <= c["ic95_sup_pp"]).all()


def test_curva_de_cobertura(res):
    c = R.curva_cobertura(res["prueba_2026"], ["poisson", "base_36m", "oraculo", "lista_fija_ideal"])
    n = len(CIRCUITOS)
    assert list(c["circuitos"]) == list(range(1, n + 1))
    assert np.allclose(c.iloc[-1][["poisson", "base_36m", "oraculo"]].astype(float), 1.0)
    assert (c["oraculo"].diff().dropna() >= -1e-12).all()


# ---------------------------------------------------------------- apartado 4.8
def test_coeficientes_e_importancias(t):
    d = T.tramo(t, T.INICIO_LARGO, pd.Period("2025-12", "M"))
    pois = T.ajustar("poisson", dict(alpha=0.01), d, COLS)
    coef = R.coeficientes(pois)
    assert {"variable", "coeficiente", "razon_por_1_de"} <= set(coef.columns)
    assert np.allclose(coef["razon_por_1_de"], np.exp(coef["coeficiente"]))
    lg = T.ajustar("lgbm", ELEGIDOS["lgbm"], d, COLS)
    imp = R.importancias_lgbm(lg, COLS)
    assert set(imp["variable"]) == set(COLS)
    assert np.isclose(imp["proporcion"].sum(), 1.0)


def _corte_manual():
    """Un corte de 2 ventanas y 20 circuitos: el grupo 3 tiene 2 homicidios en total."""
    filas = []
    for v, objetivo in enumerate(["2026-01", "2026-02"]):
        for i in range(20):
            grupo = 1 if i < 8 else (2 if i < 16 else 3)
            n = 0
            if grupo == 1:
                n = 3 if i < 4 else 1
            elif grupo == 2:
                n = 2 if i in (8, 9, 10) else 0
            elif i == 16 and v == 0:
                n = 2
            filas.append({"circuito": f"C{i:02d}", "objetivo": pd.Period(objetivo, "M"),
                          "cluster": grupo, "homicidios_objetivo": n, "y": float(n > 0),
                          "poisson": 20 - i})
    return {"prueba_2026": pd.DataFrame(filas)}


def test_por_grupo_suprime_menos_de_3_y_reserva_la_siguiente():
    e = R.errores_por_grupo(_corte_manual(), modelo="poisson")
    g = e.set_index("grupo")
    assert g.loc[3, "homicidios"] == "<3"
    # en la columna de homicidios quedó una sola «<3»: se reserva el conteo más bajo siguiente
    assert g.loc[2, "homicidios"] == R.RESERVADO
    assert np.isnan(g.loc[3, "proporcion_fuera"]) and np.isnan(g.loc[2, "proporcion_fuera"])
    visibles = [v for v in e["homicidios"] if v not in ("<3", R.RESERVADO)]
    assert all(float(v) >= 3 for v in visibles)
    for col in ("homicidios", "fuera"):
        ocultas = e[col].isin(["<3", R.RESERVADO]).sum()
        assert ocultas != 1


def test_captura_por_grupo_suma_la_captura_total(res):
    c = R.captura_por_grupo(res, modelo="poisson", suprimir=False)
    for corte, d in res.items():
        total = sum(M.esperado_top(g["poisson"].to_numpy(), g["homicidios_objetivo"].to_numpy(),
                                   R.k_de(0.10, len(g)))
                    for _, g in d.groupby("objetivo"))
        assert np.isclose(c[c["corte"] == corte]["captados"].sum(), total)


def test_errores_mas_captura_es_uno(res):
    e = R.errores_por_grupo(res, modelo="poisson", suprimir=False)
    c = R.captura_por_grupo(res, modelo="poisson", suprimir=False)
    m = e.merge(c, on=["corte", "grupo"])
    assert np.allclose(m["proporcion_fuera"] + m["captura"], 1.0)


def test_k_de_redondea_hacia_abajo_como_con_9():
    assert [R.k_de(f, 92) for f in (0.05, 0.10, 0.20)] == [4, 9, 18]
    assert R.k_de(0.05, 12) == 1


def test_sensibilidad_usa_bloques_2_y_4_y_k_4_y_18(res):
    s = R.sensibilidad(res, KM2, modelo="poisson")
    assert set(s["corte"]) == set(res)
    assert set(s["analisis"]) == {"bloques de 2", "bloques de 4", "5 % de los circuitos",
                                  "20 % de los circuitos"}
    bloques = s[s["analisis"].str.startswith("bloques")]
    assert bloques["diferencia_media_pp"].notna().all()
    ks = s[~s["analisis"].str.startswith("bloques")]
    assert ks["captura_modelo"].notna().all() and ks["captura_base"].notna().all()


# ------------------------------------------------------------------ priorización
def test_priorizacion_es_de_septiembre_a_noviembre(t):
    p = R.priorizar(t, ESPECS_MIN, "poisson", ELEGIDOS["poisson"])
    assert len(p) == len(CIRCUITOS) and set(p["circuito"]) == set(CIRCUITOS)
    assert sorted(p["puesto"]) == list(range(1, len(CIRCUITOS) + 1))
    assert (p["categoria"] == "Muy alto").sum() == 9
    assert not {"probabilidad", "y", "homicidios_objetivo"} & set(p.columns)


def test_priorizacion_reentrena_hasta_junio_agosto_2026(t, monkeypatch):
    vistos = {}

    def ajustar(tipo, params, d, columnas):
        vistos["fin"] = d["objetivo_fin"].max()
        vistos["inicio"] = d["objetivo"].min()
        return None

    def predecir(tipo, modelo, d, columnas):
        vistos["objetivo"] = set(d["objetivo"])
        return np.zeros(len(d))

    monkeypatch.setattr(T, "ajustar", ajustar)
    monkeypatch.setattr(T, "predecir", predecir)
    monkeypatch.setattr(T, "contribuciones", lambda tipo, m, d, c: (np.zeros((len(d), 1)), ["h_1"]))
    R.priorizar(t, ESPECS_MIN, "poisson", ELEGIDOS["poisson"])
    assert vistos["fin"] == pd.Period("2026-08", "M") and vistos["inicio"] == T.INICIO_LARGO
    assert vistos["objetivo"] == {pd.Period("2026-09", "M")}


def test_empates_por_codigo_y_barajar_no_cambia_puestos():
    p = pd.Series([0.5, 0.9, 0.5, 0.1], index=["C03", "C01", "C02", "C04"])
    assert R.puestos(p).to_dict() == {"C01": 1, "C02": 2, "C03": 3, "C04": 4}
    barajado = p.sample(frac=1, random_state=3)
    assert R.puestos(barajado).to_dict() == R.puestos(p).to_dict()


def test_categorias_por_puesto():
    assert list(R.categoria(pd.Series([1, 9, 10, 18, 19, 36, 37, 92]))) == \
        ["Muy alto", "Muy alto", "Alto", "Alto", "Medio", "Medio", "Bajo", "Bajo"]


def test_familias_suman_aportes_positivos_y_excluyen_quito_y_epoca():
    nombres = ["h_1", "h_2_3", "vec_h_12", "des_12", "cen_desventaja", "quito_h_12", "mes_sen", "cl_2"]
    aportes = np.array([[0.2, 0.3, 0.1, -0.4, 0.05, 9.0, 9.0, 0.0],
                        [-1.0, 0.0, -0.1, -0.2, -0.3, 5.0, 5.0, -0.1]])
    f = R.familias_que_suben(aportes, nombres)
    assert f[0] == ["historia", "espacial", "censo"]
    assert f[1] == []


# -------------------------------------------------- puntos de la curva del tablero
# Decididos el 07/12/2026 (nota 08): el mínimo de 3 se comprueba por línea y tramo con los
# homicidios distintos del panel mensual, y los circuitos empatados que cruzan un límite
# no cuentan para ningún tramo. Mundo mínimo: 6 circuitos, dos ventanas que se solapan.
MESES_C = pd.period_range("2026-01", "2026-04", freq="M")
CODIGOS_C = [f"C{i}" for i in range(1, 7)]
CORTES_C = (2, 4, 6)
DESCENDENTE = [6, 5, 4, 3, 2, 1]


def panel_c(**homicidios) -> pd.DataFrame:
    """Homicidios por circuito y mes; ej. C1={'2026-01': 2}."""
    p = pd.DataFrame(0, index=CODIGOS_C, columns=MESES_C)
    for c, meses in homicidios.items():
        for m, n in meses.items():
            p.loc[c, pd.Period(m, "M")] = n
    return p


def mundo_curva(panel: pd.DataFrame, **lineas) -> pd.DataFrame:
    """Dos ventanas (enero-marzo y febrero-abril); cada línea da el mismo puntaje en ambas."""
    filas = []
    for objetivo, fin in ((MESES_C[0], MESES_C[2]), (MESES_C[1], MESES_C[3])):
        meses = pd.period_range(objetivo, fin, freq="M")
        for i, c in enumerate(CODIGOS_C):
            filas.append({"circuito": c, "objetivo": objetivo, "objetivo_fin": fin,
                          "homicidios_objetivo": float(panel.loc[c, meses].sum()),
                          **{n: float(p[i]) for n, p in lineas.items()}})
    return pd.DataFrame(filas)


PARES_DE_3 = dict(C1={"2026-01": 2}, C2={"2026-02": 1}, C3={"2026-03": 2}, C4={"2026-04": 1},
                  C5={"2026-01": 1}, C6={"2026-02": 2})


def test_curva_todos_los_tramos_con_3_o_mas_dejan_los_cuatro_puntos():
    p = panel_c(**PARES_DE_3)
    assert R.puntos_curva(mundo_curva(p, sis=DESCENDENTE), ["sis"], p, CORTES_C) == [2, 4, 6]


def test_curva_un_tramo_con_menos_de_3_se_une_con_el_siguiente():
    p = panel_c(**{**PARES_DE_3, "C1": {"2026-01": 1}, "C2": {}})      # tramo 1: 1 homicidio
    assert R.puntos_curva(mundo_curva(p, sis=DESCENDENTE), ["sis"], p, CORTES_C) == [4, 6]


def test_curva_el_ultimo_tramo_con_menos_de_3_se_une_con_el_anterior():
    p = panel_c(**{**PARES_DE_3, "C5": {"2026-01": 1}, "C6": {}})      # último tramo: 1
    assert R.puntos_curva(mundo_curva(p, sis=DESCENDENTE), ["sis"], p, CORTES_C) == [2, 6]


def test_curva_cuenta_cada_homicidio_una_sola_vez_aunque_caiga_en_dos_ventanas():
    # febrero cae en las dos ventanas: sumando ventanas habría 4, pero son 2 distintos
    p = panel_c(**{**PARES_DE_3, "C3": {"2026-02": 1}, "C4": {"2026-02": 1},
                   "C5": {"2026-01": 2}, "C6": {"2026-03": 1}})
    assert R.puntos_curva(mundo_curva(p, sis=DESCENDENTE), ["sis"], p, CORTES_C) == [2, 6]


def test_curva_los_empatados_que_cruzan_un_limite_no_cuentan_para_ningun_tramo():
    p = panel_c(C1={"2026-01": 2}, C2={"2026-02": 5}, C3={"2026-03": 1}, C4={"2026-04": 2},
                C5={"2026-01": 2}, C6={"2026-02": 1})
    sin_empate = mundo_curva(p, sis=DESCENDENTE)
    con_empate = mundo_curva(p, sis=[6, 5, 5, 3, 2, 1])      # C2 y C3 ocupan los puestos 2 y 3
    assert R.puntos_curva(sin_empate, ["sis"], p, CORTES_C) == [2, 4, 6]
    # el tramo 1-2 solo tendría a C1 (2 homicidios): se une con el siguiente
    assert R.puntos_curva(con_empate, ["sis"], p, CORTES_C) == [4, 6]


def test_curva_si_una_linea_falla_las_tres_comparten_los_mismos_puntos():
    p = panel_c(C1={"2026-01": 3}, C3={"2026-02": 3}, C5={"2026-03": 3})
    d = mundo_curva(p, sis=DESCENDENTE, base=[6, 1, 5, 2, 4, 3])   # base: último tramo sin homicidios
    assert R.puntos_curva(d, ["sis"], p, CORTES_C) == [2, 4, 6]
    assert R.puntos_curva(d, ["sis", "base"], p, CORTES_C) == [2, 6]


def test_curva_se_niega_si_el_ultimo_corte_no_es_el_numero_de_circuitos():
    p = panel_c(**PARES_DE_3)
    with pytest.raises(ValueError, match="circuitos"):
        R.puntos_curva(mundo_curva(p, sis=DESCENDENTE), ["sis"], p, (2, 4, 8))


def test_curva_tablero_trae_la_captura_media_en_los_puntos_elegidos():
    p = panel_c(**{**PARES_DE_3, "C1": {"2026-01": 1}, "C2": {}})
    d = mundo_curva(p, sis=DESCENDENTE)
    c = R.curva_tablero(d, ["sis"], p, CORTES_C)
    assert list(c.columns) == ["circuitos", "sis"] and list(c["circuitos"]) == [4, 6]
    assert c["sis"].tolist() == pytest.approx([R._captura_k(d, "sis", 4), 1.0])


# --------------------------------------------------------------------- ejecutar
def _protocolo(tmp_path, hiper=ELEGIDOS):
    archivo = tmp_path / "codigo.py"
    archivo.write_text("x = 1\n", encoding="utf-8")
    contenido = {"modelo_elegido": "poisson", "hiperparametros": hiper,
                 "huellas": PR.huellas([archivo], tmp_path)}
    return PR.congelar(contenido, tmp_path / "protocolo.json"), archivo


@pytest.fixture(scope="module")
def salida(t, tmp_path_factory):
    raiz = tmp_path_factory.mktemp("ejecucion")
    ruta, _ = _protocolo(raiz)
    destino = raiz / "resultados"
    resumen = R.ejecutar(t, ruta, destino, KM2, PANEL, especs=ESPECS_MIN, raiz=raiz,
                         cortes_curva=CORTES_SINTETICOS)
    return raiz, ruta, destino, resumen


def test_ejecutar_escribe_todas_las_salidas(salida):
    _, _, destino, resumen = salida
    esperados = {"metricas.csv", "mensual.csv", "contraste.csv", "sensibilidad.csv",
                 "errores_por_grupo.csv", "captura_por_grupo.csv", "coeficientes.csv",
                 "importancias_lgbm.csv", "curva_cobertura.csv", "curva_tablero.csv",
                 "prioridad_2026-09_11.csv", "resumen.json"}
    assert esperados <= {p.name for p in destino.iterdir()}
    assert resumen["modelo_elegido"] == "poisson"


def test_ejecutar_escribe_la_curva_del_tablero_ya_suprimida(salida):
    _, _, destino, _ = salida
    c = pd.read_csv(destino / "curva_tablero.csv")
    assert list(c.columns) == ["circuitos", "poisson", "base_36m", "oraculo"]
    assert c["circuitos"].iloc[-1] == len(CIRCUITOS) and set(c["circuitos"]) <= set(CORTES_SINTETICOS)
    assert np.allclose(c.iloc[-1, 1:].to_numpy(dtype=float), 1.0)   # con todos los circuitos, 100 %


def test_ninguna_salida_tiene_y_por_circuito(salida):
    _, _, destino, _ = salida
    for f in destino.glob("*.csv"):
        cols = set(pd.read_csv(f).columns)
        assert not {"y", "homicidios_objetivo", "probabilidad"} & cols, f.name
        if "circuito" in cols:
            assert f.name == "prioridad_2026-09_11.csv"


def test_no_se_ejecuta_dos_veces(t, salida):
    raiz, ruta, destino, _ = salida
    with pytest.raises(FileExistsError):
        R.ejecutar(t, ruta, destino, KM2, PANEL, especs=ESPECS_MIN, raiz=raiz,
                   cortes_curva=CORTES_SINTETICOS)


def test_se_niega_si_el_protocolo_cambio(t, tmp_path):
    ruta, archivo = _protocolo(tmp_path)
    archivo.write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        R.ejecutar(t, ruta, tmp_path / "res", KM2, PANEL, especs=ESPECS_MIN, raiz=tmp_path,
                   cortes_curva=CORTES_SINTETICOS)
    assert not (tmp_path / "res").exists()


def test_usa_los_hiperparametros_del_protocolo(t, tmp_path, monkeypatch):
    # la rejilla tiene otro valor; debe usarse el del protocolo, sin volver a elegir
    hiper = {**ELEGIDOS, "poisson": dict(alpha=0.5)}
    ruta, _ = _protocolo(tmp_path, hiper)
    usados = []
    real = T.ajustar

    def ajustar(tipo, params, d, columnas):
        usados.append((tipo, json.dumps(params, sort_keys=True)))
        return real(tipo, params, d, columnas)

    monkeypatch.setattr(T, "ajustar", ajustar)
    especs = {**ESPECS_MIN, "poisson": ("poisson", [dict(alpha=0.01), dict(alpha=1.0)], COLS)}
    R.ejecutar(t, ruta, tmp_path / "res", KM2, PANEL, especs=especs, raiz=tmp_path,
               cortes_curva=CORTES_SINTETICOS)
    assert {p for tipo, p in usados if tipo == "poisson"} == {json.dumps(dict(alpha=0.5))}
