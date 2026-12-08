"""
Evidencia del período de estudio en Quito (tarea T-e del plan de correcciones).

Calcula, sobre la copia congelada, las cifras que respaldan los pasos 1, 2 y 9
del plan: volúmenes por operación, universo territorial, celdas sin
homicidios, partición temporal, concentración, persistencia, opciones de
resolución temporal y criterios de ordenamiento de circuitos.

Definiciones (todas verificadas contra el informe de avances del 11 de
octubre de 2026):

  Quito        cantón QUITO (código 1701). Coincide con el código de cantón
               en las cuatro operaciones.
  Período      1 de enero de 2023 a 31 de agosto de 2026; antecedentes de
               enero de 2020 a diciembre de 2022 (config.py).
  Universo     circuitos y subcircuitos con al menos un registro de
               homicidios, detenidos o armas en Quito durante el período
               (desaparecidas no trae códigos territoriales, solo nombres).
               Da 92 circuitos y 258 subcircuitos, todos presentes también en
               2020-2022. El circuito son los 8 primeros caracteres del código
               de subcircuito (17D06C03S02 -> 17D06C03).
  Celdas       unidad x período con 0 si no hubo homicidios. Trimestres y
               semestres hasta junio de 2026 (los últimos completos); años
               2023-2025.
  Persistencia P(homicidio en t+1 | homicidio en t) frente a
               P(homicidio en t+1 | sin homicidio en t), con orígenes desde
               enero de 2023 (o el primer trimestre de 2023) hasta el penúltimo
               período.
  Opciones     % de celdas positivas sobre los períodos objetivo: A, meses de
               febrero de 2023 a agosto de 2026; B, trimestres del segundo de
               2023 al segundo de 2026; C, ventanas de 3 meses con origen de
               enero de 2023 a mayo de 2026.
  Ranking      para cada mes objetivo de enero de 2025 a agosto de 2026 se
               ordenan los circuitos por sus homicidios en la ventana previa y
               se mide qué parte de los homicidios del mes cae en los 9
               primeros (10 % de 92). Los empates en el puesto 9 se reparten
               en proporción (valor esperado de desempatar al azar), así el
               resultado no depende del orden de los códigos. Se promedian
               los 20 meses.

El informe de avances reportó para el ranking 15,7 %, 23,8 % y 24,3 % (mes
anterior, 12 y 36 meses); con este desempate salen 15,6 %, 23,0 % y 23,7 %.
La diferencia viene del desempate del script original, que no se conservó.
El orden de los criterios es el mismo. También difieren los duplicados
exactos de armas (171 en el informe, 167 aquí).

Uso:
    python -m src.evidencia_periodo

Salidas: reports/evidencia_periodo/*.csv y resumen.txt
"""
from __future__ import annotations

import argparse
import logging
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd

from . import config
from .lector import leer_parquet

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("evidencia")

SALIDA = config.DIR_REPORTES / "evidencia_periodo"

OPERACIONES = {   # clave: (columna de fecha, columna de cantón, ¿trae códigos?)
    "homicidios": ("fecha_infraccion", "canton", True),
    "detenidos": ("fecha_detencion_aprehension", "nombre_canton", True),
    "desaparecidas": ("fecha_desaparicion", "canton", False),
    "armas": ("fecha_evento", "nombre_canton", True),
}
CANTON = "QUITO"
TOP = 0.10                       # fracción de circuitos priorizados
INICIO_RANKING = "2025-01"       # meses objetivo del ranking: hasta FIN_ESTUDIO

ANT = pd.Timestamp(config.INICIO_ANTECEDENTES)
INI = pd.Timestamp(config.INICIO_ESTUDIO)
FIN = pd.Timestamp(config.FIN_ESTUDIO)
MES_FIN = FIN.to_period("M")
# último trimestre y semestre completos dentro del período
TRIM_FIN = (MES_FIN + 1).asfreq("Q") - 1
FIN_SEM = (TRIM_FIN.end_time.normalize() if TRIM_FIN.quarter in (2, 4)
           else (TRIM_FIN - 1).end_time.normalize())
ANIO_FIN = (MES_FIN + 1).year - 1


def pct(x: float, dec: int = 1) -> str:
    """Porcentaje con redondeo comercial (44,25 -> 44,3) y coma decimal."""
    q = Decimal(str(round(100 * x, 6))).quantize(Decimal(1).scaleb(-dec),
                                                 rounding=ROUND_HALF_UP)
    return f"{q}".replace(".", ",") + " %"


def entero(n) -> str:
    return f"{int(n):,}".replace(",", ".")


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
def cargar(clave: str) -> pd.DataFrame:
    archivos = sorted(config.DIR_INTERIM.glob(f"{clave}__*.parquet"))
    if not archivos:
        raise SystemExit(f"{clave}: no hay Parquet en {config.DIR_INTERIM}. "
                         "Ejecuta src.preparar primero.")
    return pd.concat([leer_parquet(a) for a in archivos], ignore_index=True, sort=False)


def es_quito(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col].astype(str).str.strip().str.upper() == CANTON


def codigos_validos(s: pd.Series) -> pd.Series:
    s = s.dropna().astype(str).str.strip()
    return s[s.str.len() == 11]


# ---------------------------------------------------------------------------
# Cálculos
# ---------------------------------------------------------------------------
def volumenes(datos: dict[str, pd.DataFrame]) -> pd.DataFrame:
    filas = []
    for clave, (fcol, ccol, _) in OPERACIONES.items():
        df = datos[clave]
        f = df[fcol]
        q = es_quito(df, ccol)
        per = (f >= INI) & (f <= FIN)
        ant = (f >= ANT) & (f < INI)
        filas.append({
            "operacion": config.DATASETS[clave]["titulo"],
            "quito_periodo": int((q & per).sum()),
            "pais_periodo": int(per.sum()),
            "pct_quito": round(100 * (q & per).sum() / per.sum(), 4),
            "quito_antecedentes": int((q & ant).sum()),
            "duplicados_exactos_quito": int(df[q & per].duplicated().sum()),
            "inicio_serie": str(f.min().date()),
        })
    return pd.DataFrame(filas)


def universo(datos: dict[str, pd.DataFrame]) -> tuple[list[str], list[str], pd.DataFrame]:
    """Circuitos y subcircuitos de Quito en el período, y su estabilidad."""
    per, ant, filas = [], [], []
    for clave, (fcol, ccol, con_codigos) in OPERACIONES.items():
        if not con_codigos:
            continue
        df = datos[clave]
        q = df[es_quito(df, ccol)]
        s_per = codigos_validos(q.loc[(q[fcol] >= INI) & (q[fcol] <= FIN), "codigo_subcircuito"])
        s_ant = codigos_validos(q.loc[(q[fcol] >= ANT) & (q[fcol] < INI), "codigo_subcircuito"])
        per.append(s_per)
        ant.append(s_ant)
        filas.append({"fuente": clave, "distritos": s_per.str[:5].nunique(),
                      "circuitos": s_per.str[:8].nunique(), "subcircuitos": s_per.nunique()})
    s_per, s_ant = pd.concat(per), pd.concat(ant)
    circ_per, circ_ant = set(s_per.str[:8]), set(s_ant.str[:8])
    filas.append({"fuente": "unión (universo del estudio)", "distritos": s_per.str[:5].nunique(),
                  "circuitos": len(circ_per), "subcircuitos": s_per.nunique(),
                  "circuitos_nuevos_vs_2020_2022": len(circ_per - circ_ant),
                  "circuitos_desaparecidos_vs_2020_2022": len(circ_ant - circ_per)})
    return sorted(circ_per), sorted(s_per.unique()), pd.DataFrame(filas)


def homicidios_quito(datos: dict[str, pd.DataFrame]) -> pd.DataFrame:
    fcol, ccol, _ = OPERACIONES["homicidios"]
    h = datos["homicidios"]
    h = h[es_quito(h, ccol)].copy()
    h["fecha"] = h[fcol]
    h["sub"] = h["codigo_subcircuito"].astype(str).str.strip()
    h["circ"] = h["sub"].str[:8]
    return h


def panel(h: pd.DataFrame, unidad: str, universo_: list[str], freq: str,
          desde: pd.Timestamp, hasta: pd.Timestamp) -> pd.DataFrame:
    """Homicidios por unidad (filas) y período (columnas), con ceros."""
    d = h[(h["fecha"] >= desde) & (h["fecha"] <= hasta)]
    if freq == "S":
        mitad = pd.Series(np.where(d["fecha"].dt.month <= 6, "1", "2"), index=d.index)
        etiqueta = d["fecha"].dt.year.astype(str) + "-S" + mitad
        meses = pd.period_range(desde, hasta, freq="M")
        periodos = list(dict.fromkeys(f"{m.year}-S{1 if m.month <= 6 else 2}" for m in meses))
    else:
        etiqueta = d["fecha"].dt.to_period(freq)
        periodos = pd.period_range(desde, hasta, freq=freq)
    return pd.crosstab(d[unidad], etiqueta).reindex(index=universo_, columns=periodos,
                                                    fill_value=0)


def celdas_en_cero(h, circs, subs) -> pd.DataFrame:
    casos = [("Subcircuito × mes", "sub", subs, "M", FIN),
             ("Subcircuito × trimestre", "sub", subs, "Q", TRIM_FIN.end_time.normalize()),
             ("Circuito × mes", "circ", circs, "M", FIN),
             ("Circuito × trimestre", "circ", circs, "Q", TRIM_FIN.end_time.normalize()),
             ("Circuito × semestre", "circ", circs, "S", FIN_SEM),
             ("Circuito × año", "circ", circs, "Y", pd.Timestamp(f"{ANIO_FIN}-12-31"))]
    filas = []
    for nombre, unidad, univ, freq, hasta in casos:
        t = panel(h, unidad, univ, freq, INI, hasta)
        filas.append({"unidad_periodo": nombre, "periodos": t.shape[1], "celdas": t.size,
                      "pct_cero": round(100 * float((t.values == 0).mean()), 4),
                      "hasta": str(hasta.date())})
    return pd.DataFrame(filas)


def particion(M: pd.DataFrame) -> pd.DataFrame:
    tramos = [("Entrenamiento", "2023-01", "2024-12"), ("Validación", "2025-01", "2025-12"),
              ("Prueba", "2026-01", str(MES_FIN))]
    filas = []
    for nombre, a, b in tramos:
        cols = [m for m in M.columns if pd.Period(a, "M") <= m <= pd.Period(b, "M")]
        sub = M[cols]
        filas.append({"conjunto": nombre, "desde": a, "hasta": b, "meses": len(cols),
                      "homicidios_quito": int(sub.values.sum()), "celdas_circuito_mes": sub.size,
                      "celdas_positivas": int((sub.values > 0).sum()),
                      "pct_positivas": round(100 * float((sub.values > 0).mean()), 4)})
    return pd.DataFrame(filas)


def concentracion(M: pd.DataFrame) -> pd.DataFrame:
    est = [m for m in M.columns if m >= INI.to_period("M")]
    tot = M[est].sum(axis=1).sort_values(ascending=False)
    filas = []
    for frac in (0.10, 0.20):
        n = int(frac * len(tot))
        filas.append({"fraccion_circuitos": frac, "n_circuitos": n,
                      "pct_homicidios": round(100 * tot.head(n).sum() / tot.sum(), 4)})
    return pd.DataFrame(filas)


def persistencia(P: pd.DataFrame, primero, ultimo_origen, etiqueta: str) -> dict:
    """P(Y=1 en t+1 | Y=1 en t) y P(Y=1 en t+1 | Y=0 en t)."""
    pos = (P > 0).astype(int)
    origenes = [p for p in P.columns if primero <= p <= ultimo_origen]
    a = np.concatenate([pos[p].values for p in origenes])
    b = np.concatenate([pos[p + 1].values for p in origenes])
    p11, p01 = b[a == 1].mean(), b[a == 0].mean()
    return {"resolucion": etiqueta, "transiciones": len(origenes),
            "pct_si_hubo": round(100 * p11, 4), "pct_si_no_hubo": round(100 * p01, 4),
            "razon": round(p11 / p01, 2)}


def opciones(M: pd.DataFrame, Q: pd.DataFrame) -> pd.DataFrame:
    meses = [m for m in M.columns if m >= INI.to_period("M")]
    objetivos_a = meses[1:]
    trims = [q for q in Q.columns if q >= INI.to_period("Q")]
    objetivos_b = trims[1:]
    ventanas = [(M[[m + 1, m + 2, m + 3]].sum(axis=1) > 0).values
                for m in meses if m + 3 <= MES_FIN]
    return pd.DataFrame([
        {"opcion": "A. Circuito por mes", "periodos": f"{len(meses)} meses",
         "pct_celdas_con_homicidio": round(100 * float((M[objetivos_a].values > 0).mean()), 4),
         "prueba": f"{sum(m.year == MES_FIN.year for m in meses)} meses de {MES_FIN.year}"},
        {"opcion": "B. Circuito por trimestre", "periodos": f"{len(trims)} trimestres (hasta {TRIM_FIN})",
         "pct_celdas_con_homicidio": round(100 * float((Q[objetivos_b].values > 0).mean()), 4),
         "prueba": f"{sum(q.year == TRIM_FIN.year for q in trims)} trimestres de {TRIM_FIN.year}"},
        {"opcion": "C. Horizonte trimestral móvil", "periodos": f"{len(ventanas)} orígenes mensuales",
         "pct_celdas_con_homicidio": round(100 * float(np.concatenate(ventanas).mean()), 4),
         "prueba": f"{sum(m.year == MES_FIN.year and m + 3 <= MES_FIN for m in meses)} "
                   f"orígenes de {MES_FIN.year}"},
    ])


def captura_esperada(score: pd.Series, y: pd.Series, k: int) -> float:
    """Parte de y en los k primeros por score; empates en el umbral, en proporción."""
    umbral = score.sort_values(ascending=False).iloc[k - 1]
    arriba, empate = score > umbral, score == umbral
    huecos = k - int(arriba.sum())
    return float((y[arriba].sum() + huecos / empate.sum() * y[empate].sum()) / y.sum())


def ranking(M: pd.DataFrame) -> pd.DataFrame:
    k = int(TOP * len(M))
    objetivos = [m for m in M.columns if m >= pd.Period(INICIO_RANKING, "M")]
    filas = []
    for nombre, ventana in [("Homicidios del mes anterior", 1),
                            ("Homicidios de los últimos 12 meses", 12),
                            ("Homicidios de los últimos 36 meses", 36)]:
        caps = [captura_esperada(M[[m - i for i in range(1, ventana + 1)]].sum(axis=1), M[m], k)
                for m in objetivos if M[m].sum() > 0]
        filas.append({"criterio": nombre, "pct_homicidios_en_top": round(100 * np.mean(caps), 4)})
    filas.append({"criterio": "Al azar", "pct_homicidios_en_top": round(100 * k / len(M), 4)})
    t = pd.DataFrame(filas)
    t.attrs.update(k=k, meses=len(objetivos))
    return t


# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Evidencia del período (Quito)").parse_args(argv)
    SALIDA.mkdir(parents=True, exist_ok=True)

    datos = {clave: cargar(clave) for clave in OPERACIONES}
    vol = volumenes(datos)
    circs, subs, univ = universo(datos)
    h = homicidios_quito(datos)
    fuera = sorted(set(h.loc[(h["fecha"] >= INI) & (h["fecha"] <= FIN), "circ"]) - set(circs))
    if fuera:
        log.warning("Homicidios en circuitos fuera del universo: %s", fuera)

    anual = (h.groupby(h["fecha"].dt.year).size().rename("homicidios_quito")
             .rename_axis("anio").reset_index())
    ceros = celdas_en_cero(h, circs, subs)
    M = panel(h, "circ", circs, "M", ANT, FIN)
    Q = panel(h, "circ", circs, "Q", ANT, TRIM_FIN.end_time.normalize())
    part = particion(M)
    conc = concentracion(M)
    pers = pd.DataFrame([
        persistencia(M, INI.to_period("M"), MES_FIN - 1, "mensual"),
        persistencia(Q, INI.to_period("Q"), TRIM_FIN - 1, "trimestral"),
    ])
    opc = opciones(M, Q)
    rk = ranking(M)

    tablas = {"volumenes_operacion": vol, "universo_territorial": univ,
              "serie_anual_homicidios_quito": anual, "celdas_en_cero": ceros,
              "particion_temporal": part, "concentracion": conc,
              "persistencia": pers, "opciones_resolucion": opc,
              "ranking_circuitos": rk}
    for nombre, t in tablas.items():
        t.to_csv(SALIDA / f"{nombre}.csv", index=False)

    u = univ.iloc[-1]
    L = ["=" * 78,
         f"  EVIDENCIA DEL PERÍODO · {CANTON} · {config.INICIO_ESTUDIO} a {config.FIN_ESTUDIO}",
         f"  Fuente: copia congelada del {config.FECHA_COPIA} ({config.DIR_INTERIM.name})"
         if config.USAR_COPIA_CONGELADA else "  Fuente: data/raw/ (sin copia congelada)",
         "=" * 78, "", "  VOLÚMENES POR OPERACIÓN",
         f"  {'operación':<36}{'Quito':>9}{'país':>10}{'%':>9}{'2020-22':>9}{'dupl.':>7}"]
    for _, r in vol.iterrows():
        L.append(f"  {r['operacion'][:35]:<36}{entero(r['quito_periodo']):>9}"
                 f"{entero(r['pais_periodo']):>10}{pct(r['pct_quito'] / 100):>9}"
                 f"{entero(r['quito_antecedentes']):>9}{r['duplicados_exactos_quito']:>7}")
    L += ["", f"  Universo: {int(u['distritos'])} distritos, {int(u['circuitos'])} circuitos y "
              f"{int(u['subcircuitos'])} subcircuitos; circuitos nuevos frente a 2020-2022: "
              f"{int(u['circuitos_nuevos_vs_2020_2022'])}, desaparecidos: "
              f"{int(u['circuitos_desaparecidos_vs_2020_2022'])}",
          "", "  HOMICIDIOS EN QUITO POR AÑO",
          "  " + " · ".join(f"{a}: {n}" for a, n in anual.itertuples(index=False)),
          "", "  % DE CELDAS SIN HOMICIDIOS"]
    for _, r in ceros.iterrows():
        L.append(f"  {r['unidad_periodo']:<26}{r['periodos']:>4} períodos{r['celdas']:>7} celdas"
                 f"{pct(r['pct_cero'] / 100):>10}")
    L += ["", "  PARTICIÓN TEMPORAL (circuito × mes)"]
    for _, r in part.iterrows():
        L.append(f"  {r['conjunto']:<14}{r['meses']:>3} meses{r['homicidios_quito']:>6} homicidios"
                 f"{entero(r['celdas_circuito_mes']):>7} celdas{pct(r['pct_positivas'] / 100):>9} con homicidio")
    L += ["", "  CONCENTRACIÓN"]
    for _, r in conc.iterrows():
        L.append(f"  El {int(r['fraccion_circuitos'] * 100)} % de los circuitos ({int(r['n_circuitos'])}) "
                 f"reúne el {pct(r['pct_homicidios'] / 100)} de los homicidios del período")
    L += ["", "  PERSISTENCIA"]
    for _, r in pers.iterrows():
        L.append(f"  {r['resolucion']:<11} {pct(r['pct_si_hubo'] / 100)} si hubo homicidio frente a "
                 f"{pct(r['pct_si_no_hubo'] / 100)} si no (razón {r['razon']:.2f})".replace(".", ","))
    L += ["", "  OPCIONES DE RESOLUCIÓN"]
    for _, r in opc.iterrows():
        L.append(f"  {r['opcion']:<31}{r['periodos']:<30}{pct(r['pct_celdas_con_homicidio'] / 100):>8}"
                 f"  prueba: {r['prueba']}")
    L += ["", f"  RANKING: % de los homicidios del mes que caen en los {rk.attrs['k']} circuitos "
              f"priorizados (promedio de {rk.attrs['meses']} meses)"]
    for _, r in rk.iterrows():
        L.append(f"  {r['criterio']:<38}{pct(r['pct_homicidios_en_top'] / 100):>9}")
    texto = "\n".join(L)
    (SALIDA / "resumen.txt").write_text(texto, encoding="utf-8")
    print("\n" + texto)
    print(f"\n  Tablas en {SALIDA}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
