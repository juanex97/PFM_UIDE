"""
Perfil de calidad columna por columna, cruzado con el diccionario oficial.

Para cada columna reporta:
    tipo detectado, nº de valores no nulos, % de nulos REALES (contando los
    centinelas SIN_DATO / NO_APLICA / SE DESCONOCE), cardinalidad, ejemplos,
    rango (fechas y números) y la descripción oficial del campo.

Uso:
    python -m src.perfilar
    python -m src.perfilar --dataset detenidos

Salidas:
    reports/perfil_columnas.csv
    reports/deriva_esquema.csv
    reports/perfil_<dataset>.txt
"""
from __future__ import annotations

import argparse
import logging
import sys

import numpy as np
import pandas as pd

from . import config
from .lector import leer_parquet
from .diccionarios import diccionario_de_dataset

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("perfilar")


def parquets_de(clave: str) -> list:
    return sorted(config.DIR_INTERIM.glob(f"{clave}__*.parquet"))


def perfil_columna(s: pd.Series) -> dict:
    n = len(s)
    nn = int(s.notna().sum())
    d = {
        "tipo": str(s.dtype),
        "n_total": n,
        "n_no_nulos": nn,
        "pct_nulos": round(100 * (n - nn) / n, 2) if n else 100.0,
        "n_unicos": int(s.nunique(dropna=True)),
        "min": "", "max": "", "ejemplos": "",
    }
    sv = s.dropna()
    if sv.empty:
        return d
    if pd.api.types.is_datetime64_any_dtype(s):
        d["min"] = str(sv.min().date())
        d["max"] = str(sv.max().date())
        d["ejemplos"] = " | ".join(str(x.date()) for x in sv.head(3))
    elif pd.api.types.is_numeric_dtype(s):
        d["min"] = round(float(sv.min()), 4)
        d["max"] = round(float(sv.max()), 4)
        d["ejemplos"] = " | ".join(str(round(float(x), 3)) for x in sv.head(3))
    else:
        top = sv.astype(str).value_counts().head(3)
        d["ejemplos"] = " | ".join(f"{k} ({v})" for k, v in top.items())
    return d


def perfilar_dataset(clave: str) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    cfg = config.DATASETS[clave]
    archivos = parquets_de(clave)
    if not archivos:
        raise SystemExit(f"{clave}: no hay Parquet. Ejecuta primero src.preparar")

    meta_dicc, campos, cats = diccionario_de_dataset(config.carpetas_diccionario(clave))
    desc = dict(zip(campos["campo_norm"], campos["descripcion"])) if not campos.empty else {}
    n_cats = cats.groupby("campo").size().to_dict() if not cats.empty else {}

    filas = []
    for ruta in archivos:
        df = leer_parquet(ruta)
        log.info("  %s: %s filas x %d columnas", ruta.name,
                 f"{len(df):,}".replace(",", "."), df.shape[1])
        for col in df.columns:
            filas.append({
                "dataset": clave, "archivo": ruta.stem.split("__", 1)[1],
                "columna": col,
                **perfil_columna(df[col]),
                "descripcion_oficial": desc.get(col, ""),
                "n_categorias_dicc": n_cats.get(col, ""),
            })
    return pd.DataFrame(filas), meta_dicc, cats


def matriz_deriva(perfil: pd.DataFrame) -> pd.DataFrame:
    m = (perfil.assign(p=1)
         .pivot_table(index=["dataset", "columna"], columns="archivo",
                      values="p", aggfunc="max", fill_value=0).astype(int))
    m["n_archivos"] = m.sum(axis=1)
    return m.sort_values(["dataset", "n_archivos"], ascending=[True, False])


def informe_texto(clave: str, perfil: pd.DataFrame, meta: dict) -> str:
    cfg = config.DATASETS[clave]
    g = perfil[perfil["dataset"] == clave]
    total = int(g.groupby("archivo")["n_total"].max().sum())

    L = ["=" * 78,
         f"  {cfg['titulo'].upper()}",
         "=" * 78,
         f"  Fuente oficial : {config.url_dataset(clave)}",
         f"  Hoja de datos  : {' / '.join(config.hojas_datos(clave))}",
         f"  Archivos       : {g['archivo'].nunique()}",
         f"  Registros      : {f'{total:,}'.replace(',', '.')}",
         f"  Columnas       : {g['columna'].nunique()}"]
    if meta.get("Descripción"):
        L += ["", "  DESCRIPCIÓN OFICIAL", "  " + "-" * 74,
              "  " + str(meta["Descripción"])[:600]]

    fecha = cfg.get("col_fecha")
    ff = g[g["columna"] == fecha]
    if not ff.empty and str(ff["min"].iloc[0]):
        L += ["", f"  COBERTURA TEMPORAL ({fecha}): "
                  f"{ff['min'].min()} a {ff['max'].max()}"]

    L += ["", "  COLUMNAS", "  " + "-" * 74,
          f"  {'columna':<32}{'tipo':<18}{'%nulos':>8}{'únicos':>9}"]
    resumen = (g.groupby("columna")
               .agg(tipo=("tipo", "first"),
                    pct=("pct_nulos", "mean"),
                    uni=("n_unicos", "max"),
                    desc=("descripcion_oficial", "first"))
               .reindex(g["columna"].drop_duplicates()))
    for col, r in resumen.iterrows():
        L.append(f"  {str(col)[:31]:<32}{str(r['tipo'])[:17]:<18}"
                 f"{r['pct']:>7.1f}%{int(r['uni']):>9}")
        if r["desc"]:
            L.append(f"      -> {str(r['desc'])[:150]}")

    problem = resumen[resumen["pct"] > 40]
    if not problem.empty:
        L += ["", "  COLUMNAS CON MÁS DEL 40% DE VALORES AUSENTES", "  " + "-" * 74]
        for col, r in problem.sort_values("pct", ascending=False).iterrows():
            L.append(f"     {str(col):<36} {r['pct']:5.1f}%")
        L += ["", "  (incluye los centinelas SIN_DATO / NO_APLICA / SE DESCONOCE,",
              "   que el Ministerio usa como texto en vez de dejar la celda vacía)"]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Perfil de calidad de los datos")
    p.add_argument("--dataset", choices=sorted(config.DATASETS), action="append")
    args = p.parse_args(argv)

    claves = args.dataset or config.claves_disponibles()
    todos, todas_cats = [], []

    for clave in claves:
        log.info("=" * 72)
        log.info("Perfilando %s", config.DATASETS[clave]["titulo"])
        try:
            perfil, meta, cats = perfilar_dataset(clave)
        except SystemExit as e:
            log.warning(str(e))
            continue
        todos.append(perfil)
        if not cats.empty:
            todas_cats.append(cats.assign(dataset=clave))
        texto = informe_texto(clave, perfil, meta)
        (config.DIR_REPORTES / f"perfil_{clave}.txt").write_text(texto, encoding="utf-8")
        print("\n" + texto)

    if not todos:
        log.error("Nada que perfilar.")
        return 1

    perfil = pd.concat(todos, ignore_index=True)
    perfil.to_csv(config.DIR_REPORTES / "perfil_columnas.csv", index=False)
    matriz_deriva(perfil).to_csv(config.DIR_REPORTES / "deriva_esquema.csv")
    if todas_cats:
        pd.concat(todas_cats, ignore_index=True).to_csv(
            config.DIR_REPORTES / "categorias_diccionario.csv", index=False)

    print("\n" + "=" * 78)
    print("  Perfil completo en reports/perfil_columnas.csv")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
