"""
Análisis exploratorio de los 5 datasets y generación de figuras.

Uso:
    python -m src.eda
    python -m src.eda --dataset homicidios

Salidas:
    reports/figuras/*.png
    reports/resumen_eda.csv
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config, viz
from .lector import leer_parquet

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("eda")

DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]


def cargar(clave: str, columnas: list[str] | None = None) -> pd.DataFrame:
    archivos = sorted(config.DIR_INTERIM.glob(f"{clave}__*.parquet"))
    if not archivos:
        raise SystemExit(f"{clave}: no hay Parquet. Ejecuta src.preparar")
    partes = []
    for a in archivos:
        df = leer_parquet(a)
        if columnas:
            df = df[[c for c in columnas if c in df.columns]]
        df["_archivo"] = a.stem.split("__", 1)[1]
        partes.append(df)
    return pd.concat(partes, ignore_index=True, sort=False)


# ===========================================================================
# Figuras
# ===========================================================================
def fig_serie(df, clave, cfg) -> Path | None:
    col = cfg.get("col_fecha")
    if not col or col not in df.columns or df[col].isna().all():
        return None
    s = df[col].dt.to_period("M").value_counts().sort_index()
    s = s[s.index >= pd.Period("2010-01")]
    if len(s) < 2:
        return None
    x = s.index.to_timestamp()

    fig, ax = plt.subplots(figsize=(9.6, 4.0))
    ax.plot(x, s.values, color=viz.SERIES[0], label="Registros por mes")
    if len(s) >= 8:
        mm = pd.Series(s.values, index=x).rolling(12, center=True).mean()
        ax.plot(mm.index, mm.values, color=viz.SERIES[1], linestyle="--",
                linewidth=1.8, label="Media móvil 12 meses")
        ax.legend(loc="upper left", ncols=2)
    i = int(np.argmax(s.values))
    ax.annotate(f"{s.values[i]:,}".replace(",", "."), xy=(x[i], s.values[i]),
                xytext=(0, 8), textcoords="offset points", ha="center",
                fontsize=9, color=viz.TINTA_2)
    viz.titular(ax, f"{cfg['titulo']}: registros por mes",
                f"{col} · {x.min():%b %Y} – {x.max():%b %Y} · "
                f"n = {len(df):,}".replace(",", "."))
    ax.set_ylabel("Registros")
    ax.grid(axis="x", visible=False)
    return viz.guardar(fig, config.DIR_FIGURAS / f"{clave}_01_serie.png",
                       "Fuente: Ministerio del Interior · datosabiertos.gob.ec")


def fig_completitud(df, clave, cfg) -> Path:
    cols = [c for c in df.columns if not c.startswith("_")]
    pct = (df[cols].notna().mean() * 100).sort_values()
    fig, ax = plt.subplots(figsize=(8.6, 0.27 * len(pct) + 1.8))
    colores = [viz.SERIES[7] if v < 50 else viz.SERIES[3] if v < 90 else viz.SERIES[2]
               for v in pct.values]
    ax.barh(pct.index, pct.values, color=colores, height=0.66)
    for y, v in enumerate(pct.values):
        ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=8, color=viz.TINTA_2)
    viz.titular(ax, f"{cfg['titulo']}: completitud por columna",
                "Verde ≥90% · ámbar 50–90% · rojo <50%. "
                "Cuenta SIN_DATO y NO_APLICA como ausencia.")
    ax.set_xlim(0, 108)
    ax.set_xlabel("% de registros con dato")
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8)
    return viz.guardar(fig, config.DIR_FIGURAS / f"{clave}_02_completitud.png",
                       "Fuente: Ministerio del Interior · datosabiertos.gob.ec")


def fig_provincias(df, clave, cfg, n=15) -> Path | None:
    col = cfg.get("col_provincia")
    if not col or col not in df.columns:
        return None
    top = df[col].value_counts().head(n).sort_values()
    if top.empty:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 0.32 * len(top) + 1.8))
    ax.barh(top.index.astype(str), top.values, color=viz.SERIES[0], height=0.64)
    for y, v in enumerate(top.values):
        ax.text(v, y, f"  {v:,}".replace(",", "."), va="center",
                fontsize=8.5, color=viz.TINTA_2)
    viz.titular(ax, f"{cfg['titulo']}: provincias con más registros",
                "Conteo bruto, sin normalizar por población")
    ax.set_xlim(0, float(top.max()) * 1.15)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return viz.guardar(fig, config.DIR_FIGURAS / f"{clave}_03_provincias.png",
                       "Fuente: Ministerio del Interior · datosabiertos.gob.ec")


def fig_hora(df, clave, cfg) -> Path | None:
    fcol, hcol = cfg.get("col_fecha"), cfg.get("col_hora")
    if not fcol or fcol not in df.columns:
        return None
    if hcol and hcol in df.columns:
        horas = pd.to_numeric(df[hcol].astype(str).str.slice(0, 2), errors="coerce")
    else:
        return None
    dias = df[fcol].dt.dayofweek
    t = pd.crosstab(dias, horas).reindex(index=range(7), columns=range(24)).fillna(0)
    if t.values.sum() == 0:
        return None

    fig, ax = plt.subplots(figsize=(10, 3.4))
    im = ax.imshow(t.values, cmap=viz.CMAP_SEC, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(7), DIAS)
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_xlabel("Hora del día")
    ax.grid(False)
    for lado in ("left", "bottom"):
        ax.spines[lado].set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.03)
    cb.set_label("Registros", color=viz.TINTA_2, fontsize=9)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=viz.TINTA_MUTED, labelsize=8)
    viz.titular(ax, f"{cfg['titulo']}: día de la semana y hora",
                "Escala secuencial de un solo tono: más oscuro = más registros")
    return viz.guardar(fig, config.DIR_FIGURAS / f"{clave}_04_dia_hora.png",
                       "Fuente: Ministerio del Interior · datosabiertos.gob.ec")


def fig_categoria(df, clave, cfg, n=12) -> Path | None:
    for col in cfg.get("categoricas_interes", []):
        if col in df.columns and df[col].notna().any():
            top = df[col].value_counts().head(n).sort_values()
            fig, ax = plt.subplots(figsize=(8.2, 0.32 * len(top) + 1.8))
            ax.barh(top.index.astype(str).str.slice(0, 42), top.values,
                    color=viz.SERIES[2], height=0.64)
            for y, v in enumerate(top.values):
                ax.text(v, y, f"  {v:,}".replace(",", "."), va="center",
                        fontsize=8.5, color=viz.TINTA_2)
            viz.titular(ax, f"{cfg['titulo']}: distribución de «{col}»",
                        f"{df[col].nunique()} categorías distintas en total")
            ax.set_xlim(0, float(top.max()) * 1.15)
            ax.grid(axis="y", visible=False)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0, labelsize=8.5)
            return viz.guardar(fig, config.DIR_FIGURAS / f"{clave}_05_categoria.png",
                               "Fuente: Ministerio del Interior · datosabiertos.gob.ec")
    return None


def fig_comparativa(resumen: pd.DataFrame) -> Path:
    d = resumen.sort_values("registros")
    fig, ax = plt.subplots(figsize=(8.4, 3.4))
    ax.barh(d["titulo"], d["registros"], color=viz.SERIES[0], height=0.6)
    for y, v in enumerate(d["registros"]):
        ax.text(v, y, f"  {int(v):,}".replace(",", "."), va="center",
                fontsize=9, color=viz.TINTA_2)
    viz.titular(ax, "Volumen de registros por dataset",
                "Total descargado del portal de datos abiertos")
    ax.set_xlim(0, float(d["registros"].max()) * 1.18)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    return viz.guardar(fig, config.DIR_FIGURAS / "00_comparativa_datasets.png",
                       "Fuente: Ministerio del Interior · datosabiertos.gob.ec")


# ===========================================================================
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="EDA de los 5 datasets")
    p.add_argument("--dataset", choices=sorted(config.DATASETS), action="append")
    args = p.parse_args(argv)

    viz.aplicar_estilo()
    claves = args.dataset or config.claves_disponibles()
    resumen = []

    for clave in claves:
        cfg = config.DATASETS[clave]
        log.info("=" * 72)
        log.info("EDA: %s", cfg["titulo"])
        try:
            df = cargar(clave)
        except SystemExit as e:
            log.warning(str(e))
            continue

        fcol = cfg.get("col_fecha")
        tiene_fecha = fcol in df.columns and df[fcol].notna().any()
        fila = {
            "dataset": clave, "titulo": cfg["titulo"],
            "registros": len(df), "columnas": df.shape[1] - 1,
            "archivos": df["_archivo"].nunique(),
            "desde": str(df[fcol].min().date()) if tiene_fecha else "",
            "hasta": str(df[fcol].max().date()) if tiene_fecha else "",
            "pct_completitud_media": round(
                float(df[[c for c in df.columns if not c.startswith('_')]]
                      .notna().mean().mean() * 100), 1),
            "duplicados_exactos": int(df.drop(columns=["_archivo"]).duplicated().sum()),
        }
        resumen.append(fila)
        log.info("  %s registros · %d columnas · completitud media %.1f%%",
                 f"{len(df):,}".replace(",", "."), fila["columnas"],
                 fila["pct_completitud_media"])

        for f in (fig_serie(df, clave, cfg), fig_completitud(df, clave, cfg),
                  fig_provincias(df, clave, cfg), fig_hora(df, clave, cfg),
                  fig_categoria(df, clave, cfg)):
            if f:
                log.info("  figura: %s", f.name)
        del df

    if not resumen:
        log.error("Nada que analizar. Ejecuta src.preparar primero.")
        return 1

    res = pd.DataFrame(resumen)
    res.to_csv(config.DIR_REPORTES / "resumen_eda.csv", index=False)
    if len(res) > 1:
        fig_comparativa(res)

    print("\n" + "=" * 78)
    print("  RESUMEN GENERAL")
    print("=" * 78)
    print(f"  {'dataset':<34}{'registros':>12}{'cols':>6}{'desde':>12}{'hasta':>12}")
    for _, r in res.iterrows():
        print(f"  {r['titulo'][:33]:<34}{f'{r.registros:,}'.replace(',', '.'):>12}"
              f"{r.columnas:>6}{r.desde:>12}{r.hasta:>12}")
    total = int(res["registros"].sum())
    print("-" * 78)
    print(f"  {'TOTAL':<34}{f'{total:,}'.replace(',', '.'):>12}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
