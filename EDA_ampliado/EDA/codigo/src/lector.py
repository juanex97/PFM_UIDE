"""
Lectura de los XLSX del Ministerio del Interior.

No se usa pd.read_excel() directamente por cuatro razones, todas verificadas en
los archivos reales:

  1. Cada archivo tiene DOS hojas. La primera se llama "Contenido" y solo
     contiene una portada de 13 filas. pd.read_excel(ruta) devuelve esa
     portada, no los datos.
  2. Las fechas vienen como número de serie de Excel (46023), no como fecha.
  3. Hay archivos de 93 MB y 108 MB. Cargarlos de golpe con pandas puede
     consumir varios GB de RAM. Aquí se leen en streaming por lotes y se
     escriben a Parquet, que después se lee en segundos.
  4. El encabezado no siempre está en A1: el histórico de armas 2017-2025 lo
     tiene en B2 y su hoja se llama "1". Ver ubicar_encabezado().

Resultado: data/interim/<dataset>__<archivo>.parquet
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from openpyxl import load_workbook

from . import config

log = logging.getLogger(__name__)

ORIGEN = pd.Timestamp(config.ORIGEN_EXCEL)


# ---------------------------------------------------------------------------
# Selección de hoja
# ---------------------------------------------------------------------------
def elegir_hoja(wb, preferida: str | list[str] | None) -> str:
    """
    preferida puede ser un nombre o una lista de nombres válidos: el mismo
    dataset no siempre usa el mismo nombre de hoja en todos sus archivos
    (armas: "1. Armas Ilícitas" en 2026, "1" en el histórico 2017-2025).
    """
    nombres = wb.sheetnames
    opciones = [preferida] if isinstance(preferida, str) else list(preferida or [])
    for nombre in opciones:
        if nombre in nombres:
            return nombre
    # heurística: descartar portadas y quedarse con la hoja de más filas
    candidatas = [n for n in nombres
                  if "contenido" not in n.lower() and "portada" not in n.lower()]
    if not candidatas:
        candidatas = nombres
    if len(candidatas) == 1:
        return candidatas[0]
    return max(candidatas, key=lambda n: wb[n].max_row or 0)


# ---------------------------------------------------------------------------
# Normalización de nombres
# ---------------------------------------------------------------------------
def a_snake(texto) -> str:
    import unicodedata
    t = "".join(c for c in unicodedata.normalize("NFKD", str(texto))
                if not unicodedata.combining(c))
    t = t.strip().lower()
    t = re.sub(r"[^\w]+", "_", t)
    return re.sub(r"_+", "_", t).strip("_")


# ---------------------------------------------------------------------------
# Plan de tipos (se decide UNA vez y se aplica a todos los lotes,
# para que el esquema del Parquet sea estable)
# ---------------------------------------------------------------------------
def planificar_tipos(columnas: list[str], muestra: list[tuple]) -> dict[str, str]:
    df = pd.DataFrame(muestra, columns=columnas).head(2000)
    plan: dict[str, str] = {}
    for col in columnas:
        bajo = col.lower()
        if bajo.startswith(config.PREFIJOS_FECHA):
            plan[col] = "fecha"
        elif bajo.startswith("hora"):
            plan[col] = "texto"
        elif any(bajo.startswith(p) for p in config.PREFIJOS_NUMERICO):
            plan[col] = "numero"
        else:
            # sniff: si casi todo lo no nulo parece número, tratarlo como número
            s = df[col].dropna().astype(str).str.replace(",", ".", regex=False)
            if len(s) >= 20:
                conv = pd.to_numeric(s, errors="coerce")
                if conv.notna().mean() > 0.95:
                    plan[col] = "numero"
                    continue
            plan[col] = "texto"
    return plan


# ---------------------------------------------------------------------------
# Conversión de valores
# ---------------------------------------------------------------------------
def _serie_a_fecha(s: pd.Series) -> pd.Series:
    """
    Convierte números de serie de Excel, fechas ya parseadas y texto.

    El texto "AAAA/MM/DD" (fecha_localizacion de desaparecidas) se lee con
    formato explícito. Pasarlo a pd.to_datetime(dayfirst=True) junto con
    centinelas como NO_APLICA hace que pandas no infiera el formato y lea
    "2026/03/05" como 3 de mayo.
    """
    num = pd.to_numeric(s, errors="coerce")
    fechas = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")

    # rango razonable de serie de Excel: 1990-01-01 (32874) a 2100 (73050)
    validos = num.between(20000, 80000)
    if validos.any():
        fechas.loc[validos] = ORIGEN + pd.to_timedelta(num[validos].astype(float), unit="D")

    resto = fechas.isna() & s.notna()
    if not resto.any():
        return fechas
    r = s[resto]
    es_texto = r.map(lambda v: isinstance(v, str)).astype(bool)

    # fechas que openpyxl ya entregó como datetime
    if (~es_texto).any():
        fechas.loc[r.index[~es_texto]] = pd.to_datetime(r[~es_texto], errors="coerce")

    t = r[es_texto].astype(str).str.strip()
    iso = t.str.fullmatch(r"\d{4}[/-]\d{1,2}[/-]\d{1,2}").fillna(False).astype(bool)
    if iso.any():
        fechas.loc[t.index[iso]] = pd.to_datetime(
            t[iso].str.replace("/", "-", regex=False), format="%Y-%m-%d",
            errors="coerce")
    otros = t[~iso & ~t.str.upper().isin(config.SENTINELAS_NULOS)]
    if not otros.empty:
        fechas.loc[otros.index] = pd.to_datetime(otros, errors="coerce", dayfirst=True)
    return fechas


def _a_numero(s: pd.Series) -> pd.Series:
    t = s.astype(str).str.strip()
    if config.DECIMAL_COMA:
        # solo cambia la coma si NO hay punto (evita romper "1.234,5")
        con_punto = t.str.contains(r"\.", na=False)
        t = t.where(con_punto, t.str.replace(",", ".", regex=False))
        t = t.mask(con_punto, t.str.replace(".", "", regex=False)
                   .str.replace(",", ".", regex=False))
    return pd.to_numeric(t, errors="coerce")


def _limpiar_texto(s: pd.Series) -> pd.Series:
    t = s.astype("string").str.strip()
    return t.mask(t.str.upper().isin(config.SENTINELAS_NULOS))


def convertir(df: pd.DataFrame, plan: dict[str, str]) -> pd.DataFrame:
    salida = {}
    for col in df.columns:
        tipo = plan.get(col, "texto")
        if tipo == "fecha":
            salida[col] = _serie_a_fecha(df[col])
        elif tipo == "numero":
            salida[col] = _a_numero(df[col])
        else:
            salida[col] = _limpiar_texto(df[col])
    return pd.DataFrame(salida)


# ---------------------------------------------------------------------------
# Ubicación del encabezado
# ---------------------------------------------------------------------------
def ubicar_encabezado(ws, max_filas: int = 15) -> tuple[int, int, tuple]:
    """
    Devuelve (fila del encabezado, primera columna, celdas del encabezado).

    Casi todos los archivos traen el encabezado en A1, pero no todos: el
    histórico de armas 2017-2025 deja vacías la fila 1 y la columna A y empieza
    la tabla en B2. Leerlo desde A1 producía columnas col_0…col_31 y una fila
    de encabezado mezclada con los datos.

    Se toma como encabezado la primera fila con al menos 3 celdas de texto, y
    la tabla va desde su primera hasta su última celda no vacía.
    """
    filas = ws.iter_rows(min_row=1, max_row=max_filas, values_only=True)
    for n, fila in enumerate(filas, start=1):
        if fila is None:
            continue
        textos = sum(isinstance(v, str) and v.strip() != "" for v in fila)
        if textos >= 3:
            ocupadas = [i for i, v in enumerate(fila) if v is not None]
            inicio, fin = ocupadas[0], ocupadas[-1] + 1
            return n, inicio, tuple(fila[inicio:fin])
    # sin encabezado reconocible: comportamiento anterior (fila 1 desde A)
    fila = next(ws.iter_rows(min_row=1, max_row=1, values_only=True), None)
    return 1, 0, fila


# ---------------------------------------------------------------------------
# Lectura en streaming
# ---------------------------------------------------------------------------
def _lotes(ws, columnas, tamano, fila_inicio: int = 2,
           col_inicio: int = 0) -> Iterator[list[tuple]]:
    lote = []
    fin = col_inicio + len(columnas)
    for fila in ws.iter_rows(min_row=fila_inicio, values_only=True):
        if fila is None:
            continue
        fila = fila[col_inicio:fin]
        if all(v is None for v in fila):
            continue
        lote.append(fila)
        if len(lote) >= tamano:
            yield lote
            lote = []
    if lote:
        yield lote


def xlsx_a_parquet(ruta: Path, destino: Path, hoja: str | list[str] | None = None,
                   lote: int | None = None) -> dict:
    """Convierte un XLSX a Parquet leyendo por lotes. Devuelve metadatos."""
    lote = lote or config.LOTE_FILAS
    mb = ruta.stat().st_size / 1e6
    log.info("Leyendo %s (%.1f MB)", ruta.name, mb)
    if mb > 40:
        log.info("  archivo grande: puede tardar varios minutos, es normal")

    wb = load_workbook(ruta, read_only=True, data_only=True)
    nombre_hoja = elegir_hoja(wb, hoja)
    opciones = [hoja] if isinstance(hoja, str) else list(hoja or [])
    if opciones and nombre_hoja not in opciones:
        log.warning("  hoja %s no existe; se usa '%s'", opciones, nombre_hoja)
    ws = wb[nombre_hoja]

    fila_enc, col_inicio, encabezado = ubicar_encabezado(ws)
    if encabezado is None:
        wb.close()
        raise ValueError(f"{ruta.name}: la hoja '{nombre_hoja}' está vacía")
    if (fila_enc, col_inicio) != (1, 0):
        log.info("  encabezado en la fila %d, columna %d (no en A1)",
                 fila_enc, col_inicio + 1)
    columnas = [a_snake(c) if c is not None else f"col_{i}"
                for i, c in enumerate(encabezado)]

    escritor = None
    esquema = None
    plan: dict[str, str] = {}
    n_filas = 0
    destino.parent.mkdir(parents=True, exist_ok=True)

    try:
        for bruto in _lotes(ws, columnas, lote, fila_enc + 1, col_inicio):
            df = pd.DataFrame(bruto, columns=columnas)
            if not plan:
                plan = planificar_tipos(columnas, bruto)
            tabla = pa.Table.from_pandas(convertir(df, plan), preserve_index=False)
            if escritor is None:
                esquema = tabla.schema
                escritor = pq.ParquetWriter(destino, esquema, compression="snappy")
            else:
                tabla = tabla.cast(esquema)
            escritor.write_table(tabla)
            n_filas += len(df)
            if n_filas % (lote * 3) == 0:
                log.info("  ... %s filas", f"{n_filas:,}".replace(",", "."))
    finally:
        if escritor is not None:
            escritor.close()
        wb.close()

    log.info("  %s -> %s filas, %d columnas",
             destino.name, f"{n_filas:,}".replace(",", "."), len(columnas))
    return {
        "archivo": ruta.name,
        "mb": round(mb, 2),
        "hoja": nombre_hoja,
        "fila_encabezado": fila_enc,
        "hojas_disponibles": " | ".join(wb.sheetnames) if hasattr(wb, "sheetnames") else "",
        "filas": n_filas,
        "columnas": len(columnas),
        "nombres_columnas": ";".join(columnas),
        "parquet": str(destino),
        "plan_tipos": ";".join(f"{k}:{v}" for k, v in plan.items()),
    }


def leer_parquet(ruta: Path, columnas: list[str] | None = None) -> pd.DataFrame:
    return pq.read_table(ruta, columns=columnas).to_pandas()
