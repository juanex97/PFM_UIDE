"""
Utilidades de normalización: nombres de columna, texto y lectura tolerante de
archivos del sector público (que casi nunca traen el encabezado en la fila 1).
"""
from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Texto
# ---------------------------------------------------------------------------
def sin_tildes(texto: str) -> str:
    if not isinstance(texto, str):
        return ""
    return "".join(c for c in unicodedata.normalize("NFKD", texto)
                   if not unicodedata.combining(c))


def a_snake(texto: str) -> str:
    """'Fecha del Incidente ' -> 'fecha_del_incidente'"""
    t = sin_tildes(str(texto)).strip().lower()
    t = re.sub(r"[^\w]+", "_", t)
    return re.sub(r"_+", "_", t).strip("_")


def normalizar_columnas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [a_snake(c) for c in df.columns]
    # desambiguar duplicados
    vistos: dict[str, int] = {}
    nuevas = []
    for c in df.columns:
        if c in vistos:
            vistos[c] += 1
            nuevas.append(f"{c}_{vistos[c]}")
        else:
            vistos[c] = 0
            nuevas.append(c)
    df.columns = nuevas
    return df


def normalizar_texto(serie: pd.Series) -> pd.Series:
    """Para columnas de cantón/provincia: sin tildes, mayúsculas, sin dobles espacios."""
    return (serie.astype("string")
            .map(lambda x: sin_tildes(x).upper().strip() if pd.notna(x) else pd.NA)
            .str.replace(r"\s+", " ", regex=True))


# ---------------------------------------------------------------------------
# Lectura tolerante
# ---------------------------------------------------------------------------
def detectar_fila_encabezado(ruta: Path, hoja=0, max_filas: int = 15) -> int:
    """
    Los XLSX oficiales suelen traer logo, título y filas vacías antes de la
    tabla. Elegimos como encabezado la primera fila con >= 3 celdas de texto no
    nulas y sin celdas numéricas puras, que además tenga datos debajo.
    """
    try:
        muestra = pd.read_excel(ruta, sheet_name=hoja, header=None, nrows=max_filas)
    except Exception:                                            # noqa: BLE001
        return 0

    mejor, mejor_puntaje = 0, -1
    for i in range(len(muestra)):
        fila = muestra.iloc[i]
        no_nulas = fila.notna().sum()
        textos = sum(isinstance(v, str) and v.strip() != "" for v in fila)
        numeros = sum(isinstance(v, (int, float)) and pd.notna(v) for v in fila)
        if no_nulas < 3 or textos < 3:
            continue
        puntaje = textos - numeros
        if puntaje > mejor_puntaje:
            mejor, mejor_puntaje = i, puntaje
    return mejor


def leer_tabla(ruta: Path, hoja=0, nrows: int | None = None) -> pd.DataFrame:
    """Lee CSV o Excel devolviendo columnas ya normalizadas a snake_case."""
    ruta = Path(ruta)
    ext = ruta.suffix.lower()

    if ext == ".csv":
        ultimo_error: Exception | None = None
        for cod in ("utf-8", "utf-8-sig", "latin-1"):
            for sep in (",", ";", "|", "\t"):
                try:
                    df = pd.read_csv(ruta, encoding=cod, sep=sep,
                                     nrows=nrows, low_memory=False)
                    if df.shape[1] > 1:
                        return normalizar_columnas(df)
                except Exception as e:                           # noqa: BLE001
                    ultimo_error = e
        raise ValueError(f"No se pudo leer el CSV {ruta.name}: {ultimo_error}")

    if ext in (".xlsx", ".xls", ".xlsm"):
        fila = detectar_fila_encabezado(ruta, hoja)
        if fila:
            log.info("%s: encabezado detectado en la fila %d", ruta.name, fila + 1)
        df = pd.read_excel(ruta, sheet_name=hoja, header=fila, nrows=nrows)
        df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
        return normalizar_columnas(df)

    raise ValueError(f"Extensión no soportada: {ext}")


def aplicar_mapeo(df: pd.DataFrame, mapeo: dict) -> pd.DataFrame:
    """
    Renombra columnas reales -> nombres canónicos definidos en config.MAPEO.

    Cada valor del mapeo puede ser un string o una LISTA de alias. La lista es
    lo que resuelve la deriva de esquema: si el Ministerio llamó a la columna
    'fecha_incidente' en 2021 y 'fecha_del_incidente' en 2025, pones ambos y el
    pipeline se queda con el que exista en cada archivo.

        "fecha": ["fecha_incidente", "fecha_del_incidente"]
    """
    df = df.copy()
    inverso: dict[str, str] = {}
    sin_resolver: list[str] = []
    a_borrar: list[str] = []

    for canonico, alias in mapeo.items():
        if not alias:
            continue
        candidatos = [alias] if isinstance(alias, str) else list(alias)
        presentes = [c for c in candidatos if c in df.columns]

        if not presentes:
            sin_resolver.append(canonico)
            continue

        if len(presentes) == 1:
            inverso[presentes[0]] = canonico
            continue

        # Varios alias a la vez: pasa al concatenar archivos de años distintos,
        # donde la misma columna cambió de nombre. Se fusionan en una sola,
        # rellenando los huecos de la primera con las siguientes.
        log.info("Fusionando %s -> '%s' (la columna cambió de nombre entre archivos)",
                 presentes, canonico)
        base = df[presentes[0]]
        for otra in presentes[1:]:
            base = base.combine_first(df[otra])
        df[canonico] = base
        a_borrar += [c for c in presentes if c != canonico]

    if a_borrar:
        df = df.drop(columns=[c for c in a_borrar if c in df.columns])
    if sin_resolver:
        log.warning("Sin columna para: %s", ", ".join(sin_resolver))
    return df.rename(columns=inverso)
