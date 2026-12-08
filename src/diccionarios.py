"""
Lectura de los DICCIONARIOS DE DATOS que el Ministerio publica junto a los datos.

Los archivos cuyo nombre contiene "_dd" no son datos: son la documentación
oficial de cada variable. Formato verificado en los archivos reales:

  Hoja 1  "DD_<NOMBRE>"
      Institución            | MINISTERIO DEL INTERIOR
      Identificador          | MDI
      Documento Referencia   | ...
      Nombre                 | ...
      Descripción            | ...
      Nombre del campo       | Descripción del campo      <- fila separadora
      coordinacion_zonal     | Son entes de organización...
      (fila con 1ª celda vacía) | Categorias ...          <- notas, se ignoran
      provincia              | Las provincias son...
      ...

  Hoja 2  "DD_CATEGORIAS" ("Atributos" en armas 2024)
      una columna por variable; debajo, los valores permitidos.

Ninguna de las dos tablas empieza siempre en A1: en los diccionarios de 2025
la primera columna está vacía y la tabla de categorías arranca en la fila 2
(en desaparecidas, en la columna C). Por eso se localizan antes de leerlas.

Usar esto en la tesis es importante: la descripción de las columnas no la
inventas tú, la cita la fuente oficial.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from .lector import a_snake, ubicar_encabezado

HOJAS_CATEGORIAS = ("categoria", "atributo")

log = logging.getLogger(__name__)

MARCA_INICIO = "nombre del campo"


def es_diccionario(ruta: Path) -> bool:
    n = ruta.name.lower()
    return "_dd" in n or n.startswith("dd_")


def tiene_portada(ruta: Path) -> bool:
    """
    True si el libro tiene la hoja "Contenido". Todos los archivos de datos
    del MDI la traen y ningún diccionario la tiene, así que sirve para
    clasificar sin fiarse del tamaño: homicidios_dd_historica pesa 93 MB y
    aun así solo trae las hojas DD_HOMICIDIOS INTENCIONALES y DD_CATEGORIAS.
    En modo read_only abrir el libro solo lee la lista de hojas.
    """
    wb = load_workbook(ruta, read_only=True)
    try:
        return any(h.strip().lower() == "contenido" for h in wb.sheetnames)
    finally:
        wb.close()


def leer_diccionario(ruta: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    Devuelve (metadatos, campos, categorias).
      metadatos : dict con Institución, Nombre, Descripción...
      campos    : DataFrame [campo, campo_norm, descripcion]
      categorias: DataFrame [campo, categoria]
    """
    wb = load_workbook(ruta, read_only=True, data_only=True)
    metadatos: dict[str, str] = {}
    campos: list[dict] = []
    categorias: list[dict] = []

    def de_categorias(hoja: str) -> bool:
        return any(m in hoja.lower() for m in HOJAS_CATEGORIAS)

    # ---- hoja de campos: la primera que no sea de categorías --------------
    hoja_campos = next((h for h in wb.sheetnames if not de_categorias(h)),
                       wb.sheetnames[0])
    filas = list(wb[hoja_campos].iter_rows(values_only=True))
    # columna donde empieza la tabla: la de la celda "Nombre del campo"
    col = next((i for f in filas for i, v in enumerate(f or ())
                if isinstance(v, str) and v.strip().lower().startswith(MARCA_INICIO)), 0)
    en_campos = False
    for fila in filas:
        fila = tuple(fila or ())[col:]
        a = (str(fila[0]).strip() if fila and fila[0] is not None else "")
        b = (str(fila[1]).strip() if fila and len(fila) > 1 and fila[1] is not None else "")
        if not a and not b:
            continue
        if a.lower().startswith(MARCA_INICIO):
            en_campos = True
            continue
        if not en_campos:
            if a and b:
                metadatos[a] = b
            continue
        if not a:                      # nota suelta ("Categorias", fuentes...)
            continue
        campos.append({"campo": a, "campo_norm": a_snake(a), "descripcion": b})

    # ---- hoja de categorías ----------------------------------------------
    hoja_cat = next((h for h in wb.sheetnames if de_categorias(h) and h != hoja_campos),
                    None)
    if hoja_cat:
        ws = wb[hoja_cat]
        fila_enc, inicio, encabezado = ubicar_encabezado(ws)
        if encabezado:
            cabecera = [a_snake(c) if c is not None else "" for c in encabezado]
            for fila in ws.iter_rows(min_row=fila_enc + 1, values_only=True):
                for i, v in enumerate(tuple(fila or ())[inicio:inicio + len(cabecera)]):
                    if cabecera[i] and v is not None and str(v).strip():
                        categorias.append({"campo": cabecera[i],
                                           "categoria": str(v).strip()})
    wb.close()

    return (metadatos,
            pd.DataFrame(campos, columns=["campo", "campo_norm", "descripcion"]),
            pd.DataFrame(categorias, columns=["campo", "categoria"]))


def diccionario_de_dataset(carpetas: Path | list[Path]
                           ) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    Combina los archivos _dd_ de una o varias carpetas del dataset. Si un
    campo aparece en varios, gana la primera carpeta de la lista y, dentro de
    ella, el diccionario más reciente (dd_2025 antes que dd_2024). Un archivo
    con el mismo nombre en dos carpetas se lee una sola vez.
    """
    if isinstance(carpetas, Path):
        carpetas = [carpetas]
    archivos, vistos = [], set()
    for c in carpetas:
        if not c.exists():
            continue
        for p in sorted(c.glob("*.xls*"), reverse=True):
            if es_diccionario(p) and p.name not in vistos:
                vistos.add(p.name)
                archivos.append(p)
    metadatos: dict = {}
    campos, cats = [], []
    for a in archivos:
        try:
            # homicidios_dd_historica pesa 93 MB y tiene las mismas hojas que
            # el diccionario de 2025; leerlo tarda minutos y no aporta campos
            if a.stat().st_size > 5_000_000:
                log.warning("%s pesa %.0f MB: se omite por tamaño",
                            a.name, a.stat().st_size / 1e6)
                continue
            m, c, k = leer_diccionario(a)
            metadatos.update(m)
            if not c.empty:
                campos.append(c.assign(origen=a.name))
            if not k.empty:
                cats.append(k.assign(origen=a.name))
            log.info("diccionario leído: %s (%d campos)", a.name, len(c))
        except Exception as e:                                   # noqa: BLE001
            log.warning("no se pudo leer el diccionario %s: %s", a.name, e)

    df_campos = (pd.concat(campos, ignore_index=True)
                 .drop_duplicates(subset=["campo_norm"], keep="first")
                 if campos else pd.DataFrame(columns=["campo", "campo_norm",
                                                      "descripcion", "origen"]))
    df_cats = (pd.concat(cats, ignore_index=True).drop_duplicates()
               if cats else pd.DataFrame(columns=["campo", "categoria", "origen"]))
    return metadatos, df_campos, df_cats
