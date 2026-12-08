"""
Configuración del proyecto.

Los metadatos de abajo NO son suposiciones: se obtuvieron leyendo los archivos
reales del portal el 8 de septiembre de 2026 (nombres de hoja, encabezados y
formatos de valor verificados uno por uno).
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Rutas
# --------------------------------------------------------------------------
# Rutas relativas a la carpeta del código (raíz del repositorio): los datos se
# LEEN de data/ y todo lo que se ESCRIBE va a EDA_ampliado/EDA (salidas/ y docs/).
COMPARTIDA = Path(__file__).resolve().parents[4]
EDA = Path(__file__).resolve().parents[2]
RAIZ = COMPARTIDA            # lo usan las rutas de lectura del manifiesto
DIR_RAW = RAIZ / "data" / "raw"

# --------------------------------------------------------------------------
# Copia congelada (decisión D1.d del plan de correcciones)
# --------------------------------------------------------------------------
# El análisis usa SOLO los archivos del manifiesto de la copia del 11 de
# octubre de 2026, y comprueba su SHA-256 antes de convertirlos. data/raw/
# guarda la descarga de septiembre: sus históricos de homicidios y
# desaparecidas son anteriores a la revisión del portal (17 y 18 de
# septiembre) y sus archivos enero-julio repiten meses de enero-agosto, así
# que no se analiza. Con False se vuelve al comportamiento anterior (todo lo
# que haya en data/raw/).
USAR_COPIA_CONGELADA = True
FECHA_COPIA = "2026-10-11"
DIR_COPIA = RAIZ / "data" / f"raw_{FECHA_COPIA}"
MANIFIESTO_COPIA = DIR_COPIA / "MANIFIESTO_SHA256.tsv"

# Los Parquet de la copia van en su propia carpeta para que no se mezclen con
# los que salieron de data/raw/.
DIR_INTERIM = RAIZ / "data" / (f"interim_{FECHA_COPIA}" if USAR_COPIA_CONGELADA
                               else "interim")
DIR_PROCESSED = RAIZ / "data" / "processed"
# escritura: solo en la carpeta local
DIR_REPORTES = EDA / "salidas"
DIR_FIGURAS = DIR_REPORTES / "figuras"
DIR_TABLAS = DIR_REPORTES / "tablas"
DIR_DOCS = EDA / "docs"

for _d in (DIR_REPORTES, DIR_FIGURAS, DIR_TABLAS, DIR_DOCS):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Portal CKAN
# --------------------------------------------------------------------------
PORTAL = "https://www.datosabiertos.gob.ec"
API = f"{PORTAL}/api/3/action"

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0 Safari/537.36 "
    "TesisMaestriaCienciaDatos/1.0 (investigacion academica)"
)
PAUSA_ENTRE_DESCARGAS = 1.5
TIMEOUT = 600          # los archivos grandes tardan

# --------------------------------------------------------------------------
# Los 5 datasets del Ministerio del Interior
# --------------------------------------------------------------------------
# id         : slug del dataset en el portal. Se descarga el dataset entero
#              (todos sus recursos), nunca un recurso suelto: el enlace que se
#              cita es  https://www.datosabiertos.gob.ec/dataset/<id>
# hoja_datos : nombre EXACTO de la hoja con los datos. Es imprescindible:
#              la primera hoja de cada archivo se llama "Contenido" y solo
#              tiene una portada de 13 filas. Leer el archivo sin especificar
#              hoja devuelve la portada, no los datos.
# hojas_alternativas : otros nombres de esa hoja en archivos más antiguos.
# col_fecha  : columna de fecha principal para el análisis temporal.
# --------------------------------------------------------------------------
DATASETS = {
    "homicidios": {
        "id": "homicidios-intencionales",
        "titulo": "Homicidios Intencionales",
        "hoja_datos": "1. Homicidios Intencionales",
        "col_fecha": "fecha_infraccion",
        "col_hora": "hora_infraccion",
        "col_provincia": "provincia",
        "col_canton": "canton",
        "col_lat": "coordenada_y",
        "col_lon": "coordenada_x",
        "categoricas_interes": ["tipo_muerte", "arma", "tipo_arma", "sexo",
                                "presunta_motivacion", "area_hecho", "etnia"],
    },
    "detenidos": {
        "id": "personas-detenidas-aprehendidas",
        "titulo": "Personas Detenidas y Aprehendidas",
        "hoja_datos": "1. Detenidos y Aprehendidos",
        "hojas_alternativas": ["1"],     # así se llama en el histórico 2019-2025
        "col_fecha": "fecha_detencion_aprehension",
        "col_hora": "hora_detencion_aprehension",
        "col_provincia": "nombre_provincia",
        "col_canton": "nombre_canton",
        "col_lat": "latitud",
        "col_lon": "longitud",
        "categoricas_interes": ["tipo", "presunta_infraccion", "sexo", "condicion",
                                "nivel_de_instruccion", "nacionalidad", "tipo_arma"],
    },
    "desaparecidas": {
        "id": "personas-desaparecidas",
        "titulo": "Personas Desaparecidas",
        "hoja_datos": "1. Pdesaparecidas",
        "col_fecha": "fecha_desaparicion",
        "col_hora": None,
        "col_provincia": "provincia",
        "col_canton": "canton",
        "col_lat": "latitud",
        "col_lon": "longitud",
        "categoricas_interes": ["sexo", "rango_edad", "etnia", "situacion_actual",
                                "status", "motivacion"],
    },
    "armas": {
        # Se descarga el dataset COMPLETO (histórico 2017-2025 + enero-agosto
        # 2026), no solo el recurso de 2026 (14a98b75-…), que no cubre la
        # ventana de antecedentes 2020-2022 ni 2023-2025.
        "id": "armas-ilicitas",
        "titulo": "Armas Ilícitas",
        "hoja_datos": "1. Armas Ilícitas",
        # el histórico 2017-2025 llama "1" a la hoja y empieza la tabla en B2
        "hojas_alternativas": ["1"],
        "col_fecha": "fecha_evento",
        "col_hora": "hora_evento",
        "col_provincia": "nombre_provincia",
        "col_canton": "nombre_canton",
        "col_lat": "latitud",
        "col_lon": "longitud",
        "categoricas_interes": ["nombre_objeto", "clase_arma", "fabricacion",
                                "calidad_de", "tipo_delito", "tipo_lugar"],
    },
    "sustancias": {
        "id": "sustancias-sujetas-a-fiscalizacion-depositadas",
        "titulo": "Sustancias Sujetas a Fiscalización Destruidas",
        "hoja_datos": "1. Destrucción SCSF",
        "hojas_alternativas": ["1"],     # así se llama en el histórico 2016-2025
        "col_fecha": "fecha_aprehension",
        "col_hora": None,
        "col_provincia": "provincia",
        "col_canton": None,          # este dataset NO llega a nivel cantón
        "col_lat": None,
        "col_lon": None,
        "categoricas_interes": ["scsf", "coordinacion_zonal", "provincia"],
    },
}


def url_dataset(clave: str) -> str:
    """Enlace oficial del dataset completo (el que se cita en la tesis)."""
    return f"{PORTAL}/dataset/{DATASETS[clave]['id']}"


def hojas_datos(clave: str) -> list[str]:
    """Nombre principal de la hoja de datos y sus alternativas."""
    cfg = DATASETS[clave]
    return [cfg["hoja_datos"], *cfg.get("hojas_alternativas", [])]


def archivos_copia(clave: str) -> list[tuple[Path, str]]:
    """
    (ruta, SHA-256 esperado) de cada archivo del manifiesto de la copia
    congelada que pertenece al dataset. Las rutas del manifiesto son relativas
    a data/ y su segunda parte es la clave del dataset, por ejemplo
    raw_2026-10-11/homicidios/... o raw/detenidos/... (los históricos de
    detenidos y armas no cambiaron y se registraron donde ya estaban).
    """
    salida = []
    for linea in MANIFIESTO_COPIA.read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        rel, _bytes, sha = linea.split("\t")
        partes = Path(rel).parts
        if len(partes) >= 3 and partes[1] == clave:
            salida.append((RAIZ / "data" / rel, sha.strip()))
    return salida


def claves_disponibles() -> list[str]:
    """
    Datasets que se analizan: los que tienen archivos en la copia congelada
    (sustancias quedó fuera: su unidad más fina es la provincia) o los cinco
    si no se usa la copia.
    """
    if not USAR_COPIA_CONGELADA:
        return list(DATASETS)
    return [c for c in DATASETS if archivos_copia(c)]


def carpetas_diccionario(clave: str) -> list[Path]:
    """
    Dónde buscar los diccionarios oficiales del dataset, en orden de
    preferencia: primero la copia congelada (solo trae el de homicidios) y
    luego data/raw/, donde quedaron los de las demás operaciones.
    """
    carpetas = [DIR_COPIA / clave] if USAR_COPIA_CONGELADA else []
    return [*carpetas, DIR_RAW / clave]


# --------------------------------------------------------------------------
# Período que deben cubrir los datos (decisiones D1 a D1.c del plan de
# correcciones): antecedentes 2020-2022 para predictores y persistencia, y
# estudio del 1 de enero de 2023 al 31 de agosto de 2026.
# --------------------------------------------------------------------------
INICIO_ANTECEDENTES = "2020-01-01"
INICIO_ESTUDIO = "2023-01-01"
FIN_ESTUDIO = "2026-08-31"

# --------------------------------------------------------------------------
# Particularidades de los archivos (verificadas en los datos reales)
# --------------------------------------------------------------------------

# Valores que el Ministerio usa para decir "no hay dato". No son NaN: son
# texto. Si no se tratan, el análisis de completitud da 0% de nulos y miente.
SENTINELAS_NULOS = {
    "SIN_DATO", "SIN DATO", "NO_APLICA", "NO APLICA",
    "SE DESCONOCE", "DESCONOCIDO", "NO REGISTRA", "N/A", "", "-",
}
# OJO: "NINGUNA" NO está en la lista. En la columna 'arma' significa
# literalmente que no se usó arma, que es información, no ausencia de dato.

# Las fechas vienen como número de serie de Excel (46023 = 2026-01-01),
# no como fecha. Origen del calendario de Excel para Windows:
ORIGEN_EXCEL = "1899-12-30"

# Los decimales usan coma: "-3,28012". Hay que convertirlos.
DECIMAL_COMA = True

# Prefijos de nombre de columna que se tratan como cada tipo
PREFIJOS_FECHA = ("fecha",)
PREFIJOS_NUMERICO = ("edad", "peso", "latitud", "longitud", "coordenada")

# Tamaño de lote al leer archivos grandes (filas). Bajar si te falta RAM.
LOTE_FILAS = 100_000
