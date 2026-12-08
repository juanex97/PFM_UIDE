"""
Genera archivos SINTÉTICOS que replican la estructura REAL de los 5 datasets
del Ministerio del Interior, incluidas sus cuatro trampas:

  1. Dos hojas: "Contenido" (portada) + la hoja de datos.
  2. Fechas como número de serie de Excel (46023 = 2026-01-01).
  3. Decimales con coma ("-3,28012").
  4. Ausentes como texto: SIN_DATO, NO_APLICA, SE DESCONOCE.

Además crea un diccionario de datos (_dd) con el formato oficial.

Sirve para probar el pipeline completo sin descargar 250 MB.
Escribe en tests/datos_sinteticos/, separado de los datos reales de data/raw/.

Uso:  python tests/generar_datos_prueba.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
# Los archivos sintéticos van a su propia carpeta, nunca a data/: en septiembre de 2026
# se mezclaron con los datos reales de data/raw y contaminaron el EDA.
RAW = RAIZ / "tests" / "datos_sinteticos"
assert (RAIZ / "data") not in RAW.parents, "El generador no debe escribir dentro de data/"

ORIGEN = pd.Timestamp("1899-12-30")

PROVINCIAS = {
    "GUAYAS": ["GUAYAQUIL", "DURAN", "MILAGRO", "SAMBORONDON"],
    "PICHINCHA": ["QUITO", "RUMIÑAHUI", "CAYAMBE"],
    "MANABI": ["MANTA", "PORTOVIEJO", "CHONE"],
    "EL ORO": ["MACHALA", "PASAJE", "HUAQUILLAS"],
    "ESMERALDAS": ["ESMERALDAS", "QUININDE"],
    "AZUAY": ["CUENCA", "GUALACEO"],
    "LOS RIOS": ["QUEVEDO", "BABAHOYO"],
    "SANTO DOMINGO": ["SANTO DOMINGO"],
    "TUNGURAHUA": ["AMBATO"],
    "LOJA": ["LOJA"],
}
PESO_PROV = np.array([.30, .17, .09, .08, .07, .06, .06, .06, .06, .05])


def serial(ts: pd.Series) -> pd.Series:
    """Fecha -> número de serie de Excel, como lo publica el Ministerio."""
    return (ts - ORIGEN).dt.total_seconds() / 86400


def coma(x, dec=6):
    return str(round(float(x), dec)).replace(".", ",")


def base(n: int, ini: str, fin: str, rng) -> pd.DataFrame:
    i, f = pd.Timestamp(ini), pd.Timestamp(fin)
    dias = rng.integers(0, (f - i).days + 1, n)
    horas = np.arange(24)
    ph = 0.4 + np.exp(-((horas - 20) ** 2) / 26) + .5 * np.exp(-((horas - 13) ** 2) / 20)
    ph /= ph.sum()
    hh = rng.choice(horas, n, p=ph)
    mm = rng.integers(0, 60, n)
    fechas = i + pd.to_timedelta(dias, "D")
    provs = rng.choice(list(PROVINCIAS), n, p=PESO_PROV)
    cants = [rng.choice(PROVINCIAS[p]) for p in provs]
    return pd.DataFrame({
        "_fecha": fechas,
        "_hora": [f"{a:02d}:{b:02d}:00" for a, b in zip(hh, mm)],
        "_prov": provs, "_cant": cants,
        "_lat": np.round(-1.8 + rng.normal(0, 1.1, n), 6),
        "_lon": np.round(-79.5 + rng.normal(0, .9, n), 6),
    })


def ensuciar(col: pd.Series, pct: float, valor: str, rng) -> pd.Series:
    """Sustituye un % de valores por un centinela de ausencia."""
    m = rng.random(len(col)) < pct
    return col.mask(m, valor)


def escribir(df: pd.DataFrame, ruta: Path, hoja: str, titulo: str) -> None:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    portada = pd.DataFrame({
        "": [""] * 12,
        "Campo": ["Conjunto de Datos", "Institución", "Cobertura", "Periodicidad",
                  "Licencia", "Fecha de publicación", "Unidad de análisis",
                  "Fuente", "Nivel de desagregación", "Contacto", "Versión", "Nota"],
        "Valor": [titulo, "MINISTERIO DEL INTERIOR", "Nacional", "Mensual",
                  "CC-BY", "2026-08-19", "Registro administrativo",
                  "Policía Nacional del Ecuador", "Cantón", "estadistica@mdi.gob.ec",
                  "1.0", "ARCHIVO SINTÉTICO DE PRUEBA — NO SON DATOS REALES"],
    })
    with pd.ExcelWriter(ruta, engine="openpyxl") as w:
        portada.to_excel(w, sheet_name="Contenido", index=False)
        df.to_excel(w, sheet_name=hoja[:31], index=False)
    print(f"[+] {ruta.relative_to(RAIZ)}  ({len(df)} filas, {df.shape[1]} cols)")


def dic(ruta: Path, nombre: str, campos: dict[str, str],
        categorias: dict[str, list]) -> None:
    """Diccionario de datos con el formato oficial del MDI."""
    ruta.parent.mkdir(parents=True, exist_ok=True)
    filas = [["Diccionario de Datos", ""],
             ["Institución", "MINISTERIO DEL INTERIOR"],
             ["Identificador", "MDI"],
             ["Documento Referencia", ruta.stem],
             ["Nombre", nombre],
             ["Descripción", f"Operación estadística de {nombre.lower()}. "
                             "Archivo sintético de prueba."],
             ["Nombre del campo", "Descripción del campo"]]
    for k, v in campos.items():
        filas.append([k, v])
    hoja1 = pd.DataFrame(filas)
    largo = max((len(v) for v in categorias.values()), default=1)
    hoja2 = pd.DataFrame({k: list(v) + [""] * (largo - len(v))
                          for k, v in categorias.items()})
    with pd.ExcelWriter(ruta, engine="openpyxl") as w:
        hoja1.to_excel(w, sheet_name=f"DD_{nombre[:24]}", index=False, header=False)
        hoja2.to_excel(w, sheet_name="DD_CATEGORIAS", index=False)
    print(f"[+] {ruta.relative_to(RAIZ)}  (diccionario, {len(campos)} campos)")


def main() -> int:
    rng = np.random.default_rng(7)

    # ---------------- homicidios ------------------------------------------
    b = base(6000, "2024-01-01", "2026-07-31", rng)
    d = pd.DataFrame({
        "tipo_muerte": rng.choice(["ASESINATO", "HOMICIDIO", "SICARIATO", "FEMICIDIO"],
                                  len(b), p=[.55, .25, .15, .05]),
        "zona": "ZONA " + rng.integers(1, 10, len(b)).astype(str),
        "provincia": b["_prov"], "canton": b["_cant"],
        "coordenada_y": [coma(v) for v in b["_lat"]],
        "coordenada_x": [coma(v) for v in b["_lon"]],
        "area_hecho": rng.choice(["URBANO", "RURAL"], len(b), p=[.82, .18]),
        "lugar": rng.choice(["VÍA PÚBLICA", "DOMICILIO", "LOCAL COMERCIAL"], len(b)),
        "fecha_infraccion": serial(b["_fecha"]).round(0).astype(int),
        "hora_infraccion": b["_hora"],
        "arma": rng.choice(["ARMA DE FUEGO", "ARMA BLANCA", "OTRO"], len(b), p=[.83, .12, .05]),
        "tipo_arma": rng.choice(["PISTOLA", "REVOLVER", "CUCHILLO", "SIN_DATO"], len(b)),
        "presunta_motivacion": ensuciar(
            pd.Series(rng.choice(["DELINCUENCIA COMÚN", "DELINCUENCIA ORGANIZADA",
                                  "VIOLENCIA INTERPERSONAL"], len(b))), .38, "SIN_DATO", rng),
        "edad": ensuciar(pd.Series(rng.integers(15, 70, len(b)).astype(str)), .06, "SIN_DATO", rng),
        "sexo": rng.choice(["HOMBRE", "MUJER"], len(b), p=[.89, .11]),
        "etnia": ensuciar(pd.Series(rng.choice(["MESTIZO/A", "AFROECUATORIANO/A",
                                                "INDÍGENA", "BLANCO/A"], len(b))),
                          .22, "SE DESCONOCE", rng),
        "nacionalidad": rng.choice(["ECUADOR", "COLOMBIA", "VENEZUELA"], len(b), p=[.9, .05, .05]),
        "instruccion": ensuciar(pd.Series(rng.choice(["BÁSICA", "BACHILLERATO",
                                                      "SUPERIOR"], len(b))), .55, "SIN_DATO", rng),
    })
    escribir(d, RAW / "homicidios" / "mdi_homicidios_intencionales_pm_2024_2026.xlsx",
             "1. Homicidios Intencionales", "Estadísticas de homicidios intencionales")
    dic(RAW / "homicidios" / "mdi_homicidios_intencionales_dd_2025.xlsx",
        "HOMICIDIOS", {
            "tipo_muerte": "Clasificación del hecho según el tipo penal establecido en el COIP.",
            "provincia": "Circunscripción territorial donde ocurrió el hecho.",
            "canton": "División político-administrativa de segundo nivel.",
            "fecha_infraccion": "Año, mes y día en que se cometió la infracción.",
            "hora_infraccion": "Hora en que se cometió la infracción.",
            "arma": "Objeto con el que se cometió el hecho.",
            "presunta_motivacion": "Móvil presumido por la Policía Nacional.",
            "edad": "Edad de la víctima en años cumplidos.",
            "sexo": "Sexo de la víctima registrado en el documento de identidad.",
        }, {"tipo_muerte": ["ASESINATO", "HOMICIDIO", "SICARIATO", "FEMICIDIO"],
            "arma": ["ARMA DE FUEGO", "ARMA BLANCA", "OTRO"],
            "sexo": ["HOMBRE", "MUJER"]})

    # ---------------- detenidos -------------------------------------------
    b = base(20000, "2024-01-01", "2026-07-31", rng)
    d = pd.DataFrame({
        "tipo": rng.choice(["DETENIDO", "APREHENDIDO"], len(b), p=[.35, .65]),
        "edad": rng.integers(18, 70, len(b)),
        "sexo": rng.choice(["HOMBRE", "MUJER"], len(b), p=[.87, .13]),
        "nacionalidad": rng.choice(["ECUATORIANO", "COLOMBIANO", "VENEZOLANO"], len(b)),
        "nivel_de_instruccion": ensuciar(
            pd.Series(rng.choice(["BÁSICA", "BACHILLERATO", "SUPERIOR"], len(b))),
            .3, "SIN_DATO", rng),
        "condicion": rng.choice(["NORMAL", "HERIDO"], len(b), p=[.95, .05]),
        "tipo_arma": ensuciar(pd.Series(rng.choice(["NINGUNA", "PISTOLA", "CUCHILLO"],
                                                   len(b), p=[.7, .2, .1])), .1, "SIN_DATO", rng),
        "fecha_detencion_aprehension": serial(b["_fecha"]).round(0).astype(int),
        "hora_detencion_aprehension": b["_hora"],
        "lugar": rng.choice(["VÍA PÚBLICA", "DOMICILIO", "CARRETERA"], len(b)),
        "nombre_provincia": b["_prov"], "nombre_canton": b["_cant"],
        "presunta_infraccion": rng.choice(
            ["ROBO", "TRÁFICO DE DROGAS", "TENENCIA ILEGAL DE ARMAS",
             "BOLETAS", "HURTO", "ASOCIACIÓN ILÍCITA"], len(b)),
        "latitud": [coma(v, 9) for v in b["_lat"]],
        "longitud": [coma(v, 9) for v in b["_lon"]],
    })
    escribir(d, RAW / "detenidos" / "mdi_detenidosyaprehendidos_pm_2024_2026.xlsx",
             "1. Detenidos y Aprehendidos", "Estadísticas de detenidos y aprehendidos")

    # ---------------- desaparecidas ---------------------------------------
    b = base(5000, "2024-01-01", "2026-07-31", rng)
    localizado = rng.random(len(b)) < .78
    d = pd.DataFrame({
        "fecha_desaparicion": serial(b["_fecha"]).round(0).astype(int),
        "fecha_denuncia": serial(b["_fecha"] + pd.to_timedelta(
            rng.integers(0, 6, len(b)), "D")).round(0).astype(int),
        "provincia": b["_prov"], "canton": b["_cant"],
        "latitud": [coma(v) for v in b["_lat"]],
        "longitud": [coma(v) for v in b["_lon"]],
        "sexo": rng.choice(["HOMBRE", "MUJER"], len(b), p=[.55, .45]),
        "edad": rng.integers(5, 80, len(b)),
        "rango_edad": rng.choice(["NIÑO", "ADOLESCENTE", "ADULTO", "ADULTO MAYOR"],
                                 len(b), p=[.1, .28, .55, .07]),
        "etnia": ensuciar(pd.Series(rng.choice(["MESTIZO/A", "INDÍGENA",
                                                "AFROECUATORIANO/A"], len(b))),
                          .25, "SE DESCONOCE", rng),
        "fecha_localizacion": np.where(
            localizado,
            serial(b["_fecha"] + pd.to_timedelta(rng.integers(1, 60, len(b)), "D")
                   ).round(0).astype(int).astype(str),
            "NO_APLICA"),
        "situacion_actual": np.where(localizado, "LOCALIZADO", "DESAPARECIDO"),
        "motivacion": ensuciar(pd.Series(rng.choice(["VOLUNTARIA", "INVOLUNTARIA"],
                                                    len(b))), .6, "NO_APLICA", rng),
        "status": rng.choice(["EN INVESTIGACIÓN", "CERRADO"], len(b), p=[.4, .6]),
    })
    escribir(d, RAW / "desaparecidas" / "mdi_personas_desaparecidas_pm_2024_2026.xlsx",
             "1. Pdesaparecidas", "Estadísticas de Personas Desaparecidas")

    # ---------------- armas -----------------------------------------------
    b = base(9000, "2024-01-01", "2026-07-31", rng)
    d = pd.DataFrame({
        "codigo_iccs": rng.choice(["05.02.015", "09.01.001", "SIN_DATO"], len(b)),
        "nombre_objeto": rng.choice(["PISTOLA", "REVOLVER", "ESCOPETA", "FUSIL",
                                     "MUNICIÓN"], len(b), p=[.4, .27, .15, .05, .13]),
        "clase_arma": ensuciar(pd.Series(rng.choice(["CORTA", "LARGA"], len(b))),
                               .18, "SE DESCONOCE", rng),
        "calidad_de": rng.choice(["APREHENDIDO", "DECOMISADO"], len(b)),
        "fabricacion": rng.choice(["INDUSTRIAL", "ARTESANAL", "SE DESCONOCE"],
                                  len(b), p=[.62, .23, .15]),
        "fecha_evento": serial(b["_fecha"]).round(0).astype(int),
        "hora_evento": b["_hora"],
        "tipo_lugar": rng.choice(["ÁREAS DE ACCESO PÚBLICO", "DOMICILIO"], len(b)),
        "latitud": [coma(v, 9) for v in b["_lat"]],
        "longitud": [coma(v, 9) for v in b["_lon"]],
        "nombre_provincia": b["_prov"], "nombre_canton": b["_cant"],
        "tipo_delito": rng.choice(["DELITOS CONTRA LA SEGURIDAD PÚBLICA",
                                   "DELITOS CONTRA LA PROPIEDAD"], len(b)),
    })
    escribir(d, RAW / "armas" / "mdi_armasilicitas_pm_2024_2026.xlsx",
             "1. Armas Ilícitas", "Estadísticas de Armas Ilícitas")

    # ---------------- sustancias ------------------------------------------
    b = base(7000, "2023-01-01", "2026-07-31", rng)
    sust = rng.choice(["MARIHUANA (CANNABIS)", "CLORHIDRATO DE COCAÍNA",
                       "PASTA Y BASE DE COCAÍNA", "HEROÍNA", "MDMA (EXTASIS)"],
                      len(b), p=[.42, .3, .19, .05, .04])
    bruto = np.abs(rng.lognormal(6.5, 2.1, len(b))).round(1)
    d = pd.DataFrame({
        "coordinacion_zonal": "COORDINACIÓN ZONAL " + rng.integers(1, 10, len(b)).astype(str),
        "provincia": b["_prov"],
        "numero_caso_institucional": ["MDG " + f"{v:06d}" for v in rng.integers(1, 999999, len(b))],
        "scsf": sust,
        "fecha_aprehension": serial(b["_fecha"]).round(0).astype(int),
        "fecha_destruccion": serial(b["_fecha"] + pd.to_timedelta(
            rng.integers(30, 400, len(b)), "D")).round(0).astype(int),
        "peso_bruto": bruto,
        "peso_neto": (bruto * rng.uniform(.5, .95, len(b))).round(1),
    })
    escribir(d, RAW / "sustancias" / "mdi_sustancias_destruidas_pm_2023_2026.xlsx",
             "1. Destrucción SCSF", "Estadísticas de Destrucción de SCSF")
    dic(RAW / "sustancias" / "mdi_sustancias_destruidas_dd.xlsx",
        "SUSTANCIAS", {
            "coordinacion_zonal": "Entes de organización administrativa conformados por provincias.",
            "provincia": "Circunscripción territorial integrada por cantones.",
            "numero_caso_institucional": "Numérico asignado por el sistema SIAS.",
            "scsf": "Sustancia catalogada sujeta a fiscalización.",
            "fecha_aprehension": "Año, mes y día de incautación de las sustancias.",
            "fecha_destruccion": "Día, mes y año de destrucción de las sustancias.",
            "peso_bruto": "Peso total de la sustancia depositada, incluido el recipiente.",
            "peso_neto": "Peso real de la sustancia, sin el peso del recipiente.",
        }, {"scsf": list(dict.fromkeys(sust.tolist()))[:5],
            "provincia": list(PROVINCIAS)})

    print("\nSiguiente:  python -m src.preparar")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
