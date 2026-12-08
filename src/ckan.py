"""
Cliente para la API CKAN de datosabiertos.gob.ec.

Por qué API y no scraping de HTML:
  - CKAN expone /api/3/action/package_show, que devuelve el JSON con TODOS los
    recursos de un dataset, sus URLs de descarga, formato, tamaño y fecha de
    última modificación. Parsear HTML te daría lo mismo pero se rompe cada vez
    que el portal cambia una clase de CSS.
  - Es la interfaz oficial y documentada del portal, así que su uso es
    defendible en el capítulo de metodología de tu tesis.
  - Si la API está bloqueada desde tu red, usa scraper_navegador.py, que abre
    un navegador real. Ese sí es scraping.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, asdict, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import config

log = logging.getLogger(__name__)

RE_PERIODO = re.compile(r"(20\d{2})[\-_ ]?(0[1-9]|1[0-2])(?!\d)")


# ---------------------------------------------------------------------------
# Sesión HTTP
# ---------------------------------------------------------------------------
def crear_sesion() -> requests.Session:
    """Sesión con reintentos exponenciales y cabeceras de navegador."""
    s = requests.Session()
    reintentos = Retry(
        total=5,
        backoff_factor=2,            # 0s, 2s, 4s, 8s, 16s
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
        respect_retry_after_header=True,
    )
    adaptador = HTTPAdapter(max_retries=reintentos, pool_maxsize=4)
    s.mount("https://", adaptador)
    s.mount("http://", adaptador)
    s.headers.update({
        "User-Agent": config.USER_AGENT,
        "Accept": "application/json, text/html, */*",
        "Accept-Language": "es-EC,es;q=0.9,en;q=0.8",
        "Connection": "keep-alive",
    })
    return s


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
@dataclass
class Recurso:
    dataset: str
    recurso_id: str
    nombre: str
    formato: str
    url: str
    tamano_declarado: int | None = None
    modificado: str | None = None
    periodo: str | None = None          # "2025-01" si se pudo inferir del nombre

    @property
    def extension(self) -> str:
        ext = Path(self.url.split("?")[0]).suffix.lower()
        if ext in {".xlsx", ".xls", ".csv", ".zip", ".json", ".geojson"}:
            return ext
        return "." + (self.formato or "bin").lower()

    def nombre_archivo(self) -> str:
        base = re.sub(r"[^\w\-.]+", "_", self.nombre).strip("_") or self.recurso_id
        if not base.lower().endswith(self.extension):
            base += self.extension
        return base


# ---------------------------------------------------------------------------
# Consultas a la API
# ---------------------------------------------------------------------------
def _get_json(sesion: requests.Session, url: str, params: dict | None = None) -> dict:
    r = sesion.get(url, params=params, timeout=config.TIMEOUT)
    if r.status_code == 403:
        raise PermissionError(
            "El portal devolvió 403. Tu IP o tu User-Agent están bloqueados.\n"
            "Alternativas, en este orden:\n"
            "  1. Ejecuta esto desde una red distinta (no una VPN de datacenter).\n"
            "  2. Usa scraper_navegador.py, que abre un Chrome real.\n"
            "  3. Descarga los archivos a mano y colócalos en data/raw/."
        )
    r.raise_for_status()
    datos = r.json()
    if not datos.get("success"):
        raise RuntimeError(f"CKAN respondió sin éxito: {datos!r}")
    return datos["result"]


def inferir_periodo(texto: str) -> str | None:
    """Extrae 'YYYY-MM' del nombre del recurso, si está."""
    m = RE_PERIODO.search(texto or "")
    return f"{m.group(1)}-{m.group(2)}" if m else None


def obtener_metadatos(sesion: requests.Session, dataset_id: str) -> dict:
    """
    Ficha completa del dataset: título, descripción, licencia, organización,
    fechas de creación y modificación, etiquetas y lista de recursos.

    Esto es la 'descripción del dataset' que pide tu capítulo de fuentes, y
    viene de la propia institución: no la escribes tú, la citas.
    """
    return _get_json(sesion, f"{config.API}/package_show", {"id": dataset_id})


def guardar_metadatos(metadatos: dict, clave: str) -> Path:
    ruta = config.DIR_DOCS / f"metadatos_{clave}.json"
    ruta.write_text(json.dumps(metadatos, ensure_ascii=False, indent=2),
                    encoding="utf-8")
    return ruta


def resumen_metadatos(metadatos: dict) -> dict:
    """Extrae de la ficha CKAN solo lo que va al informe."""
    org = (metadatos.get("organization") or {}).get("title", "")
    return {
        "titulo": metadatos.get("title", ""),
        "descripcion": (metadatos.get("notes") or "").strip(),
        "organizacion": org,
        "licencia": metadatos.get("license_title") or metadatos.get("license_id", ""),
        "creado": (metadatos.get("metadata_created") or "")[:10],
        "modificado": (metadatos.get("metadata_modified") or "")[:10],
        "etiquetas": ", ".join(t.get("name", "") for t in metadatos.get("tags", [])),
        "n_recursos": len(metadatos.get("resources", [])),
        "url": f"{config.PORTAL}/dataset/{metadatos.get('name', '')}",
    }


def recursos_de(metadatos: dict) -> list[Recurso]:
    """Convierte la ficha CKAN en objetos Recurso."""
    dataset_id = metadatos.get("name", "")
    salida = []
    for r in metadatos.get("resources", []):
        nombre = r.get("name") or r.get("description") or r.get("id")
        salida.append(Recurso(
            dataset=dataset_id,
            recurso_id=r.get("id", ""),
            nombre=nombre,
            formato=(r.get("format") or "").upper(),
            url=r.get("url", ""),
            tamano_declarado=r.get("size"),
            modificado=r.get("last_modified") or r.get("created"),
            periodo=inferir_periodo(f"{nombre} {r.get('url','')}"),
        ))
    return salida


def listar_recursos(sesion: requests.Session, dataset_id: str) -> list[Recurso]:
    """Todos los recursos de un dataset, vía package_show."""
    res = _get_json(sesion, f"{config.API}/package_show", {"id": dataset_id})
    salida = []
    for r in res.get("resources", []):
        nombre = r.get("name") or r.get("description") or r.get("id")
        salida.append(Recurso(
            dataset=dataset_id,
            recurso_id=r.get("id", ""),
            nombre=nombre,
            formato=(r.get("format") or "").upper(),
            url=r.get("url", ""),
            tamano_declarado=r.get("size"),
            modificado=r.get("last_modified") or r.get("created"),
            periodo=inferir_periodo(f"{nombre} {r.get('url','')}"),
        ))
    log.info("%s: %d recursos encontrados", dataset_id, len(salida))
    return salida


def listar_datasets_organizacion(sesion: requests.Session, organizacion: str,
                                 filas: int = 1000) -> list[dict]:
    """Catálogo completo de una organización (p. ej. 'ecu-911')."""
    res = _get_json(sesion, f"{config.API}/package_search",
                    {"fq": f"organization:{organizacion}", "rows": filas})
    return res.get("results", [])


# ---------------------------------------------------------------------------
# Filtros
# ---------------------------------------------------------------------------
def filtrar(recursos: Iterable[Recurso], formatos: list[str] | None = None,
            desde: str | None = None, hasta: str | None = None) -> list[Recurso]:
    salida = []
    for r in recursos:
        if formatos and r.formato and r.formato not in formatos:
            continue
        if r.periodo:
            if desde and r.periodo < desde:
                continue
            if hasta and r.periodo > hasta:
                continue
        salida.append(r)
    return sorted(salida, key=lambda x: (x.periodo or "", x.nombre))


# ---------------------------------------------------------------------------
# Descarga
# ---------------------------------------------------------------------------
def sha256_archivo(ruta: Path, bloque: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with ruta.open("rb") as f:
        for trozo in iter(lambda: f.read(bloque), b""):
            h.update(trozo)
    return h.hexdigest()


def descargar(sesion: requests.Session, recurso: Recurso, destino: Path,
              forzar: bool = False) -> dict[str, Any]:
    """
    Descarga un recurso en streaming. Idempotente: si el archivo ya existe y
    no se pide forzar, no lo vuelve a bajar.
    """
    destino.mkdir(parents=True, exist_ok=True)
    ruta = destino / recurso.nombre_archivo()

    if ruta.exists() and not forzar:
        log.info("ya existe, se omite: %s", ruta.name)
        return _registro(recurso, ruta, estado="omitido")

    tmp = ruta.with_suffix(ruta.suffix + ".parcial")
    try:
        with sesion.get(recurso.url, stream=True, timeout=config.TIMEOUT) as r:
            r.raise_for_status()
            with tmp.open("wb") as f:
                for trozo in r.iter_content(chunk_size=1 << 16):
                    if trozo:
                        f.write(trozo)
        tmp.replace(ruta)
        log.info("descargado: %s (%.1f MB)", ruta.name, ruta.stat().st_size / 1e6)
        return _registro(recurso, ruta, estado="descargado")
    except Exception as e:            # noqa: BLE001
        tmp.unlink(missing_ok=True)
        log.error("falló %s: %s", recurso.nombre, e)
        return _registro(recurso, ruta, estado=f"error: {e}")
    finally:
        time.sleep(config.PAUSA_ENTRE_DESCARGAS)


def _registro(recurso: Recurso, ruta: Path, estado: str) -> dict[str, Any]:
    existe = ruta.exists()
    return {
        **asdict(recurso),
        "archivo": str(ruta.relative_to(config.RAIZ)) if existe else "",
        "bytes": ruta.stat().st_size if existe else 0,
        "sha256": sha256_archivo(ruta) if existe else "",
        "descargado_en": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "estado": estado,
    }
