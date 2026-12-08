"""
Protocolo congelado de la Tesis v4 (tarea 4 del plan ejecutable de la v4, decisión
«Protocolo con huellas» del 07/12/2026).

Antes de calcular 2026 se guarda un JSON con todo lo fijado (modelo, hiperparámetros,
cortes, métricas, referencias, bootstrap, reentrenamientos y análisis del 4.8) y las
huellas SHA-256 de los datos y del código. La ejecución única llama a `verificar`, que
se niega si alguna huella cambió. El protocolo no lleva ninguna frase sobre 2026
(«Opción C», 07/12/2026); esa declaración está en el apartado 3.1.7.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

from . import censo, config


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def archivos_registrados() -> list[Path]:
    """Datos y código cuyas huellas guarda el protocolo (lista del plan ejecutable v4)."""
    src = config.RAIZ / "src"
    return [
        config.MANIFIESTO_COPIA,
        censo.ZIP_BASE, censo.ZIP_CAPA, censo.SALIDA,
        config.DIR_PROCESSED / "quito_circuitos.geojson",
        config.DIR_PROCESSED / "quito_subcircuitos.geojson",
        src / "modelado.py", src / "modelado_v2.py", src / "modelado_v3.py",
        src / "seleccion_v4.py", src / "protocolo_v4.py", src / "prueba_v4.py",
    ]


def huellas(rutas: list[Path], raiz: Path = config.RAIZ) -> dict[str, str]:
    """SHA-256 de cada archivo, con su ruta relativa a `raiz` (barras /)."""
    salida = {}
    for ruta in rutas:
        ruta = Path(ruta)
        if not ruta.is_file():
            raise FileNotFoundError(f"No existe el archivo registrado: {ruta}")
        salida[ruta.resolve().relative_to(Path(raiz).resolve()).as_posix()] = _sha256(ruta)
    return salida


def congelar(contenido: dict, destino: Path) -> Path:
    """Guarda el protocolo una sola vez; nunca sobrescribe uno existente."""
    destino = Path(destino)
    if "huellas" not in contenido:
        raise ValueError("El protocolo debe incluir las huellas de datos y código")
    if destino.exists():
        raise FileExistsError(f"El protocolo ya está congelado: {destino}")
    destino.parent.mkdir(parents=True, exist_ok=True)
    datos = {"fecha": datetime.now().isoformat(timespec="seconds"), **contenido}
    with open(destino, "x", encoding="utf-8") as f:
        json.dump(datos, f, ensure_ascii=False, indent=2, default=str)
    return destino


def verificar(ruta: Path, raiz: Path = config.RAIZ) -> dict:
    """Devuelve el protocolo si todas las huellas coinciden; si no, ValueError."""
    protocolo = json.loads(Path(ruta).read_text(encoding="utf-8"))
    cambios = []
    for relativa, esperada in protocolo["huellas"].items():
        archivo = Path(raiz) / relativa
        if not archivo.is_file():
            cambios.append(f"{relativa} (no existe)")
        elif _sha256(archivo) != esperada:
            cambios.append(f"{relativa} (cambió)")
    if cambios:
        raise ValueError("El protocolo no coincide con los archivos: " + "; ".join(cambios))
    return protocolo
