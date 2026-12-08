"""
Descarga TODOS los recursos de los 5 datasets vía la API CKAN del portal.

Uso:
    python -m src.descargar --listar          # ver qué hay, sin descargar
    python -m src.descargar                   # descargar todo (~250 MB)
    python -m src.descargar --dataset homicidios
    python -m src.descargar --sin-pesados     # omite los > 50 MB

Escribe docs/manifiesto.csv con URL, hash SHA-256, tamaño y fecha de descarga
de cada archivo: es lo que hace reproducible el trabajo.
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from . import config, ckan

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("descargar")

MANIFIESTO = config.DIR_DOCS / "manifiesto.csv"
LIMITE_PESADO_MB = 50


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Descarga los datasets del MDI")
    p.add_argument("--dataset", choices=sorted(config.DATASETS), action="append",
                   help="Puede repetirse. Por defecto: los 5.")
    p.add_argument("--listar", action="store_true", help="Solo listar")
    p.add_argument("--forzar", action="store_true", help="Volver a descargar")
    p.add_argument("--sin-pesados", action="store_true",
                   help=f"Omitir recursos de más de {LIMITE_PESADO_MB} MB")
    p.add_argument("--limite", type=int, default=None,
                   help="Máximo de recursos por dataset (para pruebas)")
    args = p.parse_args(argv)

    claves = args.dataset or list(config.DATASETS)
    sesion = ckan.crear_sesion()
    registros: list[dict] = []
    fallo = False
    total_mb = 0.0

    for clave in claves:
        cfg = config.DATASETS[clave]
        log.info("=" * 72)
        log.info("%s  (%s)", cfg["titulo"], cfg["id"])
        log.info("=" * 72)

        try:
            recursos = ckan.listar_recursos(sesion, cfg["id"])
        except PermissionError as e:
            log.error(str(e))
            return 2
        except Exception as e:                                   # noqa: BLE001
            log.error("No se pudo consultar %s: %s", cfg["id"], e)
            log.error("Sin conexión con el portal. Prueba desde otra red o usa "
                      "scraper_navegador.py")
            fallo = True
            continue

        elegidos = []
        for r in recursos:
            mb = (r.tamano_declarado or 0) / 1e6
            if args.sin_pesados and mb > LIMITE_PESADO_MB:
                log.info("   omitido (%.0f MB): %s", mb, r.nombre)
                continue
            elegidos.append(r)
        if args.limite:
            elegidos = elegidos[: args.limite]

        for r in elegidos:
            mb = (r.tamano_declarado or 0) / 1e6
            total_mb += mb
            etiqueta = "DICCIONARIO" if "_dd" in r.nombre.lower() else "datos"
            log.info("   %-12s %8.1f MB  %s", etiqueta, mb, r.nombre)

        if args.listar:
            continue

        destino = config.DIR_RAW / clave
        for r in elegidos:
            registros.append(ckan.descargar(sesion, r, destino, forzar=args.forzar))

    if args.listar:
        log.info("=" * 72)
        log.info("TOTAL a descargar: %.0f MB", total_mb)
        return 1 if fallo else 0

    if registros:
        nuevo = pd.DataFrame(registros)
        if MANIFIESTO.exists():
            previo = pd.read_csv(MANIFIESTO)
            nuevo = pd.concat([previo, nuevo], ignore_index=True)
            nuevo = nuevo.drop_duplicates(subset=["recurso_id", "sha256"], keep="last")
        nuevo.to_csv(MANIFIESTO, index=False)
        log.info("Manifiesto: %s (%d filas)", MANIFIESTO, len(nuevo))

        errores = [r for r in registros if r["estado"].startswith("error")]
        if errores:
            log.warning("%d recursos fallaron:", len(errores))
            for r in errores:
                log.warning("   %s -> %s", r["nombre"], r["estado"])
            return 1

    if fallo:
        return 1
    if not registros:
        log.warning("No se descargó ningún archivo.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
