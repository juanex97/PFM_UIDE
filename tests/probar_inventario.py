"""
Prueba el módulo de inventario SIN conexión al portal.

Sustituye las llamadas a la API CKAN por los archivos sintéticos que ya
tienes en data/raw/, de modo que puedas verificar que el inventario lee,
cuenta y clasifica bien antes de depender de la red.

Uso:
    python tests/generar_datos_prueba.py
    python tests/probar_inventario.py
"""
from __future__ import annotations

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import pandas as pd                                              # noqa: E402

from src import config, ckan, inventario                         # noqa: E402


def _recursos_locales(carpeta: str, dataset_id: str) -> list[ckan.Recurso]:
    dir_ = config.DIR_RAW / carpeta
    salida = []
    for i, ruta in enumerate(sorted(dir_.glob("*.xlsx"))):
        salida.append(ckan.Recurso(
            dataset=dataset_id,
            recurso_id=f"local-{i}",
            nombre=ruta.stem,
            formato="XLSX",
            url=ruta.as_uri(),
            tamano_declarado=ruta.stat().st_size,
            periodo=ckan.inferir_periodo(ruta.stem),
        ))
    return salida


def main() -> int:
    mapa = {"homicidios-intencionales": "mdi", "base-de-emergencias": "ecu911"}

    def listar_falso(_sesion, dataset_id):
        return _recursos_locales(mapa[dataset_id], dataset_id)

    def descargar_falso(_sesion, recurso, _destino, forzar=False):
        origen = config.DIR_RAW / mapa[recurso.dataset] / f"{recurso.nombre}.xlsx"
        return {"archivo": str(origen.relative_to(config.RAIZ)),
                "estado": "descargado" if origen.exists() else "error: no existe"}

    ckan.listar_recursos = listar_falso                          # type: ignore[assignment]
    ckan.descargar = descargar_falso                             # type: ignore[assignment]

    print("Simulando el portal con los archivos de data/raw/ ...\n")
    cat = inventario.catalogo(None)
    if cat.empty:
        print("No hay archivos sintéticos. Ejecuta antes:")
        print("    python tests/generar_datos_prueba.py")
        return 1

    res, cols = inventario.muestrear(None, cat, por_dataset=3, filas=50_000)
    texto = inventario.informe(cat, res, cols)
    print(texto)

    (config.DIR_REPORTES / "inventario_PRUEBA.txt").write_text(texto, encoding="utf-8")
    print(f"\nGuardado en {config.DIR_REPORTES / 'inventario_PRUEBA.txt'}")
    print("\nOJO: esto usa datos INVENTADOS. Sirve para comprobar que el código")
    print("funciona, no para sacar conclusiones sobre las fuentes reales.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
