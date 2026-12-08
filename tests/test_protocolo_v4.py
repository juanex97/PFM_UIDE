"""Pruebas de src/protocolo_v4.py (tarea 4 del plan ejecutable de la v4).

El protocolo se congela una sola vez con las huellas SHA-256 de datos y código, y la
ejecución se niega si alguna cambió (decisión «Protocolo con huellas», 07/12/2026).
Solo usa archivos temporales.

Ejecutar desde 04_Codigo:  python -m pytest tests/test_protocolo_v4.py
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src import protocolo_v4 as P  # noqa: E402


@pytest.fixture
def archivos(tmp_path):
    a = tmp_path / "datos" / "a.csv"
    b = tmp_path / "src" / "b.py"
    for f, texto in ((a, "x,y\n1,2\n"), (b, "print(1)\n")):
        f.parent.mkdir(parents=True)
        f.write_text(texto, encoding="utf-8")
    return tmp_path, [a, b]


def test_huellas_son_sha256_con_rutas_relativas(archivos):
    raiz, rutas = archivos
    h = P.huellas(rutas, raiz)
    assert set(h) == {"datos/a.csv", "src/b.py"}
    assert h["datos/a.csv"] == hashlib.sha256(rutas[0].read_bytes()).hexdigest()


def test_huellas_falla_si_falta_un_archivo(archivos):
    raiz, rutas = archivos
    with pytest.raises(FileNotFoundError):
        P.huellas(rutas + [raiz / "no_existe.txt"], raiz)


def test_congelar_y_verificar_devuelven_el_contenido(archivos):
    raiz, rutas = archivos
    contenido = {"modelo": "poisson", "huellas": P.huellas(rutas, raiz)}
    ruta = P.congelar(contenido, raiz / "protocolo.json")
    leido = P.verificar(ruta, raiz)
    assert leido["modelo"] == "poisson" and leido["huellas"] == contenido["huellas"]
    assert "fecha" in json.loads(ruta.read_text(encoding="utf-8"))


def test_verificar_falla_si_cambia_un_archivo(archivos):
    raiz, rutas = archivos
    ruta = P.congelar({"huellas": P.huellas(rutas, raiz)}, raiz / "protocolo.json")
    rutas[1].write_text("print(2)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="src/b.py"):
        P.verificar(ruta, raiz)


def test_verificar_falla_si_desaparece_un_archivo(archivos):
    raiz, rutas = archivos
    ruta = P.congelar({"huellas": P.huellas(rutas, raiz)}, raiz / "protocolo.json")
    rutas[0].unlink()
    with pytest.raises(ValueError, match="datos/a.csv"):
        P.verificar(ruta, raiz)


def test_no_se_congela_dos_veces(archivos):
    raiz, rutas = archivos
    destino = raiz / "protocolo.json"
    P.congelar({"huellas": P.huellas(rutas, raiz)}, destino)
    antes = destino.read_bytes()
    with pytest.raises(FileExistsError):
        P.congelar({"huellas": {}}, destino)
    assert destino.read_bytes() == antes


def test_congelar_exige_huellas(archivos):
    raiz, _ = archivos
    with pytest.raises(ValueError, match="huellas"):
        P.congelar({"modelo": "poisson"}, raiz / "protocolo.json")


def test_archivos_registrados_son_los_del_plan():
    nombres = {p.name for p in P.archivos_registrados()}
    assert nombres == {
        "MANIFIESTO_SHA256.tsv", "BDD_CPV2022_SECT_CSV.zip", "CapaSectores.zip",
        "censo2022_circuitos.csv", "quito_circuitos.geojson", "quito_subcircuitos.geojson",
        "modelado.py", "modelado_v2.py", "modelado_v3.py",
        "seleccion_v4.py", "protocolo_v4.py", "prueba_v4.py",
    }
    assert all(p.is_relative_to(config.RAIZ) for p in P.archivos_registrados())
