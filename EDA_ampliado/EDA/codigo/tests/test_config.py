import sys; sys.dont_write_bytecode = True
from pathlib import Path
import importlib

# Raíz del repositorio (carpeta del código): EDA_ampliado/EDA/codigo/tests -> raíz
RAIZ = Path(__file__).resolve().parents[4]


def test_config_escribe_solo_en_eda():
    from src import config
    importlib.reload(config)
    for d in (config.DIR_REPORTES, config.DIR_FIGURAS, config.DIR_TABLAS, config.DIR_DOCS):
        assert config.EDA in d.parents and d.is_dir()
    assert config.DIR_INTERIM == RAIZ / "data/interim_2026-10-11"
    assert (config.DIR_PROCESSED / "quito_circuitos.geojson").exists()
