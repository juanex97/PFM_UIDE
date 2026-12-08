"""
Tarea 7, paso ⚠ (plan ejecutable de la Tesis v4): ejecución única con los datos reales.

Construye el cuadro completo de ventanas (incluidas las de 2026), fija el contexto del BYM
y llama una sola vez a `prueba_v4.ejecutar`, que verifica el protocolo congelado
(`reports/protocolo_v4/protocolo_v4.json`), calcula los seis modelos en los tres cortes,
las líneas base, las referencias, el contraste, los análisis del 4.8 y la priorización de
septiembre a noviembre de 2026, y lo guarda en `reports/tesis_v4/`. Si esa carpeta ya
tiene archivos, `ejecutar` se niega: no se repite.

Solo con autorización expresa del usuario en el momento (CLAUDE.md y plan, tarea 7).

Uso (desde 04_Codigo, con ~/.venv-tesis313):
    python -B analisis/ejecucion_unica.py
Imprime solo el resumen (ventanas por corte y archivos escritos), sin cifras por circuito.
"""
import json
import sys
import warnings
from pathlib import Path

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
from src import config                    # noqa: E402
from src import modelado as M             # noqa: E402
from src import modelado_v3 as T          # noqa: E402
from src import prueba_v4 as R            # noqa: E402

PROTOCOLO = config.DIR_REPORTES / "protocolo_v4" / "protocolo_v4.json"
DESTINO = config.DIR_REPORTES / "tesis_v4"


def main():
    from src import censo
    codigos, poligonos, _, km2 = M.universo()
    W = M.vecindad(codigos, poligonos)
    estructura = censo.cargar(codigos)
    P = T.paneles(codigos)
    T.Contexto.W, T.Contexto.codigos = W, codigos
    cluster, _ = T.segmentar(P, "larga")
    t = T.tabla(P, W, cluster, estructura, 3)
    resumen = R.ejecutar(t, PROTOCOLO, DESTINO, km2, P["homicidios"])
    print(json.dumps(resumen, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
