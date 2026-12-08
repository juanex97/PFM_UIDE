"""
Tarea 7, paso 1 (plan ejecutable de la Tesis v4): selección real solo hasta 2025.

Repite con los datos reales los dos pasos del apartado 3.1.6 usando `src/seleccion_v4.py`
(`elegir_hiperparametros` y `elegir_modelo`) y los compara con la Tabla 12 de la v4
(`diferencias_con_tabla12`). Solo usa ventanas que terminan a más tardar en diciembre de
2025: el cuadro de ventanas se recorta antes de cualquier modelo y se comprueba el tope.
No predice ni evalúa ninguna ventana de 2026 y no escribe nada en `reports/`.

Autorizado por el usuario el 07/12/2026 («Tarea 7, paso 1»). Si hay diferencias con la
Tabla 12, no se sigue: se avisa (decisión del 07/12/2026).

Uso (desde 04_Codigo, con ~/.venv-tesis313):
    python -B analisis/seleccion_real_hasta_2025.py
La salida se guarda en analisis/seleccion_real_hasta_2025_salida.txt. No imprime conteos
por circuito.
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
sys.dont_write_bytecode = True
warnings.filterwarnings("ignore")
from src import modelado as M          # noqa: E402
from src import modelado_v3 as T       # noqa: E402
from src import seleccion_v4 as S      # noqa: E402


def main():
    from src import censo
    codigos, poligonos, _, km2 = M.universo()
    W = M.vecindad(codigos, poligonos)
    estructura = censo.cargar(codigos)
    P = T.paneles(codigos)
    T.Contexto.W, T.Contexto.codigos = W, codigos
    cluster, _ = T.segmentar(P, "larga")
    t = S.hasta_2025(T.tabla(P, W, cluster, estructura, 3))      # nada de 2026 a partir de aquí
    assert t["objetivo_fin"].max() <= S.FIN_2025, "el cuadro contiene ventanas de 2026"

    elegidos, tabla_hp = S.elegir_hiperparametros(t, S.ESPECS, km2)
    elegido, tabla_movil = S.elegir_modelo(t, S.ESPECS, elegidos, km2)
    difs = S.diferencias_con_tabla12(tabla_hp, tabla_movil)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    texto = "\n".join([
        "Selección real solo hasta 2025 (tarea 7, paso 1; apartado 3.1.6 de la Tesis v4).",
        f"Ventanas que terminan a más tardar en {S.FIN_2025}; el mayor fin de ventana usado es "
        f"{t['objetivo_fin'].max()}.",
        "", "[1] Hiperparámetros elegidos (validación 2025, captura@9 y PR-AUC)",
        tabla_hp.to_string(index=False),
        "", "[2] Origen móvil 2023-01 a 2025-10 (captura media)",
        tabla_movil.to_string(index=False),
        "", f"Modelo elegido: {elegido}",
        "", "[3] Diferencias con la Tabla 12 de la v4",
        "Ninguna: todo coincide." if not difs else "\n".join(f"- {d}" for d in difs), ""])
    print(texto)
    Path(__file__).with_name("seleccion_real_hasta_2025_salida.txt").write_text(texto + "\n",
                                                                                encoding="utf-8")


if __name__ == "__main__":
    main()
