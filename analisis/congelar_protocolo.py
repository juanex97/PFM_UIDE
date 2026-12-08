"""
Tarea 7: congela el protocolo de la Tesis v4 (decisión «Protocolo con huellas», 07/12/2026).

Escribe `reports/protocolo_v4/protocolo_v4.json` una sola vez, con lo fijado antes de la
ejecución única (modelo y hiperparámetros elegidos hasta 2025, variables, cortes, métricas,
líneas base, referencias, bootstrap, reentrenamientos y los cuatro análisis del 4.8) y las
huellas SHA-256 de los datos y del código (`protocolo_v4.archivos_registrados`).
Los hiperparámetros son los de la selección real hasta 2025, que coincidió con la Tabla 12
(`analisis/seleccion_real_hasta_2025_salida.txt`). No calcula ni evalúa nada, y el protocolo
no lleva ninguna frase sobre 2026 («Opción C», 07/12/2026).

Autorizado por el usuario el 07/12/2026 («Congelar protocolo»). No se puede repetir: si el
archivo existe, `congelar` falla con FileExistsError.

Uso (desde 04_Codigo, con ~/.venv-tesis313):
    python -B analisis/congelar_protocolo.py
"""
import sys
from pathlib import Path

RAIZ_APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_APP))
sys.dont_write_bytecode = True
from src import config                    # noqa: E402
from src import modelado_v3 as T          # noqa: E402
from src import protocolo_v4 as PR        # noqa: E402
from src import prueba_v4 as R            # noqa: E402
from src import seleccion_v4 as S         # noqa: E402

DESTINO = config.DIR_REPORTES / "protocolo_v4" / "protocolo_v4.json"
MODELO_ELEGIDO = "poisson"                # selección real hasta 2025 (paso 1 de la tarea 7)


def contenido() -> dict:
    hiper = {n: params for n, (params, _, _) in S.TABLA12.items()}
    assert set(hiper) == set(S.ESPECS), "los modelos de la Tabla 12 no son los de ESPECS"
    return {
        "version": "Tesis v4",
        "modelo_elegido": MODELO_ELEGIDO,
        "hiperparametros": hiper,
        "modelos": {n: {"tipo": tipo, "variables": list(cols)}
                    for n, (tipo, _, cols) in S.ESPECS.items()},
        "horizonte_meses": 3,
        "entrenamiento_desde": str(T.INICIO_LARGO),
        "cortes": {
            "2023-2026": "origen móvil, 42 ventanas (objetivo de 2023-01 a 2026-06); cada una "
                         "con un modelo entrenado solo con ventanas que terminan antes de ella",
            "2025-2026": "el mismo origen móvil restringido a 2025 y 2026, 18 ventanas",
            "prueba_2026": "6 ventanas (objetivo de 2026-01 a 2026-06), con el modelo "
                           "reentrenado una vez con las ventanas que terminan antes de 2026"},
        "metricas": {
            "principal": "captura@9 (k = int(0,10 × 92) = 9); empates en el último puesto "
                         "repartidos por igual",
            "secundarias": ["precisión@9", "PAI", "PR-AUC", "ROC-AUC", "Brier"]},
        "lineas_base": list(R.BASES),
        "referencias": list(R.REFERENCIAS),
        "contraste": {
            "modelo": MODELO_ELEGIDO, "base": "base_36m", "diferencia": "captura@9 pareada por ventana",
            "bootstrap": {"tipo": "bloques móviles", "bloque": 3, "repeticiones": 10_000,
                          "semilla": 0, "intervalo": "percentiles 2,5 y 97,5"},
            "valor_p": "no se calcula"},
        "reentrenamientos": {
            "prueba_2026": "una vez, con las ventanas que terminan antes de 2026",
            "priorizacion": "con todas las ventanas disponibles, hasta junio-agosto de 2026; "
                            "ordena los 92 circuitos para septiembre a noviembre de 2026"},
        "analisis_4_8": {
            "interpretacion": "coeficientes de Poisson (variables estandarizadas) e importancias "
                              "de LightGBM por ganancia, con todas las ventanas disponibles",
            "errores": "proporción de homicidios fuera de los 9 circuitos, por grupo de "
                       "segmentación y corte",
            "equidad": "captura@9 por grupo de segmentación y corte",
            "sensibilidad": "contraste con bloques de 2 y 4 ventanas; captura al priorizar el "
                            "5 % y el 20 % de los circuitos (4 y 18)",
            "supresion": "cifras por grupo menores de 3 se ocultan; si queda una sola, se "
                         "reserva también la siguiente más baja"},
        "tablero": {
            "curva_cortes": list(R.CORTES_CURVA),
            "minimo_homicidios_por_tramo": 3,
            "regla": "homicidios distintos del panel mensual; los empatados que cruzan un "
                     "límite no cuentan; si falla un tramo en cualquier línea se une con el "
                     "siguiente en las tres"},
        "huellas": PR.huellas(PR.archivos_registrados()),
    }


def main():
    c = contenido()
    ruta = PR.congelar(c, DESTINO)
    PR.verificar(ruta)                       # las huellas recién guardadas coinciden
    print(f"Protocolo congelado: {ruta}")
    print(f"Modelo elegido: {c['modelo_elegido']}; archivos con huella: {len(c['huellas'])}")
    for rel in c["huellas"]:
        print(f"  {rel}")


if __name__ == "__main__":
    main()
