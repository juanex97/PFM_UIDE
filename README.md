# Apoyo a decisiones con Machine Learning para priorizar circuitos de Quito por riesgo de homicidio

Código, datos y resultados del proyecto de titulación de la Maestría en Ciencia de Datos, Universidad Internacional del Ecuador (UIDE).

**Autores:** Haro Ushiña Kevin, Heredia Vallejo Juan Carlos y Ulcuango Sandoval Alan Jojairo.

Este repositorio acompaña al documento de la tesis. El **Anexo F** de la tesis explica la reproducción paso a paso, y su **Tabla F1** indica qué script o qué parte del cuaderno produce cada tabla y cada figura. Las rutas que cita el anexo son relativas a la raíz de este repositorio.

## Contenido

| Carpeta o archivo | Contenido |
|---|---|
| `src/` | Módulos del estudio: lectura y verificación de los datos, mapa de circuitos, censo, variables, segmentación, modelos, protocolo y ejecución única de la evaluación, y tablero (`app_tablero.py`). |
| `analisis/` | Scripts de las cifras descriptivas y de los análisis complementarios. Cada uno guarda su salida en un archivo de texto con su mismo nombre, y sus figuras en una carpeta con su mismo nombre. |
| `notebooks/arquitectura_modelo_final.ipynb` | Cuaderno con el procedimiento completo de modelado. Se publica **sin salidas** (ver «Archivos que no se publican»). |
| `tests/` | Pruebas automáticas (pytest). |
| `reports/protocolo_v4/protocolo_v4.json` | Protocolo congelado antes de evaluar 2026: modelo, hiperparámetros, cortes, métricas y huellas SHA-256 de los datos y del código. |
| `reports/tesis_v4/` | Resultados de la ejecución única de la evaluación (métricas, contraste, curva de cobertura, coeficientes, sensibilidad). |
| `EDA_ampliado/` | Análisis exploratorio por circuito del apartado 3.2.4: código, tablas y figuras. |
| `data/raw_2026-10-11/` | Copia congelada de los registros del Ministerio del Interior del 11 de octubre de 2026, con su manifiesto `MANIFIESTO_SHA256.tsv`. |
| `data/raw/` | Los dos archivos históricos que el manifiesto registra en esta carpeta (armas 2017-2025 y detenidos 2019-2025) y los diccionarios de datos oficiales. |
| `data/processed/` | Polígonos de distritos, circuitos, subcircuitos y parroquias, e indicadores del Censo 2022 agregados por circuito. |
| `data/external/censo2022/SHA256.txt` | Huellas de los archivos del Censo 2022, que no se redistribuyen (ver «Datos»). |
| `requirements.lock.txt` | Versión exacta de cada biblioteca (81 paquetes). |

## Datos

- **Ministerio del Interior.** Registros de homicidios intencionales, personas desaparecidas, personas detenidas y aprehendidas, y armas ilícitas, publicados en el portal de datos abiertos del Ecuador (`https://www.datosabiertos.gob.ec`). El portal sobrescribe sus archivos, y seis de los nueve de la copia ya no figuran en él; por eso se incluye la copia exacta. El paso de preparación comprueba la huella SHA-256 de cada archivo y se detiene si alguna no coincide.
- **Archivo grande con Git LFS.** `data/raw/detenidos/mdi_detenidosyaprehendidos_pm_2019_2025.xlsx` (unos 103 MB) supera el límite de GitHub y se guarda con [Git LFS](https://git-lfs.com). Para obtenerlo al clonar hay que tener Git LFS instalado (`git lfs install` antes de `git clone`); también se puede descargar desde la página del archivo en GitHub.
- **Censo 2022 del INEC.** Los microdatos (`BDD_CPV2022_SECT_CSV.zip` y `CapaSectores.zip`) **no se redistribuyen** por su licencia; se descargan del INEC y se guardan en `data/external/censo2022/`. Sus huellas están en `SHA256.txt`. Sin ellos se pueden ejecutar la preparación, las pruebas y los análisis que no usan el censo; el repositorio ya incluye los indicadores agregados por circuito (`data/processed/censo2022_circuitos.csv`).

## Entorno

Python 3.13 (el estudio usó la 3.13.17), en un entorno virtual propio:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux o macOS: source .venv/bin/activate
pip install -r requirements.lock.txt
```

## Reproducción

Desde la raíz del repositorio y con el entorno activo:

1. `python -m src.preparar`: comprueba la huella de cada archivo de la copia y lo convierte a Parquet en `data/interim_2026-10-11/`.
2. `python -m src.mapa_quito`: reconstruye los polígonos de distritos, circuitos y subcircuitos.
3. `python -m src.censo`: reparte los indicadores del censo entre los circuitos (requiere los microdatos del INEC).
4. `python -m pytest tests`: ejecuta las pruebas automáticas.
5. `python -B analisis/<script>.py`: ejecuta cada script de la Tabla F1; su salida se guarda en `analisis/`.
6. El cuaderno `notebooks/arquitectura_modelo_final.ipynb` se abre en Jupyter o VS Code con el entorno como núcleo y se ejecutan sus celdas en orden.

**Evaluación de 2026.** La evaluación sobre 2026 se hizo una sola vez, con el protocolo congelado en `reports/protocolo_v4/protocolo_v4.json`; sus resultados están en `reports/tesis_v4/`. Antes de calcular, `prueba_v4.ejecutar` comprueba las huellas del protocolo y se detiene si alguno de esos archivos cambió; también se niega si `reports/tesis_v4/` ya tiene resultados, de modo que la evaluación no se repite sobre esa carpeta.

## Archivos que no se publican

Por una regla del estudio, ninguna tabla por circuito y período muestra conteos menores de 3. Por eso no se publican las salidas con conteos por circuito sin suprimir: la lista de priorización de septiembre a noviembre de 2026, los resultados de la primera versión del modelo (`reports/modelo/`) y las salidas del cuaderno. Se obtienen ejecutando el código.

**Tablero.** El tablero (`src/app_tablero.py`, apartado 3.2.8 de la tesis) muestra esa lista con los conteos menores de 3 suprimidos, pero necesita el archivo `reports/tesis_v4/prioridad_2026-09_11.csv` para abrirse. Ese archivo lo escribe la ejecución única (`python -B analisis/ejecucion_unica.py`), que requiere los microdatos del censo y una carpeta `reports/tesis_v4/` vacía (por ejemplo, después de mover a otro lugar la que trae el repositorio). Con la lista generada, el tablero se abre con `python -m streamlit run src/app_tablero.py`. Sin ese archivo, tres pruebas de `tests/test_salidas_reales.py` no pueden pasar.

Tampoco se publican los microdatos del Censo 2022 (licencia del INEC) ni los datos intermedios, que se generan con el paso 1.
