"""
Contraste descriptivo de los predictores (apartado 4.2 de la Tesis v4): media de cada
predictor en las filas con y sin homicidio en la ventana, y proporción de filas con
homicidio en cada grupo de segmentación.

Solo usa las ventanas de entrenamiento del primer paso de la selección: objetivo desde
enero de 2020 y fin a más tardar en diciembre de 2024. No usa 2025 ni 2026. No ajusta
ningún modelo. Las cifras son medias y proporciones de grupos de 19 a 27 circuitos;
no imprime conteos por circuito.

Uso (desde 04_Codigo, con ~/.venv-tesis313):
    python -B analisis/contraste_predictores.py
La salida se guarda en analisis/contraste_predictores_salida.txt.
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

DESDE = pd.Period("2020-01", "M")
TOPE = pd.Period("2024-12", "M")


def verificar_tope(d: pd.DataFrame) -> None:
    if (d["objetivo_fin"] > TOPE).any():
        raise ValueError(f"Hay ventanas que terminan después de {TOPE} (diciembre de 2024)")


def entrenamiento(t: pd.DataFrame) -> pd.DataFrame:
    """Filas de entrenamiento: objetivo desde enero de 2020 y fin a más tardar en diciembre de 2024."""
    d = t[(t["objetivo"] >= DESDE) & (t["objetivo_fin"] <= TOPE) & t["y"].notna()]
    verificar_tope(d)
    return d


def contraste(d: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    verificar_tope(d)
    si, no = d[d["y"] == 1], d[d["y"] == 0]
    return pd.DataFrame({"media si hubo homicidio": si[columnas].mean(),
                         "media si no hubo": no[columnas].mean()})


def por_grupo(d: pd.DataFrame) -> pd.DataFrame:
    verificar_tope(d)
    g = d.groupby("cluster")
    return pd.DataFrame({"circuitos": g["circuito"].nunique(), "filas": g.size(),
                         "% con homicidio": 100 * g["y"].mean()})


def main():
    from src import censo
    codigos, poligonos, _, km2 = M.universo()
    W = M.vecindad(codigos, poligonos)
    estructura = censo.cargar(codigos)
    P = T.paneles(codigos)
    T.Contexto.W, T.Contexto.codigos = W, codigos
    cluster, _ = T.segmentar(P, "larga")
    t = T.tabla(P, W, cluster, estructura, 3)
    d = entrenamiento(t)

    columnas = [v for v in T.VARS_V2 if v != "cluster"]
    pd.set_option("display.width", 200)
    texto = "\n".join([
        "Contraste de predictores en el entrenamiento: objetivo de enero de 2020 a octubre de 2024",
        f"(ventanas que terminan a más tardar en {TOPE}). Sin 2025 ni 2026.",
        f"{d['objetivo'].nunique()} ventanas · {len(d)} filas · {100 * d['y'].mean():.1f} % con homicidio",
        "", "[1] Media de cada predictor", contraste(d, columnas).round(3).to_string(),
        "", "[2] Grupos de segmentación", por_grupo(d).round(1).to_string(), ""])
    print(texto)
    Path(__file__).with_name("contraste_predictores_salida.txt").write_text(texto + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
