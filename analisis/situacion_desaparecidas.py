"""Situación actual de las personas desaparecidas (cifra del apartado 1.2.2, Tesis v4).

Cuenta, con la copia de datos del 11/10/2026, cuántas denuncias figuran con la
persona encontrada, fallecida o aún desaparecida. Solo registros: ningún modelo.
Sin conteos por circuito.

Origen: el 1.2.2 decía «el 93,4 % termina con la persona encontrada», cifra del
anteproyecto calculada para Quito de enero de 2023 a agosto de 2026. Este script
la reproduce y da la del período de la v4 (enero de 2020 a agosto de 2026).

Ejecutar desde 04_Codigo:  python -B analisis/situacion_desaparecidas.py
Escribe analisis/situacion_desaparecidas_salida.txt.
"""
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SALIDA = Path(__file__).with_name("situacion_desaparecidas_salida.txt")


def resumen_situacion(d: pd.DataFrame, canton, inicio: str, fin: str) -> dict:
    """Conteos y porcentajes de `situacion` entre `inicio` y `fin` (ambos días incluidos).

    `d` tiene las columnas fecha, canton y situacion. Con canton=None cuenta todo el país.
    """
    f = pd.to_datetime(d["fecha"])
    m = (f >= pd.Timestamp(inicio)) & (f < pd.Timestamp(fin) + pd.Timedelta(days=1))
    if canton is not None:
        m &= d["canton"].astype(str).str.strip().str.upper() == canton.upper()
    s = d.loc[m, "situacion"].astype(str).str.strip().str.upper()
    n = int(m.sum())
    conteos = {k: int(v) for k, v in s.value_counts().items()}
    pct = {k: round(100 * v / n, 1) for k, v in conteos.items()} if n else {}
    return {"n": n, "conteos": conteos, "pct": pct}


def cargar() -> pd.DataFrame:
    sys.path.insert(0, str(RAIZ))
    from src import config
    from src import modelado as M
    from src.lector import leer_parquet
    archivos = sorted(config.DIR_INTERIM.glob("desaparecidas__*.parquet"))
    cols = [M.FECHAS["desaparecidas"], M.CANTONES["desaparecidas"], "situacion_actual"]
    d = pd.concat([leer_parquet(a, cols) for a in archivos], ignore_index=True)
    return pd.DataFrame({"fecha": pd.to_datetime(d[cols[0]]), "canton": d[cols[1]],
                         "situacion": d[cols[2]]}), [a.name for a in archivos]


def main() -> int:
    d, archivos = cargar()
    L = ["SITUACIÓN ACTUAL DE LAS PERSONAS DESAPARECIDAS · apartado 1.2.2 (Tesis v4)",
         "Copia de datos del 11/10/2026. Solo registros; ningún modelo; sin conteos por circuito.",
         f"Archivos: {', '.join(archivos)}", ""]
    cortes = [("Quito, ene. 2020 a ago. 2026 (período de la v4)", "QUITO", "2020-01-01", "2026-08-31"),
              ("Quito, ene. 2023 a ago. 2026 (período del anteproyecto)", "QUITO", "2023-01-01", "2026-08-31"),
              ("País, ene. 2020 a ago. 2026", None, "2020-01-01", "2026-08-31")]
    for nombre, canton, ini, fin in cortes:
        r = resumen_situacion(d, canton, ini, fin)
        partes = " · ".join(f"{k} {v:,} ({r['pct'][k]} %)" for k, v in r["conteos"].items())
        L.append(f"{nombre}: n = " + f"{r['n']:,} · {partes}".replace(",", "."))
    L += ["", "Quito por año de la denuncia (n y % con la persona encontrada):"]
    for a in range(2020, 2027):
        fin = "2026-08-31" if a == 2026 else f"{a}-12-31"
        r = resumen_situacion(d, "QUITO", f"{a}-01-01", fin)
        L.append(f"   {a}: n = {r['n']:,} · encontrada {r['pct'].get('ENCONTRADO', 0)} %".replace(",", "."))
    L.append("Nota: la situación es la registrada a la fecha de la copia; los casos recientes "
             "tienen menos tiempo para resolverse.")
    SALIDA.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
