"""
Informe HTML único con todo el EDA: un solo archivo, autocontenido
(las figuras van embebidas), listo para abrir o enviar al tutor.

Uso:
    python -m src.reporte

Salida:
    reports/informe_eda.html
"""
from __future__ import annotations

import base64
import html
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from . import config

log = logging.getLogger(__name__)

SALIDA = config.DIR_REPORTES / "informe_eda.html"

CSS = """
:root{--bg:#f9f9f7;--surf:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--mut:#898781;
      --line:#e1e0d9;--brand:#16324f;--acc:#2a78d6;--warn:#eda100;--bad:#e34948;--ok:#1baf7a}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
     font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:32px 20px 80px}
header{border-bottom:3px solid var(--brand);padding-bottom:18px;margin-bottom:26px}
h1{font-size:27px;margin:0 0 6px;color:var(--brand);line-height:1.25}
.sub{color:var(--ink2);font-size:14px}
h2{font-size:20px;color:var(--brand);margin:38px 0 4px;padding-top:18px;
   border-top:1px solid var(--line)}
h3{font-size:15px;color:var(--ink2);margin:22px 0 8px;text-transform:uppercase;
   letter-spacing:.06em}
p{margin:0 0 10px}
.tiles{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0 8px}
.tile{background:var(--surf);border:1px solid var(--line);border-radius:8px;
      padding:12px 16px;min-width:132px;flex:1}
.tile .n{font-size:23px;font-weight:700;color:var(--brand);line-height:1.2}
.tile .l{font-size:11.5px;color:var(--mut);text-transform:uppercase;letter-spacing:.05em}
.scroll{overflow-x:auto;margin:10px 0 18px}
table{border-collapse:collapse;width:100%;font-size:12.5px;background:var(--surf)}
th{background:var(--brand);color:#fff;text-align:left;padding:7px 9px;
   position:sticky;top:0;font-weight:600;white-space:nowrap}
td{padding:6px 9px;border-bottom:1px solid var(--line);vertical-align:top}
tbody tr:nth-child(even){background:#f3f6f9}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.bad{color:var(--bad);font-weight:600}.warn{color:#a06f00;font-weight:600}
.ok{color:#0d7a55}
figure{margin:16px 0 22px}
figure img{width:100%;border:1px solid var(--line);border-radius:6px;background:var(--surf)}
.nota{background:#fdf6e3;border-left:4px solid var(--warn);padding:11px 14px;
      margin:14px 0;font-size:13.5px;border-radius:0 5px 5px 0}
.desc{background:var(--surf);border:1px solid var(--line);border-radius:6px;
      padding:12px 15px;font-size:13.5px;color:var(--ink2);margin:10px 0 16px}
code{background:#eef2f6;padding:1px 5px;border-radius:3px;font-size:12.5px}
footer{margin-top:46px;padding-top:16px;border-top:1px solid var(--line);
       color:var(--mut);font-size:12px}
@media(prefers-color-scheme:dark){
 :root{--bg:#0d0d0d;--surf:#1a1a19;--ink:#fff;--ink2:#c3c2b7;--line:#2c2c2a;--brand:#7fb0e8}
 tbody tr:nth-child(even){background:#212120}
 th{background:#16324f}
 .nota{background:#2a2410}
 code{background:#262624}}
"""


def _img(ruta: Path) -> str:
    if not ruta.exists():
        return ""
    b64 = base64.b64encode(ruta.read_bytes()).decode()
    return (f'<figure><img alt="{html.escape(ruta.stem)}" '
            f'src="data:image/png;base64,{b64}"></figure>')


def _num(x) -> str:
    try:
        return f"{int(x):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "—"


def _tabla_columnas(g: pd.DataFrame) -> str:
    filas = []
    vistos = set()
    for _, r in g.iterrows():
        if r["columna"] in vistos:
            continue
        vistos.add(r["columna"])
        pct = float(r["pct_nulos"])
        cls = "bad" if pct > 50 else "warn" if pct > 10 else "ok"
        rango = f"{r['min']} → {r['max']}" if str(r["min"]) not in ("", "nan") else ""
        filas.append(
            f"<tr><td><code>{html.escape(str(r['columna']))}</code></td>"
            f"<td>{html.escape(str(r['tipo']))}</td>"
            f"<td class='num {cls}'>{pct:.1f}%</td>"
            f"<td class='num'>{_num(r['n_unicos'])}</td>"
            f"<td>{html.escape(str(rango))[:40]}</td>"
            f"<td>{html.escape(str(r['ejemplos']))[:90]}</td>"
            f"<td>{html.escape(str(r['descripcion_oficial']))[:260]}</td></tr>")
    return ("<div class='scroll'><table><thead><tr>"
            "<th>Columna</th><th>Tipo</th><th>% ausente</th><th>Únicos</th>"
            "<th>Rango</th><th>Valores frecuentes</th>"
            "<th>Descripción oficial (diccionario del MDI)</th>"
            "</tr></thead><tbody>" + "".join(filas) + "</tbody></table></div>")


def construir() -> Path:
    res_p = config.DIR_REPORTES / "resumen_eda.csv"
    per_p = config.DIR_REPORTES / "perfil_columnas.csv"
    inv_p = config.DIR_REPORTES / "inventario_archivos.csv"
    if not res_p.exists() or not per_p.exists():
        raise SystemExit("Faltan reports/resumen_eda.csv o perfil_columnas.csv. "
                         "Ejecuta src.preparar, src.perfilar y src.eda primero.")

    res = pd.read_csv(res_p)
    per = pd.read_csv(per_p).fillna("")
    inv = pd.read_csv(inv_p) if inv_p.exists() else pd.DataFrame()

    total_reg = int(res["registros"].sum())
    total_col = int(res["columnas"].sum())
    n_arch = int(inv["archivo"].nunique()) if not inv.empty else int(res["archivos"].sum())
    mb = float(inv["mb"].sum()) if not inv.empty and "mb" in inv else 0
    origen = (f"copia congelada del {config.FECHA_COPIA} "
              f"(data/raw_{config.FECHA_COPIA}/MANIFIESTO_SHA256.tsv)"
              if config.USAR_COPIA_CONGELADA else "archivos de data/raw/")

    P = [f"<!doctype html><html lang='es'><head><meta charset='utf-8'>",
         "<meta name='viewport' content='width=device-width,initial-scale=1'>",
         "<title>EDA — Datos abiertos de seguridad, Ecuador</title>",
         f"<style>{CSS}</style></head><body><div class='wrap'>",
         "<header><h1>Análisis exploratorio de datos abiertos de seguridad ciudadana</h1>",
         "<div class='sub'>Operaciones estadísticas del Ministerio del Interior "
         f"del Ecuador · portal datosabiertos.gob.ec · {html.escape(origen)} · "
         f"generado el {date.today()}</div>"
         "</header>",
         "<h2>1. Resumen general</h2>",
         "<div class='tiles'>",
         f"<div class='tile'><div class='n'>{len(res)}</div><div class='l'>Datasets</div></div>",
         f"<div class='tile'><div class='n'>{n_arch}</div><div class='l'>Archivos</div></div>",
         f"<div class='tile'><div class='n'>{_num(total_reg)}</div><div class='l'>Registros</div></div>",
         f"<div class='tile'><div class='n'>{total_col}</div><div class='l'>Columnas</div></div>",
         f"<div class='tile'><div class='n'>{mb:.0f} MB</div><div class='l'>Leídos</div></div>",
         "</div>"]

    # tabla resumen
    fil = []
    for _, r in res.iterrows():
        fil.append(f"<tr><td>{html.escape(str(r['titulo']))}</td>"
                   f"<td class='num'>{_num(r['registros'])}</td>"
                   f"<td class='num'>{r['columnas']}</td>"
                   f"<td class='num'>{r['archivos']}</td>"
                   f"<td>{r['desde']}</td><td>{r['hasta']}</td>"
                   f"<td class='num'>{r['pct_completitud_media']}%</td>"
                   f"<td class='num'>{_num(r['duplicados_exactos'])}</td></tr>")
    P.append("<div class='scroll'><table><thead><tr><th>Dataset</th><th>Registros</th>"
             "<th>Columnas</th><th>Archivos</th><th>Desde</th><th>Hasta</th>"
             "<th>Completitud media</th><th>Duplicados exactos</th></tr></thead><tbody>"
             + "".join(fil) + "</tbody></table></div>")
    P.append(_img(config.DIR_FIGURAS / "00_comparativa_datasets.png"))

    P.append("""<h2>2. Cómo se leyeron los archivos</h2>
<div class='nota'><b>Cinco trampas de estos archivos.</b> Están resueltas en el
código, pero conviene que las documentes en el capítulo de calidad de datos:
<ol>
<li><b>Dos hojas por archivo.</b> La primera se llama <code>Contenido</code> y es
una portada de 13 filas. <code>pd.read_excel(ruta)</code> devuelve esa portada,
no los datos. Hay que pedir la segunda hoja por su nombre.</li>
<li><b>Las fechas son números de serie de Excel.</b> <code>46023</code> no es un
número: es el 1 de enero de 2026. Sin convertir, cualquier análisis temporal
queda mal.</li>
<li><b>Los decimales usan coma.</b> Las coordenadas vienen como
<code>-3,28012</code> y se leen como texto si no se convierten.</li>
<li><b>Los ausentes son texto, no celdas vacías.</b> El Ministerio escribe
<code>SIN_DATO</code>, <code>NO_APLICA</code> y <code>SE DESCONOCE</code>. Si no se
tratan, la completitud sale del 100% y es falsa. En este informe sí se cuentan
como ausentes.</li>
<li><b>El encabezado no siempre está en A1.</b> El histórico de armas 2017-2025
llama <code>1</code> a su hoja de datos y empieza la tabla en <code>B2</code>.
Leído desde A1, salían columnas <code>col_0…col_31</code>.</li>
</ol></div>""")

    if not inv.empty:
        fil = []
        for _, r in inv.iterrows():
            fil.append(f"<tr><td>{html.escape(str(r.get('dataset','')))}</td>"
                       f"<td><code>{html.escape(str(r['archivo']))[:60]}</code></td>"
                       f"<td>{html.escape(str(r.get('rol','')))}</td>"
                       f"<td class='num'>{r.get('mb','')}</td>"
                       f"<td class='num'>{_num(r.get('filas'))}</td>"
                       f"<td>{html.escape(str(r.get('hoja','')))[:34]}</td></tr>")
        P.append("<h3>Inventario de archivos</h3><div class='scroll'><table><thead><tr>"
                 "<th>Dataset</th><th>Archivo</th><th>Rol</th><th>MB</th>"
                 "<th>Filas</th><th>Hoja leída</th></tr></thead><tbody>"
                 + "".join(fil) + "</tbody></table></div>")

    # ---- por dataset ------------------------------------------------------
    for i, (_, r) in enumerate(res.iterrows(), start=3):
        clave = r["dataset"]
        cfg = config.DATASETS.get(clave, {})
        g = per[per["dataset"] == clave]
        fuente = config.url_dataset(clave) if cfg else ""
        hojas = " / ".join(config.hojas_datos(clave)) if cfg else ""
        P.append(f"<h2>{i}. {html.escape(str(r['titulo']))}</h2>")
        P.append("<div class='desc'>"
                 f"<b>Fuente:</b> <code>{fuente}</code><br>"
                 f"<b>Hoja de datos:</b> <code>{html.escape(hojas)}</code> · "
                 f"<b>Columna de fecha:</b> <code>{cfg.get('col_fecha','—')}</code></div>")
        P.append("<div class='tiles'>"
                 f"<div class='tile'><div class='n'>{_num(r['registros'])}</div>"
                 "<div class='l'>Registros</div></div>"
                 f"<div class='tile'><div class='n'>{r['columnas']}</div>"
                 "<div class='l'>Columnas</div></div>"
                 f"<div class='tile'><div class='n'>{r['pct_completitud_media']}%</div>"
                 "<div class='l'>Completitud</div></div>"
                 f"<div class='tile'><div class='n'>{r['desde'] or '—'}</div>"
                 "<div class='l'>Primer registro</div></div>"
                 f"<div class='tile'><div class='n'>{r['hasta'] or '—'}</div>"
                 "<div class='l'>Último registro</div></div></div>")
        for suf in ("01_serie", "02_completitud", "03_provincias",
                    "04_dia_hora", "05_categoria"):
            P.append(_img(config.DIR_FIGURAS / f"{clave}_{suf}.png"))
        P.append("<h3>Diccionario de columnas</h3>")
        P.append(_tabla_columnas(g))

    P.extend(_seccion_circuitos(len(res) + 3))

    P.append("<footer>Elaboración propia a partir de datos abiertos del Ministerio "
             "del Interior del Ecuador (licencia Creative Commons Attribution). "
             f"Las cifras de este informe salen de la {html.escape(origen)}; el "
             "portal sobrescribe algunos recursos al actualizarlos sin cambiar su "
             "identificador, por eso cada archivo leído tiene su SHA-256 "
             "registrado.</footer></div></body></html>")

    SALIDA.write_text("\n".join(P), encoding="utf-8")
    return SALIDA


# --- Sección añadida en la copia local (6/12/2026): Quito por circuito ------
TABLAS_CIRCUITO = [
    ("asignacion", "Registros de Quito asignados a uno de los 92 circuitos"),
    ("concentracion_fuentes", "Concentración por fuente (2020 a agosto 2026)"),
    ("homicidios_concentracion_anual", "Homicidios: concentración por año"),
    ("homicidios_persistencia", "Homicidios: estabilidad entre años consecutivos"),
    ("homicidios_anual_suprimido", "Homicidios por circuito y año (con supresión de conteos menores de 3)"),
]


def _tabla_csv(ruta: Path) -> str:
    t = pd.read_csv(ruta, index_col=0, dtype=str).fillna("")
    cab = "".join(f"<th>{html.escape(str(c))}</th>" for c in [t.index.name or "", *t.columns])
    filas = "".join("<tr>" + f"<td>{html.escape(str(i))}</td>"
                    + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>"
                    for i, r in zip(t.index, t.to_numpy()))
    return (f"<div class='scroll'><table><thead><tr>{cab}</tr></thead>"
            f"<tbody>{filas}</tbody></table></div>")


def _seccion_circuitos(n: int) -> list[str]:
    """Figuras circ_*.png y tablas de salidas/tablas, si existen."""
    figuras = sorted(config.DIR_FIGURAS.glob("circ_*.png"))
    if not figuras:
        return []
    P = [f"<h2>{n}. Quito por circuito (enero 2020 a agosto 2026)</h2>",
         "<div class='nota'>Estadística descriptiva de los 92 circuitos de Quito. "
         "Ninguna tabla ni figura por circuito muestra conteos menores de 3 (incluido el 0): "
         "aparece «&lt;3» y, si en una columna queda una sola celda así, se reserva también "
         "el siguiente valor más bajo. Detenidos y armas registran dónde actuó la Policía, "
         "no dónde ocurrió el delito. 2026 incluye solo enero a agosto.</div>"]
    for nombre, titulo in TABLAS_CIRCUITO:
        ruta = config.DIR_TABLAS / f"{nombre}.csv"
        if ruta.exists():
            P.append(f"<h3>{html.escape(titulo)}</h3>")
            P.append(_tabla_csv(ruta))
    P.append("<h3>Figuras</h3>")
    P.extend(_img(f) for f in figuras)
    return P


def main(argv=None) -> int:
    ruta = construir()
    print(f"\n  Informe generado: {ruta}")
    print(f"  Tamaño: {ruta.stat().st_size/1e6:.1f} MB (figuras embebidas)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
