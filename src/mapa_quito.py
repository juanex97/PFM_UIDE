"""
Mapa de circuitos y subcircuitos del cantón Quito (Distrito Metropolitano).

Uso:
    python -m src.mapa_quito

Salidas:
    reports/mapa_circuitos_quito.html            mapa interactivo
    data/processed/quito_subcircuitos.geojson
    data/processed/quito_circuitos.geojson
    data/processed/quito_distritos.geojson

Los límites NO son la cartografía oficial: la Policía Nacional no publica los
polígonos de circuitos y subcircuitos en el portal. Se reconstruyen con la
ubicación de los hechos de detenidos, homicidios y armas, que traen
coordenadas y código de subcircuito (desaparecidas no trae coordenadas):

1. Se descartan puntos fuera del cantón o lejos del resto de su subcircuito
   (errores de georreferenciación) y se quitan los repetidos en el mismo sitio.
2. Se cubre el cantón con una rejilla de ~65 m; cada celda toma el
   subcircuito que más pesa entre sus K puntos más cercanos (voto ponderado
   por distancia).
3. Los fragmentos sueltos se absorben en el vecino, la rejilla se convierte en
   polígonos, se simplifica sin abrir huecos entre vecinos y se disuelve en
   circuitos y distritos.

Con las parroquias del INEC (python -m src.parroquias), que es lo normal:
- el contorno es el límite oficial del cantón;
- cada celda vota solo con los hechos de SU parroquia, y solo de subcircuitos
  con presencia real en ella (MIN_PUNTOS_PARROQUIA y CUOTA_PARROQUIA): un
  circuito es una parroquia o un conjunto de parroquias, así que un error de
  georreferenciación no debe ganar territorio en la parroquia vecina;
- cada pieza se recorta con la línea oficial de su parroquia y las rendijas
  que quedan junto a ella pasan a la pieza con la que más borde comparten.
Así los bordes rurales coinciden con los límites parroquiales del INEC.
Sin ese archivo se usa el contorno aproximado de antes: celdas a menos de
RADIO_MAX de algún punto, suavizadas con un cierre de CIERRE metros.

En la zona urbana, con miles de puntos, el trazo es fiel; dentro de cada
parroquia rural, con pocos hechos, la división entre subcircuitos es indicativa.

Requiere además: scipy, shapely>=2.1, rasterio.
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from rasterio import features
from rasterio.transform import from_origin
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import mapping, shape

from . import circuitos, config, parroquias, viz
from .lector import leer_parquet

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-7s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("mapa_quito")

CANTON = "QUITO"                     # ojo: PUERTO QUITO es otro cantón (zona 2)
FUENTES = ("detenidos", "homicidios", "armas")
CAJA_LAT, CAJA_LON = (-0.55, 0.35), (-79.05, -78.05)   # descarta coordenadas rotas

CELDA = 0.0006                       # grados, ~65 m
K = 15                               # vecinos que votan cada celda
RADIO_MAX = 2500                     # m; más lejos de todo punto, fuera del mapa
CIERRE = 3000                        # m; une las manchas rurales y suaviza el contorno
UMBRAL_MIN = 1500                    # m; distancia a la mediana que siempre se acepta
FACTOR_ATIPICO = 4                   # ...o hasta 4 veces la distancia mediana
FRAGMENTO_MIN = 20                   # celdas; fragmentos menores se absorben
TOLERANCIA = 0.0008                  # grados, simplificación del contorno
MIN_PUNTOS_PARROQUIA = 3             # un subcircuito vota en una parroquia si tiene ahí
CUOTA_PARROQUIA = 0.15               # ...3 puntos y el 15 % de los suyos (o es su principal)

M_LAT = 110_574                      # metros por grado de latitud
M_LON = 111_320 * np.cos(np.radians(-0.2))   # ...y de longitud en Quito

SALIDA_HTML = config.DIR_REPORTES / "mapa_circuitos_quito.html"
DIR_GEO = config.DIR_PROCESSED


def _metros(lon, lat) -> np.ndarray:
    return np.column_stack([np.asarray(lon) * M_LON, np.asarray(lat) * M_LAT])


# ===========================================================================
# Puntos
# ===========================================================================
def cargar_puntos() -> pd.DataFrame:
    partes = []
    for clave in FUENTES:
        cfg = config.DATASETS[clave]
        cols = [cfg["col_canton"], "codigo_subcircuito", cfg["col_lat"], cfg["col_lon"]]
        for a in sorted(config.DIR_INTERIM.glob(f"{clave}__*.parquet")):
            df = leer_parquet(a, cols)
            df.columns = ["canton", "codigo", "lat", "lon"]
            df["dataset"] = clave
            partes.append(df)
    p = pd.concat(partes, ignore_index=True)
    p = p[p["canton"].astype("string").str.strip().str.upper() == CANTON]
    p["codigo"] = p["codigo"].astype("string").str.strip()
    p = p[p["codigo"].str.match(circuitos.PATRON_CODIGO, na=False)]
    n0 = len(p)
    p["lat"] = pd.to_numeric(p["lat"], errors="coerce")
    p["lon"] = pd.to_numeric(p["lon"], errors="coerce")
    p = p[p["lat"].between(*CAJA_LAT) & p["lon"].between(*CAJA_LON)]
    log.info("  %s hechos en %s con código; %s con coordenadas válidas",
             circuitos._miles(n0), CANTON.title(), circuitos._miles(len(p)))
    return p.reset_index(drop=True)


def depurar(p: pd.DataFrame) -> pd.DataFrame:
    """Quita puntos lejos de su subcircuito y los repetidos en el mismo sitio."""
    xy = _metros(p["lon"], p["lat"])
    p = p.assign(x=xy[:, 0], y=xy[:, 1])
    med = p.groupby("codigo")[["x", "y"]].transform("median")
    d = np.hypot(p["x"] - med["x"], p["y"] - med["y"])
    umbral = np.maximum(UMBRAL_MIN, FACTOR_ATIPICO * d.groupby(p["codigo"]).transform("median"))
    atipicos = d > umbral
    log.info("  %s puntos atípicos descartados (%.1f %%)",
             circuitos._miles(atipicos.sum()), atipicos.mean() * 100)
    p = p[~atipicos]
    # un mismo sitio (redondeo de ~10 m) cuenta una vez por subcircuito: las
    # direcciones repetidas no deben inflar el voto
    sitio = p.assign(rx=(p["x"] / 10).round(), ry=(p["y"] / 10).round())
    unicos = sitio.drop_duplicates(["codigo", "rx", "ry"])
    log.info("  %s ubicaciones distintas para trazar %d subcircuitos",
             circuitos._miles(len(unicos)), unicos["codigo"].nunique())
    return unicos.drop(columns=["rx", "ry"]).reset_index(drop=True)


# ===========================================================================
# Territorios
# ===========================================================================
def _cerrar(mascara: np.ndarray, radio: float) -> np.ndarray:
    """Cierre morfológico con un disco de `radio` celdas, sin agujeros."""
    dilatada = ndimage.distance_transform_edt(~mascara) <= radio
    cerrada = ndimage.distance_transform_edt(dilatada) > radio
    return ndimage.binary_fill_holes(cerrada | mascara)


def _votar(xy: np.ndarray, etiquetas: np.ndarray, centros: np.ndarray) -> np.ndarray:
    """Para cada centro, la etiqueta con más peso entre sus K puntos más cercanos."""
    arbol = cKDTree(xy)
    k = min(K, len(xy))
    salida = np.empty(len(centros), dtype=np.int32)
    for ini in range(0, len(centros), 50_000):
        d, i = arbol.query(centros[ini:ini + 50_000], k=k, workers=-1)
        if k == 1:
            d, i = d[:, None], i[:, None]
        lab, w = etiquetas[i], 1.0 / (d + 30.0) ** 2
        # puntaje de cada candidato = suma de pesos de los vecinos con su etiqueta
        puntaje = ((lab[:, :, None] == lab[:, None, :]) * w[:, None, :]).sum(axis=2)
        salida[ini:ini + len(lab)] = lab[np.arange(len(lab)), puntaje.argmax(axis=1)]
    return salida


def _elegibles(codigo: pd.Series, parroquia: np.ndarray) -> np.ndarray:
    """True para los puntos de un subcircuito con presencia real en su parroquia."""
    n = pd.Series(1, index=pd.MultiIndex.from_arrays([codigo.to_numpy(), parroquia]))
    n = n[parroquia > 0].groupby(level=[0, 1]).sum()
    total = n.groupby(level=0).transform("sum")
    principal = n == n.groupby(level=0).transform("max")
    validos = n[((n >= MIN_PUNTOS_PARROQUIA) & (n / total >= CUOTA_PARROQUIA)) | principal]
    return pd.MultiIndex.from_arrays([codigo.to_numpy(), parroquia]).isin(validos.index)


def rejilla(p: pd.DataFrame, codigos: list[str], parr: list[dict] | None):
    """
    Raster de índices de subcircuito (-1 = fuera), raster de parroquias
    (0 = fuera del cantón; sin parroquias, 1 = dentro) y su transformación.
    """
    if parr:
        oeste, sur, este, norte = shapely.union_all([q["geometry"] for q in parr]).bounds
        oeste, sur, este, norte = oeste - 2 * CELDA, sur - 2 * CELDA, este + 2 * CELDA, norte + 2 * CELDA
    else:
        margen = (RADIO_MAX + CIERRE) / M_LAT
        oeste, este = p["lon"].min() - margen, p["lon"].max() + margen
        sur, norte = p["lat"].min() - margen, p["lat"].max() + margen
    ancho = int(np.ceil((este - oeste) / CELDA))
    alto = int(np.ceil((norte - sur) / CELDA))
    transform = from_origin(oeste, norte, CELDA, CELDA)
    lon = oeste + (np.arange(ancho) + 0.5) * CELDA
    lat = norte - (np.arange(alto) + 0.5) * CELDA
    glon, glat = np.meshgrid(lon, lat)
    centros = _metros(glon.ravel(), glat.ravel())
    xy = p[["x", "y"]].to_numpy()

    if parr:
        id_parr = features.rasterize(((q["geometry"], i + 1) for i, q in enumerate(parr)),
                                     out_shape=(alto, ancho), transform=transform,
                                     fill=0, dtype="int32")
    else:
        cercano, _ = cKDTree(xy).query(centros, k=1, workers=-1)
        id_parr = _cerrar((cercano <= RADIO_MAX).reshape(alto, ancho),
                          CIERRE / (CELDA * M_LAT)).astype("int32")
    id_parr = id_parr.ravel()

    # parroquia en la que cae cada punto (0 si cae fuera del cantón)
    col = np.floor((p["lon"].to_numpy() - oeste) / CELDA).astype(int)
    fila = np.floor((norte - p["lat"].to_numpy()) / CELDA).astype(int)
    dentro = (col >= 0) & (col < ancho) & (fila >= 0) & (fila < alto)
    parr_punto = np.zeros(len(p), dtype="int32")
    parr_punto[dentro] = id_parr[fila[dentro] * ancho + col[dentro]]
    elegible = _elegibles(p["codigo"], parr_punto) if parr else np.ones(len(p), bool)
    if parr:
        log.info("  %s puntos fuera del cantón y %s de subcircuitos sin presencia "
                 "real en su parroquia: no votan", circuitos._miles((parr_punto == 0).sum()),
                 circuitos._miles(((parr_punto > 0) & ~elegible).sum()))

    indice = {c: i for i, c in enumerate(codigos)}
    etiqueta_punto = p["codigo"].map(indice).to_numpy()
    salida = np.full(len(centros), -1, dtype=np.int32)
    for pid in np.unique(id_parr[id_parr > 0]):
        celdas = np.flatnonzero(id_parr == pid)
        sel = elegible & (parr_punto == pid) if parr else elegible
        if not sel.any():                       # parroquia sin hechos: vota todo el cantón
            log.warning("  la parroquia %s no tiene hechos; se asigna por cercanía",
                        parr[pid - 1]["nombre"])
            sel = elegible & (parr_punto > 0)
        salida[celdas] = _votar(xy[sel], etiqueta_punto[sel], centros[celdas])
    log.info("  rejilla de %d × %d celdas de %.0f m", ancho, alto, CELDA * M_LAT)
    return salida.reshape(alto, ancho), id_parr.reshape(alto, ancho), transform


def absorber_fragmentos(r: np.ndarray) -> np.ndarray:
    """Cada subcircuito conserva su mancha mayor; los islotes pequeños pasan al vecino."""
    r = r.copy()
    vecindad = ndimage.generate_binary_structure(2, 1)
    for _ in range(3):
        cambios = 0
        for v in np.unique(r[r >= 0]):
            comp, n = ndimage.label(r == v, structure=vecindad)
            if n <= 1:
                continue
            tam = np.bincount(comp.ravel())[1:]
            mayor = tam.argmax() + 1
            for j in np.flatnonzero(tam < FRAGMENTO_MIN) + 1:
                if j == mayor:
                    continue
                isla = comp == j
                borde = ndimage.binary_dilation(isla, vecindad) & ~isla
                alrededor = r[borde]
                alrededor = alrededor[(alrededor >= 0) & (alrededor != v)]
                r[isla] = np.bincount(alrededor).argmax() if len(alrededor) else -1
                cambios += 1
        if not cambios:
            break
    return r


def _solo_poligonos(g):
    """Descarta las líneas y puntos sueltos que puede dejar una intersección."""
    partes = [x for x in shapely.get_parts(shapely.make_valid(g))
              if x.geom_type in ("Polygon", "MultiPolygon")]
    return shapely.union_all(partes) if partes else shapely.Polygon()


def _ajustar_a_parroquia(piezas: dict, limite) -> dict:
    """
    Recorta las piezas de una parroquia con su límite oficial y reparte las
    rendijas que quedan dentro entre las piezas con las que más borde comparten.
    """
    piezas = {k: _solo_poligonos(shapely.intersection(g, limite)) for k, g in piezas.items()}
    piezas = {k: g for k, g in piezas.items() if not g.is_empty}
    if not piezas:
        return piezas
    huecos = shapely.difference(limite, shapely.union_all(list(piezas.values())))
    claves = list(piezas)
    arbol = shapely.STRtree([piezas[k] for k in claves])
    for hueco in shapely.get_parts(_solo_poligonos(huecos)):
        if hueco.area < 1e-10:                  # ~1 m²
            continue
        candidatas = arbol.query(hueco.buffer(1e-6), predicate="intersects")
        if not len(candidatas):
            continue
        borde = hueco.boundary
        mejor = max(candidatas, key=lambda j: shapely.length(
            shapely.intersection(borde, piezas[claves[j]].buffer(1e-6))))
        k = claves[mejor]
        piezas[k] = shapely.union_all([piezas[k], hueco])
    return piezas


def poligonos(r: np.ndarray, id_parr: np.ndarray, transform, codigos: list[str],
              parr: list[dict] | None) -> tuple[dict[str, object], dict[str, list]]:
    """
    Polígono de cada subcircuito y, por subcircuito, las parroquias que ocupa
    (las que tienen al menos el 10 % de su área).
    """
    n_parr = int(id_parr.max()) + 1
    # una pieza por (subcircuito, parroquia): así cada pieza se ajusta a su parroquia
    pieza = np.where(r >= 0, r * n_parr + id_parr, -1).astype("int32")
    partes: dict[int, list] = {}
    for geom, v in features.shapes(pieza, mask=pieza >= 0, transform=transform,
                                   connectivity=4):
        partes.setdefault(int(v), []).append(shape(geom))
    claves = sorted(partes)
    geoms = shapely.coverage_simplify(
        np.array([shapely.union_all(partes[v]) for v in claves]), TOLERANCIA)
    piezas = {(v // n_parr, v % n_parr): g for v, g in zip(claves, geoms)}

    if parr:
        ajustadas = {}
        for pid, q in enumerate(parr, start=1):
            de_esta = {k: g for k, g in piezas.items() if k[1] == pid}
            ajustadas.update(_ajustar_a_parroquia(de_esta, q["geometry"]))
        piezas = ajustadas

    por_sub: dict[int, list] = {}
    for (s, pid), g in piezas.items():
        por_sub.setdefault(s, []).append((pid, g))
    geo, en_parroquias = {}, {}
    for s, lista in sorted(por_sub.items()):
        g = shapely.union_all([g for _, g in lista])
        geo[codigos[s]] = g
        if parr:
            en_parroquias[codigos[s]] = [parr[pid - 1]["nombre"] for pid, x in
                                         sorted(lista, key=lambda t: -t[1].area)
                                         if x.area >= 0.1 * g.area]
    return geo, en_parroquias


def colorear(geoms: dict[str, object], n_colores: int = 6) -> dict[str, int]:
    """Colores para que dos circuitos vecinos nunca se confundan (no codifican nada)."""
    claves = list(geoms)
    arbol = shapely.STRtree([geoms[c] for c in claves])
    vecinos = {c: set() for c in claves}
    for i, c in enumerate(claves):
        for j in arbol.query(geoms[c].buffer(CELDA / 2), predicate="intersects"):
            if j != i:
                vecinos[c].add(claves[j])
    color: dict[str, int] = {}
    for c in sorted(claves, key=lambda c: -len(vecinos[c])):
        usados = {color[v] for v in vecinos[c] if v in color}
        libres = [k for k in range(n_colores) if k not in usados]
        color[c] = libres[0] if libres else len(color) % n_colores
    return color


# ===========================================================================
# Salidas
# ===========================================================================
def _redondear(geom, dec: int = 5):
    return json.loads(json.dumps(mapping(geom)),
                      parse_float=lambda s: round(float(s), dec))


def _coleccion(filas: list[dict]) -> dict:
    """FeatureCollection; cada entidad lleva (lx, ly), un punto interior para su etiqueta."""
    salida = []
    for f in filas:
        g = f.pop("geometry")
        mayor = max(getattr(g, "geoms", [g]), key=lambda p: p.area)
        ancla = shapely.point_on_surface(mayor)
        f["lx"], f["ly"] = round(ancla.x, 5), round(ancla.y, 5)
        salida.append({"type": "Feature", "geometry": _redondear(g), "properties": f})
    return {"type": "FeatureCollection", "features": salida}


def capas(geo_sub: dict, cat: pd.DataFrame, puntos: pd.DataFrame,
          en_parroquias: dict[str, list], parr: list[dict] | None) -> dict[str, dict]:
    n_puntos = puntos["codigo"].value_counts()
    sub = []
    for cod, g in geo_sub.items():
        f = cat.loc[cod]
        sub.append({
            "geometry": g, "codigo": cod, "nombre": f["subcircuito"],
            "circuito": f["codigo_circuito"], "distrito": f["codigo_distrito"],
            "km2": round(shapely.area(g) * M_LAT * M_LON / 1e6, 2),
            "puntos": int(n_puntos.get(cod, 0)),
            "parroquias": en_parroquias.get(cod, []),
            **{f"r_{k}": int(f[f"registros_{k}"]) for k in circuitos.COLUMNAS},
        })

    def disolver(nivel: str, nombre: str) -> list[dict]:
        grupos: dict[str, list] = {}
        for cod, g in geo_sub.items():
            grupos.setdefault(cat.at[cod, nivel], []).append(g)
        nombres = cat.groupby(nivel)[nombre].first()
        return [{"geometry": shapely.union_all(gs), "codigo": c,
                 "nombre": nombres[c], "subcircuitos": len(gs)}
                for c, gs in grupos.items()]

    circ = disolver("codigo_circuito", "circuito")
    color = colorear({c["codigo"]: c["geometry"] for c in circ})
    for c in circ:
        c["color"] = color[c["codigo"]]
        c["distrito"] = c["codigo"][:5]
    for s in sub:
        s["color"] = color[s["circuito"]]
    dist = disolver("codigo_distrito", "distrito")
    salida = {"subcircuitos": _coleccion(sub), "circuitos": _coleccion(circ),
              "distritos": _coleccion(dist)}
    if parr:
        salida["parroquias"] = _coleccion([dict(q) for q in parr])
    return salida


def main(argv: list[str] | None = None) -> int:
    log.info("Catálogo de subcircuitos (4 datasets)")
    datos = {k: circuitos.cargar(k) for k in circuitos.COLUMNAS}
    cat = circuitos.catalogo_subcircuitos(circuitos.asignar_codigos(datos))
    del datos

    log.info("Puntos de %s", ", ".join(FUENTES))
    puntos = depurar(cargar_puntos())
    distritos_canton = sorted(puntos["codigo"].str[:5].unique())
    cat_q = cat[cat["codigo_distrito"].isin(distritos_canton)]
    puntos = puntos[puntos["codigo"].isin(cat_q.index)]

    parr = parroquias.cargar()
    if parr:
        log.info("Límites parroquiales del INEC: %d parroquias", len(parr))
    else:
        log.warning("No está %s: se usa el contorno aproximado. Para los límites "
                    "del INEC ejecuta  python -m src.parroquias", parroquias.SALIDA.name)

    codigos = sorted(puntos["codigo"].unique())
    r, id_parr, transform = rejilla(puntos, codigos, parr)
    r = absorber_fragmentos(r)
    geo_sub, en_parroquias = poligonos(r, id_parr, transform, codigos, parr)
    sin_mapa = cat_q.index.difference(list(geo_sub))
    log.info("  %d subcircuitos trazados; %d sin ubicación: %s", len(geo_sub),
             len(sin_mapa), ", ".join(sin_mapa[:10]))

    geo = capas(geo_sub, cat_q, puntos, en_parroquias, parr)
    for nombre, fc in geo.items():
        if nombre == "parroquias":              # ya está en data/processed, tal cual
            continue
        ruta = DIR_GEO / f"quito_{nombre}.geojson"
        ruta.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
        log.info("  %s (%d polígonos)", ruta.name, len(fc["features"]))

    pendientes = [{"codigo": c, "nombre": cat_q.at[c, "subcircuito"],
                   "circuito": cat_q.at[c, "codigo_circuito"]} for c in sin_mapa]
    resumen = {
        "fuentes": list(FUENTES), "copia": config.FECHA_COPIA,
        "ubicaciones": int(len(puntos)), "celda_m": round(CELDA * M_LAT),
        "sin_mapa": pendientes,
        "parroquias": "INEC, División Político-Administrativa 2012" if parr else None,
    }
    plantilla = PLANTILLA.read_text(encoding="utf-8")
    html = plantilla.replace("/*DATOS*/", json.dumps(
        {**geo, "resumen": resumen, "colores": viz.SERIES[:6]}, ensure_ascii=False))
    SALIDA_HTML.write_text(html, encoding="utf-8")
    log.info("mapa: %s (%.1f MB)", SALIDA_HTML.name, SALIDA_HTML.stat().st_size / 1e6)
    return 0


PLANTILLA = Path(__file__).with_name("mapa_quito.html")

if __name__ == "__main__":
    sys.exit(main())

