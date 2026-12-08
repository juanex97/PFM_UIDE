"""Crea EDA_Quito_circuitos.ipynb (sin salidas). Se ejecuta luego con nbconvert."""
from pathlib import Path

import nbformat as nbf

EDA = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

celdas = [
    md("""# Análisis exploratorio: del país a los circuitos de Quito

**Copia local del EDA del proyecto, ampliada el 6/12/2026.** Todo se escribe en `Descargas\\EDA`; los datos se **leen** de la copia congelada del 11/10/2026 en la carpeta compartida, que no se modifica.

- **Parte 1.** EDA original: cada fuente en el país y por provincia (período completo de cada fuente).
- **Parte 2.** Quito por circuito, cuatro fuentes, enero 2020 a agosto 2026.
- **Parte 3.** Homicidios en detalle: evolución, concentración, persistencia y ceros.

**Solo estadística descriptiva:** no se entrena ni se evalúa ningún modelo. Gini, Lorenz, los 9 primeros y la repetición entre años describen cómo se reparten los registros.

**Supresión (3.1.8 de la tesis):** ninguna tabla ni figura por circuito muestra conteos menores de 3, incluido el 0 («<3»); si en una columna queda una sola celda así, se reserva el siguiente valor más bajo. Detenidos y armas registran **dónde actuó la Policía**, no dónde ocurrió el delito."""),
    code("""import sys, logging
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path.cwd() / "codigo"))
logging.getLogger().setLevel(logging.WARNING)
import pandas as pd
from IPython.display import Image, display
from src import config, viz, eda_circuitos as E
viz.aplicar_estilo()
pd.set_option("display.width", 160)
print("Lee de:   ", config.DIR_INTERIM)
print("Escribe en:", config.DIR_REPORTES)"""),
    md("## Parte 1. País y provincia (EDA original)"),
    code("""from src import eda
eda.main([])
for f in sorted(config.DIR_FIGURAS.glob("[0-9a-z]*_0[1-5]_*.png")) + [config.DIR_FIGURAS / "00_comparativa_datasets.png"]:
    if f.exists() and not f.name.startswith("circ_"):
        display(Image(filename=str(f), width=720))"""),
    md("## Carga por circuito\n\nMisma asignación que la tesis (3.2.3): código de subcircuito, cantón QUITO y los 92 circuitos de la cartografía reconstruida."),
    code("""codigos, nombres, poligonos = E.universo()
regs, asignacion = E.registros_quito(codigos)
P = E.paneles(regs, codigos, E.INICIO, E.FIN)                       # 2020-01 a 2026-08
P_largo = E.paneles(regs, codigos, E.INICIO_ANTECEDENTES, E.FIN)    # homicidios desde 2017
E.guardar_tabla(asignacion.round(1), "asignacion")
asignacion"""),
    md("## Parte 2. Quito por circuito: cuatro fuentes"),
    code("""conc = E.tabla_concentracion_fuentes(P)
E.guardar_tabla(conc, "concentracion_fuentes")
E.guardar_tabla(E.tabla_spearman_fuentes(P), "spearman_fuentes")
E.guardar_tabla(E.tabla_infracciones(regs), "detenidos_infracciones_quito")
display(conc)
for f in (E.fig_series_fuentes(P), E.fig_lorenz_fuentes(P), E.fig_spearman_fuentes(P), E.fig_infracciones(regs)):
    display(Image(filename=str(f), width=720))"""),
    md("## Parte 3. Homicidios en detalle"),
    code("""A = E.anual(P["homicidios"])
conc_h = E.tabla_hom_concentracion_anual(A)
pers_h = E.tabla_hom_persistencia(A)
E.guardar_tabla(E.tabla_hom_anual(A, nombres), "homicidios_anual_suprimido")
E.guardar_tabla(conc_h, "homicidios_concentracion_anual")
E.guardar_tabla(pers_h, "homicidios_persistencia")
z = E.ceros(P["homicidios"])
E.guardar_tabla(z["distribucion"].rename("meses_circuito").to_frame(), "homicidios_distribucion_mensual")
total_h = P["homicidios"].sum(axis=1)
E.guardar_tabla(E.clases_mapa(total_h).value_counts().rename("circuitos").to_frame(), "homicidios_rangos_mapa")
display(conc_h, pers_h)
print(f"Meses-circuito sin homicidios: {z['pct_meses_cero']*100:.1f} %")
print("Serie anual de Quito (2017 a agosto 2026):", E.anual(P_largo['homicidios']).sum().to_dict())
for f in (E.fig_hom_serie(P_largo["homicidios"]), E.fig_hom_calor(A, nombres), E.fig_hom_lorenz_anual(A),
          E.fig_hom_mapa(total_h, poligonos), E.fig_hom_persistencia(A), E.fig_hom_ceros(P["homicidios"], A)):
    display(Image(filename=str(f), width=720))"""),
    md("## Coherencia con la nota 05 (cifras descriptivas)\n\nNota 05, sección 3.1: 2020-2022 = 490 homicidios, 14 circuitos sin homicidios, 31,0 % en los 9 primeros; 2023-2025 = 814, 9 y 33,8 %."),
    code("""for a, b in [("2020", "2022"), ("2023", "2025")]:
    t = P["homicidios"].loc[:, pd.Period(f"{a}-01", "M"):pd.Period(f"{b}-12", "M")].sum(axis=1)
    print(f"{a}-{b}: {int(t.sum())} homicidios · {(t == 0).sum()} circuitos sin homicidios · "
          f"{E.parte_top(t, 9)*100:.1f} % en los 9 primeros")"""),
    md("## Informe HTML ampliado"),
    code("""from src import reporte
reporte.main([])"""),
]

nb = nbf.v4.new_notebook(cells=celdas, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                  "language_info": {"name": "python"}})
nbf.write(nb, EDA / "EDA_Quito_circuitos.ipynb")
print("ok")
