"""Genera los ítems del RAT que usa el Exp. 5: datos/items_en_v5.csv y datos/items_es_v5.csv.

No se versionan porque llevan las fuerzas de asociación de SWOW, cuya licencia no permite redistribuirlo. Este script
los reconstruye a partir de SWOW y de los ítems de Bowden y Jung-Beeman (2003), con el mismo código y las mismas
semillas con que se hicieron en el proyecto original, así que salen idénticos.

Dos pasos:
  1. Ítems v4 (generar_items_conjunto, la regla de comRAT-G): 2,000 por idioma que igualan a los 101 ítems de Bowden
     cubiertos por SWOW-EN en fuerza (5 quintiles de P_item) y en frecuencia de la solución (3 tercios de NLF) a la vez.
     Los umbrales salen de Bowden, no se ajustan a mano. La partición entrenamiento/prueba es por solución (20 % a
     prueba), así que no hay fuga entre partes.
  2. Ítems v5: el mismo número de ítems en los dos idiomas (1,592 de entrenamiento y 397 de prueba), para que la única
     diferencia entre idiomas sea SWOW. Se quitan ítems uno por vez del estrato donde un idioma tiene más que el otro,
     al azar dentro del estrato. Ningún ítem cambia de partición.

Necesita en datos/: SWOW-EN18/strength.SWOW-EN.R123.20180827.csv, SWOW-RP22/strength.SWOWRP.R123.20220426.csv y
bowden2003_items_RAT.csv (ver README.md). Tarda unos minutos.
Correr desde la raíz del repositorio:  python exp/exp0_items/generar_items.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))                              # la raíz del repositorio
from src import rutas                                                 # noqa: E402
from src.leer_swow import leer_swow                                   # noqa: E402
from src.invertir_grafo import invertir_grafo                         # noqa: E402
from src.cobertura_items import cobertura_items                       # noqa: E402
from src.diagnosticar_item import diagnosticar_item                   # noqa: E402
from src.generar_items_conjunto import generar_items_conjunto         # noqa: E402
from src.nlf import nlf                                               # noqa: E402

# Parámetros del proyecto original (exp0_datos v4 y exp5_igualar_items.py); no cambiarlos o los ítems serán otros.
N_ITEMS = 2000                     # ítems generados por idioma (v4)
MAX_POR_SOLUCION = 4               # (A) tríadas distintas por solución
PERCENTILES = (0.10, 0.90)         # rango de Bowden que se usa como umbral de frecuencia y de fuerza
MAX_ALTERNATIVAS = 3               # (c) soluciones alternativas permitidas (Bowden: percentil 90 = 3)
FRACCION_PRUEBA = 0.2              # parte de las soluciones que va a prueba
N_MIN, N_MAX = 3, 100              # regla de comRAT-G: la solución tiene de 3 a 100 pistas posibles
SEMILLA_EXP0 = 20261119            # semillas del manifiesto exp/semillas.json del proyecto original
SEMILLA_EXP5 = 20261128

faltan = [str(r) for r in (rutas.SWOW_EN_R123, rutas.SWOW_RP_R123, rutas.BOWDEN) if not r.exists()]
if faltan:
    raise FileNotFoundError("Faltan datos (ver README.md): " + "; ".join(faltan))

# 1. SWOW (por tabuladores) y sus grafos invertidos
grafos = {"en": leer_swow(rutas.SWOW_EN_R123)[0], "es": leer_swow(rutas.SWOW_RP_R123)[0]}
entrantes = {k: invertir_grafo(g) for k, g in grafos.items()}
print("[1/4] SWOW leído:", {k: f"{len(g):,} pistas" for k, g in grafos.items()})

# 2. Bowden: cobertura en SWOW-EN, diagnósticos de los cubiertos y umbrales de los filtros
bowden = pd.read_csv(rutas.BOWDEN)
assert len(bowden) == 144, "Bowden debe tener 144 ítems"
c = cobertura_items(grafos["en"], bowden)
ref = pd.DataFrame([diagnosticar_item(it.pista1.lower(), it.pista2.lower(), it.pista3.lower(), it.solucion_usada,
                                      grafos["en"], entrantes["en"]) for _, it in c[c.cubierto].iterrows()])
ref["nlf_solucion"] = [nlf(w, "en") for w in c[c.cubierto].solucion_usada]
FILTRO = dict(nlf_min=float(ref.nlf_solucion.quantile(PERCENTILES[0])), nlf_max=float(ref.nlf_solucion.quantile(PERCENTILES[1])),
              P_min=float(ref.P_item.quantile(PERCENTILES[0])), max_alternativas=MAX_ALTERNATIVAS)
CORTES = ref.P_item.quantile([.2, .4, .6, .8]).tolist()              # quintiles de P_item de Bowden
CORTES_NLF = ref.nlf_solucion.quantile([1/3, 2/3]).tolist()          # tercios de NLF de Bowden
PROPORCIONES = pd.crosstab(pd.cut(ref.P_item, [-np.inf, *CORTES, np.inf], right=False),
                           pd.cut(ref.nlf_solucion, [-np.inf, *CORTES_NLF, np.inf], right=False)).values
excluir = set(bowden.pista1.str.lower()) | set(bowden.pista2.str.lower()) | set(bowden.pista3.str.lower()) \
          | {x.strip().lower() for s in bowden.solucion for x in s.split("/")}   # ninguna palabra de Bowden
print(f"[2/4] Bowden cubiertos: {int(c.cubierto.sum())}/144; celdas (P x NLF): {PROPORCIONES.tolist()}")


# 3. Ítems v4 por idioma, con partición por solución
def generar_y_partir(idioma):
    filtro = dict(FILTRO, idioma=idioma)
    items, conteos, _, _ = generar_items_conjunto(grafos[idioma], entrantes[idioma], N_ITEMS, SEMILLA_EXP0, CORTES,
                                                  CORTES_NLF, PROPORCIONES, filtro, N_MIN, N_MAX, excluir,
                                                  MAX_POR_SOLUCION)
    items["nlf_solucion"] = [nlf(w, idioma) for w in items.solucion]
    rng = np.random.default_rng(SEMILLA_EXP0 + 1)
    soluciones = sorted(items.solucion.unique())
    a_prueba = set(np.array(soluciones)[rng.random(len(soluciones)) < FRACCION_PRUEBA])
    items["particion"] = np.where(items.solucion.isin(a_prueba), "prueba", "entrenamiento")
    items.to_csv(rutas.DATOS / f"items_{idioma}_v4.csv", index=False)
    print(f"[3/4] {idioma}: {conteos['items']} ítems v4 ({items.particion.value_counts().to_dict()})")


for idioma in ("en", "es"):
    generar_y_partir(idioma)

# 4. Ítems v5: el mismo número por partición en los dos idiomas
rng = np.random.default_rng(SEMILLA_EXP5)
v4 = {k: pd.read_csv(rutas.DATOS / f"items_{k}_v4.csv", keep_default_na=False) for k in ("en", "es")}
CLAVE = ["estrato", "bin_nlf"]
quitar = {"en": [], "es": []}
for part, quien, otro in (("entrenamiento", "es", "en"), ("prueba", "en", "es")):
    a = v4[quien][v4[quien].particion == part]
    b = v4[otro][v4[otro].particion == part]
    vivos = a.copy()
    while len(vivos) > len(b):
        exceso = (vivos.groupby(CLAVE).size() - b.groupby(CLAVE).size()).fillna(len(vivos)).sort_values(ascending=False, kind="stable")
        celda = exceso.index[0]                                       # el estrato con más exceso
        cand = vivos[(vivos.estrato == celda[0]) & (vivos.bin_nlf == celda[1])].index
        i = int(rng.choice(cand))                                     # al azar dentro del estrato
        quitar[quien].append(i)
        vivos = vivos.drop(index=i)
for k in ("en", "es"):
    v5 = v4[k].drop(index=quitar[k]).reset_index(drop=True)
    v5.to_csv(rutas.DATOS / f"items_{k}_v5.csv", index=False)
    print(f"[4/4] {k}: datos/items_{k}_v5.csv con {v5.particion.value_counts().to_dict()}")
t = pd.concat({k: pd.read_csv(rutas.DATOS / f"items_{k}_v5.csv", keep_default_na=False).groupby(["particion", *CLAVE]).size()
               for k in ("en", "es")}, axis=1).fillna(0).astype(int)
t["diferencia"] = t.es - t.en
t.to_csv(AQUI.parent / "exp5_ebm" / "tables_items_v5.csv")             # conteos por estrato (los muestra el notebook)
print("      Conteos por estrato en exp/exp5_ebm/tables_items_v5.csv")
