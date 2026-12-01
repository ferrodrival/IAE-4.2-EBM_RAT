"""Ítems del RAT que igualan a Bowden en FUERZA y en FRECUENCIA a la vez (exp0 v4; DESIGN.md, 18).

Celdas = estratos de P_item x bins de NLF de la solución. Cada celda tiene una cuota proporcional
a la tabla cruzada de los ítems de Bowden cubiertos.
(A) Como hay pocas soluciones frecuentes, una solución puede dar hasta `max_por_solucion` ítems con
    tríadas distintas.
(C) Cada ítem lleva un `peso` = (proporción buscada de su celda) / (proporción lograda), para
    corregir al entrenar si alguna celda se queda corta (si todas se llenan, los pesos valen 1).
La v3 (`generar_items_estratos.py`) no se toca, para que siga siendo reproducible.

Es el generador de los ítems que se usan (items_en_v4.csv e items_es_v4.csv).
Ejemplo de cuotas: con 2000 ítems y la tabla de Bowden (5 estratos de P × 3 bins de NLF), si en Bowden el 4 % de los
ítems cae en la celda (P más alta, solución más frecuente), esa celda recibe ≈ 80 ítems generados.
Ojo (diagnóstico del Exp. 5): la regla hace que la solución sea un asociado hacia adelante de las tres pistas, a menudo
débil; un modelo que aprende de estos ítems aprende también esa preferencia, que no tienen los ítems de Bowden.
"""
import numpy as np
import pandas as pd
from .diagnosticar_item import diagnosticar_item
from .generar_items_estratos import _tripletas
from .nlf import nlf


def _cuotas(proporciones, n_items):
    """Reparte n_items según las proporciones, con el método del mayor residuo (suman n_items)."""
    p = np.asarray(proporciones, dtype=float)
    p = p / p.sum()                                          # proporción de cada celda
    base = np.floor(p * n_items).astype(int)                 # parte entera de la cuota
    resto = n_items - base.sum()                             # lo que falta para llegar a n_items
    orden = np.argsort(-(p * n_items - base), axis=None)[:resto]   # las celdas con mayor parte decimal
    base.flat[orden] += 1                                    # reciben una unidad más
    return base


def generar_items_conjunto(fuerza, entrantes, n_items, semilla, cortes_P, cortes_nlf, proporciones, filtro,
                           n_min=3, n_max=100, excluir=frozenset(), max_por_solucion=4, max_intentos=200):
    """cortes_P: límites internos de P (los estratos empiezan en filtro['P_min']).
    cortes_nlf: límites internos de NLF (los bins van de filtro['nlf_min'] a filtro['nlf_max']).
    proporciones: matriz (estratos de P x bins de NLF), p. ej. la tabla cruzada de Bowden.
    Orden de llenado: estratos de P de arriba abajo y, dentro de cada uno, bins de NLF del más
    frecuente al más raro (los escasos primero). En cada celda se dan pasadas sobre las soluciones
    elegibles en orden aleatorio; en cada pasada una solución aporta a lo sumo una tríada nueva.
    Devuelve (tabla con columnas estrato, bin_nlf y peso; conteos; matriz de cuotas; matriz lograda).
    """
    rng = np.random.default_rng(semilla)
    limP = [filtro["P_min"], *cortes_P, np.inf]              # límites de los estratos de fuerza
    limN = [filtro["nlf_min"], *cortes_nlf, filtro["nlf_max"]]   # límites de los bins de frecuencia
    nP, nN = len(limP) - 1, len(limN) - 1
    cuota = _cuotas(proporciones, n_items)                   # cuántos ítems quiere cada celda
    assert cuota.shape == (nP, nN), "proporciones debe ser (estratos de P x bins de NLF)"

    def pistas_de(w):
        return sorted(c for c in entrantes[w] if c.isalpha() and c != w and c not in excluir)

    # 1. soluciones candidatas: regla de comRAT-G (n_min..n_max pistas) y NLF dentro del rango de Bowden
    candidatas = []
    for w in sorted(entrantes):
        if w.isalpha() and w not in excluir and n_min <= len(pistas_de(w)) <= n_max:
            v = nlf(w, filtro["idioma"])
            if filtro["nlf_min"] <= v <= filtro["nlf_max"]:   # nan no pasa
                candidatas.append((w, v))
    pistas = {w: pistas_de(w) for w, _ in candidatas}
    fuerzas = {w: np.array([fuerza[c][w] for c in pistas[w]]) for w in pistas}   # P(w | c) de cada pista posible
    bin_de = {w: min(int(np.searchsorted(limN, v, side="right")) - 1, nN - 1) for w, v in candidatas}   # bin de NLF
    p_max = {w: np.sort(f)[-3:].mean() for w, f in fuerzas.items()}   # la tríada más fuerte posible de w
    p_min = {w: np.sort(f)[:3].mean() for w, f in fuerzas.items()}    # la más débil posible

    usos = {w: 0 for w in pistas}            # cuántos ítems lleva cada solución
    tomadas = {w: set() for w in pistas}     # tríadas ya usadas por solución
    filas, logrado = [], np.zeros((nP, nN), dtype=int)
    # 2. se llenan las celdas: estratos de P de arriba abajo (los fuertes son escasos), bins de NLF en orden
    for k in reversed(range(nP)):
        lo, hi = limP[k], limP[k + 1]
        for j in range(nN):
            # soluciones de este bin de frecuencia que tienen alguna tríada posible dentro del estrato
            elegibles = [w for w in pistas if bin_de[w] == j and p_max[w] >= lo and p_min[w] < hi]
            avance = True
            while logrado[k, j] < cuota[k, j] and avance:   # pasadas mientras falten ítems y se avance
                avance = False
                for i in rng.permutation(len(elegibles)):   # soluciones en orden aleatorio
                    if logrado[k, j] == cuota[k, j]:
                        break
                    w = elegibles[i]
                    if usos[w] >= max_por_solucion:          # (A) a lo sumo 4 ítems por solución
                        continue
                    tri = _tripletas(len(pistas[w]))         # todas las tríadas de pistas posibles de w
                    P = fuerzas[w][tri].mean(axis=1)         # P_item de cada tríada
                    dentro = [t for t in np.flatnonzero((P >= lo) & (P < hi)) if t not in tomadas[w]]
                    for t in rng.permutation(dentro)[:max_intentos]:   # tríadas del estrato, al azar
                        c1, c2, c3 = (pistas[w][x] for x in tri[t])
                        d = diagnosticar_item(c1, c2, c3, w, fuerza, entrantes)
                        tomadas[w].add(int(t))
                        if d["n_alternativas"] <= filtro["max_alternativas"]:   # (c) poca ambigüedad
                            filas.append(dict(pista1=c1, pista2=c2, pista3=c3, solucion=w,
                                              n_pistas_posibles=len(pistas[w]), estrato=k + 1, bin_nlf=j + 1, **d))
                            usos[w] += 1
                            logrado[k, j] += 1
                            avance = True
                            break                             # una tríada nueva por solución y pasada
    tabla = pd.DataFrame(filas)
    # (C) pesos: proporción buscada / proporción lograda de cada celda, normalizados a media 1
    buscada = cuota / cuota.sum()
    lograda = logrado / max(logrado.sum(), 1)
    peso_celda = np.divide(buscada, lograda, out=np.zeros_like(buscada), where=lograda > 0)
    tabla["peso"] = [peso_celda[e - 1, b - 1] for e, b in zip(tabla.estrato, tabla.bin_nlf)]
    tabla["peso"] /= tabla["peso"].mean()
    conteos = dict(candidatas=len(pistas), items=len(tabla), soluciones_distintas=tabla.solucion.nunique(),
                   celdas_cortas=int((logrado < cuota).sum()), faltan=int((cuota - logrado).clip(min=0).sum()),
                   celdas_vacias_con_cuota=int(((logrado == 0) & (cuota > 0)).sum()))
    return tabla, conteos, cuota, logrado
