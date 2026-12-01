"""Ítems del RAT con la regla de comRAT-G, muestreados por ESTRATOS de fuerza (decisión 11 de DESIGN.md).

Por qué: con tríadas al azar, los ítems generados salen con un tercio de la fuerza de los de Bowden,
y Q-learning se entrenaría con una distribución distinta de la de prueba. Aquí se fija una cuota
igual por estrato, con los estratos cortados en los quintiles de P_item de Bowden.
"""
from functools import lru_cache
from itertools import combinations
import numpy as np
import pandas as pd
from .diagnosticar_item import diagnosticar_item
from .nlf import nlf


@lru_cache(maxsize=None)
def _tripletas(n):
    """Todas las tríadas de índices 0..n-1 (n <= 100 -> a lo sumo 161,700 filas)."""
    return np.array(list(combinations(range(n), 3)), dtype=np.int16)


def generar_items_estratos(fuerza, entrantes, n_items, semilla, cortes, filtro, n_min=3, n_max=100,
                           excluir=frozenset(), max_intentos=200):
    """Misma regla que `generar_items` (solución con n_min..n_max pistas; P(w|c) = fuerza de SWOW;
    P_item = promedio de las tres) y mismos filtros (a) NLF, (b) P_item >= P_min y (c) alternativas.

    cortes: límites INTERNOS de los estratos (p. ej., los quintiles 20, 40, 60 y 80 de Bowden).
            Los estratos son [P_min, c1), [c1, c2), ..., [c_k, inf); cada uno recibe n_items / (k+1).
    Procedimiento: los estratos se llenan de arriba abajo (los ítems fuertes son los escasos); en cada
    uno, las soluciones elegibles se recorren en orden aleatorio y, para cada solución, se calculan
    las P de TODAS sus tríadas y se prueban al azar las que caen en el estrato, hasta `max_intentos`,
    hasta que una pase (c). Cada solución se usa una sola vez.
    Devuelve (tabla de ítems con columna 'estrato', conteos). Falla si un estrato no se llena.
    """
    rng = np.random.default_rng(semilla)
    limites = [filtro["P_min"], *cortes, np.inf]
    n_estratos = len(limites) - 1
    if n_items % n_estratos:
        raise ValueError(f"n_items = {n_items} no se reparte en {n_estratos} estratos iguales")
    cuota = n_items // n_estratos

    def pistas_de(w):
        return sorted(c for c in entrantes[w] if c.isalpha() and c != w and c not in excluir)

    candidatas = sorted(w for w in entrantes
                        if w.isalpha() and w not in excluir and n_min <= len(pistas_de(w)) <= n_max
                        and filtro["nlf_min"] <= nlf(w, filtro["idioma"]) <= filtro["nlf_max"])
    pistas = {w: pistas_de(w) for w in candidatas}
    fuerzas = {w: np.array([fuerza[c][w] for c in pistas[w]]) for w in candidatas}
    p_max = {w: np.sort(f)[-3:].mean() for w, f in fuerzas.items()}   # la tríada más fuerte posible
    p_min = {w: np.sort(f)[:3].mean() for w, f in fuerzas.items()}    # la más débil posible

    usadas, filas = set(), []
    conteos = dict(candidatas=len(candidatas), cuota_por_estrato=cuota)
    for k in reversed(range(n_estratos)):
        lo, hi = limites[k], limites[k + 1]
        elegibles = [w for w in candidatas if w not in usadas and p_max[w] >= lo and p_min[w] < hi]
        conteos[f"estrato{k + 1}_elegibles"] = len(elegibles)
        logrados = 0
        for i in rng.permutation(len(elegibles)):
            if logrados == cuota:
                break
            w = elegibles[i]
            tri = _tripletas(len(pistas[w]))
            P = fuerzas[w][tri].mean(axis=1)
            dentro = np.flatnonzero((P >= lo) & (P < hi))
            for j in rng.permutation(dentro)[:max_intentos]:
                c1, c2, c3 = (pistas[w][t] for t in tri[j])
                d = diagnosticar_item(c1, c2, c3, w, fuerza, entrantes)
                if d["n_alternativas"] <= filtro["max_alternativas"]:
                    filas.append(dict(pista1=c1, pista2=c2, pista3=c3, solucion=w, n_pistas_posibles=len(pistas[w]),
                                      estrato=k + 1, **d))
                    usadas.add(w)
                    logrados += 1
                    break
        conteos[f"estrato{k + 1}_items"] = logrados
        if logrados < cuota:
            raise ValueError(f"El estrato {k + 1} [{lo:.4f}, {hi:.4f}) solo logró {logrados} de {cuota} ítems ({conteos})")
    tabla = pd.DataFrame(filas).sort_values("estrato", kind="stable").reset_index(drop=True)
    return tabla, conteos
