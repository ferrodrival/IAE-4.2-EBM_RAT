"""Diagnósticos de un ítem del RAT en un grafo de SWOW (se aplican igual a Bowden y a los generados).

Para qué: describir cada ítem con los mismos números para poder igualar los generados con los de Bowden (fuerza y
ambigüedad) y para filtrar los generados (P_item mínima, pocas alternativas).
Ejemplo:  cottage/swiss/cake -> cheese en SWOW-EN R123: P = (0.14, 0.19, 0) (cake no produce cheese), P_item = 0.11;
          ninguna otra palabra se enlaza con las tres pistas (n_alternativas = 0: la solución es única en la red) y un
          par de pistas está enlazado entre sí (enlaces_entre_pistas = 1).
"""
import numpy as np
from .vecinos import vecinos


def diagnosticar_item(c1, c2, c3, w, fuerza, entrantes):
    """Devuelve:
      P1, P2, P3: p(w | c_i), la fuerza pista -> solución (0 si no hay enlace hacia adelante);
      P_item: su promedio (la probabilidad de comRAT-G, ec. E17);
      n_alternativas: otras palabras enlazadas en cualquier sentido con las tres pistas
                      (0 = solución única en la red);
      enlaces_entre_pistas: pares de pistas enlazados entre sí (0 a 3).
    """
    P = [fuerza.get(c, {}).get(w, 0.0) for c in (c1, c2, c3)]       # fuerza de cada pista hacia la solución
    V = {c: vecinos(c, fuerza, entrantes) for c in (c1, c2, c3)}     # vecinos de cada pista (ambos sentidos)
    comunes = V[c1] & V[c2] & V[c3]                                  # palabras que pasarían la prueba de Schatz
    enlaces = sum(1 for a, b in ((c1, c2), (c1, c3), (c2, c3)) if b in V[a])   # pistas enlazadas entre sí
    return dict(P1=P[0], P2=P[1], P3=P[2], P_item=float(np.mean(P)),
                n_alternativas=len(comunes - {w, c1, c2, c3}), enlaces_entre_pistas=enlaces)
