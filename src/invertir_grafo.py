"""Grafo invertido: para cada respuesta r, qué pistas c la producen y con qué fuerza.

Para qué: SWOW viene ordenado por pista (c -> lista de respuestas). Para generar ítems con la regla de comRAT-G hace
falta lo contrario: dada una posible solución w, ¿qué pistas la producen? (las candidatas a pista de un ítem).
También lo usa `vecinos` para el sentido de entrada.

Entrada:  fuerza[c][r] = P(r | c).
Salida:   entrantes[r][c] = P(r | c) (el mismo número, guardado al revés).
Ejemplo:  entrantes["cheese"] incluye {"cottage": 0.14, "swiss": 0.19, ...}: las pistas que llevan a cheese y su
          fuerza (de SWOW-EN R123). "cake" no aparece: cake no produce cheese (el enlace va al revés, cheese -> cake).
"""


def invertir_grafo(fuerza):
    """entrantes[r][c] = p(r | c). Sirve para saber qué pistas llevan a una palabra (comRAT-G)."""
    entrantes = {}
    for c, fila in fuerza.items():                    # cada pista c con sus respuestas
        for r, p in fila.items():                     # cada respuesta r con su fuerza P(r | c)
            entrantes.setdefault(r, {})[c] = p        # se anota "c lleva a r con fuerza p" en la fila de r
    return entrantes
