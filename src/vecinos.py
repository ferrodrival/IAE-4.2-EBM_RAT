"""Vecinos de una palabra en cualquier sentido (salida o entrada).

Para qué: la prueba de Schatz et al. (2022) pregunta si una palabra está enlazada con cada pista "en cualquier
sentido": la pista la produce (c -> w) o ella produce a la pista (w -> c). Esta función junta los dos sentidos.

Entrada:  palabra (str); fuerza[c][r] = P(r | c) (salidas, de leer_swow); entrantes[r][c] = P(r | c) (entradas,
          de invertir_grafo).
Salida:   el conjunto de palabras enlazadas con `palabra`.
Ejemplo:  vecinos("cheese", ...) contiene "cottage", "swiss" y "cake" (las tres pistas de ese ítem), por eso
          "cheese" pasa la prueba de ese ítem.
"""


def vecinos(palabra, fuerza, entrantes):
    """Conjunto de palabras enlazadas con `palabra` en cualquier sentido."""
    # set(fuerza[palabra]): lo que `palabra` produce como respuesta (palabra -> r)
    # set(entrantes[palabra]): las pistas que producen `palabra` (c -> palabra)
    # .get(..., {}) evita un error si la palabra no aparece en uno de los dos sentidos
    return set(fuerza.get(palabra, {})) | set(entrantes.get(palabra, {}))
