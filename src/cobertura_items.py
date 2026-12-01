"""Cobertura de ítems del RAT en un grafo de SWOW: cuántas pistas están enlazadas con la solución.

Para qué: un ítem solo se puede resolver con la prueba de Schatz si la solución está enlazada (en algún sentido) con
las tres pistas en la red. Esta función mide eso para cada ítem; con SWOW-EN R123 quedan "cubiertos" 101 de los 144
ítems de Bowden, y los cubiertos resultan algo más fáciles para las personas (el sesgo de cobertura del exp0).

Entrada:  fuerza[c][r] y una tabla con pista1, pista2, pista3 y solucion (puede traer alternativas "a/b").
Salida:   la misma tabla con n_cualquier, n_adelante, n_atras, fuerza_media_adelante, solucion_usada y cubierto.
Ejemplo:  cottage/swiss/cake -> cheese (SWOW-EN R123): cottage y swiss producen cheese (n_adelante = 2), cake no;
          cheese produce dos de las pistas, entre ellas cake (n_atras = 2). Las tres quedan enlazadas en algún
          sentido (n_cualquier = 3), así que está cubierto.
"""
import pandas as pd


def cobertura_items(fuerza, items):
    """Para cada ítem (columnas pista1, pista2, pista3, solucion; la solución puede ser "a/b")
    cuenta, con la mejor solución válida:
      n_cualquier: pistas con enlace c->s o s->c   (la prueba de Schatz et al., 2022; ec. E18)
      n_adelante:  pistas con enlace c->s          (la dirección en que propaga la activación)
      n_atras:     pistas con enlace s->c
      fuerza_media_adelante: promedio de p(s | c) sobre las tres pistas (0 si no hay enlace)
    cubierto = (n_cualquier == 3).
    """
    filas = []
    for _, it in items.iterrows():
        pistas = [it["pista1"].lower(), it["pista2"].lower(), it["pista3"].lower()]
        mejor = None
        for s in [x.strip().lower() for x in str(it["solucion"]).split("/")]:   # cada solución aceptada
            adelante = [fuerza.get(c, {}).get(s, 0.0) for c in pistas]         # P(s | c): la pista produce s
            atras = [fuerza.get(s, {}).get(c, 0.0) for c in pistas]            # P(c | s): s produce la pista
            fila = dict(solucion_usada=s,
                        n_cualquier=sum((a > 0) or (b > 0) for a, b in zip(adelante, atras)),   # enlace en algún sentido
                        n_adelante=sum(a > 0 for a in adelante),
                        n_atras=sum(b > 0 for b in atras),
                        fuerza_media_adelante=sum(adelante) / 3)
            # se queda la solución alternativa con más enlaces (primero en cualquier sentido, luego hacia adelante)
            if mejor is None or (fila["n_cualquier"], fila["n_adelante"]) > (mejor["n_cualquier"], mejor["n_adelante"]):
                mejor = fila
        filas.append(mejor)
    out = pd.concat([items.reset_index(drop=True), pd.DataFrame(filas)], axis=1)
    out["cubierto"] = out["n_cualquier"] == 3                                   # las tres pistas enlazadas
    return out
