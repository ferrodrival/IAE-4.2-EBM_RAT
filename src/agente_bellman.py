"""Planificador de Bellman sobre la creencia n (E10): el óptimo de RECOMPENSA, el contraste teórico.

Recompensa (E19): +1 si la respuesta es la solución, -c por sondeo; presupuesto T.
En un estado n sin acierto todavía:
    parar:        0 (adivinar; bajo el modelo del agente la solución no se ha visto, así que vale 0)
    sondear(i):   -c + h_i(n) p_i(n) + (1 - h_i(n)) V_{k-1}(n + e_i)
    V_k(n) = max(parar, sondear(0..2)),  con V_0 = 0 y V = 0 si n1+n2+n3 = T.
`horizonte` = k pasos de anticipación: T (o None) es el óptimo exacto; 1 es el miope, que es con el
que debe coincidir EFE-h1 cuando beta -> infinito (Da Costa et al., 2023).
Empates: se prefiere sondear la pista de menor índice sobre las demás y sondear sobre parar.

Ejemplo (creencia sin ruido, c = 0.04): en n = (0, 0, 0), h ≈ (0.077, 0.085, 0.079) y p ≈ (0.62, 0.50, 0.54).
Sondear la pista 1 paga −0.04 y gana 0.077 · 0.62 ≈ 0.048 de inmediato, más lo que valga seguir si falla;
V(0, 0, 0) = 0.044 > 0, así que conviene empezar a buscar.
"""
from functools import lru_cache


class BellmanBusqueda:
    ACCIONES = (0, 1, 2, "parar")

    def __init__(self, modelo, T, c, horizonte=None):
        self.m, self.T, self.c = modelo, T, c
        self.horizonte = T if horizonte is None else horizonte
        self._V = lru_cache(maxsize=None)(self._valor)     # V_k(n) se calcula una sola vez por (n, k)

    def q(self, n, a, k=None):
        """Valor esperado de la acción a en n con k pasos de anticipación.

        Entrada: n (sondeos por pista), a (0, 1, 2 o "parar"), k (pasos que mira hacia adelante; por omisión T o 1).
        Salida:  Q(n, a) en unidades de recompensa (+1 por acertar, −c por sondeo)."""
        k = self.horizonte if k is None else k
        if a == "parar":
            return 0.0                                     # rendirse: bajo la creencia, la solución no está vista
        h, p = self.m.h[n, a], self.m.p[n, a]
        siguiente = tuple(x + (j == a) for j, x in enumerate(n))    # n + e_a
        # −c (el sondeo) + h·p (acierto ahora: +1 con prob. h·p) + (1 − h)·V_{k−1}(n + e_a) (sigue sin acierto)
        # Con t = 1 y no solución (h·(1 − p)) el episodio termina sin premio: aporta 0.
        return -self.c + h * p + (1 - h) * (self._V(siguiente, k - 1) if k > 1 else 0.0)

    def _valor(self, n, k):
        if sum(n) >= self.T or k <= 0:                     # sin presupuesto o sin pasos de anticipación
            return 0.0
        return max(self.q(n, a, k) for a in self.ACCIONES)  # V_k(n) = max_a q(n, a)

    def actuar(self, n):
        valores = [self.q(n, a) for a in self.ACCIONES]
        # el mayor valor; en empate gana el índice menor (−j): pista 1 antes que 2 y 3, y sondear antes que parar
        return self.ACCIONES[max(range(4), key=lambda j: (valores[j], -j))]
