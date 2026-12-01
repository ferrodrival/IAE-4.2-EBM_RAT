"""EFE-DP: la energía libre esperada de varios pasos, calculada hacia atrás sobre la creencia n
(E9; la DPEFE de Paul et al., 2024, validada en B1, con el término epistémico repuesto).

Para cada estado n (sin acierto todavía) y acción a, con k pasos de anticipación:
    G_k(n, a) = G_1(n, a) + P(sigue | n, a) * sum_a' q_{k-1}(a' | n') G_{k-1}(n', a')
    q_{k-1}(. | n') = softmax(-precision_plan * G_{k-1}(n', .))      (Paul et al.: precision_plan = 1)
donde G_1 es la de EFE-h1 (pragmático + epistémico), n' = n + e_a y solo se sigue si el sondeo
no dio t = 1 (si da t = 1 o se para, el episodio termina y no hay más G). En n con n1+n2+n3 = T
solo se puede parar. Se elige con softmax(-precision * G), precision = 1024 (decisión 13).
Con beta -> infinito, G crece como beta y la softmax de la recursión se vuelve un máximo: EFE-DP
coincide con el Bellman de horizonte T.

Diferencia con Bellman: Bellman suma el valor de la MEJOR acción futura (max); EFE-DP suma el promedio de las G futuras
pesado por una softmax con precisión 1 (el agente se imagina eligiendo con algo de azar). Como en cada paso futuro la
información vuelve a restar, sondear acumula G negativa y la EFE-DP persiste aún más que EFE-h1.
"""
from functools import lru_cache
import numpy as np
from .agente_efe import AgenteEFE


class AgenteEFEDP(AgenteEFE):
    def __init__(self, modelo, T, c, beta, precision=1024.0, precision_plan=1.0, epistemico=True, rng=None):
        super().__init__(modelo, T, c, beta, precision, epistemico, rng)
        self.precision_plan = precision_plan
        self._Gk = lru_cache(maxsize=None)(self._G_k)     # G_k(n, a) se calcula una vez por (n, a, k)

    def G1(self, n, a):
        return AgenteEFE.G(self, n, a)                     # la G de un paso (riesgo − información)

    def _G_k(self, n, a, k):
        if a != "parar" and sum(n) >= self.T:
            return np.inf                                   # sin presupuesto no se puede sondear
        g = self.G1(n, a)
        if a == "parar" or k <= 1:
            return g                                       # parar termina; con k = 1 no se mira más allá
        n2 = tuple(x + (j == a) for j, x in enumerate(n))  # n' = n + e_a (solo si el sondeo no acertó)
        sigue = 1 - self.m.h[n, a]                         # P(sigue | n, a) = 1 − h_a(n)
        gs = np.array([self._Gk(n2, b, k - 1) for b in self.ACCIONES])   # G_{k−1}(n', a') de cada a'
        finitos = np.isfinite(gs)                          # quita las acciones imposibles (inf)
        x = -self.precision_plan * (gs[finitos] - gs[finitos].min())
        q = np.exp(x) / np.exp(x).sum()                    # q(a' | n') = softmax(−1 · G_{k−1})
        return g + sigue * float(q @ gs[finitos])          # G_k = G_1 + P(sigue) · E_q[G_{k−1}]

    def G(self, n, a):
        return self._Gk(n, a, self.T - sum(n) + 1)          # anticipa hasta agotar el presupuesto
