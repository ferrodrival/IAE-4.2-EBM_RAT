"""Agente de inferencia activa con horizonte 1 (EFE-h1): E5 a E8 del glosario.

Resultados posibles de una acción (un mismo espacio para todas, así la normalización de C no
cambia la elección):  acierto (t = 1 y es la solución), fallo (t = 1 y no lo es), sigue (t = 0)
y rendirse.  Recompensa de cada resultado (E19): R = 1 - c, -c, -c y 0.
Preferencias (E5, decidido el 19/11):  ln C_beta(o) = beta R(o) - ln Z.
Para sondear(i) en n:  Q(o) = (h p, h (1 - p), 1 - h) con h = h_i(n), p = p_i(n);  parar: rendirse.
    G(a) = -E_Q[ln C_beta(o)] - IG(a)                         (E6, forma IGPV)
    IG(a) = H[Q(o | a)] - ambigüedad = H[Q(o | a)]            (E7; recuperación determinista: ambigüedad 0)
    P(a) = softmax(-precision G(a)), con precision = 1024     (E8; como Paul et al.)
Con beta -> infinito, G / beta -> -E[R]: el agente elige como el Bellman MIOPE (horizonte 1).
`epistemico=False` quita IG: es la ablación de H.4.

Ejemplo (n = (0, 0, 0), β = 1, c = 0.04): sondear la pista 1 tiene Q(o) = (0.048, 0.030, 0.923);
riesgo −β E[R] = −0.008 y ganancia de información H[Q] = 0.323, así que G = −0.331; parar tiene G = 0.
La información pesa ~40 veces más que la recompensa: por eso con β baja la EFE casi nunca se rinde.
"""
import numpy as np


def entropia(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]                                           # 0 · ln 0 = 0
    return float(-(p * np.log(p)).sum())                   # H[p] = −Σ p ln p (en nats)


class AgenteEFE:
    ACCIONES = (0, 1, 2, "parar")

    def __init__(self, modelo, T, c, beta, precision=1024.0, epistemico=True, rng=None):
        self.m, self.T, self.c, self.beta = modelo, T, c, beta
        self.precision, self.epistemico = precision, epistemico
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def resultados(self, n, a):
        """(probabilidades, recompensas) de los resultados de la acción a en n.

        Ejemplo: en (0,0,0), sondear la pista 1 -> ([0.048, 0.030, 0.923], [0.96, −0.04, −0.04])."""
        if a == "parar":
            return np.array([1.0]), np.array([0.0])        # rendirse es seguro: un solo resultado, R = 0
        h, p = self.m.h[n, a], self.m.p[n, a]
        # Q(o | n, a) sobre (acierto, fallo, sigue) y sus recompensas
        return np.array([h * p, h * (1 - p), 1 - h]), np.array([1 - self.c, -self.c, -self.c])

    def G(self, n, a):
        prob, R = self.resultados(n, a)
        pragmatico = -self.beta * float(prob @ R)          # -E[ln C_beta] sin la constante ln Z
        ig = entropia(prob) if self.epistemico else 0.0    # ganancia de información = H[Q(o | a)]
        return pragmatico - ig                             # G = riesgo − información (menor G = mejor)

    def probabilidades(self, n):
        g = np.array([self.G(n, a) for a in self.ACCIONES])
        x = -self.precision * (g - g.min())                # restar el mínimo evita desbordes en exp
        e = np.exp(x)
        return e / e.sum()                                 # P(a) = softmax(−γ G), γ = 1024

    def actuar(self, n):
        """Con precisión 1024 es casi determinista; empates exactos: la de menor índice."""
        g = [self.G(n, a) for a in self.ACCIONES]
        if np.isinf(self.precision):
            return self.ACCIONES[int(np.argmin(g))]
        p = self.probabilidades(n)
        return self.ACCIONES[int(self.rng.choice(4, p=p))]   # se muestrea la acción de P(a)

    def actuar_determinista(self, n):
        """La acción de menor G (para comparar decisiones con Bellman, M2)."""
        g = [self.G(n, a) for a in self.ACCIONES]
        return self.ACCIONES[min(range(4), key=lambda j: (round(g[j], 12), j))]
