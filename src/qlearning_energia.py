"""Q-learning lineal en el 5b del Exp. 5 (27/11/2026): el RL sin modelo con las preferencias que da la energía.

Es el mismo agente que el de metáforas del Exp. 2 (src/metaforas.QLearningMetafora), con tres listas en el RAT:
    sondear(i): φ = [1, n_i/T, Σn/T, f, (ln(f + 1e-4) + 5)/5, v/3]    f = fuerza del siguiente asociado de la pista i
    parar:      φ = [1, Σn/T, v/3]
    Q(n, v, a) = w · φ;   δ = r + max_a' Q(n', v', a') − Q(n, v, a);   w ← w + α δ φ
Recompensa (la misma que optimizan Bellman y la EFE en 5b): r = U(v') − U(v) − c al sondear y 0 al parar, con
v' = máx(v, o) y U(nivel) = u medio del nivel según la energía. No usa la creencia P(o | n, v, i): aprende solo de los
episodios con los ítems (o pares) de ENTRENAMIENTO, 3 épocas, α = 0.01, ε de 0.3 a 0.02 (como en el Exp. 2).
"""
import numpy as np

from .ebm_rat import EntornoRATEnergia
from .metaforas import QLearningMetafora, entrenar_ql_metafora

ACCIONES_RAT = (0, 1, 2, "parar")


class EntornoRATEnergiaQL(EntornoRATEnergia):
    """El entorno de 5b más lo único extra que observa Q-learning: la fuerza del siguiente asociado de cada pista."""

    def fuerza_siguiente(self, i):
        lista = self.listas[i]
        return float(self.fuerza[self.pistas[i]][lista[self.n[i]]]) if self.n[i] < len(lista) else 0.0

    def __init__(self, pistas, soluciones, fuerza, T, lp_item, pos_vocab, pos_cand, util):
        super().__init__(pistas, soluciones, fuerza, T, lp_item, pos_vocab, pos_cand, util)
        self.fuerza = fuerza


class QLearningEnergia(QLearningMetafora):
    """QLearningMetafora con las tres pistas del RAT como acciones de sondeo."""

    def permitidas(self, n):
        return ACCIONES_RAT if sum(n) < self.T else ("parar",)


def jugar_ql(agente, ent):
    """Un episodio sin aprendizaje (ε = 0): sondea mientras Q(sondear) > Q(parar) y quede presupuesto."""
    while sum(ent.n) < agente.T:
        a = agente.actuar(tuple(ent.n), ent.v, ent)
        if a == "parar":
            break
        ent.secuencia.append(a)
        ent.sondear(a)
    return ent


def entrenar_ql(agente, items, crear_entorno, U, epocas, rng):
    """Entrena con la recompensa incremental U(v') − U(v) − c (la función del Exp. 2, sin cambios)."""
    return entrenar_ql_metafora(agente, items, crear_entorno, U, epocas, rng)


def pesos_legibles(agente):
    """Los 9 pesos con su nombre, para imprimir qué aprendió."""
    nombres = ["sondear: 1", "sondear: n_i/T", "sondear: Σn/T", "sondear: f", "sondear: ln f", "sondear: v/3",
               "parar: 1", "parar: Σn/T", "parar: v/3"]
    return dict(zip(nombres, np.round(agente.w, 4)))
