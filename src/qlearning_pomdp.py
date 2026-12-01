"""Q-learning tabular en el POMDP explícito del RAT (28/11/2026, para la parte 1 del notebook del Exp. 5).

Es el contraste "sin modelo" dentro del mismo POMDP: el agente no usa la creencia q(s | n) ni la predictiva Q(o | n, a);
aprende Q(n, a) solo jugando episodios. Cada episodio sortea un estado oculto s ~ D (un ítem de entrenamiento) y el
modelo generativo (A y B) devuelve las observaciones, como en ModeloGenerativoRAT.muestrear.

    estado n = (n1, n2, n3)       acciones: sondear la pista 1, 2 o 3, o parar
    recompensa R(o) = (1 − c, −c, −c, 0) para (acierto, fallo, sigue, rendirse)      (la misma que usa la EFE)
    Q(n, a) ← Q(n, a) + α [r + max_a' Q(n', a') − Q(n, a)]       (γ = 1; tras acierto, fallo o parar: r solo)
    α = 1 / visitas de (n, a); exploración ε-greedy de 0.3 a 0.02; Q empieza en 0.

Lo que se encontró al probarlo (28/11, inglés, semilla 0), contra Bellman, que sí usa el modelo:
  - Bellman: Q(0,0,0, sondear) ≈ 0.043 y retorno real 0.045 por ítem (comprobado jugando 100,000 episodios).
  - Q-learning (100,000 episodios): sobreestima Q(0,0,0) unas 4 veces (≈ 0.17; el máximo de estimaciones ruidosas se
    acumula en los 10 pasos) y su política rinde 0.015 por ítem.
  - Con α fijo = 0.05 o con Double Q-learning (doble=True) subestima y aprende a rendirse (retorno 0).
  La ganancia de sondear (~0.04 por ítem) es muy chica frente al ruido de un episodio (±1): es la misma dificultad
  del Q-learning lineal del Exp. 1. No cambia ningún resultado de los experimentos.
"""
import numpy as np

ACCIONES = (0, 1, 2, "parar")


class QLearningPOMDP:
    def __init__(self, modelo, T, c, doble=False, rng=None):
        """modelo: ModeloGenerativoRAT (de él solo se usan K, Q y N para generar episodios).
        doble: Double Q-learning (van Hasselt, 2010): una tabla elige la mejor acción y la otra la evalúa."""
        self.m, self.T, self.c, self.doble = modelo, T, c, doble
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.tablas, self.visitas = ({}, {}), ({}, {})
        self.curva = []

    def permitidas(self, n):
        return ACCIONES if sum(n) < self.T else ("parar",)

    def q(self, n, a):
        """Q(n, a) aprendido (con doble=True, el promedio de las dos tablas)."""
        if not self.doble:
            return self.tablas[0].get((n, a), 0.0)
        return 0.5 * (self.tablas[0].get((n, a), 0.0) + self.tablas[1].get((n, a), 0.0))

    def valores(self, n):
        return {a: self.q(n, a) for a in self.permitidas(n)}

    def actuar(self, n, epsilon=0.0):
        acc = self.permitidas(n)
        if epsilon > 0 and self.rng.random() < epsilon:
            return acc[self.rng.integers(len(acc))]
        v = [self.q(n, a) for a in acc]
        return acc[int(np.argmax(v))]                      # empate: la primera

    def paso(self, j, n, a):
        """El modelo generativo para el ítem j: (recompensa, n siguiente o None si termina)."""
        if a == "parar":
            return 0.0, None
        if self.m.K[j, a] == n[a] + 1:                     # aparece la primera palabra que pasa la prueba
            return (1 - self.c if self.m.Q[j, a] == 1 else -self.c), None
        return -self.c, tuple(x + (i == a) for i, x in enumerate(n))

    def entrenar(self, episodios=50000, eps_inicial=0.3, eps_final=0.02, bloque=None):
        """Juega `episodios` episodios con s ~ D. Guarda en self.curva la recompensa media de cada bloque."""
        bloque = bloque or max(episodios // 25, 1)
        suma = 0.0
        for e in range(episodios):
            eps = eps_inicial + (eps_final - eps_inicial) * e / max(episodios - 1, 1)
            j = int(self.rng.integers(self.m.N))           # s ~ D (uniforme sobre los ítems de entrenamiento)
            n, total = (0, 0, 0), 0.0
            while n is not None:
                a = self.actuar(n, eps)
                r, n2 = self.paso(j, n, a)
                k = int(self.rng.integers(2)) if self.doble else 0
                A, B, vis = self.tablas[k], self.tablas[1 - k] if self.doble else self.tablas[0], self.visitas[k]
                if n2 is None:
                    objetivo = r
                else:
                    acc = self.permitidas(n2)
                    mejor = acc[int(np.argmax([A.get((n2, b), 0.0) for b in acc]))]   # A elige
                    objetivo = r + B.get((n2, mejor), 0.0)                             # B evalúa (sin doble: A)
                vis[n, a] = vis.get((n, a), 0) + 1
                A[n, a] = A.get((n, a), 0.0) + (objetivo - A.get((n, a), 0.0)) / vis[n, a]
                total += r
                n = n2
            suma += total
            if (e + 1) % bloque == 0:
                self.curva.append(dict(episodios=e + 1, recompensa=suma / bloque))
                suma = 0.0
        return self


def retorno_real(modelo, politica, T, c, episodios=20000, semilla=1):
    """Recompensa media por ítem de una política, jugando episodios con el modelo generativo (s ~ D)."""
    ev = QLearningPOMDP(modelo, T, c)
    rng, total = np.random.default_rng(semilla), 0.0
    for _ in range(episodios):
        j, n = int(rng.integers(modelo.N)), (0, 0, 0)
        while n is not None:
            a = "parar" if sum(n) >= T else politica(n)
            r, n = ev.paso(j, n, a)
            total += r
    return total / episodios
