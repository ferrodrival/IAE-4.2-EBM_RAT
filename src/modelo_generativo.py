"""El modelo generativo del agente en el RAT escrito como POMDP explícito (D, A, B, C), 24/11/2026.

`ModeloCreencia` (pomdp_busqueda.py) guarda solo el resultado final: h_i(n) y p_i(n). Aquí se escriben las
piezas de las que salen, con la notación de inferencia activa (Friston et al., 2016; Sajid et al., 2021), y se
comprueba que dan exactamente lo mismo. No cambia ningún resultado: los agentes siguen usando ModeloCreencia.

ESTADO OCULTO s (lo que el agente no ve): cómo es el ítem que tiene enfrente, resumido en
    s = (k_1, k_2, k_3, q_1, q_2, q_3)
    k_i = lugar de la lista de la pista i donde aparece la PRIMERA palabra que pasa la prueba (T + 1 si no aparece)
    q_i = 1 si esa palabra es la solución, 0 si es otra palabra enlazada con las tres pistas (un falso positivo)
    Hay N valores posibles de s: uno por ítem de entrenamiento (con ruido, 10 sorteos por ítem).

ESTADO OBSERVADO n = (n_1, n_2, n_3): cuántas veces ha sondeado cada pista sin acierto. 286 estados con Σn ≤ 10.

ACCIONES a ∈ {sondear pista 1, sondear pista 2, sondear pista 3, parar (rendirse)}.

OBSERVACIONES o ∈ {acierto, fallo, sigue, rendirse}:
    acierto = la palabra pasa la prueba y es la solución; fallo = pasa la prueba y no lo es; sigue = no pasa.

D = P(s): el PRIOR. La distribución empírica de los ítems de entrenamiento: D(s) = 1 / N para cada uno.
A = P(o | s, n, a): la VEROSIMILITUD. Determinista: si k_a = n_a + 1 sale acierto (q_a = 1) o fallo (q_a = 0);
    si k_a > n_a + 1 sale sigue. (Si k_a ≤ n_a el ítem ya habría terminado: ese s ya no es posible en n.)
B = P(n' | n, a): las TRANSICIONES. Deterministas: sondear a con "sigue" lleva a n + e_a; acierto, fallo o
    parar terminan el episodio.
POSTERIOR q(s | n) ∝ D(s) · 1[k_i > n_i para toda i]: tras n sondeos sin acierto, solo quedan los ítems cuya
    primera palabra buena está más adelante. Es Bayes con verosimilitud 0/1; la constante es S(n).
PREDICTIVA Q(o | n, a) = Σ_s q(s | n) A(o | s, n, a) = (h p, h (1 − p), 1 − h): de aquí salen h_i(n) y p_i(n).
C_β(o) ∝ exp(β R(o)) con R = (1 − c, −c, −c, 0): las PREFERENCIAS a priori sobre resultados (Da Costa et al., 2023).
G(n, a) = −E_Q[ln C_β(o)] − H[Q(o | n, a)]: la energía libre esperada de un paso (la ambigüedad vale 0 porque A
    es determinista). La parte −ln Z de C_β es la misma para todas las acciones y se omite (como en agente_efe.py).

Correr:  python -m src.modelo_generativo     (imprime cada pieza con números y comprueba contra ModeloCreencia)
"""
import numpy as np

OBS = ("acierto", "fallo", "sigue", "rendirse")
ACCIONES = (0, 1, 2, "parar")


class ModeloGenerativoRAT:
    def __init__(self, K, Q, T, c):
        self.K, self.Q = np.asarray(K), np.asarray(Q)        # N x 3: un renglón por valor posible del estado oculto
        self.T, self.c, self.N = T, c, len(self.K)
        self.D = np.full(self.N, 1.0 / self.N)                 # prior: distribución empírica uniforme

    # ---------------------------------------------------------------- piezas del POMDP
    def A(self, n, a):
        """Verosimilitud: matriz N x 4 con P(o | s, n, a) para cada s (renglones de 0 y 1)."""
        out = np.zeros((self.N, 4))
        if a == "parar":
            out[:, 3] = 1.0
            return out
        llega = self.K[:, a] == n[a] + 1
        out[llega & (self.Q[:, a] == 1), 0] = 1.0              # acierto
        out[llega & (self.Q[:, a] == 0), 1] = 1.0              # fallo
        out[~llega, 2] = 1.0                                   # sigue
        return out

    def B(self, n, a, o):
        """Transición: el siguiente n (None si el episodio termina)."""
        if a == "parar" or OBS[o] in ("acierto", "fallo"):
            return None
        return tuple(x + (j == a) for j, x in enumerate(n))

    def posterior(self, n):
        """q(s | n) ∝ D(s) · 1[k > n]: los ítems compatibles con n sondeos sin acierto."""
        compatible = np.all(self.K > np.array(n), axis=1)
        q = self.D * compatible
        return q / q.sum() if q.sum() > 0 else q

    def predictiva(self, n, a):
        """Q(o | n, a) = Σ_s q(s | n) A(o | s, n, a)."""
        return self.posterior(n) @ self.A(n, a)

    def R(self):
        return np.array([1 - self.c, -self.c, -self.c, 0.0])

    def C(self, beta):
        """Preferencias normalizadas C_β(o) = exp(β R(o)) / Z sobre los cuatro resultados (β = inf: todo al acierto)."""
        if np.isinf(beta):
            return np.array([1.0, 0.0, 0.0, 0.0])
        x = np.exp(beta * (self.R() - self.R().max()))
        return x / x.sum()

    def G(self, n, a, beta, epistemico=True):
        """Energía libre esperada de un paso: riesgo (−β E[R]) menos ganancia de información H[Q(o)]."""
        Qo = self.predictiva(n, a)
        ig = -sum(p * np.log(p) for p in Qo if p > 0) if epistemico else 0.0
        return -beta * float(Qo @ self.R()) - ig, -beta * float(Qo @ self.R()), ig

    # ---------------------------------------------------------------- generar datos con el modelo
    def muestrear(self, politica, rng):
        """Genera un episodio con el modelo: sortea s ~ D, y en cada paso a = politica(n), o ~ A, n' = B.
        Devuelve (s, lista de (n, a, o)). Es lo que el agente "imagina" que puede pasar."""
        j = rng.choice(self.N, p=self.D)
        s, n, traza = (tuple(int(x) for x in self.K[j]), tuple(int(x) for x in self.Q[j])), (0, 0, 0), []
        while True:
            a = "parar" if sum(n) >= self.T else politica(n)
            o = int(np.argmax(self.A(n, a)[j]))
            traza.append((n, a, OBS[o]))
            n = self.B(n, a, o)
            if n is None:
                return s, traza


def _fmt(v):
    return "[" + ", ".join(f"{x:.4f}" for x in v) + "]"


def demostrar(K, Q, T, c, imprimir=print):
    """Imprime cada pieza del POMDP con números y comprueba que coincide con ModeloCreencia y AgenteEFE."""
    from .pomdp_busqueda import ModeloCreencia, estados
    from .agente_efe import AgenteEFE
    mg, mc = ModeloGenerativoRAT(K, Q, T, c), ModeloCreencia(K, Q, T)
    imprimir(f"Estado oculto s = (k1, k2, k3, q1, q2, q3): {mg.N} valores posibles (uno por ítem de entrenamiento)")
    imprimir(f"  ejemplos de s: {[tuple(int(x) for x in K[j]) + tuple(int(x) for x in Q[j]) for j in range(3)]}")
    imprimir(f"Estados observados n: {len(estados(T))} | acciones: {ACCIONES} | observaciones: {OBS}")
    imprimir(f"Prior D(s) = 1/{mg.N} = {mg.D[0]:.2e} para cada s")
    for n in [x for x in [(0, 0, 0), (1, 0, 0), (2, 1, 0), (3, 3, 3)] if sum(x) < T]:
        q = mg.posterior(n)
        imprimir(f"\nn = {n}: posterior q(s|n) deja {int((q > 0).sum())} de {mg.N} s posibles (S(n) = {mc.S[n]:.4f})")
        for a in (0, 1, 2):
            Qo = mg.predictiva(n, a)
            h = Qo[0] + Qo[1]
            p = Qo[0] / h if h > 0 else 0.0
            imprimir(f"  sondear {a}: Q(o) = {_fmt(Qo[:3])} -> h = {h:.4f}, p = {p:.4f}"
                     f"  | ModeloCreencia: h = {mc.h[n, a]:.4f}, p = {mc.p[n, a]:.4f}")
    imprimir("\nPreferencias C_β(o) sobre (acierto, fallo, sigue, rendirse):")
    for beta in (0, 1, 4, 16, np.inf):
        imprimir(f"  β = {beta:>4}: {_fmt(mg.C(beta))}")
    imprimir("\nG(n = (0,0,0), a) = riesgo − ganancia de información (la acción elegida es la de menor G):")
    for beta in (1, 4, 16):
        filas = [mg.G((0, 0, 0), a, beta) for a in ACCIONES]
        elegida = ACCIONES[int(np.argmin([f[0] for f in filas]))]
        txt = " | ".join(f"{a}: {g:+.4f} ({r:+.4f} − {ig:.4f})" for a, (g, r, ig) in zip(ACCIONES, filas))
        imprimir(f"  β = {beta:>2}: {txt} -> elige {elegida}")
    # comprobación en todos los estados: la predictiva del POMDP = h, p de ModeloCreencia y G = AgenteEFE
    dif_h = dif_g = 0.0
    efe = AgenteEFE(mc, T, c, 1)
    for n in estados(T):
        if sum(n) >= T or mc.S[n] == 0:
            continue
        for a in (0, 1, 2):
            Qo = mg.predictiva(n, a)
            dif_h = max(dif_h, abs(Qo[0] + Qo[1] - mc.h[n, a]))
            dif_g = max(dif_g, abs(mg.G(n, a, 1)[0] - efe.G(n, a)))
    imprimir(f"\nComprobación en todos los estados: máx |h POMDP − h ModeloCreencia| = {dif_h:.1e}; "
             f"máx |G POMDP − G AgenteEFE| = {dif_g:.1e}")
    return mg, dif_h, dif_g


if __name__ == "__main__":
    import pandas as pd
    from . import rutas
    from .leer_swow import leer_swow
    from .invertir_grafo import invertir_grafo
    from .pomdp_busqueda import primer_acierto_por_lista
    from .agente_efe import AgenteEFE
    from .pomdp_busqueda import ModeloCreencia
    T, c = 10, 0.04
    fuerza, _ = leer_swow(rutas.SWOW_EN_R123)
    entrantes = invertir_grafo(fuerza)
    v4 = pd.read_csv(rutas.DATOS / "items_en_v4.csv", keep_default_na=False)
    entren = v4[v4.particion == "entrenamiento"]
    kq = [primer_acierto_por_lista((r.pista1, r.pista2, r.pista3), {r.solucion}, fuerza, entrantes, T)
          for r in entren.itertuples()]
    K, Q = np.array([a for a, _ in kq]), np.array([b for _, b in kq])
    mg, _, _ = demostrar(K, Q, T, c)
    efe = AgenteEFE(ModeloCreencia(K, Q, T), T, c, 1)
    s, traza = mg.muestrear(efe.actuar_determinista, np.random.default_rng(0))
    print(f"\nUn episodio generado con el modelo (EFE-h1, β = 1): s = {s}")
    for n, a, o in traza:
        print(f"  n = {n}  a = {a}  ->  o = {o}")
