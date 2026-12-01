"""La tarea de metáforas (exp2): buscar un puente entre un tópico T y un vehículo V (sección 2.2 del plan).

Decidido contigo el 19/11:
- **Memoria del agente: SWOW R1** (las primeras respuestas). La adecuación se EVALÚA en **R2+R3**
  (R123 − R1, las otras respuestas de las mismas personas), que el agente nunca ve: así no es circular.
- **Puente:** w con enlace hacia adelante desde T y desde V en R1 (w está en las dos listas).
- **Episodio "aceptar o seguir":** el agente sondea la lista de T o la de V (de más a menos fuerte; con
  ruido, ruido nuevo en cada sondeo como en el RAT), guarda el mejor puente que ha encontrado y decide
  cuándo parar; responde ese puente (o nada). Presupuesto de T sondeos.
- **Valor percibido** de un puente (lo que el agente juzga con su memoria):
      u(w) = pct_a(w) + lambda * pct_psi(w)
  con a(w) = A_T[w] A_V[w] en R1 (E12, producto de Xiao et al.) y psi = Ψm (E14), ambos pasados a
  percentiles con los puentes de los pares de ENTRENAMIENTO. El estado de creencia ve el nivel v ∈ {0, 1,
  2, 3} del mejor puente encontrado (0 = ninguno; 1 a 3 = tercios de u en entrenamiento).
- **Recompensa incremental:** sondear da U(max(v, o)) − U(v) − c, con o el nivel de lo que salió (0 si
  no es puente) y U(nivel) = u medio de los puentes de entrenamiento de ese nivel; parar da 0. La suma es
  U(respuesta) − c · sondeos.
- **Novedad (lector de referencia = SWOW R123 completo):** P0(·|T) = 0.5 P + 0.5 P² renormalizada (P =
  fuerzas de R123 normalizadas por fuente); n1(w) = −ln P0(w|T) (E13) y Ψm(w) = n1(w) + ln P0(m|T), con m el
  asociado más fuerte de T (E14). La EFE usa lambda = 0: si baja beta y sube la novedad, no es porque se
  la pidamos (H.3).
"""
from functools import lru_cache
import numpy as np
from .agente_efe import entropia

ACCIONES = (0, 1, "parar")
N_MIN = 5


# ---------- grafos ----------
def leer_conteos(ruta):
    """conteo[c][r] y N[c] de un archivo strength de SWOW (minúsculas; las variantes se suman). Las grafías de
    pista que el archivo trae por separado ("Papa" y "papa") se conservan separadas, igual que en `leer_swow`."""
    from .leer_swow import grafias_separadas, normalizar
    separadas = grafias_separadas(ruta)
    conteo, N, vistos = {}, {}, set()
    with open(ruta, encoding="utf-8") as fh:
        fh.readline()
        for linea in fh:
            c0, r0, k, n, _ = linea.rstrip("\n").split("\t")      # pista, respuesta, conteo k, total N, fuerza
            c, r = normalizar(c0, separadas), normalizar(r0, separadas)
            fila = conteo.setdefault(c, {})
            fila[r] = fila.get(r, 0) + int(float(k))              # variantes de mayúsculas de la respuesta: se suman
            if c0 not in vistos:                                  # N se cuenta una vez por grafía de la pista
                vistos.add(c0)
                N[c] = N.get(c, 0) + int(float(n))
    return conteo, N


def grafo_r23(ruta_r123, ruta_r1):
    """fuerza23[c][r] = (conteo R123 − conteo R1) / (N R123 − N R1): las respuestas 2 y 3.

    Para qué: la adecuación de un puente se mide con lo que las MISMAS personas dieron como 2.ª y 3.ª respuesta, que el
    agente (que solo ve R1) nunca vio. Ejemplo: si 100 personas vieron "ear", 30 respondieron "jewelry" en total
    (R123) y 10 la dieron como primera (R1), F23[ear, jewelry] = (30 − 10) / (N123 − N1)."""
    c123, n123 = leer_conteos(ruta_r123)
    c1, n1 = leer_conteos(ruta_r1)
    f23 = {}
    for c, fila in c123.items():
        den = n123[c] - n1.get(c, 0)                              # respuestas 2 y 3 de esa pista
        if den <= 0:
            continue
        resto = {r: k - c1.get(c, {}).get(r, 0) for r, k in fila.items()}   # veces que r salió como 2.ª o 3.ª
        f23[c] = {r: k / den for r, k in resto.items() if k > 0}           # como proporción
    return f23


class Novedad:
    """n1(w|T) = −ln P0(w|T) y Ψm(w|T), con P0 = 0.5 P + 0.5 P² sobre R123 normalizado por fuente."""

    def __init__(self, fuerza123, alfa=0.5):
        """alfa: peso de la caminata de 2 pasos en P0 = (1 − alfa) P + alfa P² (0.5 en todo el proyecto; 0 = solo la
        fuerza directa, la ablación de la sección 6.10 del plan)."""
        self.alfa = alfa
        # P(r | c) normalizada por fuente: las fuerzas de cada pista suman 1
        self.P = {c: {r: f / s for r, f in fila.items()} for c, fila in fuerza123.items() if (s := sum(fila.values())) > 0}
        self._p0 = lru_cache(maxsize=4096)(self._calcular)        # P0(· | T) se calcula una vez por tópico

    def _calcular(self, T):
        p1 = self.P.get(T, {})                                     # P(r | T): un paso desde el tópico
        p0 = {r: (1 - self.alfa) * f for r, f in p1.items()}       # (1 − α) P
        if self.alfa > 0:
            for x, fx in p1.items():                               # + α P²: dos pasos T -> x -> r
                for r, fr in self.P.get(x, {}).items():
                    p0[r] = p0.get(r, 0.0) + self.alfa * fx * fr
        s = sum(p0.values())
        p0 = {r: v / s for r, v in p0.items()} if s > 0 else {}    # se renormaliza: P0(· | T) suma 1
        moda = max(p1, key=p1.get) if p1 else None                 # m: el asociado más fuerte de T
        return p0, (p0.get(moda, np.nan) if moda else np.nan)      # (P0, P0(m | T)) para Ψm

    def n1(self, w, T):
        p0, _ = self._p0(T)
        return -np.log(p0[w]) if p0.get(w, 0) > 0 else np.nan     # sorpresa de w dado T (E13)

    def psi(self, w, T):
        p0, pm = self._p0(T)
        # Ψm(w) = −ln P0(w | T) + ln P0(m | T): cuánto más sorprende w que el asociado típico m (0 si w = m)
        return -np.log(p0[w]) + np.log(pm) if p0.get(w, 0) > 0 else np.nan


# ---------- valor percibido ----------
class Valor:
    """u(w) = pct_a(w) + lambda pct_psi(w), percentiles con los puentes de entrenamiento; niveles por tercios."""

    def __init__(self, a_entren, psi_entren, lam):
        self.a_ref, self.psi_ref, self.lam = np.sort(a_entren), np.sort(psi_entren), lam
        u = np.array([self.u(a, p) for a, p in zip(a_entren, psi_entren)])   # u de todos los puentes de entrenamiento
        self.cortes = np.quantile(u, [1 / 3, 2 / 3])                         # tercios: niveles 1, 2 y 3
        niv = np.searchsorted(self.cortes, u, side="right") + 1
        self.U = np.array([0.0] + [u[niv == k].mean() for k in (1, 2, 3)])  # U(0) = 0 (sin puente); U(k) = u medio

    def u(self, a, psi):
        pa = np.searchsorted(self.a_ref, a, side="right") / len(self.a_ref)  # percentil de la adecuación a(w)
        pp = np.searchsorted(self.psi_ref, psi, side="right") / len(self.psi_ref) if np.isfinite(psi) else 0.0
        return pa + self.lam * pp                                            # u = pct_a + λ pct_Ψ

    def nivel(self, u):
        return int(np.searchsorted(self.cortes, u, side="right")) + 1   # 1, 2 o 3 según el tercio en que cae u


# ---------- entorno ----------
class EntornoMetafora:
    def __init__(self, T_, V_, fuerza1, novedad, valor, presupuesto, rng, ruido=0.0, orden=None):
        """orden: grafo con las fuerzas que deciden el ORDEN de recuperación (None = fuerza1). Sirve para la
        ablación "sin fuerzas" de exp4 (orden aleatorio); el valor percibido sigue usando fuerza1."""
        self.T_, self.V_, self.f1, self.nov, self.valor = T_, V_, fuerza1, novedad, valor
        self.presupuesto, self.rng, self.ruido = presupuesto, rng, ruido
        orden = fuerza1 if orden is None else orden
        self.listas = []
        for c in (T_, V_):                                         # lista 0 = asociados de T; lista 1 = de V
            asoc = sorted(((-orden[c][w], w) for w in fuerza1.get(c, {}) if w not in (T_, V_)))   # de más a menos fuerte
            self.listas.append([w for _, w in asoc])
        # log(fuerza): la activación base de cada asociado (con ruido se le suma N(0, ruido) en cada sondeo)
        self._logf = [np.log(np.array([orden[c][w] for w in l])) if l else np.array([]) for c, l in zip((T_, V_), self.listas)]
        self._libre = [np.ones(len(l), bool) for l in self.listas]   # asociados aún no recuperados
        self.n = [0, 0]                                            # sondeos en T y en V
        self.mejor, self.u_mejor, self.v = None, -np.inf, 0        # mejor puente, su valor u y su nivel v
        self.secuencia = []

    def es_puente(self, w):
        return w in self.f1.get(self.T_, {}) and w in self.f1.get(self.V_, {})   # w es asociado de T Y de V

    def u_de(self, w):
        a = self.f1[self.T_][w] * self.f1[self.V_][w]             # a(w) = A_T[w] · A_V[w] en R1 (Xiao et al.)
        return self.valor.u(a, self.nov.psi(w, self.T_))           # u = pct_a + λ pct_Ψ

    def fuerza_siguiente(self, i):
        if not self._libre[i].any():
            return 0.0
        j = int(np.argmax(np.where(self._libre[i], self._logf[i], -np.inf)))
        return float(np.exp(self._logf[i][j]))

    def sondear(self, i):
        """Devuelve (w, o): o = nivel del puente (1 a 3) o 0 si no es puente o la lista se acabó."""
        self.n[i] += 1                                             # el sondeo cuenta aunque la lista se acabe
        if not self._libre[i].any():
            return None, 0
        act = self._logf[i] + (self.rng.normal(0, self.ruido, len(self._logf[i])) if self.ruido > 0 else 0.0)
        j = int(np.argmax(np.where(self._libre[i], act, -np.inf)))   # el más activo de los que quedan
        self._libre[i][j] = False
        w = self.listas[i][j]
        if not self.es_puente(w):
            return w, 0                                            # no está en las dos listas: nivel 0
        u = self.u_de(w)
        o = self.valor.nivel(u)                                    # nivel 1 a 3 (tercio de u en entrenamiento)
        if u > self.u_mejor:
            self.mejor, self.u_mejor = w, u                        # se guarda el mejor puente visto
        self.v = max(self.v, o)                                    # el estado v = el mejor nivel hasta ahora
        return w, o

    @property
    def sondeos(self):
        return sum(self.n)


def jugar_metafora(agente, ent):
    while True:
        n, v = tuple(ent.n), ent.v                                 # el estado que ve el agente: (n, v)
        if sum(n) >= ent.presupuesto:
            return ent                                             # presupuesto agotado: responde ent.mejor
        a = agente.actuar(n, v, ent)
        if a == "parar":
            return ent                                             # el agente acepta su mejor puente
        ent.secuencia.append(a)
        ent.sondear(a)


# ---------- creencia ----------
def secuencias_de_niveles(T_, V_, fuerza1, novedad, valor, presupuesto, rng, ruido, muestras, orden=None):
    """Para un par: `muestras` sorteos de los niveles que salen al sondear cada lista (presupuesto lugares)."""
    salida = []
    for _ in range(muestras):
        ent = EntornoMetafora(T_, V_, fuerza1, novedad, valor, presupuesto, rng, ruido, orden)
        # nivel de cada uno de los primeros `presupuesto` sondeos de la lista de T y de la de V, p. ej. [[0,2,0,…],[1,0,…]]
        salida.append([[ent.sondear(i)[1] for _ in range(presupuesto)] for i in (0, 1)])
    return salida


def estados_metafora(presupuesto):
    return [((a, b), v) for a in range(presupuesto + 1) for b in range(presupuesto + 1 - a) for v in range(4)]


class ModeloMetafora:
    """P(o | n, v, i): distribución conjunta empírica (pares de entrenamiento) del nivel que sale al sondear
    la lista i en el estado (n, v). Exacta bajo la distribución empírica (v es función del par y de n);
    si una celda tiene menos de N_MIN casos se condiciona solo a n."""

    def __init__(self, seqs, valor, presupuesto):
        S = np.array(seqs)                         # casos x 2 x presupuesto
        self.U, self.presupuesto, self.P = valor.U, presupuesto, {}
        for (n, v) in estados_metafora(presupuesto):
            if sum(n) >= presupuesto:
                continue
            previo = np.zeros(len(S), int)
            for i in (0, 1):
                if n[i]:
                    previo = np.maximum(previo, S[:, i, :n[i]].max(axis=1))   # mejor nivel visto en cada par
            celda = previo == v                                    # los pares que estarían en este (n, v)
            for i in (0, 1):
                # nivel que sale en el siguiente sondeo de i; con menos de N_MIN casos se usa solo n
                base = S[celda, i, n[i]] if celda.sum() >= N_MIN else S[:, i, n[i]]
                self.P[n, v, i] = np.bincount(base, minlength=4) / len(base)   # P(o | n, v, i), o = 0..3


# ---------- agentes ----------
def _sig(n, i):
    return tuple(x + (j == i) for j, x in enumerate(n))


class BellmanMetafora:
    def __init__(self, modelo, presupuesto, c, horizonte=None):
        self.m, self.T, self.c = modelo, presupuesto, c
        self.horizonte = presupuesto if horizonte is None else horizonte
        self._V = lru_cache(maxsize=None)(self._valor)

    def q(self, n, v, a, k=None):
        k = self.horizonte if k is None else k
        if a == "parar":
            return 0.0
        if sum(n) >= self.T:
            return -np.inf
        total = -self.c                                            # el sondeo cuesta c
        for o, pr in enumerate(self.m.P[n, v, a]):
            if pr > 0:
                v2 = max(v, o)                                     # el mejor nivel tras ver o
                # recompensa incremental U(v') − U(v) más el valor de seguir desde (n + e_a, v')
                total += pr * (self.m.U[v2] - self.m.U[v] + (self._V(_sig(n, a), v2, k - 1) if k > 1 else 0.0))
        return total

    def _valor(self, n, v, k):
        if sum(n) >= self.T or k <= 0:
            return 0.0
        return max(self.q(n, v, a, k) for a in ACCIONES)

    def actuar(self, n, v, ent=None):
        q = [self.q(n, v, a) for a in ACCIONES]
        return ACCIONES[max(range(3), key=lambda j: (q[j], -j))]


class EFEMetafora:
    """EFE-h1 (dp=False) o EFE-DP (dp=True). Resultados de sondear: o ∈ {0, 1, 2, 3}; R(o) = U(max(v,o)) − U(v) − c.
    G = −beta E[R] − IG, IG = H[P(o)] (recuperación determinista: ambigüedad 0). Parar: G = 0."""

    def __init__(self, modelo, presupuesto, c, beta, dp=False, precision=1024.0, precision_plan=1.0, epistemico=True, rng=None):
        self.m, self.T, self.c, self.beta, self.dp = modelo, presupuesto, c, beta, dp
        self.precision, self.precision_plan, self.epistemico = precision, precision_plan, epistemico
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._Gk = lru_cache(maxsize=None)(self._G_k)

    def G1(self, n, v, a):
        if a == "parar":
            return 0.0
        P = self.m.P[n, v, a]                                      # Q(o | n, v, a), o = nivel 0..3
        R = np.array([self.m.U[max(v, o)] - self.m.U[v] - self.c for o in range(4)])   # R(o) incremental
        return -self.beta * float(P @ R) - (entropia(P) if self.epistemico else 0.0)   # riesgo − información

    def _G_k(self, n, v, a, k):
        if a != "parar" and sum(n) >= self.T:
            return np.inf                                          # sin presupuesto no se puede sondear
        g = self.G1(n, v, a)
        if a == "parar" or k <= 1 or not self.dp:
            return g                                               # EFE-h1 (dp=False) se queda en un paso
        esperado = 0.0
        for o, pr in enumerate(self.m.P[n, v, a]):                 # cada nivel posible del sondeo
            if pr <= 0:
                continue
            gs = np.array([self._Gk(_sig(n, a), max(v, o), a2, k - 1) for a2 in ACCIONES])   # G futuras desde (n', v')
            f = np.isfinite(gs)
            x = -self.precision_plan * (gs[f] - gs[f].min())
            qd = np.exp(x) / np.exp(x).sum()                       # softmax(−1 · G) de las acciones futuras
            esperado += pr * float(qd @ gs[f])                     # promedio sobre lo que puede salir
        return g + esperado                                        # G_k = G_1 + E[G_{k−1}]

    def G(self, n, v, a):
        return self._Gk(n, v, a, self.T - sum(n) + 1)

    def actuar_determinista(self, n, v):
        g = [self.G(n, v, a) for a in ACCIONES]
        return ACCIONES[min(range(3), key=lambda j: (round(g[j], 12), j))]

    def actuar(self, n, v, ent=None):
        g = np.array([self.G(n, v, a) for a in ACCIONES])
        x = -self.precision * (g - g[np.isfinite(g)].min())
        e = np.where(np.isfinite(g), np.exp(x), 0.0)               # las acciones imposibles (G = inf) quedan en 0
        return ACCIONES[int(self.rng.choice(3, p=e / e.sum()))]    # P(a) = softmax(−γ G), γ = 1024


class AleatorioMetafora:
    """Control: sondea T o V al azar y no para hasta agotar el presupuesto (responde el mejor puente)."""

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def actuar(self, n, v, ent=None):
        return int(self.rng.integers(2))


class QLearningMetafora:
    """Q-learning con rasgos lineales (como en el RAT). Sondear(i): [1, n_i/T, Σn/T, f, (ln(f+1e-4)+5)/5, v/3];
    parar: [1, Σn/T, v/3]. Recompensa incremental."""
    NS, NP = 6, 3

    def __init__(self, presupuesto, c, alfa=0.01, gamma_d=1.0, epsilon=0.0, rng=None):
        self.T, self.c, self.alfa, self.gamma_d, self.epsilon = presupuesto, c, alfa, gamma_d, epsilon
        self.w = np.zeros(self.NS + self.NP)
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def phi(self, n, v, a, ent):
        x = np.zeros(self.NS + self.NP)
        tot = sum(n) / self.T
        if a == "parar":
            x[self.NS:] = [1.0, tot, v / 3]
        else:
            f = ent.fuerza_siguiente(a)
            x[:self.NS] = [1.0, n[a] / self.T, tot, f, (np.log(f + 1e-4) + 5) / 5, v / 3]
        return x

    def permitidas(self, n):
        return ACCIONES if sum(n) < self.T else ("parar",)

    def valores(self, n, v, ent):
        return {a: float(self.w @ self.phi(n, v, a, ent)) for a in self.permitidas(n)}

    def actuar(self, n, v, ent):
        acc = self.permitidas(n)
        if self.rng.random() < self.epsilon:
            return acc[self.rng.integers(len(acc))]
        val = self.valores(n, v, ent)
        mejor = max(val.values())
        return next(a for a in acc if val[a] == mejor)

    def episodio(self, ent, U):
        while True:
            n, v = tuple(ent.n), ent.v
            a = self.actuar(n, v, ent)
            x = self.phi(n, v, a, ent)
            if a == "parar":
                r, fin = 0.0, True
            else:
                ent.sondear(a)
                r = U[ent.v] - U[v] - self.c
                fin = sum(ent.n) >= self.T
            obj = r if fin else r + self.gamma_d * max(self.valores(tuple(ent.n), ent.v, ent).values())
            self.w += self.alfa * (obj - self.w @ x) * x
            if fin:
                return


def entrenar_ql_metafora(ag, pares, crear_entorno, U, epocas, rng, eps_inicial=0.3, eps_final=0.02):
    total, k = epocas * len(pares), 0
    for _ in range(epocas):
        for j in rng.permutation(len(pares)):
            ag.epsilon = eps_inicial + (eps_final - eps_inicial) * k / max(total - 1, 1)
            ag.episodio(crear_entorno(*pares[j]), U)
            k += 1
    ag.epsilon = 0.0
    return ag
