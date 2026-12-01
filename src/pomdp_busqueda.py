"""El POMDP de búsqueda de la palabra puente en el RAT (sección 2.2 del plan).

Entorno (lo que el agente NO ve completo):
- cada pista i tiene su lista de asociados hacia adelante en SWOW, de más a menos fuerte
  (empates por orden alfabético; sin las propias pistas);
- sondear(i) devuelve el siguiente asociado w de la pista i y la prueba t(w) = 1 si w tiene enlace,
  en cualquier sentido, con las tres pistas (la prueba de Schatz et al.);
- el episodio termina en el primer t = 1 (se responde esa palabra) o cuando el agente se rinde o se
  acaba el presupuesto T: entonces "adivina" como Schatz et al. (la recuperada con enlace a más
  pistas; empates al azar). Acierta si la respuesta es la solución.

Creencia del agente (decidido el 19/11): el estado n = (n1, n2, n3) = sondeos por pista, sin acierto
todavía. Lo que el agente sabe de dónde suele estar la primera palabra que pasa la prueba sale de la
distribución CONJUNTA EMPÍRICA en los ítems de entrenamiento: para cada ítem y cada lista, k_i = lugar
de la primera palabra con t = 1 y q_i = 1 si esa palabra es la solución. Con eso, en el estado n:
    S(n)    = fracción de ítems sin acierto en los primeros n_i de cada lista;
    h_i(n)  = P(el siguiente sondeo de i da t = 1 | S(n));
    p_i(n)  = P(esa palabra es la solución | t = 1 en ese sondeo).
Es exacto bajo la distribución empírica: no supone independencia entre pistas.
La versión con las piezas del POMDP escritas una por una (D, A, B, C) está en `modelo_generativo.py`.

Ejemplo (cottage, swiss, cake -> cheese, SWOW-EN R123, T = 10): la lista de cottage empieza con cheese,
que ya pasa la prueba, así que k = (1, 1, 11) y q = (1, 1, 0): en cottage y en swiss el primer acierto es
el lugar 1 y es la solución; en cake no hay acierto en los primeros 10 (k = T + 1).
"""
from itertools import product
import numpy as np
from .vecinos import vecinos


def listas_de_asociados(pistas, fuerza, largo=None):
    """Asociados hacia adelante de cada pista, de más a menos fuerte (empates: orden alfabético).

    Entrada: pistas (tupla de 3 palabras), fuerza[c][r] = P(r | c), largo (cuántos conservar; None = todos).
    Salida:  lista de 3 listas de palabras, una por pista.
    Ejemplo: listas_de_asociados(("cottage", "swiss", "cake"), fuerza, 3) -> [["cheese", "house", "cabin"], ["cheese", "chocolate", "alps"],
             ["birthday", "chocolate", "icing"]]:
             lo primero que el agente encontraría al sondear cada pista."""
    listas = []
    for c in pistas:
        # (-f, w): ordenar por -fuerza deja primero la más fuerte; con la misma fuerza manda el orden alfabético.
        # Se quitan las propias pistas (una pista no puede ser la respuesta).
        asoc = sorted(((-f, w) for w, f in fuerza.get(c, {}).items() if w not in pistas))
        listas.append([w for _, w in asoc][:largo])        # largo = T: el agente nunca ve más allá
    return listas


def prueba(w, pistas, fuerza, entrantes):
    """t(w) = 1 si w tiene enlace, en cualquier sentido, con las tres pistas.

    Ejemplo: prueba("cheese", ("cottage", "swiss", "cake"), ...) = 1; prueba("house", ...) = 0 (no se enlaza con swiss)."""
    v = vecinos(w, fuerza, entrantes)                      # palabras enlazadas con w (salida o entrada)
    return int(all(c in v for c in pistas))                # 1 solo si las TRES pistas están entre ellas


def primer_acierto_por_lista(pistas, soluciones, fuerza, entrantes, T):
    """k_i (1..T, o T+1 si no hay acierto en los primeros T) y q_i (1 si esa palabra es la solución).

    Es el ESTADO OCULTO s de un ítem en el POMDP (ver modelo_generativo.py). Se calcula para cada ítem de entrenamiento.
    Ejemplo: cottage/swiss/cake -> cheese con T = 10 da k = [1, 1, 11] y q = [1, 1, 0]."""
    k, q = [], []
    for lista in listas_de_asociados(pistas, fuerza, T):
        # pos = índice (desde 0) de la primera palabra de la lista que pasa la prueba; None si ninguna
        pos = next((j for j, w in enumerate(lista) if prueba(w, pistas, fuerza, entrantes)), None)
        k.append(T + 1 if pos is None else pos + 1)        # k es el LUGAR (desde 1); T + 1 = "no aparece"
        q.append(0 if pos is None else int(lista[pos] in soluciones))   # ¿esa primera palabra es la solución?
    return k, q


def primer_acierto_con_ruido(pistas, soluciones, fuerza, entrantes, T, ruido, rng, muestras=10):
    """k y q con recuperación ruidosa: se simulan `muestras` órdenes de recuperación por lista.
    Devuelve listas de (k, q), una por muestra (cada una se usa como un ítem más del modelo)."""
    salida = []
    for _ in range(muestras):                              # 10 órdenes distintos por ítem (MUESTRAS_RUIDO)
        ent = EntornoRAT(pistas, soluciones, fuerza, entrantes, T, rng, ruido)
        k, q = [], []
        for i in range(3):
            pos = None
            for j in range(T):                             # se sondea la pista i hasta T veces
                w, t = ent.sondear(i)
                if t == 1:                                 # la primera que pasa la prueba fija k_i y q_i
                    pos = j; q.append(int(w in soluciones)); break
            k.append(T + 1 if pos is None else pos + 1)
            if pos is None:
                q.append(0)
        salida.append((k, q))
    return salida


def estados(T, m=3):
    """Todos los n con n1 + ... + nm <= T.

    Ejemplo con T = 2: (0,0,0), (0,0,1), (0,0,2), (0,1,0), (0,1,1), (0,2,0), (1,0,0), (1,0,1), (1,1,0), (2,0,0)."""
    # Con T = 10 y 3 pistas son 286 estados; 220 tienen n1 + n2 + n3 < 10 (en ellos todavía se puede sondear).
    return [n for n in product(range(T + 1), repeat=m) if sum(n) <= T]


class ModeloCreencia:
    """h_i(n) y p_i(n) a partir de k (N x 3) y q (N x 3) de los ítems de entrenamiento.

    Entrada: k y q (un renglón por ítem de entrenamiento: 1,592 sin ruido; 15,920 con ruido) y el presupuesto T.
    Guarda:  S[n], h[n, i] y p[n, i] para los 286 estados n.
    Ejemplo (SWOW-EN, sin ruido): S[(0,0,0)] = 1, h[(0,0,0), 0] = 0.077, p[(0,0,0), 0] = 0.62; tras un fallo en la
             pista 1, S[(1,0,0)] = 0.923 (quedan 1,469 de 1,592 ítems) y h[(1,0,0), 0] baja a 0.072."""

    def __init__(self, k, q, T):
        self.k, self.q, self.T = np.asarray(k), np.asarray(q), T
        self.h, self.p, self.S = {}, {}, {}
        for n in estados(T):
            # vivos = ítems que siguen siendo posibles en n: su primera palabra buena está MÁS ALLÁ de lo ya
            # sondeado en cada lista (k_i > n_i para toda i). Es el posterior sobre el estado oculto.
            vivos = np.all(self.k > np.array(n), axis=1)
            self.S[n] = vivos.mean()                       # S(n): fracción de ítems todavía posibles
            for i in range(3):
                if sum(n) >= T or not vivos.any():         # sin presupuesto o sin ítems compatibles
                    self.h[n, i], self.p[n, i] = 0.0, 0.0
                    continue
                acierta = vivos & (self.k[:, i] == n[i] + 1)          # el PRÓXIMO sondeo de i da t = 1
                self.h[n, i] = acierta.sum() / vivos.sum()            # h_i(n) = P(t = 1 | vivos)
                self.p[n, i] = self.q[acierta, i].mean() if acierta.any() else 0.0   # p_i(n) = P(solución | t = 1)


class EntornoRAT:
    """Un ítem del RAT como entorno: sondear(i), rendirse() y la respuesta final.

    ruido = 0: cada sondeo devuelve el siguiente asociado por orden de fuerza.
    ruido > 0: cada sondeo recupera, entre los asociados de la pista que aún no se han recuperado,
    el de mayor log(fuerza) + N(0, ruido), con ruido nuevo en cada sondeo (como ACT-R y Schatz et al.).
    """

    def __init__(self, pistas, soluciones, fuerza, entrantes, T, rng, ruido=0.0):
        self.pistas, self.soluciones, self.T, self.rng, self.ruido = pistas, soluciones, T, rng, ruido
        self.fuerza, self.entrantes = fuerza, entrantes
        # sin ruido basta con los primeros T de cada lista; con ruido puede salir cualquiera de la lista completa
        self.listas = listas_de_asociados(pistas, fuerza, None if ruido > 0 else T)
        if ruido > 0:
            # log(fuerza) de cada asociado: la "activación" base a la que se suma el ruido en cada sondeo
            self._logf = [np.log(np.array([fuerza[c][w] for w in lista])) if lista else np.array([])
                          for c, lista in zip(pistas, self.listas)]
            self._libre = [np.ones(len(lista), dtype=bool) for lista in self.listas]   # aún no recuperados
        self.n = [0, 0, 0]                                 # sondeos por pista (el estado observado)
        self.recuperadas = []          # (palabra, número de pistas enlazadas)
        self.respuesta, self.adivino = None, None

    def siguiente(self, i):
        """Qué asociado devolvería sondear(i) (sin ruido); None si la lista se acabó."""
        return self.listas[i][self.n[i]] if self.n[i] < len(self.listas[i]) else None

    def fuerza_siguiente(self, i):
        """La fuerza del siguiente asociado de la pista i (observable; lo usa Q-learning). 0 si no hay."""
        # con ruido, "el siguiente" se aproxima por el más fuerte de los que quedan libres
        w = self.siguiente(i) if self.ruido == 0 else (
            self.listas[i][int(np.argmax(np.where(self._libre[i], self._logf[i], -np.inf)))] if self._libre[i].any() else None)
        return self.fuerza[self.pistas[i]][w] if w is not None else 0.0

    def sondear(self, i):
        """Devuelve (palabra, t). Si la lista se acabó, devuelve (None, 0) y cuenta como sondeo."""
        if self.ruido > 0:
            if self._libre[i].any():
                # activación = log(fuerza) + ruido gaussiano nuevo; los ya recuperados quedan en -inf
                act = np.where(self._libre[i], self._logf[i] + self.rng.normal(0, self.ruido, len(self._logf[i])), -np.inf)
                j = int(np.argmax(act)); self._libre[i][j] = False; w = self.listas[i][j]
            else:
                w = None
        else:
            w = self.siguiente(i)
        self.n[i] += 1                                     # el sondeo cuenta aunque la lista se haya acabado
        if w is None:
            return None, 0
        v = vecinos(w, self.fuerza, self.entrantes)
        enl = sum(1 for c in self.pistas if c in v)        # con cuántas pistas se enlaza w (0 a 3)
        self.recuperadas.append((w, enl))                  # se guarda para adivinar si el agente se rinde
        if enl == 3:                                       # pasa la prueba de Schatz: se responde w
            self.respuesta, self.adivino = w, False
        return w, int(enl == 3)

    def rendirse(self):
        """Adivina como Schatz et al.: la recuperada con enlace a más pistas (empates al azar)."""
        if self.recuperadas:
            mejor = max(e for _, e in self.recuperadas)
            empatadas = [w for w, e in self.recuperadas if e == mejor]
            self.respuesta = empatadas[self.rng.integers(len(empatadas))]
        self.adivino = True

    @property
    def sondeos(self):
        return sum(self.n)

    @property
    def correcto(self):
        return self.respuesta in self.soluciones


def jugar(agente, entorno):
    """Corre un episodio: el agente elige 0, 1, 2 (sondear) o 'parar' hasta un t = 1, rendirse o agotar T.
    Devuelve el entorno ya terminado (respuesta, correcto, sondeos y la secuencia de pistas sondeadas)."""
    entorno.secuencia = []
    while True:
        n = tuple(entorno.n)
        if sum(n) >= entorno.T:                            # presupuesto agotado: se adivina
            entorno.rendirse()
            return entorno
        # Q-learning necesita ver el entorno (la fuerza del siguiente asociado); los demás, solo n
        a = agente.actuar(n, entorno) if getattr(agente, "usa_entorno", False) else agente.actuar(n)
        if a == "parar":                                   # el agente se rinde antes de agotar T
            entorno.rendirse()
            return entorno
        entorno.secuencia.append(a)                        # para medir la estrategia (ARC, Smith)
        _, t = entorno.sondear(a)
        if t == 1:                                         # encontró una palabra que pasa la prueba
            return entorno
