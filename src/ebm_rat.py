"""Experimento 5 en el RAT: un modelo basado en energía (EBM) de la solución, y la EFE con preferencias aprendidas.

5a. EBM (Keras). Energía de que la palabra w sea la solución de las pistas (c1, c2, c3):
        E(c, w) = −g(c) · h(w)
        g(c) = Dense(φ(x_c1) + φ(x_c2) + φ(x_c3))    (no depende del orden de las pistas; φ = Dense + ReLU)
        h(w) = Dense(x_w)
    x = vectores de SWOW (src/vectores_swow.py), fijos. Distribución de Boltzmann sobre los candidatos (palabras
    sueltas del vocabulario, sin las pistas):
        p_τ(w | c) = exp(−E(c, w)/τ) / Z_τ(c),   Z_τ(c) = Σ_v exp(−E(c, v)/τ)
    Con ~25,000 candidatos Z se suma EXACTA (no hacen falta Langevin ni divergencia contrastiva: esas existen porque
    en imágenes Z no se puede calcular). Entrenamiento: máxima verosimilitud exacta, −ln p_1(solución | c).

5b. Búsqueda con preferencias aprendidas. Mismo entorno que exp1 (sondear la lista de una pista, de más a menos
    fuerte) pero SIN la prueba de Schatz: el episodio termina solo cuando el agente para o se acaba el presupuesto.
    Cada palabra recuperada w tiene un valor u(w) = percentil de ln p_1(w | c) entre las palabras recuperadas en los
    ítems de entrenamiento (0 si w no es candidata). Nivel o ∈ {0, 1, 2, 3}: 0 = no candidata; 1 a 3 = tercios de u.
    Estado de creencia (n, v): n = sondeos por pista y v = nivel de la mejor palabra encontrada.
        P(o | n, v, i)     = distribución empírica (ítems de entrenamiento) del nivel que sale al sondear i en (n, v)
        R(o | v)           = U(max(v, o)) − U(v) − c,  U(nivel) = u medio de ese nivel en entrenamiento, U(0) = 0
        EFE:  G = −β E[R] − H[P(o)];  ln C_β(o) = β R(o): las preferencias salen del EBM, no de "es la solución"
    Se responde la palabra de mayor u encontrada; acierta si es la solución.
    Es la misma estructura que la tarea de metáforas (src/metaforas.py) pero con tres listas.
"""
from functools import lru_cache
from itertools import product

import numpy as np

from .agente_efe import entropia
from .pomdp_busqueda import listas_de_asociados

N_MIN = 5


# =============================================================================================== 5a. el EBM
def candidatos(vocab):
    """Índices del vocabulario que pueden ser respuesta: palabras sueltas (solo letras)."""
    return np.array([i for i, w in enumerate(vocab) if w.isalpha()])


def construir_ebm(X, cand, dim=64, semilla=0, forma="por_pista"):
    """Modelo de Keras: entrada = índices de las 3 pistas; salida = −E(c, w) para cada candidato w (los logits).

    forma = "suma":       −E = g(c) · h(w),  g(c) = Dense(Σ_i φ(x_ci)). Suma las pistas ANTES de comparar con w:
                          no puede exigir que w se asocie con las tres a la vez (aprende sobre todo qué palabras suelen
                          ser solución).
    forma = "por_pista":  s_i = a(x_ci) · b(x_w) + b0 para cada pista (bilineal de rango `dim`), y
                          −E = Σ_i ln σ(s_i): un "y" suave, alto solo si w se asocia con LAS TRES pistas. Sin sesgo
                          propio por palabra, para que no memorice qué palabras suelen ser solución.
    """
    import keras
    from keras import layers, ops
    keras.utils.set_random_seed(semilla)
    emb = layers.Embedding(X.shape[0], X.shape[1], trainable=False, name="vectores_swow")
    emb.build((None,))
    emb.set_weights([X])
    Xc = ops.convert_to_tensor(X[cand])
    entrada = keras.Input(shape=(3,), dtype="int32", name="pistas")
    if forma == "suma":
        phi = layers.Dense(dim, activation="relu", name="phi")
        g = layers.Dense(dim, name="g")(ops.sum(phi(emb(entrada)), axis=1))      # (lote, dim)
        h = layers.Dense(dim, name="h")(Xc)                                        # (candidatos, dim)
        logits = ops.matmul(g, ops.transpose(h))                                    # −E(c, w) = g(c) · h(w)
    else:
        a = layers.Dense(dim, use_bias=False, name="a")(emb(entrada))              # (lote, 3, dim)
        b = layers.Dense(dim, name="b")(Xc)                                         # (candidatos, dim)
        s = ops.einsum("lpd,cd->lpc", a, b)                                         # (lote, 3, candidatos)
        logits = ops.sum(ops.log_sigmoid(s), axis=1)                                # −E = Σ_i ln σ(s_i)
    return keras.Model(entrada, logits, name=f"ebm_rat_{forma}")


def mascara_pistas(logits, pistas_idx, pos_cand):
    """Las pistas no pueden ser la respuesta: su logit pasa a −inf."""
    out = np.array(logits, dtype=np.float64)
    for f, fila in enumerate(pistas_idx):
        for p in fila:
            j = pos_cand.get(int(p))
            if j is not None:
                out[f, j] = -np.inf
    return out


def entrenar_ebm(X, cand, pistas_idx, sol_pos, semilla, dim=64, epocas=300, lote=64, val=0.1, paciencia=15, lr=1e-3,
                 forma="por_pista"):
    """Máxima verosimilitud exacta (entropía cruzada sobre todos los candidatos); 10 % aparte para parar."""
    import keras
    import tensorflow as tf
    tf.config.experimental.enable_op_determinism()
    modelo = construir_ebm(X, cand, dim, semilla, forma)
    rng = np.random.default_rng(semilla)
    orden = rng.permutation(len(pistas_idx))
    n_val = int(round(val * len(orden)))
    iv, it = orden[:n_val], orden[n_val:]
    modelo.compile(optimizer=keras.optimizers.Adam(lr),
                   loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    hist = modelo.fit(pistas_idx[it], sol_pos[it], validation_data=(pistas_idx[iv], sol_pos[iv]), epochs=epocas,
                      batch_size=lote, verbose=0, shuffle=True,
                      callbacks=[keras.callbacks.EarlyStopping(patience=paciencia, restore_best_weights=True)])
    return modelo, hist.history


def log_p(modelo, pistas_idx, pos_cand, tau=1.0):
    """ln p_τ(w | c) para cada ítem (renglón) y candidato (columna), con las pistas excluidas. Exacto."""
    z = mascara_pistas(modelo.predict(pistas_idx, verbose=0, batch_size=256), pistas_idx, pos_cand) / tau
    m = z.max(axis=1, keepdims=True)
    return z - (m + np.log(np.exp(z - m).sum(axis=1, keepdims=True)))


def rango_solucion(lp, sols):
    """Rango (1 = la más probable) de la mejor solución de cada ítem; sols = lista de listas de posiciones."""
    return np.array([min(int((fila > fila[s]).sum()) + 1 for s in ss) for fila, ss in zip(lp, sols)])


def prob_solucion(lp, sols, tau=1.0):
    """P_τ(la muestra es una solución): exacta, Σ_s p_τ(s | c). Con τ distinto de 1 se re-normaliza."""
    z = lp / tau
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=1, keepdims=True)
    return np.array([p[i, ss].sum() for i, ss in enumerate(sols)])


def _MLP(oculto, cero=False):
    """Dense(oculto, ReLU) -> Dense(1) aplicado sobre el último eje (sirve para tensores de cualquier rango).
    cero=True: la última capa empieza en 0, así que al inicio la red devuelve 0 (la corrección residual es nula)."""
    import keras
    from keras import layers

    class MLP(keras.layers.Layer):
        def __init__(self):
            super().__init__()
            ini = "zeros" if cero else "glorot_uniform"
            self.d1 = layers.Dense(oculto, activation="relu")
            self.d2 = layers.Dense(1, kernel_initializer=ini, bias_initializer="zeros")

        def call(self, x):
            return self.d2(self.d1(x))

    return MLP()


class EBMRelacional:
    """EBM con rasgos RELACIONALES de SWOW (24/11/2026).

    Para cada pista c_i y candidato w, tres rasgos que no dicen QUÉ palabra es w, solo cómo se relaciona con c_i:
        r_i(w) = [ ln(F[c_i, w] + ε),  ln(F[w, c_i] + ε),  cos(x_ci, x_w) ]      (ε = 1e-4)
    residual=True (la forma usada, decidida contigo):
        −E(c, w) = Σ_i ln(F[c_i, w] + F[w, c_i] + ε)   +   Σ_i MLP(r_i(w))
                   └── energía fija de SWOW (sin aprender) ┘   └── corrección aprendida, empieza en 0 ┘
        Al empezar a entrenar el EBM ES la energía fija; con la parada temprana sobre validación (que incluye la
        época 0) el modelo final nunca queda peor que ella en validación.
    residual=False (registro de la exploración): −E = Σ_i ln σ(MLP(r_i(w))).
    variante (25/11/2026, exploratorias contra el sobreajuste al generador de ítems, fijadas ANTES de entrenar):
        "libre":     la corrección usa los tres rasgos sin restricción (la corrida prerregistrada; aprendió a premiar
                     enlaces débiles, el sesgo del generador).
        "monotona":  la corrección no puede bajar cuando sube ln F[c_i, w] o ln F[w, c_i] ("más asociación nunca hace
                     menos probable la solución"): pesos de la primera capa ≥ 0 para esos dos rasgos y de la segunda
                     capa ≥ 0 (con ReLU, eso basta para que la red sea no decreciente en ellos). El coseno, libre.
        "semantica": la corrección solo ve el coseno; las fuerzas quedan solo en la parte fija.
    p(w | c) = exp(−E) / Z con Z exacta sobre todos los candidatos; máxima verosimilitud exacta con un ciclo propio
    (tf.GradientTape) porque los rasgos se arman por lote desde matrices dispersas.
    """
    EPS = 1e-4

    def __init__(self, fuerza, X, vocab, cand, oculto=16, semilla=0, residual=True, variante="libre"):
        import keras
        from scipy.sparse import csr_matrix
        assert variante in ("libre", "monotona", "semantica")
        self.X, self.cand, self.residual, self.variante = X, cand, residual, variante
        pv = {w: i for i, w in enumerate(vocab)}
        pc = {int(i): j for j, i in enumerate(cand)}
        filas, cols, vals, filas_b, cols_b, vals_b = [], [], [], [], [], []
        for c, fila in fuerza.items():
            if c not in pv:
                continue
            jc = pc.get(pv[c])
            for r, f in fila.items():
                j = pc.get(pv.get(r, -1))
                if j is not None:                       # F[c, w]: la pista c produce el candidato w
                    filas.append(pv[c]); cols.append(j); vals.append(f)
                if jc is not None and r in pv:          # F[w, r] visto desde r: el candidato c produce la pista r
                    filas_b.append(pv[r]); cols_b.append(jc); vals_b.append(f)
        n, m = len(vocab), len(cand)
        self.Fw = csr_matrix((vals, (filas, cols)), shape=(n, m))
        self.Fb = csr_matrix((vals_b, (filas_b, cols_b)), shape=(n, m))
        self.Xc = X[cand]
        keras.utils.set_random_seed(semilla)
        self.mlp = _MLP(oculto, cero=residual)
        self.mlp(np.zeros((1, 1 if variante == "semantica" else 3), np.float32))   # construye los pesos
        self.proyectar()

    def proyectar(self):
        """Variante monótona: pone en 0 los pesos negativos que romperían la monotonía (se llama tras cada paso)."""
        if self.variante != "monotona":
            return
        W1, b1, W2, b2 = self.mlp.get_weights()
        W1[:2] = np.maximum(W1[:2], 0.0)                # renglones de ln F[c, w] y ln F[w, c]
        self.mlp.set_weights([W1, b1, np.maximum(W2, 0.0), b2])

    def rasgos(self, pistas_idx):
        """(R, base): R = (lote, 3, candidatos, 3) y base = Σ_i ln(F[c_i, w] + F[w, c_i] + ε), (lote, candidatos)."""
        p = np.asarray(pistas_idx).ravel()
        Fw, Fb = self.Fw[p].toarray(), self.Fb[p].toarray()
        L, m = len(pistas_idx), len(self.cand)
        base = np.log(Fw + Fb + self.EPS).reshape(L, 3, m).sum(axis=1).astype(np.float32)
        R = np.stack([np.log(Fw + self.EPS), np.log(Fb + self.EPS), self.X[p] @ self.Xc.T], axis=-1).astype(np.float32)
        return R.reshape(L, 3, m, 3), base

    def _z(self, R, base):
        """−E a partir de los rasgos (tensores de TensorFlow)."""
        import tensorflow as tf
        if self.variante == "semantica":
            R = R[..., 2:3]                                               # solo el coseno
        s = tf.squeeze(self.mlp(R), -1)                                   # (lote, 3, candidatos)
        if self.residual:
            return base + tf.reduce_sum(s, axis=1)
        return tf.reduce_sum(tf.math.log_sigmoid(s), axis=1)

    def logits(self, pistas_idx, pos_cand=None):
        """−E(c, w) para cada candidato; con pos_cand, las pistas quedan en −inf."""
        R, base = self.rasgos(pistas_idx)
        z = self._z(R, base).numpy()
        return mascara_pistas(z, pistas_idx, pos_cand) if pos_cand is not None else z

    def logits_fijos(self, pistas_idx, pos_cand=None):
        """La energía fija de SWOW (sin aprender): −E_0 = Σ_i ln(F[c_i, w] + F[w, c_i] + ε)."""
        _, base = self.rasgos(pistas_idx)
        return mascara_pistas(base, pistas_idx, pos_cand) if pos_cand is not None else base

    def log_p(self, pistas_idx, pos_cand, tau=1.0, lote=32, fija=False):
        """ln p_τ(w | c), exacto (Z sumada sobre todos los candidatos). fija=True usa la energía sin aprender."""
        out = []
        for k in range(0, len(pistas_idx), lote):
            trozo = pistas_idx[k:k + lote]
            z = (self.logits_fijos(trozo, pos_cand) if fija else self.logits(trozo, pos_cand)) / tau
            mx = z.max(axis=1, keepdims=True)
            out.append(z - (mx + np.log(np.exp(z - mx).sum(axis=1, keepdims=True))))
        return np.vstack(out)

    def entrenar(self, pistas_idx, sol_pos, pos_cand, semilla, epocas=60, lote=32, val=0.1, paciencia=6, lr=3e-3,
                 imprimir=None):
        """Adam sobre −ln p(solución | pistas); 10 % aparte para la parada temprana (se guarda la mejor época,
        contando la época 0, antes de cualquier paso de gradiente)."""
        import keras
        import tensorflow as tf
        opt = keras.optimizers.Adam(lr)
        rng = np.random.default_rng(semilla)
        orden = rng.permutation(len(pistas_idx))
        n_val = int(round(val * len(orden)))
        iv, it = orden[:n_val], orden[n_val:]

        def perdida(idx):
            """−ln p(solución | pistas) promedio del lote, con Z exacta (softmax sobre todos los candidatos)."""
            R, base = self.rasgos(pistas_idx[idx])
            z = self._z(tf.convert_to_tensor(R), tf.convert_to_tensor(base))
            mask = np.zeros(z.shape, np.float32)
            for f, fila in enumerate(pistas_idx[idx]):
                for p in fila:
                    j = pos_cand.get(int(p))
                    if j is not None:
                        mask[f, j] = -1e9
            return tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(sol_pos[idx], z + mask))

        def validacion():
            return sum(float(perdida(iv[k:k + 64])) * len(iv[k:k + 64]) for k in range(0, len(iv), 64)) / len(iv)

        mejor = validacion()
        pesos, sin_mejora = [w.copy() for w in self.mlp.get_weights()], 0
        hist = dict(loss=[np.nan], val_loss=[mejor], mejor_epoca=0)
        if imprimir:
            imprimir(0, np.nan, mejor)
        for e in range(1, epocas + 1):
            perm = rng.permutation(it)
            tot = 0.0
            for k in range(0, len(perm), lote):
                idx = perm[k:k + lote]
                with tf.GradientTape() as cinta:
                    L = perdida(idx)
                grads = cinta.gradient(L, self.mlp.trainable_variables)
                opt.apply_gradients(zip(grads, self.mlp.trainable_variables))
                self.proyectar()
                tot += float(L) * len(idx)
            vl = validacion()
            hist["loss"].append(tot / len(it)); hist["val_loss"].append(vl)
            if imprimir:
                imprimir(e, hist["loss"][-1], vl)
            if vl < mejor - 1e-4:
                mejor, pesos, sin_mejora, hist["mejor_epoca"] = vl, [w.copy() for w in self.mlp.get_weights()], 0, e
            else:
                sin_mejora += 1
                if sin_mejora >= paciencia:
                    break
        self.mlp.set_weights(pesos)
        return hist


# =============================================================================================== 5b. búsqueda
class Utilidad:
    """u(w) = percentil de ln p(w|c) entre las palabras recuperadas en entrenamiento; niveles por tercios."""

    def __init__(self, lp_recuperadas):
        self.ref = np.sort(np.asarray(lp_recuperadas))
        u = self.u_de_lp(self.ref)
        self.cortes = np.quantile(u, [1 / 3, 2 / 3])
        niv = self.nivel(u)
        self.U = np.array([0.0] + [u[niv == k].mean() for k in (1, 2, 3)])

    def u_de_lp(self, lp):
        return np.searchsorted(self.ref, lp, side="right") / len(self.ref)

    def nivel(self, u):
        return np.searchsorted(self.cortes, u, side="right") + 1


class EntornoRATEnergia:
    """Las listas de exp1 (sin ruido); cada sondeo devuelve el nivel de la palabra según el EBM. Sin prueba de Schatz."""

    def __init__(self, pistas, soluciones, fuerza, T, lp_item, pos_vocab, pos_cand, util):
        self.pistas, self.soluciones, self.T = pistas, soluciones, T
        self.listas = listas_de_asociados(pistas, fuerza, T)
        self.lp, self.pos_vocab, self.pos_cand, self.util = lp_item, pos_vocab, pos_cand, util
        self.n, self.v, self.mejor, self.u_mejor, self.secuencia = [0, 0, 0], 0, None, -np.inf, []

    def u_de(self, w):
        j = self.pos_cand.get(self.pos_vocab.get(w, -1))
        return None if j is None or not np.isfinite(self.lp[j]) else float(self.util.u_de_lp(self.lp[j]))

    def sondear(self, i):
        w = self.listas[i][self.n[i]] if self.n[i] < len(self.listas[i]) else None
        self.n[i] += 1
        u = None if w is None else self.u_de(w)
        if u is None:
            return w, 0
        o = int(self.util.nivel(u))
        if u > self.u_mejor:
            self.mejor, self.u_mejor = w, u
        self.v = max(self.v, o)
        return w, o

    @property
    def sondeos(self):
        return sum(self.n)

    @property
    def correcto(self):
        return self.mejor in self.soluciones


def secuencia_de_niveles(env):
    """Los niveles que salen al sondear cada lista hasta T (para la creencia)."""
    return [[env.sondear(i)[1] for _ in range(env.T)] for i in range(3)]


def _sig(n, i):
    return tuple(x + (j == i) for j, x in enumerate(n))


def estados_energia(T):
    return [(n, v) for n in product(range(T + 1), repeat=3) if sum(n) <= T for v in range(4)]


class ModeloEnergia:
    """P(o | n, v, i): distribución empírica del nivel del siguiente sondeo de i, entre los ítems de entrenamiento
    cuyo mejor nivel en n es v (si hay menos de N_MIN, se condiciona solo a n). Como ModeloMetafora, con 3 listas."""

    def __init__(self, seqs, util, T):
        S = np.array(seqs)                                       # ítems x 3 x T
        self.U, self.T, self.P = util.U, T, {}
        for n, v in estados_energia(T):
            if sum(n) >= T:
                continue
            previo = np.zeros(len(S), int)
            for i in range(3):
                if n[i]:
                    previo = np.maximum(previo, S[:, i, :n[i]].max(axis=1))
            celda = previo == v
            for i in range(3):
                base = S[celda, i, n[i]] if celda.sum() >= N_MIN else S[:, i, n[i]]
                self.P[n, v, i] = np.bincount(base, minlength=4) / len(base)


ACCIONES = (0, 1, 2, "parar")


class BellmanEnergia:
    def __init__(self, modelo, T, c, horizonte=None):
        self.m, self.T, self.c = modelo, T, c
        self.horizonte = T if horizonte is None else horizonte
        self._V = lru_cache(maxsize=None)(self._valor)

    def q(self, n, v, a, k=None):
        k = self.horizonte if k is None else k
        if a == "parar":
            return 0.0
        if sum(n) >= self.T:
            return -np.inf
        total = -self.c
        for o, pr in enumerate(self.m.P[n, v, a]):
            if pr > 0:
                v2 = max(v, o)
                total += pr * (self.m.U[v2] - self.m.U[v] + (self._V(_sig(n, a), v2, k - 1) if k > 1 else 0.0))
        return total

    def _valor(self, n, v, k):
        if sum(n) >= self.T or k <= 0:
            return 0.0
        return max(self.q(n, v, a, k) for a in ACCIONES)

    def actuar(self, n, v):
        q = [self.q(n, v, a) for a in ACCIONES]
        return ACCIONES[max(range(4), key=lambda j: (q[j], -j))]


class EFEEnergia:
    """EFE-h1 (dp=False) o EFE-DP (dp=True) con preferencias aprendidas: ln C_β(o) = β R(o), R del EBM."""

    def __init__(self, modelo, T, c, beta, dp=False, precision=1024.0, precision_plan=1.0, epistemico=True, rng=None):
        self.m, self.T, self.c, self.beta, self.dp = modelo, T, c, beta, dp
        self.precision, self.precision_plan, self.epistemico = precision, precision_plan, epistemico
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self._Gk = lru_cache(maxsize=None)(self._G_k)

    def G1(self, n, v, a):
        if a == "parar":
            return 0.0
        P = self.m.P[n, v, a]
        R = np.array([self.m.U[max(v, o)] - self.m.U[v] - self.c for o in range(4)])
        return -self.beta * float(P @ R) - (entropia(P) if self.epistemico else 0.0)

    def _G_k(self, n, v, a, k):
        if a != "parar" and sum(n) >= self.T:
            return np.inf
        g = self.G1(n, v, a)
        if a == "parar" or k <= 1 or not self.dp:
            return g
        esperado = 0.0
        for o, pr in enumerate(self.m.P[n, v, a]):
            if pr <= 0:
                continue
            gs = np.array([self._Gk(_sig(n, a), max(v, o), a2, k - 1) for a2 in ACCIONES])
            f = np.isfinite(gs)
            x = -self.precision_plan * (gs[f] - gs[f].min())
            qd = np.exp(x) / np.exp(x).sum()
            esperado += pr * float(qd @ gs[f])
        return g + esperado

    def G(self, n, v, a):
        return self._Gk(n, v, a, self.T - sum(n) + 1)

    def actuar(self, n, v):
        g = np.array([self.G(n, v, a) for a in ACCIONES])
        x = -self.precision * (g - g[np.isfinite(g)].min())
        e = np.where(np.isfinite(g), np.exp(x), 0.0)
        return ACCIONES[int(self.rng.choice(4, p=e / e.sum()))]

    def actuar_determinista(self, n, v):
        g = [self.G(n, v, a) for a in ACCIONES]
        return ACCIONES[min(range(4), key=lambda j: (round(g[j], 12), j))]


class AleatorioEnergia:
    """Control: sondea una pista al azar y nunca para (agota T); responde la de mayor u."""

    def __init__(self, rng=None):
        self.rng = rng if rng is not None else np.random.default_rng(0)

    def actuar(self, n, v):
        return int(self.rng.integers(3))


def jugar_energia(agente, env):
    while sum(env.n) < env.T:
        a = agente.actuar(tuple(env.n), env.v)
        if a == "parar":
            break
        env.secuencia.append(a)
        env.sondear(a)
    return env


def creencia_energia(lp_de_item, items, P, fuerza, pv, pc, T, lote=32):
    """La creencia de 5b con los ítems de entrenamiento (la misma cuenta que exp/exp5_ebm/exp5_rat.py):
    Utilidad = percentiles de ln p(w | c) de las palabras recuperadas (primeros T de cada lista) y
    ModeloEnergia = P(o | n, v, i). lp_de_item(P_lote) devuelve ln p para un lote de índices de pistas."""
    listas = [listas_de_asociados((r.pista1, r.pista2, r.pista3), fuerza, T) for r in items.itertuples()]
    por_item, todos = [], []
    for k in range(0, len(items), lote):
        for f, ls in zip(lp_de_item(P[k:k + lote]), listas[k:k + lote]):
            d = {}
            for w in {w for l in ls for w in l}:
                j = pc.get(pv.get(w, -1))
                if j is not None and np.isfinite(f[j]):
                    d[j] = float(f[j])
            por_item.append(d)
            todos += list(d.values())
    util = Utilidad(todos)
    seqs = [secuencia_de_niveles(EntornoRATEnergia((r.pista1, r.pista2, r.pista3), {r.solucion}, fuerza, T, d, pv, pc, util))
            for r, d in zip(items.itertuples(), por_item)]
    return util, ModeloEnergia(seqs, util, T)
