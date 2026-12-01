"""Vectores de palabras sacados de SWOW mismo (para el experimento 5, el EBM), sin datos externos. 24/11/2026.

Procedimiento (el de De Deyne et al., 2019, para SWOW, salvo que aquí se simetriza para incluir respuestas):
  1. W = F + F^T: la red de asociación sin dirección (F[c][r] = fuerza c -> r). Así también tienen vector las
     palabras que solo aparecen como respuesta (6 pistas de Bowden y ~20 % de las soluciones generadas).
  2. Solo los nodos con al menos `min_grado` vecinos (los de 1 o 2 son respuestas idiosincráticas de una persona).
  3. PPMI: PMI(i, j) = ln( P(i, j) / (P(i) P(j)) ), con P(i, j) = W_ij / ΣW; se dejan solo los positivos.
     Quita el efecto de que las palabras frecuentes se asocian con todo.
  4. SVD truncada de la PPMI (k dimensiones): X = U sqrt(S). Cada renglón se normaliza a longitud 1, así que el
     producto punto entre dos vectores es su coseno.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds


def matriz_simetrica(fuerza, min_grado=3):
    """(W simétrica dispersa, vocabulario ordenado) con los nodos de grado >= min_grado."""
    pares = {}
    for c, fila in fuerza.items():
        for r, f in fila.items():
            if r == c:
                continue
            a, b = (c, r) if c < r else (r, c)
            pares[a, b] = pares.get((a, b), 0.0) + f
    grado = {}
    for a, b in pares:
        grado[a] = grado.get(a, 0) + 1
        grado[b] = grado.get(b, 0) + 1
    vocab = sorted(w for w, g in grado.items() if g >= min_grado)
    idx = {w: i for i, w in enumerate(vocab)}
    filas, cols, vals = [], [], []
    for (a, b), f in pares.items():
        if a in idx and b in idx:
            filas += [idx[a], idx[b]]
            cols += [idx[b], idx[a]]
            vals += [f, f]
    n = len(vocab)
    return csr_matrix((vals, (filas, cols)), shape=(n, n)), vocab


def ppmi(W):
    """PPMI de una matriz simétrica dispersa de pesos."""
    W = W.tocoo()
    total = W.data.sum()
    marg = np.asarray(W.sum(axis=1)).ravel() / total
    pmi = np.log((W.data / total) / (marg[W.row] * marg[W.col]))
    keep = pmi > 0
    return csr_matrix((pmi[keep], (W.row[keep], W.col[keep])), shape=W.shape)


def vectores_swow(fuerza, k=100, min_grado=3, semilla=0):
    """Devuelve (X, vocab): X es len(vocab) x k con renglones de norma 1."""
    W, vocab = matriz_simetrica(fuerza, min_grado)
    M = ppmi(W)
    v0 = np.random.default_rng(semilla).standard_normal(M.shape[0])      # arranque fijo: la SVD es reproducible
    U, S, _ = svds(M, k=k, v0=v0)
    orden = np.argsort(S)[::-1]
    X = U[:, orden] * np.sqrt(S[orden])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X.astype(np.float32), vocab


def vecinos_cercanos(X, vocab, palabra, k=8):
    i = vocab.index(palabra)
    sim = X @ X[i]
    return [(vocab[j], round(float(sim[j]), 3)) for j in np.argsort(-sim)[1:k + 1]]
