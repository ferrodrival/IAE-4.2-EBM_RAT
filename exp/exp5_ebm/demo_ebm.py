"""Lógica de la demostración del Exp. 5 (la usa el notebook de Marimo exp5_marimo_rat.py): cargar SWOW y el EBM, proponer soluciones, jugar la búsqueda de 5b paso a paso (Bellman,
EFE-h1, EFE-DP, Q-learning y aleatorio) y preparar los datos de las guías visuales (guia_visual.py)."""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
sys.path.insert(0, str(RAIZ))
from src import rutas                                                     # noqa: E402
from src.leer_swow import leer_swow                                       # noqa: E402
from src.vectores_swow import vectores_swow                               # noqa: E402
from src.ebm_rat import (candidatos, EBMRelacional, creencia_energia, EntornoRATEnergia, BellmanEnergia,   # noqa: E402
                         EFEEnergia, AleatorioEnergia)
from src.pomdp_busqueda import listas_de_asociados                        # noqa: E402
from src.qlearning_energia import EntornoRATEnergiaQL, QLearningEnergia, entrenar_ql   # noqa: E402

T, C = 10, 0.04
CARPETAS = {"libre": "raw", "monotona": "raw_monotona", "semantica": "raw_semantica"}
AGENTES = ["EFE-DP", "EFE-h1", "Bellman (T)", "Q-learning", "Aleatorio"]
PESOS_QL = ["sondear: 1", "sondear: n_i/T", "sondear: Σn/T", "sondear: f", "sondear: ln f", "sondear: v/3",
            "parar: 1", "parar: Σn/T", "parar: v/3"]


CARPETAS_ES = {"libre": "raw_es_libre", "monotona": "raw_es_monotona", "semantica": "raw_es_semantica"}  # exp5_rat_idiomas.py
EJEMPLO = {"en": ("cottage", "swiss", "cake"), "es": ("carruaje", "galante", "yelmo")}


def carpeta(variante, cod="en"):
    """Dónde están los pesos del EBM y su entrenamiento: en inglés, los de exp5_rat.py; en español, los de
    exp5_rat_idiomas.py (mismas semillas y mismo entrenamiento)."""
    return AQUI / (CARPETAS if cod == "en" else CARPETAS_ES)[variante]


def generados(variante, cod="en"):
    """28/11/2026: resultados en los 397 ítems generados de prueba, con el MISMO procedimiento en los dos idiomas
    (exp5_rat_idiomas.py): raw_en_<variante>/ y raw_es_<variante>/."""
    return AQUI / f"raw_{cod}_{variante}"


def _pesos_ql_guardados(tarea, idioma, energia, semilla, variante="monotona"):
    """Los pesos del Q-learning de 5b. RAT: los de exp5_rat_idiomas.py en los dos idiomas (mismo procedimiento; en
    inglés, si todavía no está, los de exp5_qlearning.py). Metáforas: los de exp5_qlearning.py."""
    arch = generados(variante, idioma) / "exp5_ql_pesos.csv" if tarea == "RAT" else None
    if arch is None or not arch.exists():
        arch = AQUI / "raw_qlearning" / f"exp5_ql_pesos_{variante}.csv"
    if not arch.exists():
        return None
    t = pd.read_csv(arch)
    f = t[(t.tarea == tarea) & (t.idioma == idioma) & (t.energia == energia) & (t.semilla == semilla)]
    return f[PESOS_QL].values[0].astype(float) if len(f) else None


@lru_cache(maxsize=2)
def datos(cod="en"):
    """SWOW (EN o RP), vectores, candidatos, ítems y el EBM fijo de un idioma (se cargan una vez; ~1 minuto)."""
    fuerza, _ = leer_swow(rutas.SWOW_EN_R123 if cod == "en" else rutas.SWOW_RP_R123)
    X, vocab = vectores_swow(fuerza)
    pv = {w: i for i, w in enumerate(vocab)}
    cand = candidatos(vocab)
    pc = {int(i): j for j, i in enumerate(cand)}
    v4 = pd.read_csv(rutas.DATOS / f"items_{cod}_v5.csv", keep_default_na=False)   # 28/11: v5, 1,592 + 397 en los dos idiomas
    v4 = v4[v4.apply(lambda r: all(x in pv for x in (r.pista1, r.pista2, r.pista3)) and pv.get(r.solucion, -1) in pc, axis=1)]
    entren = v4[v4.particion == "entrenamiento"].reset_index(drop=True)
    prueba = v4[v4.particion == "prueba"].reset_index(drop=True)
    P_entren = np.array([[pv[x] for x in (r.pista1, r.pista2, r.pista3)] for r in entren.itertuples()])
    bowden = pd.read_csv(rutas.BOWDEN) if cod == "en" else None
    return dict(cod=cod, fuerza=fuerza, X=X, vocab=vocab, pv=pv, cand=cand, pc=pc, entren=entren, prueba=prueba,
                P_entren=P_entren, bowden=bowden, fijo=EBMRelacional(fuerza, X, vocab, cand, semilla=0))


def energias_disponibles(cod="en"):
    """'fija' y, por variante, la semilla 0 si ya está entrenada."""
    return ["fija"] + [f"{v} (semilla 0)" for v in (CARPETAS if cod == "en" else CARPETAS_ES)
                       if (carpeta(v, cod) / "semilla_00.npz").exists()]


def disponible(nombre, cod="en"):
    """Si los pesos de esa energía y semilla ya existen (la fija siempre)."""
    if nombre == "fija":
        return True
    variante, k = nombre.split(" (semilla ")
    return (carpeta(variante, cod) / f"semilla_{int(k.rstrip(')')):02d}.npz").exists()


@lru_cache(maxsize=12)
def ebm(nombre, cod="en"):
    """(modelo, es_fija) de la energía elegida."""
    d = datos(cod)
    if nombre == "fija":
        return d["fijo"], True
    variante, k = nombre.split(" (semilla ")
    e = EBMRelacional(d["fuerza"], d["X"], d["vocab"], d["cand"], semilla=0, variante=variante)
    z = np.load(carpeta(variante, cod) / f"semilla_{int(k.rstrip(')')):02d}.npz", allow_pickle=True)
    e.mlp.set_weights([z[f"w{i}"] for i in range(4)])
    return e, False


@lru_cache(maxsize=12)
def creencia(nombre, cod="en"):
    d = datos(cod)
    e, fija = ebm(nombre, cod)
    return creencia_energia(lambda P: e.log_p(P, d["pc"], fija=fija), d["entren"], d["P_entren"], d["fuerza"], d["pv"],
                            d["pc"], T)


def solucion_bowden(pistas, cod="en"):
    """La solución conocida del ítem: en inglés, de Bowden (con el % humano a 15 s) y, si no está ahí, de los ítems
    generados en inglés (28/11/2026, como en español); en español, de los ítems generados."""
    def generados(c):
        d = datos(c)
        v = pd.concat([d["entren"], d["prueba"]])
        s = v[(v.pista1 == pistas[0]) & (v.pista2 == pistas[1]) & (v.pista3 == pistas[2])]
        return ({s.solucion.iloc[0]}, None) if len(s) else (set(), None)
    if cod == "es":
        return generados("es")
    b = datos()["bowden"]
    s = b[(b.pista1.str.lower() == pistas[0]) & (b.pista2.str.lower() == pistas[1]) & (b.pista3.str.lower() == pistas[2])]
    if len(s):
        return {x.strip().lower() for x in str(s.solucion.iloc[0]).split("/")}, int(s.pct_15s.iloc[0])
    return generados("en")


def _pistas(p1, p2, p3, cod):
    """En español SWOW distingue mayúsculas ("Papa"/"papa"): se respeta lo escrito si existe; si no, en minúsculas."""
    pv = datos(cod)["pv"]
    return tuple(x.strip() if (cod == "es" and x.strip() in pv) else x.strip().lower() for x in (p1, p2, p3))


def proponer(p1, p2, p3, nombre, tau, semilla=0, k=10, cod="en"):
    """Las k palabras más probables con p_τ, 10 muestras exactas y, si el ítem es conocido, el lugar de la solución."""
    d = datos(cod)
    pistas = _pistas(p1, p2, p3, cod)
    faltan = [w for w in pistas if w not in d["pv"]]
    if faltan:
        return pd.DataFrame(), f"No están en el vocabulario de SWOW: {', '.join(faltan)}", None
    if not disponible(nombre, cod):
        return pd.DataFrame(), (f"La energía «{nombre}» en {cod} todavía no está entrenada (exp5_rat_es.py puede seguir "
                                "corriendo). Elige la fija u otra semilla."), None
    e, fija = ebm(nombre, cod)
    P = np.array([[d["pv"][w] for w in pistas]])
    z = (e.logits_fijos(P, d["pc"]) if fija else e.logits(P, d["pc"]))[0]
    lp = e.log_p(P, d["pc"], tau=float(tau), fija=fija)[0]
    top = np.argsort(-lp)[:k]
    tabla = pd.DataFrame({"lugar": range(1, k + 1), "palabra": [d["vocab"][d["cand"][j]] for j in top],
                          "−E": np.round(z[top], 3), "p_τ": np.round(np.exp(lp[top]), 4)})
    p = np.exp(lp) / np.exp(lp).sum()
    muestras = [d["vocab"][d["cand"][j]] for j in np.random.default_rng(int(semilla)).choice(len(p), 10, p=p)]
    texto = f"**10 muestras de p_τ (τ = {tau}):** {', '.join(muestras)}"
    sols, pct = solucion_bowden(pistas, cod)
    if sols:
        idx = [d["pc"][d["pv"][s]] for s in sols if d["pv"].get(s, -1) in d["pc"]]
        lugar = min(int((lp > lp[j]).sum()) + 1 for j in idx)
        etiqueta = ("Ítem de Bowden" if pct is not None else
                    f"Ítem generado en {'inglés' if cod == 'en' else 'español'}")
        texto += (f"\n\n**{etiqueta}.** Solución: "
                  f"*{', '.join(sorted(sols))}*, en el lugar {lugar}; P_τ(muestra = solución) = {np.exp(lp[idx]).sum():.3f}"
                  + (f"; la resuelve el {pct}% de las personas a 15 s." if pct is not None else "."))
    lp1 = e.log_p(P, d["pc"], fija=fija)[0]
    return tabla, texto, (pistas, lp1)


def _semilla_de(nombre, semilla):
    """La semilla del Q-learning: la del EBM si la energía es aprendida; la elegida aparte si es la fija."""
    return int(semilla) if nombre == "fija" else int(nombre.split("semilla ")[1].rstrip(")"))


@lru_cache(maxsize=8)
def q_learning(nombre, semilla=0, cod="en"):
    """El Q-learning de 5b para esta energía: los pesos de exp5_qlearning.py si existen; si no (otra variante o
    semilla), lo entrena aquí igual (3 épocas con los ítems de entrenamiento, ~1 min). Devuelve (agente, origen)."""
    d = datos(cod)
    util, _ = creencia(nombre, cod)
    k = _semilla_de(nombre, semilla)
    variante = "monotona" if nombre == "fija" else nombre.split(" (semilla ")[0]
    ag = QLearningEnergia(T, C, 0.01)
    w = _pesos_ql_guardados("RAT", cod, "fija" if nombre == "fija" else "aprendida", k, variante)
    if w is not None:
        ag.w = w
        return ag, "pesos guardados por el experimento"
    e, fija = ebm(nombre, cod)
    items = []
    for j in range(0, len(d["entren"]), 32):
        lote = d["entren"].iloc[j:j + 32]
        for f, r in zip(e.log_p(d["P_entren"][j:j + 32], d["pc"], fija=fija), lote.itertuples()):
            ps = (r.pista1, r.pista2, r.pista3)
            dd = {}
            for wd in {x for l in listas_de_asociados(ps, d["fuerza"], T) for x in l}:
                c = d["pc"].get(d["pv"].get(wd, -1))
                if c is not None and np.isfinite(f[c]):
                    dd[c] = float(f[c])
            items.append((ps, r.solucion, dd))
    rng = np.random.default_rng(k)
    ag.rng = rng
    entrenar_ql(ag, items, lambda ps, s_, dd: EntornoRATEnergiaQL(ps, {s_}, d["fuerza"], T, dd, d["pv"], d["pc"], util),
                util.U, 3, rng)
    return ag, "entrenado ahora (3 épocas)"


def buscar_detalle(pistas, lp1, nombre, agente, beta, semilla=0, cod="en"):
    """Juega la búsqueda de 5b con el agente elegido. Devuelve la traza (tabla), la respuesta (texto) y el
    recorrido (para dibujarlo): las listas de asociados y cada paso con su lista, lugar, palabra, nivel, v y mejor."""
    d = datos(cod)
    util, modelo = creencia(nombre, cod)
    b = float(beta)
    bb = 1e9 if np.isinf(b) else b
    origen = ""
    if agente == "Q-learning":
        ag, origen = q_learning(nombre, int(semilla) if nombre == "fija" else 0, cod)
    else:
        ag = {"EFE-DP": lambda: EFEEnergia(modelo, T, C, bb, dp=True), "EFE-h1": lambda: EFEEnergia(modelo, T, C, bb),
              "Bellman (T)": lambda: BellmanEnergia(modelo, T, C), "Aleatorio": lambda: AleatorioEnergia()}[agente]()
    sols, _ = solucion_bowden(pistas, cod)
    env = EntornoRATEnergiaQL(pistas, sols, d["fuerza"], T, lp1, d["pv"], d["pc"], util)
    filas, pasos = [], []
    while sum(env.n) < T:
        n, v = tuple(env.n), env.v
        if isinstance(ag, EFEEnergia):
            val = {f"G({a})": round(float(ag.G(n, v, a)), 3) for a in (0, 1, 2, "parar")}
            a = ag.actuar_determinista(n, v)
        elif isinstance(ag, BellmanEnergia):
            val = {f"Q({a})": round(float(ag.q(n, v, a)), 3) for a in (0, 1, 2, "parar")}
            a = ag.actuar(n, v)
        elif isinstance(ag, QLearningEnergia):
            val = {f"Q({a})": round(q, 3) for a, q in ag.valores(n, v, env).items()}
            a = ag.actuar(n, v, env)
        else:
            val, a = {}, ag.actuar(n, v)
        if a == "parar":
            filas.append({"paso": len(filas) + 1, "n": str(n), "v": v, **val, "acción": "parar"})
            pasos.append(dict(lista=None, lugar=None, palabra=None, o=None, v=v, mejor=env.mejor, valores=val))
            break
        lugar = env.n[a]
        w, o = env.sondear(a)
        filas.append({"paso": len(filas) + 1, "n": str(n), "v": v, **val, "acción": f"sondear {pistas[a]}", "palabra": w,
                      "nivel o": o, "mejor": env.mejor})
        pasos.append(dict(lista=a, lugar=lugar, palabra=w, o=o, v=env.v, mejor=env.mejor, valores=val))
    resp = f"**Respuesta: {env.mejor}** tras {env.sondeos} sondeos"
    if sols:
        resp += f" — {'correcta' if env.correcto else 'incorrecta'} (solución: {', '.join(sorted(sols))})."
    if origen:
        resp += f" (Q-learning: {origen}; no usa β.)"
    recorrido = dict(nombres=list(pistas), listas=[list(l) for l in env.listas], pasos=pasos, mejor=env.mejor,
                     soluciones=sorted(sols), presupuesto=T)
    return pd.DataFrame(filas), resp, recorrido


def buscar(pistas, lp1, nombre, agente, beta, semilla=0, cod="en"):
    """Juega la búsqueda de 5b con el agente elegido y devuelve la traza paso a paso y la respuesta."""
    return buscar_detalle(pistas, lp1, nombre, agente, beta, semilla, cod)[:2]


def grafo_5a(pistas, nombre, tau, k=8, semilla=0, cod="en"):
    """Lo que dibuja la guía visual de 5a: las k candidatas más probables (y la solución de Bowden si no entra), con
    las fuerzas F[c, w] y F[w, c] de cada pista, la energía fija, la corrección aprendida, p_τ y 10 muestras."""
    d = datos(cod)
    e, fija = ebm(nombre, cod)
    P = np.array([[d["pv"][w] for w in pistas]])
    z0 = e.logits_fijos(P, d["pc"])[0]
    z = z0 if fija else e.logits(P, d["pc"])[0]
    lp = e.log_p(P, d["pc"], tau=float(tau), fija=fija)[0]
    orden = [int(j) for j in np.argsort(-lp)[:k]]
    sols, _ = solucion_bowden(pistas, cod)
    for s_ in sols:
        j = d["pc"].get(d["pv"].get(s_, -1))
        if j is not None and j not in orden:
            orden.append(j)
    p = np.exp(lp) / np.exp(lp).sum()
    cuenta = pd.Series([int(j) for j in np.random.default_rng(int(semilla)).choice(len(p), 10, p=p)]).value_counts()
    f = d["fuerza"]
    cands = []
    for j in orden:
        w = d["vocab"][d["cand"][j]]
        cands.append(dict(palabra=w, ida=[float(f.get(c, {}).get(w, 0.0)) for c in pistas],
                          vuelta=[float(f.get(w, {}).get(c, 0.0)) for c in pistas], E_fija=float(z0[j]),
                          correccion=float(z[j] - z0[j]), menos_E=float(z[j]), p=float(np.exp(lp[j])),
                          lugar=int((lp > lp[j]).sum()) + 1, muestras=int(cuenta.get(j, 0)), solucion=w in sols))
    return dict(pistas=list(pistas), candidatas=cands, tau=float(tau), fija=fija,
                muestras_fuera=int(10 - sum(c["muestras"] for c in cands)), n_candidatas=len(d["cand"]))


# =============================================================================================== datos de las gráficas
@lru_cache(maxsize=2)
def pomdp_rat(cod="en"):
    """La creencia del POMDP del RAT (Exp. 1) y su modelo generativo explícito, con los ítems de entrenamiento del
    idioma: K = lugar de la primera palabra enlazada con las tres pistas en cada lista, Q = si es la solución."""
    from src.invertir_grafo import invertir_grafo
    from src.pomdp_busqueda import primer_acierto_por_lista, ModeloCreencia
    from src.modelo_generativo import ModeloGenerativoRAT
    d = datos(cod)
    ent = invertir_grafo(d["fuerza"])
    kq = [primer_acierto_por_lista((r.pista1, r.pista2, r.pista3), {r.solucion}, d["fuerza"], ent, T) for r in d["entren"].itertuples()]
    K, Q = np.array([a for a, _ in kq]), np.array([b for _, b in kq])
    return ModeloCreencia(K, Q, T), ModeloGenerativoRAT(K, Q, T, C)


@lru_cache(maxsize=8)
def ql_pomdp(cod="en", episodios=50000, semilla=0):
    """Q-learning tabular en el POMDP (src/qlearning_pomdp.py), entrenado con episodios del modelo generativo, y el
    Bellman exacto (que sí usa la creencia). Devuelve (ql, bellman, retorno real de cada política por ítem)."""
    from src.qlearning_pomdp import QLearningPOMDP, retorno_real
    from src.agente_bellman import BellmanBusqueda
    creencia, modelo = pomdp_rat(cod)
    ql = QLearningPOMDP(modelo, T, C, rng=np.random.default_rng(int(semilla))).entrenar(int(episodios))
    bell = BellmanBusqueda(creencia, T, C)
    ret = {"Q-learning": retorno_real(modelo, lambda n: ql.actuar(n), T, C),
           "Bellman (T)": retorno_real(modelo, bell.actuar, T, C)}
    return ql, bell, ret


NOMBRE_ENERGIA = {"fija": "fija", "libre": "libre", "monotona": "monótona", "semantica": "semántica"}


def _raw(cod, variante):
    return carpeta(variante, cod)


@lru_cache(maxsize=2)
def resultados_5a(cod="en"):
    """Por semilla, energía y conjunto: top-1, top-10 y P_τ(solución) para cada τ.
    Los dos idiomas: fija, libre, monótona y semántica en los 397 generados de prueba (exp5_rat_idiomas.py, mismo
    procedimiento). Inglés, además: Bowden (144, exp5_rat.py)."""
    fuentes = [("generados prueba", v, generados(v, cod) / "exp5_5a_por_item.csv") for v in CARPETAS]
    if cod == "en":                                               # de exp5_rat.py solo Bowden (sus generados eran v4)
        fuentes += [("Bowden", v, _raw("en", v) / "exp5_5a_por_item.csv") for v in CARPETAS]
    filas = []
    for conjunto, v, arch in fuentes:
        if not arch.exists():
            continue
        a = pd.read_csv(arch)
        a = a[a.conjunto == conjunto]
        if v != "monotona":
            a = a[a.energia == "aprendida"]                       # la fija es la misma en todas las variantes
        a = a.assign(energia=np.where(a.energia == "fija", "fija", NOMBRE_ENERGIA[v]))
        taus = [c for c in a.columns if c.startswith("p_tau_")]
        g = a.groupby(["energia", "conjunto", "semilla"])
        r = g.agg(top1=("rango", lambda x: (x == 1).mean()), top10=("rango", lambda x: (x <= 10).mean()),
                  ln_p_sol=("ln_p_sol", "mean")).join(g[taus].mean()).reset_index()
        filas.append(r)
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()


@lru_cache(maxsize=2)
def entrenamiento(cod="en"):
    """Pérdida de validación por época y semilla de cada variante (de raw*/exp5_entrenamiento.csv)."""
    filas = []
    for v in (CARPETAS if cod == "en" else CARPETAS_ES):
        arch = _raw(cod, v) / "exp5_entrenamiento.csv"
        if arch.exists():
            filas.append(pd.read_csv(arch).assign(variante=NOMBRE_ENERGIA[v]))
    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()


def _familia(agente):
    if agente.startswith("EFE"):
        fam, b = agente.split(" b=")
        return fam, b
    return agente, "-"


@lru_cache(maxsize=2)
def resultados_5b(cod="en"):
    """Por conjunto, semilla, energía y agente: acierto, sondeos y ARC medios. Los dos idiomas: los 397 generados de
    prueba (exp5_rat_idiomas.py, mismo procedimiento, con Q-learning en los episodios). Inglés, además: Bowden (144;
    exp5_rat.py y el Q-learning de exp5_qlearning.py). La fija se lee una sola vez (de la monótona)."""
    fuentes = [("generados prueba", v, generados(v, cod) / "exp5_5b_episodios.csv") for v in CARPETAS]
    if cod == "en":
        fuentes += [("Bowden", v, carpeta(v, "en") / "exp5_5b_episodios.csv") for v in CARPETAS]
        fuentes += [("Bowden", v, AQUI / "raw_qlearning" / f"exp5_ql_rat_{v}_episodios.csv") for v in CARPETAS]
    partes = []
    for conjunto, v, arch in fuentes:
        if not arch.exists():
            continue
        e = pd.read_csv(arch, keep_default_na=False, na_values=[""])
        if v != "monotona":
            e = e[e.energia == "aprendida"]
        partes.append(e.assign(energia=np.where(e.energia == "fija", "fija", NOMBRE_ENERGIA[v]), conjunto=conjunto))
    if not partes:
        return pd.DataFrame()
    b = pd.concat(partes, ignore_index=True)
    b = b[~b.agente.isin(["Bellman miope"])]
    r = b.groupby(["conjunto", "energia", "agente", "semilla"])[["correcto", "sondeos", "ARC"]].mean().reset_index()
    fam = r.agente.map(_familia)
    r["familia"], r["beta"] = [f for f, _ in fam], [x for _, x in fam]
    return r
