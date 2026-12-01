# /// script
# [tool.marimo.display]
# theme = "dark"
# ///
import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", app_title="Exp. 5, RAT: POMDP, EBM (5a) y búsqueda (5b)")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Experimento 5 en el RAT: el modelo generativo, el EBM (5a) y la búsqueda (5b)

    Tres partes, **cada una con su propio panel de controles, su idioma (inglés o español), gráficas interactivas y
    tablas dinámicas** (se ordenan, filtran y buscan; en las gráficas, pasar el mouse muestra los valores y hacer clic en
    la leyenda o en un punto filtra la tabla de abajo):

    1. **El POMDP explícito**: el modelo generativo del agente (estado oculto, prior, verosimilitud, preferencias y $G$).
    2. **5a, el EBM**: la energía de cada palabra como solución de las tres pistas y el muestreo con temperatura $\tau$.
    3. **5b, la búsqueda**: el agente sondea las listas de SWOW con preferencias tomadas de la energía. Cinco agentes:
       **EFE-DP, EFE-h1, Bellman (T), Q-learning y Aleatorio**.

    **β contra τ.** β es la precisión de las preferencias de un **agente**, $\ln C_\beta(o)=\beta R(o)$: cuánto pesa la
    recompensa frente a la información. Por eso aparece en las partes 1 y 3, donde hay un agente que decide. En la parte 2
    no hay agente; su control equivalente es la temperatura τ del muestreo, $p(w)\propto e^{-E/\tau}$ (la misma forma, con
    τ en el papel de 1/β), que dice qué tan variadas salen las respuestas.

    **Las energías** (todas dan $p_\tau(w\mid c) \propto e^{-E(c,w)/\tau}$ sobre las palabras sueltas de SWOW):

    | Energía | Qué es | Idiomas |
    |---|---|---|
    | **fija** | $-E_0=\sum_i \ln(F[c_i,w]+F[w,c_i]+\varepsilon)$: solo SWOW, **no aprende nada**. Baja si $w$ está enlazada con fuerza a las tres pistas. | en, es |
    | **libre** | fija + una corrección aprendida (red de 81 parámetros) con tres rasgos por pista: fuerza pista→$w$, fuerza $w$→pista y coseno de los vectores. **Sin restricciones**: aprendió el sesgo del generador de ítems. | en, es |
    | **monótona** | la misma corrección, pero **no puede bajar cuando sube una fuerza** (pesos ≥ 0). Es la que usa 5b. | en, es |
    | **semántica** | la corrección **solo ve el coseno** (el parecido de significado). | en, es |

    **Inglés y español, en las mismas condiciones.** Los dos idiomas hacen exactamente lo mismo y solo cambia SWOW
    (SWOW-EN o SWOW-RP): los mismos 1,592 ítems generados de entrenamiento y 397 de prueba por idioma (generados con la
    misma regla, `items_<idioma>_v5.csv`), las mismas 20 semillas, el mismo entrenamiento del EBM y los mismos agentes
    (`exp5_rat_idiomas.py`). El inglés tiene, además, los 144 ítems de Bowden, que tienen el % de personas que los
    resuelven y no existen en español (`exp5_rat.py`, la prueba prerregistrada).

    La primera carga de cada idioma tarda 1 a 2 minutos; elegir otra energía o semilla tarda ~20 s la primera vez.
    """)
    return


@app.cell
def _(mo):
    import sys
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import altair as alt
    _dir = Path(mo.notebook_dir() or Path.cwd())
    RAIZ = next(p for p in [_dir, *_dir.parents, Path.cwd(), *Path.cwd().parents] if (p / "src" / "rutas.py").exists())
    EXP5 = RAIZ / "exp" / "exp5_ebm"
    for _p in (RAIZ, EXP5):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
    try:
        sys.stdout.reconfigure(errors="replace")      # con `marimo run` en Windows, β y τ no caben en cp1252
    except Exception:
        pass
    import demo_ebm as demo
    import guia_visual as gv
    from src.modelo_generativo import OBS, ACCIONES
    from src.agente_efe import AgenteEFE
    T, C = 10, 0.04
    COLORES = {"EFE-DP": "#F5B78E", "EFE-h1": "#C3A6E0", "Bellman (T)": "#A8D8EA", "Q-learning": "#F2DE8A",
               "Aleatorio": "#9a9a9a", "fija": "#9a9a9a", "libre": "#F4AFC8", "monótona": "#BBDD8C",
               "semántica": "#9DB8E8"}

    def escala(dominio):
        """Escala de color fija por nombre (la misma en todas las gráficas)."""
        return alt.Scale(domain=list(dominio), range=[COLORES.get(x, "#cccccc") for x in dominio])

    def oscuro(grafica):
        """Tema oscuro para Altair, con fondo transparente."""
        return (grafica.configure(background="transparent")
                .configure_axis(labelColor="#dddddd", titleColor="#dddddd", gridColor="#3a3a3a", domainColor="#777777",
                                tickColor="#777777")
                .configure_legend(labelColor="#dddddd", titleColor="#dddddd")
                .configure_title(color="#eeeeee", fontSize=13, anchor="start")
                .configure_header(labelColor="#dddddd", titleColor="#dddddd")
                .configure_view(stroke=None))

    def energias_de(cod):
        """Las energías del RAT en cada idioma: {etiqueta: clave}."""
        _todas = {"fija": "fija", "libre": "libre", "monótona": "monotona", "semántica": "semantica"}
        return {k: v for k, v in _todas.items() if v == "fija" or demo.disponible(f"{v} (semilla 0)", cod)}

    def nombre_de(clave, semilla):
        return "fija" if clave == "fija" else f"{clave} (semilla {semilla})"

    COLUMNAS = {
        # parte 1, el POMDP
        "acción": "la acción evaluada: sondear la pista 1, 2 o 3, o parar (rendirse)",
        "riesgo −βE[R]": "riesgo: −β × recompensa esperada de la acción (más bajo = más recompensa)",
        "información H[Q]": "entropía de lo que se espera observar: cuánto se aprendería (se resta en G)",
        "G": "energía libre esperada = riesgo − información; el agente elige la acción con G más baja",
        "paso": "número de decisión dentro del episodio (1 = la primera)",
        "n": "sondeos ya hechos en cada pista (n1, n2, n3) antes de decidir",
        "observación": "lo que devolvió el sondeo: acierto, fallo, sigue o rendirse",
        "Q Bellman": "valor esperado de la acción calculado con el modelo (Bellman, β = ∞); gana el más alto",
        "Q aprendido": "Q(n, a) que aprendió Q-learning sin modelo, solo jugando episodios; gana el más alto",
        "recompensa por ítem": "recompensa media real de la política: +1 − c al acertar, −c por sondeo",
        "quién": "el EBM (su palabra más probable) o el agente de 5b que buscó",
        "respuesta": "la palabra que propone el EBM o la mejor que encontró el agente al parar",
        "lugar en el EBM": "en qué lugar pone el EBM esa respuesta (1 = la que el EBM elegiría)",
        "Q(n, mejor acción)": "el valor que el agente cree tener en el estado n (comparable con la recompensa real en n = (0,0,0))",
        # parte 2, el EBM
        "lugar": "posición de la palabra al ordenar por probabilidad (1 = la más probable)",
        "palabra": "la palabra candidata (o la recuperada en ese sondeo)",
        "−E": "menos la energía total (fija + corrección); más alto = mejor solución según el modelo",
        "p_τ": "probabilidad de que una muestra con temperatura τ sea esta palabra",
        "−E fija": "parte fija de −E, solo de SWOW: Σ ln(F[c,w] + F[w,c] + ε)",
        "corrección": "lo que suma la red aprendida a −E (0 con la energía fija)",
        "¿solución?": "si la palabra es la solución conocida del ítem",
        "energía": "la energía (modelo) con la que se calculó la fila",
        "energia": "la energía (modelo) con la que se calculó la fila",
        "3 más probables": "las tres palabras con mayor p (τ = 1)",
        "lugar de la solución": "en qué lugar queda la solución al ordenar por p (1 = la primera)",
        "p(solución)": "probabilidad de que una muestra (τ = 1) sea la solución",
        "conjunto": "ítems evaluados: Bowden (144, con datos humanos) o generados de prueba (no vistos al entrenar)",
        "semilla": "semilla del entrenamiento (0 a 19): cada una es un modelo entrenado aparte",
        "semillas": "cuántas semillas se promedian en la fila",
        "top1": "fracción de ítems con la solución en el 1.er lugar",
        "top1_de": "desviación estándar de top1 entre semillas",
        "top10": "fracción de ítems con la solución entre los 10 primeros lugares",
        "top10_de": "desviación estándar de top10 entre semillas",
        "rango_mediano": "lugar mediano de la solución entre los ítems",
        "ln_p_sol": "ln de la probabilidad de la solución (τ = 1), media sobre ítems; más cerca de 0 = mejor",
        # parte 3, la búsqueda
        "v": "el mejor nivel (0 a 3) encontrado hasta ese paso",
        "nivel o": "nivel de la palabra recuperada (0 = sin valor; 3 = el tercio de más valor según la energía)",
        "mejor": "la mejor respuesta encontrada hasta ese paso (la que daría si parara)",
        "agente": "el agente que busca",
        "familia": "el agente sin su β",
        "beta": "β de la EFE (− si el agente no usa β)",
        "correcto": "fracción de ítems en que la respuesta final fue la solución",
        "acierto": "fracción de ítems en que la respuesta final fue la solución (media entre semillas)",
        "acierto_de": "desviación estándar del acierto entre semillas",
        "sondeos": "sondeos medios por ítem (máximo 10)",
        "sondeos_de": "desviación estándar de los sondeos entre semillas",
        "ARC": "agrupamiento de los sondeos: 1 = agota una pista antes de pasar a otra; 0 = como al azar; < 0 = alterna",
        # tablas de los experimentos (CSV)
        "prueba": "la hipótesis o contraste que se prueba",
        "media_aprendida": "media con la energía aprendida", "media_fija": "media con la energía fija",
        "mediana_dif": "mediana de la diferencia por ítem (aprendida − fija)",
        "media_X": "media del primer término del contraste", "media_Y": "media del segundo término del contraste",
        "media_QL": "media de Q-learning", "media_otro": "media del agente contra el que se compara",
        "contra": "el agente contra el que se compara Q-learning", "grupo": "idioma y energía del contraste",
        "medida": "la variable comparada",
        "A12": "probabilidad de que el primero supere al segundo (0.5 = iguales; 1 = siempre mayor)",
        "W": "estadístico de la prueba de Wilcoxon pareada", "p": "valor p de la prueba",
        "p_holm": "valor p corregido por comparaciones múltiples (Holm)",
        "sostiene": "si la hipótesis se sostiene (p < 0.05 en la dirección predicha)",
        "rho": "correlación de Spearman", "ic_lo": "límite inferior del intervalo de confianza al 95 %",
        "ic_hi": "límite superior del intervalo de confianza al 95 %",
    }

    def explicar(col):
        """Qué significa una columna (también las que tienen patrón: F(c→w), G(·), Q(·), p_tau_x...)."""
        if col in COLUMNAS:
            return COLUMNAS[col]
        if col.startswith("F(") and "→w)" in col:
            return f"fuerza en SWOW de «{col[2:-3]}» a la palabra: proporción de personas que respondieron la palabra a esa pista"
        if col.startswith("F(w→"):
            return f"fuerza inversa: proporción de personas que respondieron «{col[4:-1]}» a la palabra"
        if col.startswith("Q(") and col[2:-1] in ("acierto", "fallo", "sigue", "rendirse"):
            return f"probabilidad predicha de observar «{col[2:-1]}» si se toma la acción"
        _acc = col[2:-1]
        _acc = f"sondear la pista {int(_acc) + 1}" if _acc.isdigit() else _acc
        if col.startswith("G("):
            return f"G de {_acc} (EFE); el agente elige la acción con G más baja"
        if col.startswith("Q("):
            return f"valor esperado de {_acc} (Bellman o Q-learning); el agente elige la acción con Q más alta"
        if col.startswith("p_tau_") or col.startswith("P(sol) tau="):
            t = col.replace("p_tau_", "").replace("P(sol) tau=", "")
            return f"probabilidad (media) de que una muestra con τ = {t} sea la solución"
        return ""

    def tabla(df, etiqueta="", **kw):
        """Tabla dinámica (ordenar, filtrar, buscar) con la explicación de sus columnas arriba y al pasar el mouse por
        cada encabezado."""
        df = df.reset_index(drop=True)
        tips = {c: explicar(str(c)) for c in df.columns if explicar(str(c))}
        partes = [mo.md(f"**{etiqueta}**")] if etiqueta else []
        if tips:
            partes.append(mo.md("<small>" + " · ".join(f"<b>{c}</b>: {t}" for c, t in tips.items()) + "</small>"))
        partes.append(mo.ui.table(df, selection=None, header_tooltip=tips or None, **kw))
        return mo.vstack(partes, gap=0.4)

    def paso_del_reloj(reloj, auto, n_pasos, inicio=0):
        """Con «reproducir» activo, el paso avanza con cada tic del reloj (y vuelve a empezar); si no, None."""
        if not auto.value or not reloj.value:
            return None
        cuenta = int(str(reloj.value).rsplit("(", 1)[-1].rstrip(")") or 0)
        return inicio + cuenta % (n_pasos - inicio + 1)

    def calculando(que):
        """28/11/2026: borra la salida anterior de la celda en cuanto empieza a calcular y avisa qué está haciendo, para
        que al cambiar de idioma, energía o semilla no se vean por un rato los resultados de la elección anterior."""
        mo.output.replace(mo.callout(mo.md(f"⏳ **Calculando…** {que}"), kind="neutral"))
    return (ACCIONES, AgenteEFE, C, EXP5, OBS, T, alt, calculando, demo, energias_de, escala, gv, nombre_de, np,
            oscuro, paso_del_reloj, pd, tabla)


# =============================================================================================== 1. POMDP
@app.cell
def _(mo):
    mo.md(r"""
    ## 1. El POMDP explícito (el modelo generativo del agente)

    | Pieza | En el modelo |
    |---|---|
    | Estado oculto $s$ | $(k_1,k_2,k_3,q_1,q_2,q_3)$: en qué lugar de cada lista aparece la primera palabra enlazada con las tres pistas y si es la solución |
    | Estado observado $n$ | $(n_1,n_2,n_3)$: sondeos por pista sin acierto |
    | Prior $D$ | $D(s)=1/N$: la distribución de los ítems de entrenamiento del idioma |
    | Verosimilitud $A$ | determinista: si $k_a=n_a+1$ sale acierto o fallo según $q_a$; si no, sigue |
    | Posterior | $q(s\mid n)\propto D(s)\,\mathbf{1}[k>n]$: quedan los ítems compatibles con $n$ |
    | Preferencias $C_\beta$ | $C_\beta(o)\propto e^{\beta R(o)}$, $R=(1-c,-c,-c,0)$ |
    | $G$ | $-\beta\,E[R]-H[Q(o\mid n,a)]$: riesgo menos ganancia de información |

    Es la creencia del Exp. 1 (no depende de pistas concretas ni de la energía).
    """)
    return


@app.cell
def _(mo):
    idioma_1 = mo.ui.radio(["en", "es"], value="en", label="idioma", inline=True)
    return (idioma_1,)


@app.cell
def _(idioma_1, mo):
    beta_1 = mo.ui.dropdown(["0.5", "1", "2", "4", "8", "16", "inf"], value="1", label="β (precisión de las preferencias)")
    estado_1 = mo.ui.dropdown(["(0, 0, 0)", "(1, 0, 0)", "(2, 1, 0)", "(3, 3, 3)", "(5, 2, 1)"], value="(0, 0, 0)",
                              label="estado n")
    agente_1 = mo.ui.dropdown(["EFE-h1", "EFE-DP", "Bellman (T)", "Q-learning", "Aleatorio"], value="EFE-h1",
                              label="agente del episodio")
    episodios_1 = mo.ui.dropdown(["10000", "50000", "200000"], value="50000", label="episodios de Q-learning")
    semilla_1 = mo.ui.number(start=0, stop=999, value=0, label="semilla (episodio y Q-learning)")
    mo.callout(mo.vstack([mo.md("**Controles de la parte 1**"), idioma_1,
                          mo.hstack([beta_1, estado_1], justify="start"),
                          mo.hstack([agente_1, episodios_1, semilla_1], justify="start"),
                          mo.md("*β solo afecta a la EFE. Q-learning no usa la creencia: aprende jugando episodios que "
                                "genera el modelo (200,000 tardan ~40 s).*")]), kind="info")
    return agente_1, beta_1, episodios_1, estado_1, semilla_1


@app.cell
def _(calculando, demo, idioma_1, mo):
    calculando(f"el POMDP en {idioma_1.value} (1 a 2 minutos la primera vez que se elige un idioma).")
    with mo.status.spinner("Leyendo SWOW y armando la creencia del POMDP (1 a 2 minutos la primera vez)..."):
        creencia_1, pomdp_1 = demo.pomdp_rat(idioma_1.value)
    mo.md(f"POMDP en **{idioma_1.value}**: {pomdp_1.N:,} estados ocultos (uno por ítem de entrenamiento), T = {pomdp_1.T}.")
    return creencia_1, pomdp_1


@app.cell
def _(calculando, demo, episodios_1, idioma_1, mo, semilla_1):
    calculando(f"entrenando Q-learning en el POMDP ({idioma_1.value}, {int(episodios_1.value):,} episodios).")
    with mo.status.spinner("Entrenando Q-learning con episodios del modelo y midiendo el retorno real de cada política..."):
        ql_1, bellman_1, retorno_1 = demo.ql_pomdp(idioma_1.value, int(episodios_1.value), int(semilla_1.value))
    mo.output.clear()
    return bellman_1, ql_1, retorno_1


@app.cell
def _(ACCIONES, alt, bellman_1, beta_1, creencia_1, estado_1, mo, np, OBS, oscuro, pd, pomdp_1, ql_1, tabla):
    _b = float(beta_1.value)
    _bb = 1e9 if np.isinf(_b) else _b
    _n = tuple(int(x) for x in estado_1.value.strip("()").split(","))
    _q = pomdp_1.posterior(_n)
    _filas, _largo = [], []
    _et = {0: "pista 1", 1: "pista 2", 2: "pista 3"}
    for _a in ACCIONES:
        _Qo = pomdp_1.predictiva(_n, _a)
        _g, _r, _ig = pomdp_1.G(_n, _a, _bb)
        _filas.append({"acción": _et.get(_a, str(_a)), **{f"Q({o})": round(float(p), 4) for o, p in zip(OBS, _Qo)},
                       "riesgo −βE[R]": round(_r, 4), "información H[Q]": round(_ig, 4), "G": round(_g, 4),
                       "Q Bellman": round(float(bellman_1.q(_n, _a)), 4), "Q aprendido": round(ql_1.q(_n, _a), 4)})
        _largo += [{"acción": _et.get(_a, str(_a)), "término": "riesgo −βE[R]", "valor": _r},
                   {"acción": _et.get(_a, str(_a)), "término": "− información −H[Q]", "valor": -_ig}]
    _tabla = pd.DataFrame(_filas)
    _elegida = _tabla.loc[_tabla.G.idxmin(), "acción"]
    _elige_b = _tabla.loc[_tabla["Q Bellman"].idxmax(), "acción"]
    _elige_q = _tabla.loc[_tabla["Q aprendido"].idxmax(), "acción"]
    _C = pomdp_1.C(_b)
    print(f"n = {_n}: quedan {int((_q > 0).sum())} de {pomdp_1.N} estados ocultos (S(n) = {creencia_1.S[_n]:.4f})")
    print(f"C_beta (beta = {_b:g}): " + ", ".join(f"{o} {c:.4f}" for o, c in zip(OBS, _C)) + f" | elige: {_elegida}")
    _barras = alt.Chart(pd.DataFrame(_largo)).mark_bar().encode(
        x=alt.X("acción:N", sort=None, title="acción"), y=alt.Y("valor:Q", title="contribución a G"),
        color=alt.Color("término:N", scale=alt.Scale(range=["#F5B78E", "#A8D8EA"])),
        tooltip=["acción", "término", alt.Tooltip("valor:Q", format=".4f")])
    _puntos = alt.Chart(_tabla).mark_point(shape="diamond", size=140, filled=True, color="#ffffff").encode(
        x=alt.X("acción:N", sort=None), y="G:Q", tooltip=["acción", alt.Tooltip("G:Q", format=".4f")])
    _g1 = (_barras + _puntos).properties(width=250, height=230, title=f"G en n = {_n} (rombo = G; elige {_elegida})")
    _betas = [0.25, 0.5, 1, 2, 4, 8, 16, 32, 64]
    _curva = pd.DataFrame([{"β": b, "acción": _et.get(a, str(a)), "G": pomdp_1.G(_n, a, b)[0]} for b in _betas for a in ACCIONES])
    _g2 = alt.Chart(_curva).mark_line(point=True).encode(
        x=alt.X("β:Q", scale=alt.Scale(type="log"), title="β (escala log)"), y=alt.Y("G:Q", title="G"),
        color=alt.Color("acción:N", scale=alt.Scale(range=["#F5B78E", "#C3A6E0", "#F4AFC8", "#9a9a9a"])),
        tooltip=["acción", "β", alt.Tooltip("G:Q", format=".4f")]).properties(
        width=270, height=230, title="G de cada acción según β (gana la más baja)")
    if np.isfinite(_b):
        _g2 = _g2 + alt.Chart(pd.DataFrame({"β": [_b]})).mark_rule(color="#ffffff", strokeDash=[4, 3]).encode(x="β:Q")
    mo.vstack([mo.md(f"**Posterior:** quedan {int((_q > 0).sum())} de {pomdp_1.N} estados ocultos. **C_β** = "
                     f"({', '.join(f'{c:.3f}' for c in _C)}) sobre (acierto, fallo, sigue, rendirse). "
                     f"**Elige — EFE: {_elegida}; Bellman: {_elige_b}; Q-learning: {_elige_q}.**"),
               oscuro(alt.hconcat(_g1, _g2).resolve_scale(color="independent")),
               tabla(_tabla, "Cada acción en este estado: lo que predice el modelo, G (EFE), Q de Bellman y Q aprendido")])
    return


@app.cell
def _(alt, bellman_1, episodios_1, estado_1, mo, oscuro, pd, ql_1, retorno_1, tabla):
    _n = tuple(int(x) for x in estado_1.value.strip("()").split(","))
    _curva = pd.DataFrame(ql_1.curva)
    _ref = pd.DataFrame({"y": [retorno_1["Bellman (T)"]]})
    _g = (alt.Chart(_curva).mark_line(point=True, color="#F2DE8A").encode(
        x=alt.X("episodios:Q", title="episodios de entrenamiento"),
        y=alt.Y("recompensa:Q", title="recompensa media por episodio (con exploración)"),
        tooltip=["episodios", alt.Tooltip("recompensa:Q", format=".4f")])
        + alt.Chart(_ref).mark_rule(color="#A8D8EA", strokeDash=[5, 3]).encode(y="y:Q")).properties(
        width=520, height=220, title="Q-learning aprendiendo (línea punteada: lo que obtiene Bellman)")
    _tab = pd.DataFrame([{"agente": k, "recompensa por ítem": round(v, 4),
                          "Q(n, mejor acción)": round(max(ql_1.valores(_n).values()) if k == "Q-learning"
                                                      else max(float(bellman_1.q(_n, a)) for a in (0, 1, 2, "parar")), 4)}
                         for k, v in retorno_1.items()])
    mo.vstack([mo.md(rf"""### Q-learning en el POMDP

    El mismo problema, sin modelo: Q-learning no usa $q(s\mid n)$; aprende $Q(n,a)$ jugando {int(episodios_1.value):,}
    episodios que genera el modelo (se sortea un ítem $s\sim D$ y el modelo responde). Bellman sí usa la creencia y
    calcula el valor exacto. La ganancia de sondear es pequeña (~0.04 por ítem) frente al ruido de cada episodio (±1),
    así que Q-learning necesita muchos episodios: **sobreestima $Q$** (el máximo de estimaciones ruidosas se acumula en
    los 10 pasos) y su política rinde menos que la de Bellman. Es la misma dificultad del Q-learning del Exp. 1."""),
               oscuro(_g), tabla(_tab, f"Recompensa real de cada política (20,000 episodios nuevos) y valor en n = {_n}")])
    return


@app.cell
def _(ACCIONES, agente_1, AgenteEFE, alt, bellman_1, beta_1, C, creencia_1, mo, np, oscuro, pd, pomdp_1, ql_1,
      semilla_1, T, tabla):
    from src.agente_efe_dp import AgenteEFEDP
    _b = float(beta_1.value)
    _bb = 1e9 if np.isinf(_b) else _b
    _rng = np.random.default_rng(int(semilla_1.value))
    if agente_1.value == "EFE-h1":
        _ag = AgenteEFE(creencia_1, T, C, _bb)
        _pol, _val, _sim = _ag.actuar_determinista, (lambda n, a: _ag.G(n, a)), "G"
    elif agente_1.value == "EFE-DP":
        _ag = AgenteEFEDP(creencia_1, T, C, _bb)
        _pol, _val, _sim = _ag.actuar_determinista, (lambda n, a: _ag.G(n, a)), "G"
    elif agente_1.value == "Bellman (T)":
        _pol, _val, _sim = bellman_1.actuar, (lambda n, a: bellman_1.q(n, a)), "Q"
    elif agente_1.value == "Q-learning":
        _pol, _val, _sim = (lambda n: ql_1.actuar(n)), (lambda n, a: ql_1.q(n, a)), "Q"
    else:
        _azar = np.random.default_rng(int(semilla_1.value) + 1)
        _pol, _val, _sim = (lambda n: int(_azar.integers(3))), None, ""
    _s, _traza = pomdp_1.muestrear(_pol, _rng)
    _filas = [{"paso": i + 1, "n": str(n),
               **({f"{_sim}({a})": round(float(_val(n, a)), 4) for a in ACCIONES if sum(n) < T} if _val else {}),
               "acción": str(a), "observación": o} for i, (n, a, o) in enumerate(_traza)]
    _partes = [mo.md(f"**Un episodio generado por el modelo** ({agente_1.value}"
                     + (f", β = {_b:g}" if agente_1.value.startswith("EFE") else "")
                     + f"): se sortea un estado oculto de $D$, $k$ = {_s[0]}, $q$ = {_s[1]}, y el modelo produce las "
                     "observaciones." + (" El aleatorio sondea al azar y nunca para." if not _val else ""))]
    if _val:
        _largo = pd.DataFrame([{"paso": f["paso"], "acción": k[2:-1], "valor": v, "elegida": f["acción"]}
                               for f in _filas for k, v in f.items() if k[:2] in ("G(", "Q(")])
        _que = "G (gana la más baja)" if _sim == "G" else "Q (gana la más alta)"
        _partes.append(oscuro(alt.Chart(_largo).mark_line(point=True).encode(
            x=alt.X("paso:O"), y=alt.Y("valor:Q", title=_que),
            color=alt.Color("acción:N", scale=alt.Scale(range=["#F5B78E", "#C3A6E0", "#F4AFC8", "#9a9a9a"])),
            tooltip=["paso", "acción", alt.Tooltip("valor:Q", format=".4f"), "elegida"]).properties(
            width=520, height=220, title=f"{_que} de cada acción a lo largo del episodio imaginado")))
    for _f in _filas:
        print(_f)
    _partes.append(tabla(pd.DataFrame(_filas), "El episodio, paso a paso"))
    mo.vstack(_partes)
    return


# =============================================================================================== 2. 5a, el EBM
@app.cell
def _(mo):
    mo.md(r"""
    ## 2. 5a: el EBM, energía de cada palabra como solución

    $$-E(c,w) = \underbrace{\sum_i \ln\big(F[c_i,w]+F[w,c_i]+\varepsilon\big)}_{\text{energía fija}} +
    \underbrace{\sum_i \mathrm{MLP}(r_i(w))}_{\text{corrección (libre, monótona o semántica)}}
    \qquad p_\tau(w\mid c)=\frac{e^{-E(c,w)/\tau}}{\sum_v e^{-E(c,v)/\tau}}$$

    Aquí no hay agente ni β: el EBM propone directamente, muestreando del vocabulario.
    """)
    return


@app.cell
def _(mo):
    idioma_2 = mo.ui.radio(["en", "es"], value="en", label="idioma", inline=True)
    return (idioma_2,)


@app.cell
def _(demo, energias_de, idioma_2, mo):
    _ej = demo.EJEMPLO[idioma_2.value]
    pista1_a = mo.ui.text(value=_ej[0], label="pista 1")
    pista2_a = mo.ui.text(value=_ej[1], label="pista 2")
    pista3_a = mo.ui.text(value=_ej[2], label="pista 3")
    energia_a = mo.ui.dropdown(list(energias_de(idioma_2.value)), value="monótona", label="energía (modelo)")
    semilla_a = mo.ui.slider(0, 19, value=1, label="semilla del modelo", show_value=True)
    tau_a = mo.ui.slider(0.25, 4.0, step=0.25, value=1.0, label="τ (temperatura del muestreo)", show_value=True)
    mo.callout(mo.vstack([mo.md("**Controles de la parte 2 (5a)**"), idioma_2,
                          mo.hstack([pista1_a, pista2_a, pista3_a], justify="start"),
                          mo.hstack([energia_a, semilla_a, tau_a], justify="start"),
                          mo.md("*La semilla solo aplica a las energías aprendidas. Solo aparecen las energías ya entrenadas en el idioma.*")]),
               kind="info")
    return energia_a, pista1_a, pista2_a, pista3_a, semilla_a, tau_a


@app.cell
def _(alt, calculando, demo, energia_a, energias_de, escala, idioma_2, mo, nombre_de, np, oscuro, pd, pista1_a, pista2_a, pista3_a, semilla_a, tabla, tau_a):
    _cod = idioma_2.value
    _ens = energias_de(_cod)
    _nombre = nombre_de(_ens[energia_a.value], semilla_a.value)
    calculando(f"la energía {energia_a.value} en {_cod} (la primera vez, 30 s a 2 minutos).")
    with mo.status.spinner("Cargando el idioma y la energía elegida..."):
        _tabla, _texto, _estado = demo.proponer(pista1_a.value, pista2_a.value, pista3_a.value, _nombre, tau_a.value,
                                                cod=_cod)
    if _estado is None:
        _salida = mo.callout(mo.md(_texto), kind="warn")
    else:
        _D = demo.datos(_cod)
        _pistas, _ = _estado
        _e, _fija = demo.ebm(_nombre, _cod)
        _P = np.array([[_D["pv"][w] for w in _pistas]])
        _R, _ = _e.rasgos(_P)
        _top = [_D["pc"][_D["pv"][w]] for w in _tabla.palabra]
        _z0 = _e.logits_fijos(_P, _D["pc"])[0]
        _tabla["−E fija"] = np.round(_z0[_top], 3)
        _tabla["corrección"] = np.round(_tabla["−E"].values - _z0[_top], 3)
        for _i, _c in enumerate(_pistas):
            _tabla[f"F({_c}→w)"] = [round(float(np.exp(_R[0, _i, j, 0]) - _e.EPS), 4) for j in _top]
            _tabla[f"F(w→{_c})"] = [round(float(np.exp(_R[0, _i, j, 1]) - _e.EPS), 4) for j in _top]
        _sols, _ = demo.solucion_bowden(_pistas, _cod)
        _tabla["¿solución?"] = _tabla.palabra.isin(_sols)
        _barras = alt.Chart(_tabla).mark_bar().encode(
            y=alt.Y("palabra:N", sort=None, title=None), x=alt.X("p_τ:Q", title=f"p_τ (τ = {tau_a.value})"),
            color=alt.condition(alt.datum["¿solución?"], alt.value("#F2DE8A"), alt.value("#BBDD8C")),
            tooltip=["lugar", "palabra", alt.Tooltip("p_τ:Q", format=".4f"), alt.Tooltip("−E:Q", format=".3f"),
                     alt.Tooltip("−E fija:Q", format=".3f"), alt.Tooltip("corrección:Q", format="+.3f")]).properties(
            width=260, height=260, title="Las 10 más probables (amarillo = solución)")
        _comp, _curva = [], []
        _idx = [_D["pc"][_D["pv"][s]] for s in _sols if _D["pv"].get(s, -1) in _D["pc"]]
        for _et, _k in _ens.items():
            if not demo.disponible(nombre_de(_k, semilla_a.value), _cod):
                continue
            _ee, _ff = demo.ebm(nombre_de(_k, semilla_a.value), _cod)
            _lp = _ee.log_p(_P, _D["pc"], fija=_ff)[0]
            _fila = {"energía": _et, "3 más probables": ", ".join(_D["vocab"][_D["cand"][j]] for j in np.argsort(-_lp)[:3])}
            if _idx:
                _fila["lugar de la solución"] = min(int((_lp > _lp[j]).sum()) + 1 for j in _idx)
                _fila["p(solución)"] = round(float(np.exp(_lp[_idx]).sum()), 4)
                for _t in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
                    _lt = _ee.log_p(_P, _D["pc"], tau=_t, fija=_ff)[0]
                    _curva.append({"energía": _et, "τ": _t, "P_τ(solución)": float(np.exp(_lt[_idx]).sum())})
            _comp.append(_fila)
        _graficas = [_barras]
        if _curva:
            _graficas.append(alt.Chart(pd.DataFrame(_curva)).mark_line(point=True).encode(
                x=alt.X("τ:Q"), y=alt.Y("P_τ(solución):Q", scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("energía:N", scale=escala(_ens)),
                tooltip=["energía", "τ", alt.Tooltip("P_τ(solución):Q", format=".4f")]).properties(
                width=260, height=260, title="Probabilidad de muestrear la solución según τ"))
        print(_texto)
        print(_tabla.to_string(index=False))
        _salida = mo.vstack([
            mo.md(f"**Energía: {energia_a.value}**" + ("" if _fija else f" (semilla {semilla_a.value})")
                  + f", τ = {tau_a.value}. " + _texto),
            oscuro(alt.hconcat(*_graficas).resolve_scale(color="independent")),
            tabla(_tabla, "Las 10 más probables, con la energía desglosada y las fuerzas"),
            tabla(pd.DataFrame(_comp), "Las energías en este ítem (τ = 1)")])
    _salida
    return


@app.cell
def _(mo):
    comparar_a = mo.ui.checkbox(label="Comparar con lo que responden los agentes de 5b en este ítem (EFE con β = 1; "
                                      "la primera vez tarda 1 a 2 minutos)", value=True)
    mo.vstack([mo.md(r"""
    ### El EBM contra los agentes que buscan

    En 5a no hay agente: el EBM ve **todo el vocabulario** y propone directamente. Los agentes de 5b (incluido
    **Q-learning**) solo ven lo que van sondeando en las listas de las pistas, y responden la mejor palabra que
    encontraron. Con la misma energía y el mismo ítem, ¿llegan a la palabra que el EBM pone primero?
    """), comparar_a])
    return (comparar_a,)


@app.cell
def _(calculando, comparar_a, demo, energia_a, energias_de, idioma_2, mo, nombre_de, np, pd, pista1_a, pista2_a,
      pista3_a, semilla_a, tabla):
    _cod = idioma_2.value
    _nombre = nombre_de(energias_de(_cod)[energia_a.value], semilla_a.value)
    if comparar_a.value:
        calculando(f"la búsqueda de los cinco agentes en {_cod} con la energía {energia_a.value} (la primera vez, ~1 minuto).")
    _, _texto, _estado = demo.proponer(pista1_a.value, pista2_a.value, pista3_a.value, _nombre, 1.0, cod=_cod)
    if not comparar_a.value or _estado is None:
        _salida = mo.md("")
    else:
        _D = demo.datos(_cod)
        _pistas, _lp = _estado
        _sols, _ = demo.solucion_bowden(_pistas, _cod)
        _top = _D["vocab"][_D["cand"][int(np.argmax(_lp))]]
        _filas = [{"quién": "EBM (5a)", "respuesta": _top, "sondeos": "—", "lugar en el EBM": 1,
                   "¿solución?": _top in _sols if _sols else "—"}]
        with mo.status.spinner("Jugando la búsqueda con cada agente..."):
            for _ag in demo.AGENTES:
                _, _, _rec = demo.buscar_detalle(*_estado, _nombre, _ag, "1", semilla_a.value, cod=_cod)
                _w = _rec["mejor"]
                _j = _D["pc"].get(_D["pv"].get(_w, -1)) if _w else None
                _filas.append({"quién": _ag, "respuesta": _w or "(ninguna)",
                               "sondeos": sum(1 for p in _rec["pasos"] if p["lista"] is not None),
                               "lugar en el EBM": int((_lp > _lp[_j]).sum()) + 1 if _j is not None else "—",
                               "¿solución?": (_w in _sols) if _sols else "—"})
        _salida = tabla(pd.DataFrame(_filas), "Qué responde cada uno en este ítem")
    _salida
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Guía visual de 5a: cómo arma el EBM su distribución

    El mismo ítem, la misma energía y la misma τ de los controles de arriba, en cuatro pasos: **(1)** las pistas;
    **(2)** sus enlaces en SWOW con las candidatas que mejor quedan (arista continua: la pista evoca la palabra; discontinua:
    la palabra evoca la pista; grosor ∝ √fuerza; punteada roja: no hay enlace, y entonces $\ln\varepsilon$ hunde la energía);
    **(3)** la energía de cada candidata (fija + corrección aprendida); **(4)** $p_\tau$ (el tamaño del nodo) y las 10 muestras
    exactas. Cambia τ y mira cómo se reparten los tamaños.
    """)
    return


@app.cell
def _(mo):
    paso_a = mo.ui.slider(1, 4, value=4, label="paso de la construcción", show_value=True)
    auto_a = mo.ui.checkbox(label="▶ reproducir solo")
    reloj_a = mo.ui.refresh(options=["1s", "2s", "3s"], default_interval="2s", label="cada")
    return auto_a, paso_a, reloj_a


@app.cell
def _(auto_a, mo, paso_a, reloj_a):
    mo.hstack([paso_a, auto_a, reloj_a if auto_a.value else mo.md("")], justify="start", align="center")
    return


@app.cell
def _(auto_a, demo, energia_a, energias_de, gv, idioma_2, mo, nombre_de, paso_a, paso_del_reloj, pista1_a, pista2_a,
      pista3_a, reloj_a, semilla_a, tau_a):
    _cod = idioma_2.value
    _nombre = nombre_de(energias_de(_cod)[energia_a.value], semilla_a.value)
    _pistas = demo._pistas(pista1_a.value, pista2_a.value, pista3_a.value, _cod)
    _paso = paso_del_reloj(reloj_a, auto_a, 4, 1) or paso_a.value
    if any(w not in demo.datos(_cod)["pv"] for w in _pistas) or not demo.disponible(_nombre, _cod):
        _salida = mo.md("(Corrige las pistas o elige una energía ya entrenada en los controles de la parte 2.)")
    else:
        _salida = mo.Html(gv.svg_5a_rat(demo.grafo_5a(_pistas, _nombre, tau_a.value, cod=_cod), _paso))
    _salida
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Resultados de 5a (20 semillas)

    Cada punto es una semilla. **Haz clic en una energía de la leyenda** (con Mayús, varias) o en puntos sueltos para
    filtrar las tablas de abajo. *generados prueba* son los 397 ítems que el EBM no vio, en los dos idiomas y en las
    mismas condiciones; en inglés aparece además *Bowden*, los 144 ítems con datos humanos.
    """)
    return


@app.cell
def _(alt, calculando, demo, escala, idioma_2, mo, oscuro, pd):
    calculando(f"leyendo los resultados de 5a en {idioma_2.value}.")
    _r = demo.resultados_5a(idioma_2.value)
    if _r.empty:
        grafica_5a = None
        _salida = mo.callout(mo.md("Todavía no hay resultados de 5a en este idioma (los produce "
                                   "`exp5_rat_idiomas.py`, que puede seguir corriendo)."), kind="warn")
    else:
        _ens = [e for e in ("fija", "libre", "monótona", "semántica") if e in set(_r.energia)]
        _graf = alt.Chart(_r).mark_circle(size=60).encode(
            x=alt.X("conjunto:N", title=None), xOffset=alt.XOffset("energia:N", sort=_ens),
            y=alt.Y("top1:Q", title="solución en el 1.er lugar (top-1)", scale=alt.Scale(zero=False)),
            color=alt.Color("energia:N", scale=escala(_ens), title="energía", sort=_ens),
            tooltip=["energia", "conjunto", "semilla", alt.Tooltip("top1:Q", format=".3f"), alt.Tooltip("top10:Q", format=".3f")]
        ).properties(width=420, height=250, title="Top-1 por semilla")
        grafica_5a = mo.ui.altair_chart(oscuro(_graf), chart_selection="point", legend_selection=["energia"])
        _taus = [c for c in _r.columns if c.startswith("p_tau_")]
        _l = _r.melt(id_vars=["energia", "conjunto", "semilla"], value_vars=_taus, var_name="τ", value_name="P(solución)")
        _l["τ"] = _l["τ"].str.replace("p_tau_", "").astype(float)
        _l = _l.groupby(["energia", "conjunto", "τ"])["P(solución)"].mean().reset_index()
        _curvas = alt.Chart(_l).mark_line(point=True).encode(
            x=alt.X("τ:Q", scale=alt.Scale(type="log")), y=alt.Y("P(solución):Q", title="P_τ(muestra = solución), media"),
            color=alt.Color("energia:N", scale=escala(_ens), title="energía"), strokeDash="conjunto:N",
            tooltip=["energia", "conjunto", "τ", alt.Tooltip("P(solución):Q", format=".4f")]).properties(
            width=330, height=230, title="Al subir τ, la solución pierde probabilidad")
        _salida = mo.vstack([grafica_5a, oscuro(_curvas)])
    _salida
    return (grafica_5a,)


@app.cell
def _(demo, grafica_5a, idioma_2, mo, tabla):
    _r = demo.resultados_5a(idioma_2.value)
    if grafica_5a is None:
        _salida = mo.md("")
    else:
        _sel = grafica_5a.value if len(grafica_5a.value) else _r
        _res = (_sel.groupby(["energia", "conjunto"]).agg(top1=("top1", "mean"), top1_de=("top1", "std"),
                                                           top10=("top10", "mean"), ln_p_sol=("ln_p_sol", "mean"),
                                                           semillas=("semilla", "nunique")).round(4).reset_index())
        _salida = mo.vstack([tabla(_res, "Resumen (media y DE entre semillas) de lo seleccionado"),
                             tabla(_sel.round(4), "Por semilla", page_size=10)])
    _salida
    return


@app.cell
def _(alt, demo, escala, idioma_2, mo, oscuro):
    _h = demo.entrenamiento(idioma_2.value)
    if _h.empty:
        _salida = mo.md("")
    else:
        _sel = alt.selection_point(fields=["semilla"], on="mouseover", nearest=True)
        _ens = [e for e in ("libre", "monótona", "semántica") if e in set(_h.variante)]
        _g = alt.Chart(_h).mark_line(point=alt.OverlayMarkDef(size=12)).encode(
            x=alt.X("epoca:Q", title="época (0 = energía fija, antes de aprender)"),
            y=alt.Y("validacion:Q", title="pérdida de validación", scale=alt.Scale(zero=False)),
            detail="semilla:N", color=alt.Color("variante:N", scale=escala(_ens)),
            opacity=alt.condition(_sel, alt.value(1.0), alt.value(0.25)),
            tooltip=["variante", "semilla", "epoca", alt.Tooltip("validacion:Q", format=".4f")]).add_params(_sel).properties(
            width=230, height=220).facet(column=alt.Column("variante:N", title=None, sort=_ens))
        _salida = mo.vstack([mo.md("**Curvas de entrenamiento** (una línea por semilla; pasa el mouse para resaltar una). "
                                   "La parada temprana guarda la época con menor pérdida, incluida la 0."),
                             oscuro(_g)])
    _salida
    return


# =============================================================================================== 3. 5b, la búsqueda
@app.cell
def _(mo):
    mo.md(r"""
    ## 3. 5b: la búsqueda con preferencias tomadas de la energía

    El agente sondea las listas de asociados de cada pista (de más a menos fuerte), **sin la prueba de Schatz**. Cada
    palabra recuperada recibe un valor $u(w)$ (el percentil de su $\ln p_1(w\mid c)$ según la energía) y un nivel $o$ de 0
    a 3. El estado es $(n, v)$, con $v$ el mejor nivel visto, y las preferencias son
    $\ln C_\beta(o)=\beta\,[U(\max(v,o))-U(v)-c]$: aquí β sí aplica, porque hay un agente que decide.

    | Agente | Cómo decide | ¿Usa β? |
    |---|---|---|
    | **EFE-DP** / **EFE-h1** | minimiza $G$ = riesgo − información, planeando hasta el final o un paso | sí |
    | **Bellman (T)** | maximiza la recompensa esperada con la misma creencia $P(o\mid n,v,i)$ | no (es β = ∞) |
    | **Q-learning** | **sin modelo**: aprendió $Q(n,v,a)=w\cdot\phi$ jugando 3 épocas con los ítems de entrenamiento, con la misma recompensa (agregado exploratorio) | no |
    | **Aleatorio** | sondea una pista al azar y nunca para | no |
    """)
    return


@app.cell
def _(mo):
    idioma_3 = mo.ui.radio(["en", "es"], value="en", label="idioma", inline=True)
    return (idioma_3,)


@app.cell
def _(demo, energias_de, idioma_3, mo):
    _ej = demo.EJEMPLO[idioma_3.value]
    pista1_b = mo.ui.text(value=_ej[0], label="pista 1")
    pista2_b = mo.ui.text(value=_ej[1], label="pista 2")
    pista3_b = mo.ui.text(value=_ej[2], label="pista 3")
    energia_b = mo.ui.dropdown(list(energias_de(idioma_3.value)), value="monótona", label="energía (preferencias)")
    semilla_b = mo.ui.slider(0, 19, value=1, label="semilla del modelo", show_value=True)
    agente_b = mo.ui.dropdown(demo.AGENTES, value="EFE-DP", label="agente")
    beta_b = mo.ui.dropdown(["0.5", "1", "2", "4", "8", "16", "inf"], value="1", label="β (solo EFE)")
    mo.callout(mo.vstack([mo.md("**Controles de la parte 3 (5b)**"), idioma_3,
                          mo.hstack([pista1_b, pista2_b, pista3_b], justify="start"),
                          mo.hstack([energia_b, semilla_b], justify="start"),
                          mo.hstack([agente_b, beta_b], justify="start"),
                          mo.md("*β solo afecta a EFE-DP y EFE-h1; Bellman, Q-learning y el aleatorio no lo usan. Con la "
                                "energía fija, la semilla elige cuál de los 20 Q-learning entrenados se usa.*")]), kind="info")
    return agente_b, beta_b, energia_b, pista1_b, pista2_b, pista3_b, semilla_b


@app.cell
def _(agente_b, alt, beta_b, calculando, demo, energia_b, energias_de, idioma_3, mo, nombre_de, oscuro, pd, pista1_b, pista2_b, pista3_b, semilla_b, tabla):
    _cod = idioma_3.value
    _nombre = nombre_de(energias_de(_cod)[energia_b.value], semilla_b.value)
    calculando(f"la búsqueda de {agente_b.value} en {_cod} con la energía {energia_b.value} (al cambiar de idioma, energía "
               "o semilla, 30 s a 1 minuto la primera vez).")
    _, _texto, _estado = demo.proponer(pista1_b.value, pista2_b.value, pista3_b.value, _nombre, 1.0, cod=_cod)
    recorrido_b = None
    if _estado is None:
        _salida = mo.callout(mo.md(_texto), kind="warn")
    else:
        with mo.status.spinner("Armando la creencia con esta energía (la primera vez, ~1 minuto; Q-learning sin pesos "
                               "guardados, ~1 minuto más)..."):
            _traza, _resp, recorrido_b = demo.buscar_detalle(*_estado, _nombre, agente_b.value, beta_b.value,
                                                             semilla_b.value, cod=_cod)
        print(_traza.to_string(index=False))
        print(_resp)
        _nom = dict(enumerate(recorrido_b["nombres"]))
        _largo = pd.DataFrame([{"paso": i + 1, "acción": _nom.get(int(k[2:-1]), k[2:-1]) if k[2:-1].isdigit() else k[2:-1],
                                "valor": v, "eligió": f.get("acción", "")}
                               for i, f in enumerate(_traza.to_dict("records")) for k, v in f.items()
                               if isinstance(k, str) and k[:2] in ("G(", "Q(") and pd.notna(v) and abs(v) < 1e8])
        _partes = [mo.md(f"**{agente_b.value}**" + (f" con β = {beta_b.value}" if agente_b.value.startswith("EFE") else "")
                         + f", preferencias de la energía {energia_b.value}. " + _resp)]
        if not _largo.empty:
            _que = "G (gana la más baja)" if agente_b.value.startswith("EFE") else "Q (gana la más alta)"
            _partes.append(oscuro(alt.Chart(_largo).mark_line(point=True).encode(
                x=alt.X("paso:O"), y=alt.Y("valor:Q", title=_que),
                color=alt.Color("acción:N", scale=alt.Scale(range=["#F5B78E", "#C3A6E0", "#F4AFC8", "#9a9a9a"])),
                tooltip=["paso", "acción", alt.Tooltip("valor:Q", format=".4f"), "eligió"]).properties(
                width=520, height=210, title=f"Con qué valores decidió en cada paso: {_que}")))
        _partes.append(mo.accordion({"Ver la traza en tabla": tabla(_traza)}))
        _salida = mo.vstack(_partes)
    _salida
    return (recorrido_b,)


@app.cell
def _(mo):
    mo.md(r"""
    ### Guía visual de 5b: la búsqueda paso a paso

    Una columna por pista con sus asociados en SWOW, de más a menos fuerte (en gris tenue, lo que el agente **todavía no
    ha visto**: el estado oculto). Cada sondeo destapa la siguiente palabra de una lista y la colorea según su nivel $o$; el
    número a la izquierda es el paso en que se sondeó y ★ marca la mejor respuesta hasta ese momento. Abajo, el estado
    $(n, v)$ y los valores ($G$ o $Q$) con los que el agente eligió ese paso.
    """)
    return


@app.cell
def _(mo, recorrido_b):
    _n = len(recorrido_b["pasos"]) if recorrido_b else 0
    paso_b = mo.ui.slider(0, max(_n, 1), value=_n, label="paso de la búsqueda", show_value=True)
    auto_b = mo.ui.checkbox(label="▶ reproducir solo")
    reloj_b = mo.ui.refresh(options=["1s", "2s", "3s"], default_interval="1s", label="cada")
    return auto_b, paso_b, reloj_b


@app.cell
def _(auto_b, mo, paso_b, reloj_b):
    mo.hstack([paso_b, auto_b, reloj_b if auto_b.value else mo.md("")], justify="start", align="center")
    return


@app.cell
def _(auto_b, gv, mo, paso_b, paso_del_reloj, recorrido_b, reloj_b):
    if recorrido_b is None:
        _salida = mo.md("(Corrige las pistas en los controles de la parte 3.)")
    else:
        _auto = paso_del_reloj(reloj_b, auto_b, len(recorrido_b["pasos"]), 0)
        _salida = mo.Html(gv.svg_5b(recorrido_b, paso_b.value if _auto is None else _auto))
    _salida
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Resultados de 5b (20 semillas): los cinco agentes

    Cada punto es una semilla (media sobre los ítems de evaluación). Con **ítems de evaluación = generados de prueba**,
    los dos idiomas están en las mismas condiciones (397 ítems, mismas semillas, mismos agentes); en inglés se puede
    elegir también **Bowden** (144 ítems con datos humanos, la prueba prerregistrada). **Haz clic en un agente de la
    leyenda** (con Mayús, varios) o en puntos sueltos para filtrar las tablas y las barras de abajo. El β elegido aquí
    es el de las dos EFE.
    """)
    return


@app.cell
def _(energias_de, idioma_3, mo):
    energia_r = mo.ui.dropdown(list(energias_de(idioma_3.value)), value="monótona", label="energía de las preferencias")
    beta_r = mo.ui.dropdown(["1", "4", "16", "inf"], value="1", label="β de las EFE")
    _conjuntos = ["generados de prueba (397)"] + (["Bowden (144, solo inglés)"] if idioma_3.value == "en" else [])
    conjunto_r = mo.ui.dropdown(_conjuntos, value=_conjuntos[0], label="ítems de evaluación")
    mo.hstack([mo.md(f"Idioma: **{idioma_3.value}** (el de la parte 3)"), conjunto_r, energia_r, beta_r], justify="start")
    return beta_r, conjunto_r, energia_r


@app.cell
def _(alt, beta_r, calculando, conjunto_r, demo, energia_r, escala, idioma_3, mo, oscuro):
    calculando(f"leyendo los resultados de 5b en {idioma_3.value}.")
    _r = demo.resultados_5b(idioma_3.value)
    _conj = "Bowden" if conjunto_r.value.startswith("Bowden") else "generados prueba"
    if not _r.empty:
        _r = _r[_r.conjunto == _conj]
    if _r.empty:
        datos_5b, grafica_5b = None, None
        _salida = mo.callout(mo.md("Todavía no hay resultados de 5b en este idioma y con estos ítems (los produce "
                                   "`exp5_rat_idiomas.py`, que puede seguir corriendo)."), kind="warn")
    else:
        _agentes = ["EFE-DP", "EFE-h1", "Bellman (T)", "Q-learning", "Aleatorio"]
        datos_5b = _r[(_r.energia == energia_r.value) & (_r.familia.isin(_agentes))
                      & ((_r.beta == beta_r.value) | (_r.beta == "-"))].copy()
        _puntos = alt.Chart(datos_5b).mark_circle(size=60).encode(
            x=alt.X("sondeos:Q", title="sondeos por ítem", scale=alt.Scale(domain=[0, 10.6])),
            y=alt.Y("correcto:Q", title="acierto"),
            color=alt.Color("familia:N", scale=escala(_agentes), title="agente", sort=_agentes),
            tooltip=[alt.Tooltip("familia", title="agente"), "beta", "semilla", alt.Tooltip("correcto:Q", format=".3f"),
                     alt.Tooltip("sondeos:Q", format=".2f"), alt.Tooltip("ARC:Q", format=".3f")])
        grafica_5b = mo.ui.altair_chart(oscuro(_puntos.properties(
            width=520, height=300, title=f"Acierto contra sondeos por semilla ({idioma_3.value}, {_conj}, energía {energia_r.value}, β = {beta_r.value})")),
            chart_selection="point", legend_selection=["familia"])
        _salida = grafica_5b
    _salida
    return datos_5b, grafica_5b


@app.cell
def _(alt, datos_5b, escala, grafica_5b, mo, oscuro, tabla):
    if grafica_5b is None:
        _salida = mo.md("")
    else:
        _sel = grafica_5b.value if len(grafica_5b.value) else datos_5b
        _res = (_sel.groupby("familia").agg(acierto=("correcto", "mean"), acierto_de=("correcto", "std"),
                                            sondeos=("sondeos", "mean"), sondeos_de=("sondeos", "std"), ARC=("ARC", "mean"),
                                            semillas=("semilla", "nunique")).round(4).reset_index()
                .rename(columns={"familia": "agente"}))
        _agentes = ["EFE-DP", "EFE-h1", "Bellman (T)", "Q-learning", "Aleatorio"]
        _barras = alt.Chart(_res).mark_bar().encode(
            y=alt.Y("agente:N", sort=_agentes, title=None), x=alt.X("acierto:Q"),
            color=alt.Color("agente:N", scale=escala(_agentes), legend=None),
            tooltip=["agente", alt.Tooltip("acierto:Q", format=".3f"), alt.Tooltip("acierto_de:Q", format=".3f"),
                     alt.Tooltip("sondeos:Q", format=".2f")]).properties(width=420, height=150, title="Acierto medio")
        _salida = mo.vstack([oscuro(_barras),
                             tabla(_res, "Resumen por agente (media y DE entre semillas)"),
                             tabla(_sel.round(4), "Por semilla", page_size=10)])
    _salida
    return


@app.cell
def _(EXP5, mo, pd, tabla):
    _bloques = [mo.md("## De dónde salen las tablas del RAT\n\n**Los dos idiomas en las mismas condiciones** "
                      "(397 generados de prueba, mismas semillas y agentes): `exp/exp5_ebm/exp5_rat_idiomas.py` con "
                      "`EXP5_IDIOMA` = en o es y `EXP5_VARIANTE` = libre, monotona o semantica. Los ítems v5 los arma "
                      "`exp5_igualar_items.py`.")]
    _p = EXP5 / "tables_items_v5.csv"
    if _p.exists():
        _bloques += [mo.md("**Ítems v5 por estrato y partición** (`exp/exp5_ebm/tables_items_v5.csv`): 1,592 de "
                           "entrenamiento y 397 de prueba en los dos idiomas"), tabla(pd.read_csv(_p))]
    _por_archivo = (("exp5_5a_resumen.csv", "5a: top-1, top-10, ln p(solución) y P_τ(solución), media de 20 semillas"),
                    ("exp5_5b_resumen.csv", "5b: acierto, sondeos y ARC"),
                    ("exp5_pruebas.csv", "pruebas (H7 a H9)"),
                    ("exp5_ql_pruebas.csv", "Q-learning contra Bellman (T) y EFE-DP β = 1 (exploratorio)"))
    _grupos = [(f"tables_{_c}_{_v}", f"{_cn}, {_vn}, generados de prueba") for _v, _vn in
               (("libre", "libre"), ("monotona", "monótona"), ("semantica", "semántica"))
               for _c, _cn in (("en", "inglés"), ("es", "español"))]
    _grupos += [(None, "**Solo inglés: Bowden** (`exp5_rat.py`, prerregistrada, y `exp5_qlearning.py`)")]
    _grupos += [(_t, f"inglés, {_vn}, Bowden (su 5a incluye también los generados v4, 408, anteriores a v5)")
                for _t, _vn in (("tables", "libre"), ("tables_monotona", "monótona"), ("tables_semantica", "semántica"))]
    for _carpeta, _nombre in _grupos:
        if _carpeta is None:
            _bloques.append(mo.md(_nombre))
            continue
        for _arch, _que in _por_archivo:
            _p = EXP5 / _carpeta / _arch
            if _p.exists():
                _bloques += [mo.md(f"**{_nombre}**, `exp/exp5_ebm/{_carpeta}/{_arch}`: {_que}"),
                             tabla(pd.read_csv(_p).round(4))]
    _ql_en = []
    for _v, _vn in (("libre", "libre"), ("monotona", "monótona"), ("semantica", "semántica")):
        _ql_en += [(f"exp5_ql_rat_{_v}_resumen.csv", f"inglés: 5b con Q-learning ({_vn}), junto a los demás agentes"),
                   (f"exp5_ql_rat_{_v}_pruebas.csv", f"inglés: Q-learning contra Bellman (T) y EFE-DP β = 1 ({_vn}; exploratorio)")]
    for _arch, _que in _ql_en:
        _p = EXP5 / "tables_qlearning" / _arch
        if _p.exists():
            _bloques += [mo.md(f"`exp/exp5_ebm/tables_qlearning/{_arch}`: {_que}"),
                         tabla(pd.read_csv(_p).round(4))]
    mo.accordion({"Ver las tablas": mo.vstack(_bloques)})
    return


if __name__ == "__main__":
    app.run()
