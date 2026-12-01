"""Guías visuales del Exp. 5 para los notebooks de Marimo (27/11/2026): dibujos SVG, en tema oscuro, de cómo el EBM arma
la distribución de 5a (el grafo pistas -> candidatas) y de cómo avanza la búsqueda de 5b (las listas de asociados que
el agente va sondeando). Reciben lo que preparan demo_ebm.grafo_5a y demo_ebm.buscar_detalle.

Código de colores (el mismo en todas las guías):
    pistas (o T y V): naranja, morado y rosa, una por pista; sus aristas, del mismo color
    candidatas: verde, más grande cuanto mayor p_τ; la solución de Bowden con anillo amarillo
    niveles del sondeo en 5b: 0 gris (sin valor / no es puente), 1 celeste, 2 azul, 3 verde
    arista continua = F[pista, w] (la pista evoca w); discontinua = F[w, pista] (w evoca la pista);
    punteada roja = no hay enlace en ningún sentido (ln ε: la energía se dispara)
"""
from html import escape

TEXTO, TENUE, FONDO_NODO = "#e8e8e8", "#8a8a8a", "#2b2b2b"
PISTAS = ["#F5B78E", "#C3A6E0", "#F4AFC8"]                    # naranja, morado, rosa
VERDE, AMARILLO, ROJO = "#BBDD8C", "#F2DE8A", "#EE9A9A"
NIVELES = ["#6f6f6f", "#A8D8EA", "#9DB8E8", "#BBDD8C"]        # o = 0, 1, 2, 3
HALO = "paint-order:stroke;stroke:#141414;stroke-width:3px;stroke-linejoin:round"


def _t(x, y, s, tam=13, color=TEXTO, ancla="start", peso="normal", estilo="", halo=True):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{tam}" fill="{color}" text-anchor="{ancla}" font-weight="{peso}" '
            f'font-style="{estilo or "normal"}" style="{HALO if halo else ""}">{escape(str(s))}</text>')


def _caja(x, y, texto, color, ancho=None, alto=30, tam=14):
    ancho = ancho or max(70, 9 * len(texto) + 24)
    return (f'<rect x="{x - ancho / 2:.1f}" y="{y - alto / 2:.1f}" width="{ancho:.1f}" height="{alto}" rx="8" fill="{FONDO_NODO}" '
            f'stroke="{color}" stroke-width="2.5"/>' + _t(x, y + 5, texto, tam, color, "middle", "bold", halo=False))


def _svg(ancho, alto, cuerpo):
    return (f'<svg viewBox="0 0 {ancho} {alto}" width="100%" style="max-width:{ancho}px;font-family:system-ui,sans-serif" '
            f'xmlns="http://www.w3.org/2000/svg">{cuerpo}</svg>')


def _grosor(f):
    return 1.0 + 16.0 * f ** 0.5                                  # raíz: las fuerzas pequeñas siguen visibles


PASOS_5A = {1: "1. Las pistas", 2: "2. Sus asociados en SWOW", 3: "3. La energía de cada candidata",
            4: "4. p_τ y 10 muestras exactas"}


def svg_5a_rat(g, paso):
    """El grafo de 5a en el RAT, construido en 4 pasos (paso = 1 a 4)."""
    cands = g["candidatas"]
    fila, x_p, x_c = 50, 120, 470
    alto = max(3 * 90, len(cands) * fila) + 120
    y_c = [80 + k * fila for k in range(len(cands))]
    y_p = [80 + (len(cands) - 1) * fila * k / 2 for k in range(3)] if len(cands) > 1 else [80, 160, 240]
    partes = [_t(20, 30, PASOS_5A[paso], 16, TEXTO, peso="bold")]
    if paso == 1:
        partes.append(_t(x_c - 60, 80 + (len(cands) - 1) * fila / 2,
                         f"… {g['n_candidatas']:,} palabras sueltas de SWOW como candidatas", 14, TENUE, estilo="italic"))
    if paso >= 2:
        for k, c in enumerate(cands):                           # aristas pista -> candidata (debajo de los nodos)
            for i in range(3):
                ida, vuelta = c["ida"][i], c["vuelta"][i]
                if ida > 0:
                    partes.append(f'<line x1="{x_p + 55}" y1="{y_p[i] - 3:.1f}" x2="{x_c}" y2="{y_c[k] - 3:.1f}" '
                                  f'stroke="{PISTAS[i]}" stroke-opacity="0.75" stroke-width="{_grosor(ida):.1f}"/>')
                if vuelta > 0:
                    partes.append(f'<line x1="{x_p + 55}" y1="{y_p[i] + 4:.1f}" x2="{x_c}" y2="{y_c[k] + 4:.1f}" '
                                  f'stroke="{PISTAS[i]}" stroke-opacity="0.6" stroke-dasharray="6 4" '
                                  f'stroke-width="{_grosor(vuelta):.1f}"/>')
                if ida == 0 and vuelta == 0:
                    partes.append(f'<line x1="{x_p + 55}" y1="{y_p[i]:.1f}" x2="{x_c}" y2="{y_c[k]:.1f}" stroke="{ROJO}" '
                                  f'stroke-opacity="0.45" stroke-dasharray="1 5" stroke-width="1.5"/>')
    for i, w in enumerate(g["pistas"]):
        partes.append(_caja(x_p, y_p[i], w, PISTAS[i], ancho=110))
    if paso >= 2:
        pmax = max(c["p"] for c in cands) or 1.0
        emin, emax = min(c["menos_E"] for c in cands), max(c["menos_E"] for c in cands)
        for k, c in enumerate(cands):
            r = 7 + 20 * (c["p"] / pmax) ** 0.5 if paso >= 4 else 9
            relleno = VERDE if paso >= 4 else FONDO_NODO
            opac = 0.25 + 0.75 * (c["p"] / pmax) ** 0.5 if paso >= 4 else 1.0
            partes.append(f'<circle cx="{x_c}" cy="{y_c[k]}" r="{r:.1f}" fill="{relleno}" fill-opacity="{opac:.2f}" '
                          f'stroke="{AMARILLO if c["solucion"] else VERDE}" stroke-width="{3.5 if c["solucion"] else 1.5}"/>')
            etiqueta = c["palabra"] + ("  ★ solución" if c["solucion"] else "")
            partes.append(_t(x_c + 34, y_c[k] - 4, etiqueta, 14, AMARILLO if c["solucion"] else TEXTO, peso="bold"))
            if paso == 3:
                largo = 150 * (c["menos_E"] - emin) / (emax - emin + 1e-9) + 4
                partes.append(f'<rect x="{x_c + 34}" y="{y_c[k] + 3}" width="{largo:.1f}" height="7" rx="3" fill="{VERDE}" '
                              f'fill-opacity="0.7"/>')
                det = (f"−E = {c['menos_E']:.2f}" if g["fija"] else
                       f"−E = {c['E_fija']:.2f} (fija) {c['correccion']:+.2f} (MLP) = {c['menos_E']:.2f}")
                partes.append(_t(x_c + 44 + largo, y_c[k] + 11, det, 11, TENUE))
            if paso >= 4:
                partes.append(_t(x_c + 34, y_c[k] + 13, f"p_τ = {c['p']:.3f}  ·  lugar {c['lugar']}"
                                 + (f"  ·  ×{c['muestras']} en las 10 muestras" if c["muestras"] else ""), 11, TENUE))
    leyenda = (f"continua: F[pista, w] (la pista evoca w) · discontinua: F[w, pista] · grosor ∝ √F · "
               f"punteada roja: sin enlace (ln ε, la energía se dispara)")
    if paso >= 4:
        leyenda = f"τ = {g['tau']:g} · tamaño ∝ √p_τ · {g['muestras_fuera']} de 10 muestras cayeron fuera de estas candidatas"
    partes.append(_t(20, alto - 20, leyenda, 11, TENUE))
    return _svg(780, alto, "".join(partes))


def svg_5b(rec, paso):
    """La búsqueda de 5b hasta el paso `paso` (0 = antes de empezar): una columna por lista de asociados."""
    listas, pasos, nombres = rec["listas"], rec["pasos"], rec["nombres"]
    ncol, ancho = len(listas), 780
    col = ancho / ncol
    filas = max(len(l) for l in listas) if listas else 0
    filas = min(max(filas, 1), rec["presupuesto"])
    alto = 110 + filas * 30 + 120
    hechos = pasos[:paso]
    visto = {}                                                    # (lista, lugar) -> (número de paso, nivel)
    for k, p in enumerate(hechos):
        if p["lista"] is not None:
            visto[p["lista"], p["lugar"]] = (k + 1, p["o"])
    actual = hechos[-1] if hechos else None
    mejor = actual["mejor"] if actual else None
    partes = []
    for i, (nom, lista) in enumerate(zip(nombres, listas)):
        cx = col * i + col / 2
        partes.append(_caja(cx, 40, nom, PISTAS[i % 3], ancho=min(col - 40, 160)))
        sondeos = sum(1 for (li, _) in visto if li == i)
        partes.append(_t(cx, 72, f"n = {sondeos}", 12, TENUE, "middle"))
        for j in range(filas):
            y = 100 + j * 30
            w = lista[j] if j < len(lista) else "(se acabó la lista)"
            x0, an = cx - (col - 50) / 2, col - 50
            if (i, j) in visto:
                num, o = visto[i, j]
                es_actual = actual is not None and actual["lista"] == i and actual["lugar"] == j
                partes.append(f'<rect x="{x0:.1f}" y="{y - 12}" width="{an:.1f}" height="24" rx="12" fill="{NIVELES[o]}" '
                              f'fill-opacity="0.9" stroke="{TEXTO if es_actual else "none"}" stroke-width="3"/>')
                marca = "★ " if w == mejor else ""
                partes.append(_t(cx, y + 5, marca + w, 13, "#141414", "middle", "bold", halo=False))
                partes.append(_t(x0 - 6, y + 5, num, 11, TEXTO, "end"))
            else:
                partes.append(f'<rect x="{x0:.1f}" y="{y - 12}" width="{an:.1f}" height="24" rx="12" fill="{FONDO_NODO}" '
                              f'stroke="#444" stroke-dasharray="3 3"/>')
                partes.append(_t(cx, y + 5, w, 12, "#5c5c5c", "middle", estilo="italic", halo=False))
    y0 = 110 + filas * 30
    if actual is None:
        estado = f"Inicio: n = ({', '.join('0' for _ in listas)}), v = 0, sin respuesta. Mueve el paso o pulsa reproducir."
    elif actual["lista"] is None:
        estado = f"Paso {paso}: PARAR. Responde «{mejor}»." if mejor else f"Paso {paso}: PARAR sin respuesta."
    else:
        estado = (f"Paso {paso}: sondea «{nombres[actual['lista']]}» → «{actual['palabra']}» (nivel o = {actual['o']}); "
                  f"v = {actual['v']}; mejor hasta ahora: «{mejor}»")
    partes.append(_t(20, y0 + 10, estado, 14, TEXTO, peso="bold"))
    if actual is not None and actual["valores"]:
        txt = "   ".join(f"{k} = {v:.3f}" for k, v in actual["valores"].items())
        partes.append(_t(20, y0 + 34, "valores con los que decidió este paso: " + txt, 11, TENUE))
    if paso >= len(pasos) and pasos:
        fin = f"Fin: {sum(1 for p in pasos if p['lista'] is not None)} sondeos; responde «{rec['mejor']}»"
        if rec["soluciones"]:
            fin += " (correcta)" if rec["mejor"] in rec["soluciones"] else f" (la solución era «{', '.join(rec['soluciones'])}»)"
        partes.append(_t(20, y0 + 58, fin, 13, AMARILLO, peso="bold"))
    x = 20
    for o, nom in enumerate(["0 sin valor / no es puente", "1", "2", "3 (el mejor tercio)"]):
        partes.append(f'<rect x="{x}" y="{alto - 32}" width="14" height="14" rx="3" fill="{NIVELES[o]}"/>')
        partes.append(_t(x + 20, alto - 20, f"nivel {nom}", 11, TENUE))
        x += 70 + 7 * len(nom)
    partes.append(_t(x + 10, alto - 20, "· gris tenue: lo que el agente aún no ha visto · ★ mejor", 11, TENUE))
    return _svg(ancho, alto, "".join(partes))
