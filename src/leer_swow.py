"""Lee un archivo de fuerzas de SWOW (strength.*.csv) como un grafo dirigido y ponderado."""


def grafias_separadas(ruta):
    """Grafías de PISTA que se conservan tal cual (sin pasar a minúsculas), decidido contigo el 24/11/2026.

    Si el archivo trae como pistas distintas dos grafías que solo difieren en mayúsculas (en SWOW-RP: "Papa" y
    "papa", "Boca" y "boca", "USA" y "usa", "Biblia" y "biblia", "Rusia" y "rusia"), pasarlas a minúsculas las
    funde en un solo nodo cuyas fuerzas suman más de 1. Para no fundirlas, la grafía que no está toda en
    minúsculas se conserva como nodo propio, como pista y como respuesta ("Papa" ≠ "papa"). En SWOW-EN no hay
    ningún caso, así que el grafo en inglés no cambia.
    """
    grupos = {}
    with open(ruta, encoding="utf-8") as fh:
        fh.readline()
        for linea in fh:
            c = linea.split("\t", 1)[0]
            grupos.setdefault(c.lower(), set()).add(c)
    separadas = set()
    for minus, variantes in grupos.items():
        if len(variantes) > 1:
            separadas |= {v for v in variantes if v != minus}
    return frozenset(separadas)


def normalizar(palabra, separadas):
    """Minúsculas, salvo las grafías que se conservan (ver `grafias_separadas`)."""
    return palabra if palabra in separadas else palabra.lower()


def leer_swow(ruta, solo_alfabeticas=False):
    """Devuelve (fuerza, info).

    fuerza[c][r] = p(r | c): la fuerza de la asociación pista c -> respuesta r (columna *.Strength).
    El archivo es TSV con 5 columnas: cue, response, R123 (o R1), N, R123.Strength (o R1.Strength).

    OJO (error del 12/11/2026): se parte por tabuladores a mano. El módulo csv de Python trata
    las comillas como delimitadores de campo y se "traga" cientos de miles de líneas.

    - Las palabras se pasan a minúsculas. Si dos variantes chocan (por ejemplo "May" y "may"),
      se queda la fuerza mayor y se cuenta en info["colisiones"].
    - Excepción (24/11/2026): si dos grafías de una misma palabra son PISTAS distintas en el archivo
      ("Papa" y "papa" en SWOW-RP), no se funden: la que tiene mayúsculas queda como nodo propio
      (info["separadas"]). Ver `grafias_separadas`.
    - solo_alfabeticas=True descarta palabras con espacios, guiones o dígitos, como hicieron
      Schatz et al. (2022) con su SWOW-EN.
    - Falla en voz alta si una línea no tiene 5 campos.
    """
    fuerza = {}
    filas = colisiones = descartadas = 0
    separadas = grafias_separadas(ruta)
    with open(ruta, encoding="utf-8") as fh:
        cabecera = fh.readline().rstrip("\n").split("\t")
        if len(cabecera) != 5 or not cabecera[4].endswith("Strength"):
            raise ValueError(f"Cabecera inesperada en {ruta}: {cabecera}")
        for num, linea in enumerate(fh, start=2):
            campos = linea.rstrip("\n").split("\t")
            if len(campos) != 5:
                raise ValueError(f"{ruta}, línea {num}: {len(campos)} campos en lugar de 5")
            c, r, _, _, s = campos
            if solo_alfabeticas and not (c.isalpha() and r.isalpha()):
                descartadas += 1
                continue
            c, r, p = normalizar(c, separadas), normalizar(r, separadas), float(s)
            fila = fuerza.setdefault(c, {})
            if r in fila:
                colisiones += 1
                p = max(p, fila[r])
            fila[r] = p
            filas += 1
    info = dict(columna=cabecera[4], filas_leidas=filas, descartadas=descartadas, colisiones=colisiones,
                separadas=sorted(separadas),
                pistas=len(fuerza), aristas=sum(len(v) for v in fuerza.values()))
    return fuerza, info
