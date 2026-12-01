"""Frecuencia léxica como -ln f(w) (ec. E15; Momen y Zarrieß, 2026b).

Para qué: la novedad de un puente puede confundirse con lo rara que es la palabra (una palabra rara siempre parece
"novedosa"). NLF mide esa rareza para controlarla como covariable (Exp. 2) y para igualar los ítems generados con los
de Bowden (exp0).

Entrada:  palabra y idioma ("en" o "es").
Salida:   NLF = −ln f(w), con f la frecuencia relativa de la biblioteca `wordfreq` (corpus mixto de cada idioma).
          Más alto = más rara. nan si wordfreq no la conoce.
Ejemplo:  "cheese" en inglés tiene f ≈ 3.7e-5, así que NLF ≈ 10.2; "the" tiene f ≈ 0.054, NLF ≈ 2.9.
"""
import math
from wordfreq import word_frequency


def nlf(palabra, idioma):
    """NLF-Human: -ln de la frecuencia de `wordfreq` ('en' o 'es'). nan si la palabra no aparece."""
    f = word_frequency(palabra, idioma)               # frecuencia relativa (0 si no está en su lista)
    return -math.log(f) if f > 0 else float("nan")   # −ln f; ln 0 no existe, así que nan
