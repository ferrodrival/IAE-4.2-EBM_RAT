"""Pruebas rápidas del POMDP explícito (src/modelo_generativo.py) con ítems de juguete."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.modelo_generativo import ModeloGenerativoRAT


def test_posterior_y_predictiva():
    K = np.array([[1, 3, 11], [2, 1, 4], [11, 11, 2]])
    Q = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 1]])
    m = ModeloGenerativoRAT(K, Q, 10, 0.04)
    assert np.isclose(m.D.sum(), 1)
    assert np.isclose(m.posterior((0, 0, 0)).sum(), 1)
    assert np.isclose(m.predictiva((0, 0, 0), 0).sum(), 1)


def test_cuotas_y_cobertura():
    """El reparto de cuotas del generador de ítems suma lo pedido, y la cobertura cuenta enlaces en los dos sentidos."""
    import pandas as pd
    from src.generar_items_conjunto import _cuotas
    from src.cobertura_items import cobertura_items
    cuota = _cuotas(np.array([[2, 7, 11], [8, 8, 4]]), 100)
    assert cuota.sum() == 100 and cuota.shape == (2, 3)
    fuerza = {"cottage": {"cheese": 0.2}, "swiss": {"cheese": 0.5}, "cheese": {"cake": 0.1}}
    c = cobertura_items(fuerza, pd.DataFrame([dict(pista1="cottage", pista2="swiss", pista3="cake", solucion="cheese")]))
    assert bool(c.cubierto[0]) and c.n_adelante[0] == 2 and c.n_atras[0] == 1
