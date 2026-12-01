"""runOne: el POMDP explícito del RAT en inglés, cada pieza con números. No reporta resultados. Necesita SWOW en datos/."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "exp5_ebm"))
import demo_ebm as demo
from src.modelo_generativo import demostrar

creencia, modelo = demo.pomdp_rat("en")
demostrar(modelo.K, modelo.Q, demo.T, demo.C)
