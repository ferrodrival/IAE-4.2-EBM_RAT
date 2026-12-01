"""Abre el notebook de Marimo del Exp. 5 en modo aplicación para ver sus resultados.

Uso, desde la raíz del repositorio:
    python ejecutar.py

Marimo abre el navegador con las tablas y gráficas de 5a, 5b y el entrenamiento, en inglés, español y Bowden, leídas
de los resultados guardados en exp/exp5_ebm/raw*/ (no se vuelve a entrenar nada). Las partes en vivo (el POMDP, la
búsqueda y el Q-learning) necesitan SWOW y los ítems generados: ver README.md. Para editar el notebook en lugar de
solo verlo: marimo edit exp/exp5_ebm/exp5_marimo_rat.py
"""
import subprocess
import sys
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parent / "exp" / "exp5_ebm" / "exp5_marimo_rat.py"
sys.exit(subprocess.call([sys.executable, "-m", "marimo", "run", str(NOTEBOOK), *sys.argv[1:]]))
