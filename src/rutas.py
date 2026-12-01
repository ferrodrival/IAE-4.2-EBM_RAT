"""Rutas de los datos dentro de este repositorio. SWOW y los ítems de Bowden no se incluyen, y los ítems generados se reconstruyen con exp/exp0_items/generar_items.py: ver README.md."""
from pathlib import Path

CODIGO = Path(__file__).resolve().parent.parent
DATOS = CODIGO / "datos"
SWOW_EN_R123 = DATOS / "SWOW-EN18" / "strength.SWOW-EN.R123.20180827.csv"
SWOW_RP_R123 = DATOS / "SWOW-RP22" / "strength.SWOWRP.R123.20220426.csv"
BOWDEN = DATOS / "bowden2003_items_RAT.csv"
