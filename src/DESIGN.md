# Diseño

- EBM residual: la energía fija de SWOW más una corrección aprendida que empieza en 0, para que en la época 0 sea
  exactamente la energía fija y la parada temprana nunca deje un modelo peor en validación.
- La normalización Z se suma exacta sobre los 31,345 candidatos: no hacen falta Langevin ni divergencia contrastiva.
- La monótona y la semántica se fijaron antes de mirar Bowden (la libre es la prerregistrada).
- Inglés y español en las mismas condiciones: mismos ítems por partición, semillas, agentes y orden del azar.
- `metaforas.py` se incluye porque el Q-learning del RAT (`qlearning_energia.QLearningEnergia`) hereda de su clase; la
  parte de metáforas del experimento no está en este repositorio.
- Los resultados que lee el notebook están en `exp/exp5_ebm/raw*/`, recortados a las filas y columnas que usa
  `demo_ebm.py` (los mismos valores). Se versionan, a diferencia del resto de `raw/`, porque sin ellos las tablas del
  notebook quedarían vacías; volver a generarlos tarda 3.5 h en inglés y 12 h en español.
- Los ítems generados (`datos/items_*_v5.csv`) no se versionan porque llevan fuerzas de SWOW. En su lugar se incluye
  el generador (`cobertura_items`, `diagnosticar_item`, `generar_items_estratos`, `generar_items_conjunto` y `nlf`,
  copiados sin cambios del proyecto original) y `exp/exp0_items/generar_items.py`, que los reconstruye idénticos.
  De `generar_items_estratos` solo se usa `_tripletas`; el módulo se copia entero para no tocar el código.
