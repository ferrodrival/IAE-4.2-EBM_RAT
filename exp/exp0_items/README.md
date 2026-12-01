# exp0_items: los ítems del RAT generados sobre SWOW

**Objetivo.** Reconstruir los ítems generados que usa el Exp. 5 (`datos/items_en_v5.csv` y `datos/items_es_v5.csv`),
que no se versionan porque llevan las fuerzas de asociación de SWOW.

**Hipótesis.** Con el mismo código, los mismos datos y las mismas semillas que el proyecto original, los archivos salen
idénticos byte a byte.

**Métodos.** `generar_items.py`, en dos pasos:

1. **Ítems v4** (`src/generar_items_conjunto.py`, la regla de comRAT-G: la solución tiene de 3 a 100 pistas
   posibles). Se toman los 101 ítems de Bowden y Jung-Beeman (2003) cuyas tres pistas están enlazadas con la solución
   en SWOW-EN (`src/cobertura_items.py`). De ellos salen, sin ajustes a mano, los umbrales de los filtros (percentiles
   10 y 90 de la frecuencia de la solución y de la fuerza P_item; a lo sumo 3 soluciones alternativas) y las 15 celdas
   (5 quintiles de P_item × 3 tercios de la frecuencia de la solución). Se generan 2,000 ítems por idioma con cuotas
   proporcionales a la tabla cruzada de Bowden, hasta 4 por solución y sin ninguna palabra de Bowden. La partición es
   por solución (20 % de las soluciones a prueba), para que no haya fuga entre entrenamiento y prueba. Semilla 20261119.
2. **Ítems v5**: el mismo número de ítems en los dos idiomas (1,592 de entrenamiento y 397 de prueba), para que la
   única diferencia entre idiomas sea SWOW. Se quita un ítem por vez del estrato donde ese idioma tiene más ítems que
   el otro, al azar dentro del estrato. Ningún ítem cambia de partición. Semilla 20261128.

Escribe también `exp/exp5_ebm/tables_items_v5.csv`, los conteos por estrato y partición que muestra el notebook (solo
números, sin palabras de SWOW, por eso sí se versiona).

**Problemas.** SWOW-EN R123 (2018) y SWOW-RP R123 (2022), y la tabla normativa de Bowden y Jung-Beeman (2003).

**Indicadores.** Igualdad byte a byte con los archivos originales; ítems por partición.

## Bitácora de hallazgos

- 2026-12-01: corrido con los datos del proyecto original: `items_en_v4`, `items_es_v4`, `items_en_v5`,
  `items_es_v5` y `tables_items_v5.csv` idénticos byte a byte. Bowden cubiertos: 101/144; inglés v4 con 2,000 ítems
  (1,592 + 408) y español v4 con 1,994 (1,597 + 397); los dos v5 con 1,592 + 397.
