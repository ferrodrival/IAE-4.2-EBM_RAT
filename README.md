# Experimento 5: un modelo basado en energía para el RAT

El modelo generativo del agente escrito como POMDP explícito, un EBM que aprende qué palabra une a tres pistas sobre SWOW, y la búsqueda con sus preferencias, en inglés y en español (bitácora, 4.2). El notebook es de Marimo, interactivo.

## Resultados

Con la energía aprendida, la solución queda en primer lugar en el 93.7 % (inglés) y el 94.8 % (español) de los ítems generados de prueba, contra 72.3 % y 75.6 % con la energía fija de SWOW. En los 144 ítems de Bowden la aprendida pierde (41.4 % libre, 61.1 % monótona y 54.3 % semántica, contra 68.1 % de la fija): aprendió la regla del generador de ítems. Con sus preferencias, la EFE con β = 1 sondea las 10 veces y Bellman unas 2.

Para verlos: `python ejecutar.py`, que abre el notebook de Marimo en el navegador con las tablas y gráficas interactivas leídas de los resultados guardados (ver «Cómo correrlo»).

![Fracción de ítems con la solución en primer lugar con cada energía (media de 20 semillas).](exp/exp5_ebm/figs/exp5_rat_acierto_idiomas.png)

*Fracción de ítems con la solución en primer lugar con cada energía (media de 20 semillas).*

![Acierto contra sondeos de los cinco agentes con las preferencias de cada energía.](exp/exp5_ebm/figs/exp5_rat_busqueda_8.png)

*Acierto contra sondeos de los cinco agentes con las preferencias de cada energía.*

## Estructura

- `src/`: el código del método (las funciones, sin cambios respecto al notebook original) y `DESIGN.md`.
- `exp/README.md`: el índice de experimentos. Cada `exp/expN_*/` tiene su `README.md` (objetivo, hipótesis,
  métodos, problemas, indicadores y bitácora de hallazgos), el notebook, `figs/` y `tables/`.
- `ejecutar.py`: abre el notebook de Marimo con los resultados (las cifras de la bitácora).
- `exp/runOne.py`: una corrida pequeña para ver el método paso a paso, aparte de los resultados.
- `test/test_humo.py`: pruebas rápidas de las funciones de `src/` (`python -m pytest test`).

## Cómo correrlo

```
pip install -r requirements.txt
```

```
python ejecutar.py
```

Abre el notebook de Marimo en modo aplicación. Para editarlo: `marimo edit exp/exp5_ebm/exp5_marimo_rat.py`.

### Datos que no se incluyen

- **SWOW** (Small World of Words; su licencia no permite redistribuirlo): descárgalo de
  https://smallworldofwords.org/en/project/research y deja
  `datos/SWOW-EN18/strength.SWOW-EN.R123.20180827.csv` (inglés) y
  `datos/SWOW-RP22/strength.SWOWRP.R123.20220426.csv` (español rioplatense).
- **Ítems generados del RAT** (`datos/items_en_v5.csv` y `datos/items_es_v5.csv`): 1,592 de entrenamiento y 397 de
  prueba por idioma, construidos sobre SWOW con la regla de comRAT-G. Como llevan las fuerzas de asociación de SWOW
  (columnas `P1`, `P2`, `P3` y `P_item`), tampoco se redistribuyen. Solo los usan las partes del notebook que cargan
  SWOW (entrenar el Q-learning y buscar en vivo); sin ellos el notebook muestra igual todos los resultados guardados.
  Se generan con el paso siguiente.

### Generar los ítems

Con SWOW y la tabla de Bowden ya en `datos/`, desde la raíz del repositorio:

```
python exp/exp0_items/generar_items.py
```

Tarda unos minutos y escribe `datos/items_en_v5.csv` y `datos/items_es_v5.csv` (y, de paso, los intermedios
`items_*_v4.csv`). Usa el mismo código y las mismas semillas que el proyecto original, así que los archivos salen
idénticos byte a byte a los que se usaron en los resultados. Necesita `wordfreq` (ya está en `requirements.txt`) para
la frecuencia de las soluciones. Qué hace cada paso: `exp/exp0_items/README.md`.
- **Ítems de Bowden y Jung-Beeman (2003)**: la tabla normativa está en el artículo
  (https://link.springer.com/content/pdf/10.3758/BF03195543.pdf). Pásala a `datos/bowden2003_items_RAT.csv` con las
  columnas `pista1, pista2, pista3, solucion, pct_15s`.

Las tablas y figuras de los resultados ya están en `exp/exp5_ebm/tables/` y `exp/exp5_ebm/figs/`, y los resultados que
lee el notebook en `exp/exp5_ebm/raw*/`: no hace falta volver a entrenar nada. Esos resultados no contienen palabras ni
fuerzas de SWOW, solo rangos, probabilidades y conteos por semilla. Sin SWOW, las celdas interactivas (el POMDP, la
búsqueda en vivo y el Q-learning) muestran un error de archivo no encontrado; las de resultados guardados funcionan.

## Licencia

El código se publica con licencia MIT (ver `LICENSE`). SWOW y los ítems de Bowden y Jung-Beeman conservan sus
propias licencias y no forman parte de este repositorio.
