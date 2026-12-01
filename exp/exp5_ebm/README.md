# exp5: el modelo generativo explícito y un modelo basado en energía en el RAT

**Objetivo.** ¿Aprender la energía con datos mejora la energía fija de SWOW como solucionador del RAT, en su parecido con las personas y como preferencias de la búsqueda?

**Hipótesis.** Un EBM aprendido da más probabilidad a la solución que la energía fija en Bowden; su dificultad se parece a la humana; con sus preferencias la EFE con β = 1 sigue sondeando más que Bellman.

**Métodos.** POMDP explícito (D, A, B, C) y Q-learning tabular entrenado con episodios del modelo. EBM residual: energía fija de SWOW más una corrección aprendida (MLP de 81 parámetros que empieza en 0), libre, monótona o semántica; máxima verosimilitud exacta sobre 31,345 candidatos, Adam 3e-3, lotes de 32, hasta 60 épocas, paciencia 6. 5b: EFE-DP, EFE-h1, Bellman, Q-learning y aleatorio con las preferencias de cada energía, T = 10 y c = 0.04.

**Problemas.** Ítems generados: 1,592 de entrenamiento y 397 de prueba por idioma (inglés y español, mismas condiciones; solo cambia SWOW). Inglés: además los 144 ítems de Bowden y Jung-Beeman (2003). 20 semillas.

**Indicadores.** Solución en primer lugar (top-1, más alto es mejor); ρ de Spearman con el % humano a 15 s; acierto y sondeos por ítem; Wilcoxon por ítem con Holm y A12.

## Bitácora de hallazgos

- 2026-11-25: H7 se refuta en Bowden: top-1 0.414 (libre), 0.611 (monótona), 0.543 (semántica) contra 0.681 (fija); en los generados mejora (0.937 en inglés y 0.948 en español contra 0.723 y 0.756): aprendió la regla del generador.
- 2026-11-25: la semejanza con las personas se sostiene (ρ = 0.45), pero la energía fija da lo mismo (0.46).
- 2026-11-28: la EFE con β = 1 sondea 10 veces contra unas 2 de Bellman en los dos idiomas; EFE-DP con β = ∞ coincide con Bellman; Q-learning para tras unos 2 sondeos y el aleatorio acierta casi como la EFE.
- 2026-11-28: en el POMDP, Q-learning sobreestima Q(0,0,0) de 4 a 8 veces; con 200,000 episodios casi alcanza a Bellman en inglés (0.042 contra 0.043), no en español (0.016 contra 0.021).
