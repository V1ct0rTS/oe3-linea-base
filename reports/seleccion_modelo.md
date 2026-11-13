# Selección del modelo

Generado por `uv run python -m oe3.evaluate` a partir de `reports/matriz_modelos.csv`.

## Regla

Entre los modelos con pliegues válidos de la validación por origen móvil, se elige el más simple según `seleccion.orden_complejidad` (M0 < M1 < M2) cuyo CV(RMSE) medio de prueba no supere al mejor en más de 2 puntos porcentuales (`seleccion.tolerancia_cvrmse_pp`). Se usa ese orden y no p porque M2 no tiene un número de parámetros comparable. Sin pliegues válidos se usa el primero del orden.

**Regla de inclusión del clima** (`seleccion.regla_clima`): un modelo con variables climáticas (M1, M2) solo es candidato si temp_c o punto_rocio_c son significativas con OLS y con errores robustos a la autocorrelación (HAC), con α = 0.05, y si ese modelo no empeora fuera de muestra más de 2 puntos frente al mejor modelo sin clima.

## Modelo elegido

**M0**. No hay pliegues válidos para comparar los modelos; se usa M0, el más simple según seleccion.orden_complejidad, hasta que haya días suficientes para la validación.
