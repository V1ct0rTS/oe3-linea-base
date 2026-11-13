# Selección del modelo

Generado por `uv run python -m oe3.evaluate` a partir de `reports/matriz_modelos.csv`.

## Regla

Entre los modelos con pliegues válidos de la validación por origen móvil, se elige el de menos parámetros (p) cuyo CV(RMSE) medio de prueba no supere al mejor en más de 2 puntos porcentuales (`seleccion.tolerancia_cvrmse_pp`). Si empatan en p, el de menor CV(RMSE). Sin pliegues válidos se usa M0.

## Modelo elegido

**M0**. No hay pliegues válidos para comparar los modelos; se usa M0, el más simple, hasta que haya días suficientes para la validación.
