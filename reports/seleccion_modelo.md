# Selección del modelo

Generado por `uv run python -m oe3.evaluate` a partir de `reports/matriz_modelos.csv`.

## Regla

Entre los modelos con pliegues válidos de la validación por origen móvil, se elige el más simple según `seleccion.orden_complejidad` (M0 < M1 < M2) cuyo CV(RMSE) medio de prueba no supere al mejor en más de 2 puntos porcentuales (`seleccion.tolerancia_cvrmse_pp`). Se usa ese orden y no p porque M2 no tiene un número de parámetros comparable. Sin pliegues válidos se usa el primero del orden.

**Clima excluido de la línea base** (`modelos.usar_clima = false`): el pre-análisis no mostró un aporte significativo del clima (ver la decisión en `docs/protocolo.md`). Los candidatos son M0, M1, M2, solo con calendario y horario; MC (OLS con clima) no participa. La significancia del clima se sigue calculando como evidencia (`reports/variables.md`).

## Modelo elegido

**M0**. La línea base excluye el clima (modelos.usar_clima = false): candidatos M0, M1, M2, solo con calendario y horario. Mejor CV(RMSE) de prueba: 21.22 %. Dentro de la tolerancia de 2 puntos: M0, M1. Se elige M0, el más simple según el orden M0 < M1 < M2 (CV(RMSE) 21.22 %).
