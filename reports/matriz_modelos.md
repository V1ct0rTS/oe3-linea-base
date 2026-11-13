# Matriz comparativa de modelos

Generado por `uv run python -m oe3.evaluate`. Validación por origen móvil: ventana inicial 7 días, horizonte 1 día(s), periodo 2026-11-07 a 2026-11-21. Solo filas con usar_entrenamiento = True. CV(RMSE) y NMBE en %, MAE en kWh; NMBE positivo = el modelo subestima.

## Prueba (fuera de la muestra, p = 0): media ± desviación entre pliegues

| modelo | pliegues | horas | sin predicción | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 0 | 0 | 0 | — ± — | — ± — | — ± — | — ± — |
| M1 | 0 | 0 | 0 | — ± — | — ± — | — ± — | — ± — |

## Dentro de la muestra (ajuste con todas las horas usables del periodo, con p)

| modelo | p | horas | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---:|---:|---:|---:|---:|
| M0 | 48 | 138 | 17.93 | 0.00 | 0.89 | 0.89 |
| M1 | 50 | 138 | 17.93 | 0.00 | 0.89 | 0.88 |

## Avisos

- Sin pliegues: hay 7 días operativos en el periodo de análisis y se necesitan al menos 7 de entrenamiento + 1 de prueba.
