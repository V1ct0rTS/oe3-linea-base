# Matriz comparativa de modelos

Generado por `uv run python -m oe3.evaluate`. Validación por origen móvil: ventana inicial 7 días, horizonte 1 día(s), periodo 2026-11-07 a 2026-11-21. Solo filas con usar_entrenamiento = True. CV(RMSE) y NMBE en %, MAE en kWh; NMBE positivo = el modelo subestima.

## Prueba (fuera de la muestra, p = 0): media ± desviación entre pliegues

| modelo | pliegues | horas | sin predicción | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 0 | 0 | 0 | — ± — | — ± — | — ± — | — ± — |
| M1 | 0 | 0 | 0 | — ± — | — ± — | — ± — | — ± — |
| M2 | 0 | 0 | 0 | — ± — | — ± — | — ± — | — ± — |

## Diagnóstico de los residuos de prueba (horas usables de todos los pliegues)

rho1 = autocorrelación de orden 1; DW = Durbin-Watson; Ljung-Box con 24 rezagos; n efectivo = n(1 − rho1)/(1 + rho1) (ASHRAE Guideline 14). Detalle en `reports/residuos.md`.

| modelo | rho1 | DW | p Ljung-Box | n efectivo |
|---|---:|---:|---:|---:|
| M0 | — | — | — | — |
| M1 | — | — | — | — |
| M2 | — | — | — | — |

## Dentro de la muestra (ajuste con todas las horas usables del periodo, con p)

M2 no tiene un número de parámetros comparable: sus métricas dentro de la muestra van sin la corrección por p (columna «corrección p»).

| modelo | p | corrección p | horas | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---|---:|---:|---:|---:|---:|
| M0 | 48 | sí | 138 | 17.93 | 0.00 | 0.89 | 0.89 |
| M1 | 50 | sí | 138 | 17.93 | 0.00 | 0.89 | 0.88 |
| M2 | — | no (M2 sin p comparable) | 138 | 15.76 | 0.00 | 0.87 | 1.11 |

## Avisos

- Sin pliegues: hay 7 días operativos en el periodo de análisis y se necesitan al menos 7 de entrenamiento + 1 de prueba.
