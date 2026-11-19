# Matriz comparativa de modelos

Generado por `uv run python -m oe3.evaluate`. Validación por origen móvil: ventana inicial 5 días, horizonte 1 día(s), periodo de selección 2026-11-07 a 2026-11-11 (el periodo de reporte de la línea base no interviene). Solo filas con usar_entrenamiento = True. CV(RMSE) y NMBE en %, MAE en kWh; NMBE positivo = el modelo subestima.

## Prueba (fuera de la muestra, p = 0): media ± desviación entre pliegues

| modelo | pliegues | horas | sin predicción | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 0 | 0 | 0 | — ± — | — ± — | — ± — | — ± — |
| M2 | 0 | 0 | 0 | — ± — | — ± — | — ± — | — ± — |

## Diagnóstico de los residuos de prueba (horas usables de todos los pliegues)

rho1 = autocorrelación de orden 1; DW = Durbin-Watson; Ljung-Box con 24 rezagos; n efectivo = n(1 − rho1)/(1 + rho1) (ASHRAE Guideline 14). Detalle en `reports/residuos.md`.

| modelo | rho1 | DW | p Ljung-Box | n efectivo |
|---|---:|---:|---:|---:|
| M0 | — | — | — | — |
| M2 | — | — | — | — |

## Dentro de la muestra (ajuste con todas las horas usables del periodo de selección, con p)

M2 no tiene un número de parámetros comparable: sus métricas dentro de la muestra van sin la corrección por p (columna «corrección p»).

| modelo | p | corrección p | horas | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---|---:|---:|---:|---:|---:|
| M0 | 48 | sí | 115 | 17.82 | 0.00 | 0.91 | 0.77 |
| M2 | — | no (M2 sin p comparable) | 115 | 26.33 | -0.00 | 0.66 | 1.86 |

## Avisos

- Sin pliegues: hay 5 días operativos en el periodo de análisis y se necesitan al menos 5 de entrenamiento + 1 de prueba.
