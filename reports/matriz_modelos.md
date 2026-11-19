# Matriz comparativa de modelos

Generado por `uv run python -m oe3.evaluate`. Validación por origen móvil: ventana inicial 5 días, horizonte 1 día(s), periodo de selección 2026-11-07 a 2026-11-17 (el periodo de reporte de la línea base no interviene). Solo filas con usar_entrenamiento = True. CV(RMSE) y NMBE en %, MAE en kWh; NMBE positivo = el modelo subestima.

## Prueba (fuera de la muestra, p = 0): media ± desviación entre pliegues

| modelo | pliegues | horas | sin predicción | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 6 | 135 | 0 | 21.22 ± 8.30 | 1.21 ± 4.94 | 0.77 ± 0.16 | 1.39 ± 0.39 |
| M2 | 6 | 135 | 0 | 30.35 ± 5.48 | 1.83 ± 6.23 | 0.56 ± 0.08 | 2.12 ± 0.17 |

## Diagnóstico de los residuos de prueba (horas usables de todos los pliegues)

rho1 = autocorrelación de orden 1; DW = Durbin-Watson; Ljung-Box con 24 rezagos; n efectivo = n(1 − rho1)/(1 + rho1) (ASHRAE Guideline 14). Detalle en `reports/residuos.md`.

| modelo | rho1 | DW | p Ljung-Box | n efectivo |
|---|---:|---:|---:|---:|
| M0 | 0.46 | 0.97 | 0.000 | 50 |
| M2 | 0.67 | 0.64 | 0.000 | 27 |

## Dentro de la muestra (ajuste con todas las horas usables del periodo de selección, con p)

M2 no tiene un número de parámetros comparable: sus métricas dentro de la muestra van sin la corrección por p (columna «corrección p»).

| modelo | p | corrección p | horas | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---|---:|---:|---:|---:|---:|
| M0 | 48 | sí | 250 | 18.27 | -0.00 | 0.87 | 1.03 |
| M2 | — | no (M2 sin p comparable) | 250 | 17.11 | -0.00 | 0.86 | 1.08 |

## Detalle por pliegue

| modelo | pliegue | día de prueba | días entr. | horas entr. | p | horas prueba | sin pred. | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 1 | 2026-11-12 | 5 | 115 | 48 | 20 | 0 | 20.61 | 7.39 | 0.63 | 1.68 |
| M0 | 2 | 2026-11-13 | 6 | 135 | 48 | 23 | 0 | 13.43 | 0.90 | 0.89 | 1.06 |
| M0 | 3 | 2026-11-14 | 7 | 158 | 48 | 22 | 0 | 34.05 | 2.74 | 0.54 | 1.90 |
| M0 | 4 | 2026-11-15 | 8 | 180 | 48 | 24 | 0 | 27.63 | 4.63 | 0.76 | 1.63 |
| M0 | 5 | 2026-11-16 | 9 | 204 | 48 | 24 | 0 | 18.84 | -1.85 | 0.88 | 1.12 |
| M0 | 6 | 2026-11-17 | 10 | 228 | 48 | 22 | 0 | 12.75 | -6.57 | 0.91 | 0.96 |
| M2 | 1 | 2026-11-12 | 5 | 115 | — | 20 | 0 | 25.32 | 9.85 | 0.44 | 2.33 |
| M2 | 2 | 2026-11-13 | 6 | 135 | — | 23 | 0 | 25.77 | 3.33 | 0.60 | 2.21 |
| M2 | 3 | 2026-11-14 | 7 | 158 | — | 22 | 0 | 33.27 | 3.83 | 0.56 | 1.97 |
| M2 | 4 | 2026-11-15 | 8 | 180 | — | 24 | 0 | 35.30 | 4.17 | 0.60 | 2.27 |
| M2 | 5 | 2026-11-16 | 9 | 204 | — | 24 | 0 | 37.10 | -1.81 | 0.52 | 2.00 |
| M2 | 6 | 2026-11-17 | 10 | 228 | — | 22 | 0 | 25.33 | -8.42 | 0.65 | 1.94 |
