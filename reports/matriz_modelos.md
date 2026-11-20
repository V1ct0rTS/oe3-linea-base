# Matriz comparativa de modelos

Generado por `uv run python -m oe3.evaluate`. Validación por origen móvil: ventana inicial 5 días, horizonte 1 día(s), periodo de selección 2026-11-07 a 2026-11-17 (el periodo de reporte de la línea base no interviene). Solo filas con usar_entrenamiento = True. CV(RMSE) y NMBE en %, MAE en kWh; NMBE positivo = el modelo subestima.

## Prueba (fuera de la muestra, p = 0): media ± desviación entre pliegues

| modelo | pliegues | horas | sin predicción | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 6 | 135 | 0 | 21.27 ± 8.23 | 1.23 ± 4.65 | 0.76 ± 0.16 | 1.40 ± 0.38 |
| M1 | 6 | 135 | 0 | 21.43 ± 8.43 | 1.02 ± 5.52 | 0.76 ± 0.16 | 1.44 ± 0.44 |
| M2 | 6 | 135 | 0 | 31.78 ± 4.62 | 4.30 ± 10.40 | 0.50 ± 0.15 | 2.21 ± 0.27 |

## Diagnóstico de los residuos de prueba (horas usables de todos los pliegues)

rho1 = autocorrelación de orden 1; DW = Durbin-Watson; Ljung-Box con 24 rezagos; n efectivo = n(1 − rho1)/(1 + rho1) (ASHRAE Guideline 14). Detalle en `reports/residuos.md`.

| modelo | rho1 | DW | p Ljung-Box | n efectivo |
|---|---:|---:|---:|---:|
| M0 | 0.46 | 0.97 | 0.000 | 50 |
| M1 | 0.46 | 0.96 | 0.000 | 50 |
| M2 | 0.70 | 0.60 | 0.000 | 24 |

## Dentro de la muestra (ajuste con todas las horas usables del periodo de selección, con p)

M2 no tiene un número de parámetros comparable: sus métricas dentro de la muestra van sin la corrección por p (columna «corrección p»).

| modelo | p | corrección p | horas | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---|---:|---:|---:|---:|---:|
| M0 | 48 | sí | 251 | 18.29 | -0.00 | 0.87 | 1.03 |
| M1 | 53 | sí | 251 | 18.07 | -0.00 | 0.88 | 1.01 |
| M2 | — | no (M2 sin p comparable) | 251 | 16.46 | -0.00 | 0.87 | 1.03 |

## Detalle por pliegue

| modelo | pliegue | día de prueba | días entr. | horas entr. | p | horas prueba | sin pred. | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 1 | 2026-11-12 | 5 | 116 | 48 | 21 | 0 | 20.58 | 7.24 | 0.62 | 1.68 |
| M0 | 2 | 2026-11-13 | 6 | 137 | 48 | 23 | 0 | 13.67 | 1.31 | 0.89 | 1.09 |
| M0 | 3 | 2026-11-14 | 7 | 160 | 48 | 22 | 0 | 34.05 | 2.74 | 0.54 | 1.90 |
| M0 | 4 | 2026-11-15 | 8 | 182 | 48 | 23 | 0 | 27.62 | 3.86 | 0.76 | 1.63 |
| M0 | 5 | 2026-11-16 | 9 | 205 | 48 | 24 | 0 | 18.84 | -1.61 | 0.88 | 1.12 |
| M0 | 6 | 2026-11-17 | 10 | 229 | 48 | 22 | 0 | 12.84 | -6.17 | 0.91 | 0.98 |
| M1 | 1 | 2026-11-12 | 5 | 116 | 51 | 21 | 0 | 20.75 | 7.30 | 0.61 | 1.71 |
| M1 | 2 | 2026-11-13 | 6 | 137 | 52 | 23 | 0 | 13.80 | 1.22 | 0.89 | 1.10 |
| M1 | 3 | 2026-11-14 | 7 | 160 | 53 | 22 | 0 | 34.71 | 7.28 | 0.52 | 2.09 |
| M1 | 4 | 2026-11-15 | 8 | 182 | 53 | 23 | 0 | 27.48 | 0.27 | 0.76 | 1.62 |
| M1 | 5 | 2026-11-16 | 9 | 205 | 53 | 24 | 0 | 19.33 | -4.22 | 0.87 | 1.15 |
| M1 | 6 | 2026-11-17 | 10 | 229 | 53 | 22 | 0 | 12.55 | -5.73 | 0.92 | 0.96 |
| M2 | 1 | 2026-11-12 | 5 | 116 | — | 21 | 0 | 29.43 | 18.71 | 0.22 | 2.51 |
| M2 | 2 | 2026-11-13 | 6 | 137 | — | 23 | 0 | 29.24 | 11.80 | 0.49 | 2.50 |
| M2 | 3 | 2026-11-14 | 7 | 160 | — | 22 | 0 | 34.03 | 8.29 | 0.54 | 2.12 |
| M2 | 4 | 2026-11-15 | 8 | 182 | — | 23 | 0 | 35.23 | -0.07 | 0.61 | 2.28 |
| M2 | 5 | 2026-11-16 | 9 | 205 | — | 24 | 0 | 37.61 | -4.20 | 0.51 | 1.98 |
| M2 | 6 | 2026-11-17 | 10 | 229 | — | 22 | 0 | 25.15 | -8.73 | 0.66 | 1.86 |

## Metadatos

Fin del periodo de selección 2026-11-17; modelos habilitados M0,M1,M2; usar_clima false; ventana inicial 5 días; horizonte 1 día(s); huella del dataset `4627ad342ebb…`; commit 24667db+cambios. Quien usa esta matriz verifica que coincidan con la configuración y el dataset actuales.
