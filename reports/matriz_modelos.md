# Matriz comparativa de modelos

Generado por `uv run python -m oe3.evaluate`. Validación por origen móvil: ventana inicial 5 días, horizonte 1 día(s), periodo de selección 2026-11-07 a 2026-11-17 (el periodo de reporte de la línea base no interviene). Solo filas con usar_entrenamiento = True. CV(RMSE) y NMBE en %, MAE en kWh; NMBE positivo = el modelo subestima.

## Prueba (fuera de la muestra, p = 0): media ± desviación entre pliegues

| modelo | pliegues | horas | sin predicción | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | 6 | 135 | 0 | 21.22 ± 8.30 | 1.21 ± 4.94 | 0.77 ± 0.16 | 1.39 ± 0.39 |
| M1 | 6 | 135 | 0 | 21.36 ± 8.52 | 1.05 ± 5.65 | 0.76 ± 0.16 | 1.44 ± 0.45 |
| M2 | 6 | 135 | 0 | 31.91 ± 4.36 | 4.45 ± 10.44 | 0.50 ± 0.15 | 2.23 ± 0.26 |

## Diagnóstico de los residuos de prueba (horas usables de todos los pliegues)

rho1 = autocorrelación de orden 1; DW = Durbin-Watson; Ljung-Box con 24 rezagos; n efectivo = n(1 − rho1)/(1 + rho1) (ASHRAE Guideline 14). Detalle en `reports/residuos.md`.

| modelo | rho1 | DW | p Ljung-Box | n efectivo |
|---|---:|---:|---:|---:|
| M0 | 0.46 | 0.97 | 0.000 | 50 |
| M1 | 0.46 | 0.96 | 0.000 | 50 |
| M2 | 0.69 | 0.58 | 0.000 | 24 |

## Dentro de la muestra (ajuste con todas las horas usables del periodo de selección, con p)

M2 no tiene un número de parámetros comparable: sus métricas dentro de la muestra van sin la corrección por p (columna «corrección p»).

| modelo | p | corrección p | horas | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---|---:|---:|---:|---:|---:|
| M0 | 48 | sí | 250 | 18.27 | -0.00 | 0.87 | 1.03 |
| M1 | 53 | sí | 250 | 18.07 | 0.00 | 0.88 | 1.00 |
| M2 | — | no (M2 sin p comparable) | 250 | 15.20 | 0.00 | 0.89 | 0.92 |

## Detalle por pliegue

| modelo | pliegue | día de prueba | días entr. | horas entr. | p | horas prueba | sin pred. | CV(RMSE) | NMBE | R² | MAE |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 1 | 2026-11-12 | 5 | 115 | 48 | 20 | 0 | 20.61 | 7.39 | 0.63 | 1.68 |
| M0 | 2 | 2026-11-13 | 6 | 135 | 48 | 23 | 0 | 13.43 | 0.90 | 0.89 | 1.06 |
| M0 | 3 | 2026-11-14 | 7 | 158 | 48 | 22 | 0 | 34.05 | 2.74 | 0.54 | 1.90 |
| M0 | 4 | 2026-11-15 | 8 | 180 | 48 | 24 | 0 | 27.63 | 4.63 | 0.76 | 1.63 |
| M0 | 5 | 2026-11-16 | 9 | 204 | 48 | 24 | 0 | 18.84 | -1.85 | 0.88 | 1.12 |
| M0 | 6 | 2026-11-17 | 10 | 228 | 48 | 22 | 0 | 12.75 | -6.57 | 0.91 | 0.96 |
| M1 | 1 | 2026-11-12 | 5 | 115 | 51 | 20 | 0 | 20.84 | 7.56 | 0.62 | 1.72 |
| M1 | 2 | 2026-11-13 | 6 | 135 | 52 | 23 | 0 | 13.66 | 0.80 | 0.89 | 1.09 |
| M1 | 3 | 2026-11-14 | 7 | 158 | 53 | 22 | 0 | 34.71 | 7.28 | 0.52 | 2.09 |
| M1 | 4 | 2026-11-15 | 8 | 180 | 53 | 24 | 0 | 27.39 | 1.00 | 0.76 | 1.62 |
| M1 | 5 | 2026-11-16 | 9 | 204 | 53 | 24 | 0 | 19.41 | -4.62 | 0.87 | 1.17 |
| M1 | 6 | 2026-11-17 | 10 | 228 | 53 | 22 | 0 | 12.14 | -5.74 | 0.92 | 0.92 |
| M2 | 1 | 2026-11-12 | 5 | 115 | — | 20 | 0 | 29.72 | 18.55 | 0.23 | 2.51 |
| M2 | 2 | 2026-11-13 | 6 | 135 | — | 23 | 0 | 29.87 | 12.39 | 0.47 | 2.57 |
| M2 | 3 | 2026-11-14 | 7 | 158 | — | 22 | 0 | 34.05 | 8.36 | 0.54 | 2.12 |
| M2 | 4 | 2026-11-15 | 8 | 180 | — | 24 | 0 | 34.97 | 0.61 | 0.61 | 2.25 |
| M2 | 5 | 2026-11-16 | 9 | 204 | — | 24 | 0 | 37.41 | -4.62 | 0.51 | 2.02 |
| M2 | 6 | 2026-11-17 | 10 | 228 | — | 22 | 0 | 25.44 | -8.60 | 0.65 | 1.93 |

## Metadatos

Fin del periodo de selección 2026-11-17; modelos habilitados M0,M1,M2; usar_clima false; ventana inicial 5 días; horizonte 1 día(s); huella del dataset `e65aed910ea6…`; commit 60d9e54. Quien usa esta matriz verifica que coincidan con la configuración y el dataset actuales.
