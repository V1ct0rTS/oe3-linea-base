# Diagnóstico de residuos

Generado por `uv run python -m oe3.diagnostics`. Residuos = observado − predicho en las horas utilizables. rho1 = autocorrelación de orden 1; DW = Durbin-Watson (≈ 2 sin autocorrelación); Ljung-Box con 24 rezagos (p pequeño = hay autocorrelación); n efectivo = n(1 − rho1)/(1 + rho1) (ASHRAE Guideline 14).

| modelo | residuos | n | media (kWh) | desv. (kWh) | rho1 | DW | p Ljung-Box | n efectivo |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M0 | fuera de muestra (pliegues) | 135 | 0.12 | 2.03 | 0.46 | 0.97 | 0.000 | 50 |
| M1 | fuera de muestra (pliegues) | 135 | 0.10 | 2.05 | 0.46 | 0.96 | 0.000 | 50 |
| M2 | fuera de muestra (pliegues) | 135 | 0.45 | 2.95 | 0.70 | 0.60 | 0.000 | 24 |
| v1 (vigente) | dentro de la muestra (entrenamiento) | 251 | -0.00 | 1.54 | 0.36 | 1.22 | 0.000 | 117 |
