# Diagnóstico de residuos

Generado por `uv run python -m oe3.diagnostics`. Residuos = observado − predicho en las horas utilizables. rho1 = autocorrelación de orden 1; DW = Durbin-Watson (≈ 2 sin autocorrelación); Ljung-Box con 24 rezagos (p pequeño = hay autocorrelación); n efectivo = n(1 − rho1)/(1 + rho1) (ASHRAE Guideline 14).

| modelo | residuos | n | media (kWh) | desv. (kWh) | rho1 | DW | p Ljung-Box | n efectivo |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1 (vigente) | dentro de la muestra (entrenamiento) | 115 | 0.00 | 1.27 | 0.09 | 1.82 | 0.000 | 96 |
