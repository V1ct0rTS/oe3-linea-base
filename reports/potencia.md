# Análisis de potencia para el efecto de la temperatura (T41)

Generado por `uv run python -m oe3.potencia`. **Estimación, no certeza**: supone que el efecto, la variabilidad de los residuos, la variación de la temperatura y la proporción de días utilizables se mantienen como en los datos actuales.

| dato | valor |
|---|---|
| efecto estimado de temp_c (horas de ventana, descontado el calendario) | +0.264 kWh/°C |
| desviación de los residuos σ | 1.30 kWh |
| desviación de la temperatura descontada s | 1.25 °C |
| autocorrelación de orden 1 de los residuos ρ | -0.06 |
| horas de ventana utilizables por día | 8.7 |
| datos actuales | 61 horas en 7 días; p de decisión 0.067 |
| días para que el efecto sea apenas significativo (potencia 50 %) | 7 |
| días para detectarlo con potencia 80% | 14 (122 horas de ventana) |
| días utilizables esperados hasta el 2026-12-10 | 29 (34 días de calendario × 86% utilizables) |

**Conclusión provisional:** con los datos esperados hasta el 2026-12-10 **alcanzaría** para detectar el efecto con la potencia indicada, si el efecto real es del tamaño estimado.

Fórmula: n = ((z₁₋α/₂ + z_potencia) · σ / (|b| · s))² · (1 + ρ)/(1 − ρ); días = n / horas por día; α = 0.05. El factor (1 + ρ)/(1 − ρ) corrige por autocorrelación (n efectivo, ASHRAE Guideline 14). Si el efecto real es menor que el estimado, harán falta más días; el estimado con una semana tiene un intervalo de confianza amplio.
