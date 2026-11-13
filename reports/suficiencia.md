# Suficiencia de datos (T24)

Generado por `uv run python -m oe3.suficiencia`, sobre el periodo de análisis (datos.inicio a datos.fin).

| criterio | valor |
|---|---|
| días utilizables (≥ 20 horas utilizables) | 6 de 7: laborable 4, finde 2 |
| completitud (horas utilizables / horas) | 93.2% |
| pliegues posibles con la ventana inicial | 0 |
| franjas hora × tipo de día con < 4 observaciones | 33 de 48 (mínimo 2) |
| franjas hora de la semana con ≥ 4 observaciones | 0 de 168 |
| temperatura en la ventana de los aires | 25.9 a 36.0 °C (p5–p95: 25.9–32.7); 5 de 9 franjas de 1 °C con ≥ 4 horas |

**Granularidad admitida:** hora × tipo de día (con franjas por debajo del mínimo).

**Modelos:**

- M0: admitido
- M1: no admitido: sin pliegues para validarlo fuera de muestra
- M2: no admitido: sin pliegues para validarlo fuera de muestra

**Avisos:**

- 33 de 48 franjas hora × tipo de día tienen menos de 4 observaciones: sus promedios son poco estables.
- Hora de la semana: 0 de 168 franjas con al menos 4 observaciones; hacen falta todas para pasar a esa granularidad.
- Sin pliegues de validación: no se puede comparar modelos fuera de muestra (ventana inicial 7 días). Solo M0, el más simple, es defendible.
