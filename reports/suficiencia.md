# Suficiencia de datos (T24)

Generado por `uv run python -m oe3.suficiencia`, sobre el periodo de selección (datos.inicio al menor entre datos.fin y linea_base.entrenamiento_fin): el periodo de reporte de la línea base no interviene en la decisión de qué modelos se comparan.

| criterio | valor |
|---|---|
| días utilizables (≥ 20 horas utilizables) | 5 de 5: laborable 3, finde 2 |
| completitud (horas utilizables / horas) | 95.8% |
| pliegues posibles con la ventana inicial | 0 |
| franjas hora × tipo de día con < 4 observaciones | 48 de 48 (mínimo 2) |
| franjas hora de la semana con ≥ 4 observaciones | 0 de 168 |
| temperatura en la ventana de los aires | 25.9 a 32.9 °C (p5–p95: 25.9–32.3); 4 de 8 franjas de 1 °C con ≥ 4 horas |

**Granularidad admitida:** hora × tipo de día (con franjas por debajo del mínimo).

**Modelos:**

- M0: admitido
- M1: no candidato: la línea base no usa clima (modelos.usar_clima = false)
- M2: no admitido: sin pliegues para validarlo fuera de muestra

**Avisos:**

- 48 de 48 franjas hora × tipo de día tienen menos de 4 observaciones: sus promedios son poco estables.
- Hora de la semana: 0 de 168 franjas con al menos 4 observaciones; hacen falta todas para pasar a esa granularidad.
- Sin pliegues de validación: no se puede comparar modelos fuera de muestra (ventana inicial 5 días). Solo M0, el más simple, es defendible.
