# Suficiencia de datos (T24)

Generado por `uv run python -m oe3.suficiencia`, sobre el periodo de selección (datos.inicio al menor entre datos.fin y linea_base.entrenamiento_fin): el periodo de reporte de la línea base no interviene en la decisión de qué modelos se comparan.

| criterio | valor |
|---|---|
| días utilizables (≥ 20 horas utilizables) | 11 de 11: laborable 6, no laborable (sábado, domingo y festivo) 5 |
| días utilizables por día de la semana (festivo = domingo) | lunes 1, martes 2, miércoles 1, jueves 1, viernes 1, sábado 2, domingo o festivo 3 |
| completitud (horas utilizables / horas) | 95.1% |
| pliegues posibles con la ventana inicial | 6 |
| franjas hora × tipo de día con < 4 observaciones | 0 de 48 (mínimo 4) |
| franjas hora de la semana con ≥ 4 observaciones | 0 de 168 |
| temperatura en la ventana de los aires | 25.9 a 36.0 °C (p5–p95: 26.3–32.0); 8 de 9 franjas de 1 °C con ≥ 4 horas |

**Granularidad admitida:** hora × tipo de día.

**Modelos:**

- M0: admitido
- M1: admitido (solo calendario y horario)
- M2: admitido (solo calendario y horario)

**Avisos:**

- Hora de la semana: 0 de 168 franjas con al menos 4 observaciones; hacen falta todas para pasar a esa granularidad.
