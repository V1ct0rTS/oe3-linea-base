# Calidad del dataset horario

Generado por `uv run python -m oe3.clean` a partir del crudo vigente de `data/raw/MANIFEST.csv`. No editar a mano.

- Rango (UTC): 2026-11-06 23:00 a 2026-11-13 15:00
- Horas totales: 160
- Horas usables para entrenar: 150 (sin evento, no reconstruidas, cobertura ≥ 0.9 y fracción de lecturas saturadas ≤ 1.0)
- Horas sin evento ni reconstrucción pero con cobertura < 0.9: 0
- Horas con lecturas sobre el rango del sensor (fuera_rango_sensor, informativa): 11; fracción media de lecturas saturadas en ellas: 0.169
- Energía total: 1511.3 kWh

## Horas por marca

Si una hora cumple varias condiciones, la marca es la de mayor prioridad (evento > reconstruida > fuera_rango_sensor > ok). fuera_rango_sensor es informativa: la hora se usa para entrenar salvo que la fracción de lecturas saturadas supere calidad.frac_max_sobre_rango (1.0).

| marca | horas |
|---|---:|
| ok | 140 |
| reconstruida | 0 |
| fuera_rango_sensor | 10 |
| evento | 10 |

Condiciones (no excluyentes): reconstruida 2, fuera_rango_sensor 11, evento 10, horas con saltos inválidos del contador 0.

## Cobertura media por día operativo

Los días de los extremos están incompletos (menos de 24 horas).

| día operativo | tipo | horas | cobertura media | horas usables | energía (kWh) |
|---|---|---:|---:|---:|---:|
| 2026-11-06 | laborable | 12 | 1.000 | 12 | 110.3 |
| 2026-11-07 | finde | 24 | 1.000 | 24 | 184.4 |
| 2026-11-08 | finde | 24 | 1.000 | 24 | 202.6 |
| 2026-11-09 | laborable | 24 | 0.976 | 21 | 230.2 |
| 2026-11-10 | laborable | 24 | 1.000 | 24 | 249.9 |
| 2026-11-11 | laborable | 24 | 0.973 | 22 | 257.6 |
| 2026-11-12 | laborable | 24 | 0.944 | 20 | 246.7 |
| 2026-11-13 | laborable | 4 | 0.987 | 3 | 29.6 |

## Atípicos (T13)

Límite físico: energía horaria > 35 kWh o negativa. Filtro de Hampel por hora × tipo de día: |x − mediana de las otras horas del grupo| > 3 × 1,4826 × MAD del tipo de día, solo en grupos con al menos 4 horas. Son informativos: no se excluyen del entrenamiento (calidad.excluir_atipicos = false).

| hora UTC | hora local | tipo de día | energía (kWh) | regla | marca |
|---|---|---|---:|---|---|
| 2026-11-07 01:00 | Fri 06 Nov 20:00 | laborable | 10.77 | hampel | ok |
| 2026-11-07 08:00 | Sat 07 Nov 03:00 | laborable | 3.96 | hampel | ok |
| 2026-11-10 08:00 | Tue 10 Nov 03:00 | laborable | 11.23 | hampel | ok |
| 2026-11-11 01:00 | Tue 10 Nov 20:00 | laborable | 15.85 | hampel | ok |
| 2026-11-12 01:00 | Wed 11 Nov 20:00 | laborable | 16.67 | hampel | ok |
| 2026-11-12 08:00 | Thu 12 Nov 03:00 | laborable | 5.34 | hampel | ok |
| 2026-11-13 00:00 | Thu 12 Nov 19:00 | laborable | 10.35 | hampel | ok |
| 2026-11-13 03:00 | Thu 12 Nov 22:00 | laborable | 8.39 | hampel | evento |
| 2026-11-13 04:00 | Thu 12 Nov 23:00 | laborable | 2.34 | hampel | evento |
| 2026-11-13 08:00 | Fri 13 Nov 03:00 | laborable | 11.61 | hampel | ok |
| 2026-11-13 09:00 | Fri 13 Nov 04:00 | laborable | 11.28 | hampel | ok |

## Avisos

- Clima tomado de open-meteo-11.00N74.76W24m (2).csv.
