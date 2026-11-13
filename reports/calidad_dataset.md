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

## Avisos

- Clima tomado de open-meteo-11.00N74.76W24m (2).csv.
