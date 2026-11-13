# Calidad del dataset horario

Generado por `uv run python -m oe3.clean` a partir del crudo vigente de `data/raw/MANIFEST.csv`. No editar a mano.

- Rango (UTC): 2026-11-06 23:00 a 2026-11-13 15:00
- Horas totales: 160
- Horas usables para entrenar: 141 (marca ok y cobertura ≥ 0.9)
- Horas con marca ok pero cobertura < 0.9: 1
- Energía total: 1511.3 kWh

## Horas por marca

Si una hora cumple varias condiciones, la marca es la de mayor prioridad (evento > reconstruida > fuera_rango_sensor > ok).

| marca | horas |
|---|---:|
| ok | 142 |
| reconstruida | 2 |
| fuera_rango_sensor | 10 |
| evento | 6 |

Condiciones (no excluyentes): reconstruida 2, fuera_rango_sensor 11, evento 6, horas con saltos inválidos del contador 0.

## Cobertura media por día operativo

Los días de los extremos están incompletos (menos de 24 horas).

| día operativo | tipo | horas | cobertura media | horas usables | energía (kWh) |
|---|---|---:|---:|---:|---:|
| 2026-11-06 | laborable | 12 | 1.000 | 12 | 110.3 |
| 2026-11-07 | finde | 24 | 1.000 | 24 | 184.4 |
| 2026-11-08 | finde | 24 | 1.000 | 24 | 202.6 |
| 2026-11-09 | laborable | 24 | 0.976 | 21 | 230.2 |
| 2026-11-10 | laborable | 24 | 1.000 | 21 | 249.9 |
| 2026-11-11 | laborable | 24 | 0.973 | 19 | 257.6 |
| 2026-11-12 | laborable | 24 | 0.944 | 16 | 246.7 |
| 2026-11-13 | laborable | 4 | 0.987 | 4 | 29.6 |

## Avisos

- No hay descarga de clima en data/external (T07): temp_c y punto_rocio_c quedan vacías.
