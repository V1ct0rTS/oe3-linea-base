# Calidad del dataset horario

Generado por `uv run python -m oe3.clean` a partir del crudo vigente de `data/raw/MANIFEST.csv`. No editar a mano.

- Rango (UTC): 2026-11-06 23:00 a 2026-11-19 17:00
- Horas totales: 306
- Horas usables para entrenar: 292 (sin evento, no reconstruidas, cobertura ≥ 0.9 y fracción de lecturas saturadas ≤ 1.0)
- Horas sin evento ni reconstrucción pero con cobertura < 0.9: 2
- Horas con lecturas sobre el rango del sensor (fuera_rango_sensor, informativa): 19; fracción media de lecturas saturadas en ellas: 0.202
- Energía total: 2868.0 kWh

## Horas por marca

Si una hora cumple varias condiciones, la marca es la de mayor prioridad (evento > reconstruida > fuera_rango_sensor > ok). fuera_rango_sensor es informativa: la hora se usa para entrenar salvo que la fracción de lecturas saturadas supere calidad.frac_max_sobre_rango (1.0).

| marca | horas |
|---|---:|
| ok | 276 |
| reconstruida | 2 |
| fuera_rango_sensor | 18 |
| evento | 10 |

Condiciones (no excluyentes): reconstruida 4, fuera_rango_sensor 19, evento 10, horas con saltos inválidos del contador 0.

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
| 2026-11-13 | laborable | 24 | 0.996 | 23 | 253.9 |
| 2026-11-14 | finde | 24 | 0.984 | 22 | 206.0 |
| 2026-11-15 | finde | 24 | 0.997 | 24 | 204.7 |
| 2026-11-16 | finde | 24 | 1.000 | 24 | 194.7 |
| 2026-11-17 | laborable | 24 | 0.974 | 22 | 238.2 |
| 2026-11-18 | laborable | 24 | 1.000 | 24 | 247.1 |
| 2026-11-19 | laborable | 6 | 1.000 | 6 | 41.8 |

## Atípicos (T13)

Límite físico: energía horaria > 35 kWh o negativa. Filtro de Hampel por hora × tipo de día: |x − mediana de las otras horas del grupo| > 3 × 1,4826 × MAD del tipo de día, solo en grupos con al menos 4 horas. Son informativos: no se excluyen del entrenamiento (calidad.excluir_atipicos = false).

| hora UTC | hora local | tipo de día | energía (kWh) | regla | marca |
|---|---|---|---:|---|---|
| 2026-11-07 08:00 | Sat 07 Nov 03:00 | laborable | 3.96 | hampel | ok |
| 2026-11-07 18:00 | Sat 07 Nov 13:00 | finde | 4.21 | hampel | ok |
| 2026-11-08 08:00 | Sun 08 Nov 03:00 | finde | 11.20 | hampel | ok |
| 2026-11-08 09:00 | Sun 08 Nov 04:00 | finde | 10.73 | hampel | ok |
| 2026-11-08 17:00 | Sun 08 Nov 12:00 | finde | 6.76 | hampel | ok |
| 2026-11-09 00:00 | Sun 08 Nov 19:00 | finde | 15.11 | hampel | ok |
| 2026-11-09 08:00 | Mon 09 Nov 03:00 | finde | 11.22 | hampel | ok |
| 2026-11-09 09:00 | Mon 09 Nov 04:00 | finde | 10.37 | hampel | ok |
| 2026-11-10 08:00 | Tue 10 Nov 03:00 | laborable | 11.23 | hampel | ok |
| 2026-11-12 01:00 | Wed 11 Nov 20:00 | laborable | 16.67 | hampel | ok |
| 2026-11-13 00:00 | Thu 12 Nov 19:00 | laborable | 10.36 | hampel | ok |
| 2026-11-13 03:00 | Thu 12 Nov 22:00 | laborable | 8.39 | hampel | evento |
| 2026-11-13 04:00 | Thu 12 Nov 23:00 | laborable | 2.34 | hampel | evento |
| 2026-11-13 08:00 | Fri 13 Nov 03:00 | laborable | 11.61 | hampel | ok |
| 2026-11-13 09:00 | Fri 13 Nov 04:00 | laborable | 11.28 | hampel | ok |
| 2026-11-14 00:00 | Fri 13 Nov 19:00 | laborable | 10.29 | hampel | ok |
| 2026-11-16 09:00 | Mon 16 Nov 04:00 | finde | 3.27 | hampel | ok |
| 2026-11-17 00:00 | Mon 16 Nov 19:00 | finde | 10.18 | hampel | ok |
| 2026-11-17 08:00 | Tue 17 Nov 03:00 | finde | 4.24 | hampel | ok |
| 2026-11-17 09:00 | Tue 17 Nov 04:00 | finde | 3.50 | hampel | ok |
| 2026-11-18 17:00 | Wed 18 Nov 12:00 | laborable | 9.29 | hampel | ok |
| 2026-11-19 08:00 | Thu 19 Nov 03:00 | laborable | 11.45 | hampel | ok |

## Avisos

- Clima tomado de open-meteo_2026-11-06_2026-11-18_descarga-20261119T191022Z.csv.
- Ninguna descarga de clima registrada cubre todo el dataset; se usó la más reciente (open-meteo_2026-11-06_2026-11-18_descarga-20261119T191022Z.csv).
- 18 horas sin clima porque la descarga no cubre h y h+1 (la primera: 2026-11-18 23:00 UTC). La línea base no usa clima (modelos.usar_clima = false); solo afecta a la evidencia del análisis exploratorio.
