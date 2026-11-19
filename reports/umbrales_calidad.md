# Umbrales de calidad (T14)

Generado por `uv run python -m oe3.clean`. Provisional: una semana de datos.

## Sensibilidad de `calidad.cobertura_min_hora`

Horas que se excluirían del entrenamiento con cada umbral, entre las horas sin evento y no reconstruidas.

| umbral | horas excluidas | % | horas usables |
|---:|---:|---:|---:|
| 0.50 | 0 | 0.0 | 294 |
| 0.55 | 0 | 0.0 | 294 |
| 0.60 | 0 | 0.0 | 294 |
| 0.65 | 0 | 0.0 | 294 |
| 0.70 | 0 | 0.0 | 294 |
| 0.75 | 0 | 0.0 | 294 |
| 0.80 | 0 | 0.0 | 294 |
| 0.85 | 2 | 0.7 | 292 |
| 0.90 | 2 | 0.7 | 292 |
| 0.95 | 3 | 1.0 | 291 |
| 1.00 | 10 | 3.4 | 284 |

## Energía del contador frente a la integral de la potencia

Diferencia relativa (contador − integral) / contador, por tramo de cobertura. La integral suma potencia × tiempo cubierto por cada lectura (el mismo tramo de la cobertura); la escalada la divide por la cobertura. Si la diferencia escalada es pequeña, las lecturas de la hora representan bien su energía.

| tramo de cobertura | horas | mediana bruta (%) | mediana escalada (%) | p90 de |escalada| (%) |
|---|---:|---:|---:|---:|
| [0.00, 0.50) | 1 | 6.07 | -318.51 | 318.51 |
| [0.50, 0.80) | 5 | 40.79 | -2.61 | 39.80 |
| [0.80, 0.90) | 5 | 18.13 | 0.31 | 8.92 |
| [0.90, 0.95) | 2 | 5.30 | -1.52 | 3.18 |
| [0.95, 0.99) | 2 | 2.68 | -1.78 | 3.14 |
| [0.99, 1.00] | 291 | 0.14 | 0.14 | 0.20 |

## Justificación

**cobertura_min_hora = 0.9.** Con este umbral se excluyen 2 horas (0.7 % de las elegibles). En las horas con cobertura ≥ 0,90 la mediana de la diferencia escalada entre el contador y la integral es -1.52 % (295 horas), frente a -2.61 % por debajo (11 horas). La energía de la hora sale del contador (no de la integral), así que una cobertura baja no la sesga directamente; lo que se pierde es la información de potencia y la certeza de que no hubo un evento dentro de la hora. 0,9 deja fuera las horas con más de 6 minutos sin lecturas sin perder casi horas útiles.

**disparadores.horas_min_dia = 20** (83% del día). La desviación diaria del CUSUM suma las horas utilizables del día: un día con pocas horas suma menos y parece un día con menor desviación. Con 20 horas falta como máximo un sexto del día. En los datos, 12 de 12 días completos cumplen el umbral (horas utilizables por día: 2026-11-07: 24, 2026-11-08: 24, 2026-11-09: 21, 2026-11-10: 24, 2026-11-11: 22, 2026-11-12: 20, 2026-11-13: 23, 2026-11-14: 22, 2026-11-15: 24, 2026-11-16: 24, 2026-11-17: 22, 2026-11-18: 24).
