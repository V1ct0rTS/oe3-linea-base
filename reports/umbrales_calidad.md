# Umbrales de calidad (T14)

Generado por `uv run python -m oe3.clean`. Provisional: una semana de datos.

## Sensibilidad de `calidad.cobertura_min_hora`

Horas que se excluirían del entrenamiento con cada umbral, entre las horas sin evento y no reconstruidas.

| umbral | horas excluidas | % | horas usables |
|---:|---:|---:|---:|
| 0.50 | 0 | 0.0 | 150 |
| 0.55 | 0 | 0.0 | 150 |
| 0.60 | 0 | 0.0 | 150 |
| 0.65 | 0 | 0.0 | 150 |
| 0.70 | 0 | 0.0 | 150 |
| 0.75 | 0 | 0.0 | 150 |
| 0.80 | 0 | 0.0 | 150 |
| 0.85 | 0 | 0.0 | 150 |
| 0.90 | 0 | 0.0 | 150 |
| 0.95 | 0 | 0.0 | 150 |
| 1.00 | 6 | 4.0 | 144 |

## Energía del contador frente a la integral de la potencia

Diferencia relativa (contador − integral) / contador, por tramo de cobertura. La integral suma potencia × tiempo cubierto por cada lectura (el mismo tramo de la cobertura); la escalada la divide por la cobertura. Si la diferencia escalada es pequeña, las lecturas de la hora representan bien su energía.

| tramo de cobertura | horas | mediana bruta (%) | mediana escalada (%) | p90 de |escalada| (%) |
|---|---:|---:|---:|---:|
| [0.00, 0.50) | 1 | 6.07 | -318.69 | 318.69 |
| [0.50, 0.80) | 4 | 32.05 | -0.87 | 45.43 |
| [0.80, 0.90) | 2 | 7.07 | -4.46 | 8.33 |
| [0.90, 0.95) | 1 | 6.99 | 0.44 | 0.44 |
| [0.95, 0.99) | 1 | 1.63 | -3.48 | 3.48 |
| [0.99, 1.00] | 151 | 0.15 | 0.15 | 0.22 |

## Justificación

**cobertura_min_hora = 0.9.** Con este umbral se excluyen 0 horas (0.0 % de las elegibles). Todas las horas con cobertura < 0.9 (7 horas) ya tienen un evento o están reconstruidas, así que hoy el umbral no excluye horas adicionales: actúa como red de seguridad para cortes cortos que no lleguen a un evento ni a una frontera de hora. En las horas con cobertura ≥ 0,90 la mediana de la diferencia escalada entre el contador y la integral es 0.15 % (153 horas), frente a -4.46 % por debajo (7 horas). La energía de la hora sale del contador (no de la integral), así que una cobertura baja no la sesga directamente; lo que se pierde es la información de potencia y la certeza de que no hubo un evento dentro de la hora. 0,9 deja fuera las horas con más de 6 minutos sin lecturas sin perder casi horas útiles.

**disparadores.horas_min_dia = 20** (83% del día). La desviación diaria del CUSUM suma las horas utilizables del día: un día con pocas horas suma menos y parece un día con menor desviación. Con 20 horas falta como máximo un sexto del día. En los datos, 6 de 6 días completos cumplen el umbral (horas utilizables por día: 2026-11-07: 24, 2026-11-08: 24, 2026-11-09: 21, 2026-11-10: 24, 2026-11-11: 22, 2026-11-12: 20).
