# Procedimiento de depuración (T17)

De los datos crudos de ARMSTRONG-001 al dataset horario depurado
(`data/processed/dataset_horario.parquet`). Se ejecuta con `uv run python -m oe3.clean`
(`clean.construir_dataset`), sin pasos manuales. Las reglas se aplican en este orden.
**Ningún dato se borra**: los problemas se marcan, y solo las marcas deciden qué horas entran al
entrenamiento (`usar_entrenamiento`).

| # | Regla | Justificación | Parámetro (`config.yaml`) | Código |
|---:|---|---|---|---|
| 1 | **Crudo congelado y verificado.** Se usa la última exportación registrada en `data/raw/MANIFEST.csv` y se verifica su sha256 antes de leerla. | Reproducibilidad: el resultado depende de un archivo identificado, que nunca se modifica. | — (`data/raw/MANIFEST.csv`) | `extract.leer_crudos` |
| 2 | **Lectura y UTC.** `measured_at` pasa a índice tz-aware en UTC; se detectan la codificación y el separador (UTF-16/TSV o UTF-8/CSV) y la forma de la marca de tiempo (ms UTC, o texto: sin zona se interpreta en `sitio.zona_horaria`, la hora del panel de Grafana; con zona se respeta); `received_at`, si viene, también pasa a UTC; de `extra_values` (si viene) se extraen `uptime_s` y `sampling_interval_ms`. | Las exportaciones de Grafana cambian de formato; todo se guarda en UTC y se convierte a hora local en un solo lugar (regla 12). | — | `extract.leer_exportacion_grafana` |
| 3 | **Medidor y duplicados.** Solo `meter_id` = ARMSTRONG-001; si hay dos lecturas con la misma marca de tiempo, se conserva la primera. | El SHELLY-001 es referencia, no fuente; un duplicado contaría dos veces el mismo instante. | `sitio.medidor` | `extract.filtrar_medidor` |
| 4 | **Lecturas con nulos.** Se descartan las lecturas con algún nulo en el contador, la potencia o la corriente de los conductores; el número queda en los avisos del reporte de calidad. | Un nulo en el contador vaciaría toda la energía posterior al acumularla. | `sitio.conductores` | `clean.regularizar` |
| 5 | **Contador total.** `contador_wh` = suma de `phase_<c>_total_active_energy_wh` de los conductores (A + C). | El tablero tiene dos conductores; la fase B está deshabilitada. | `sitio.conductores` | `clean.energia_por_intervalo` |
| 6 | **Saltos del contador.** Un incremento negativo (reinicio o desborde) o mayor que la potencia máxima × Δt + margen (salto imposible) no se usa: se sustituye por la potencia media de las dos lecturas × Δt. | La energía no puede bajar ni crecer más rápido de lo que el tablero puede consumir; sustituir (no poner 0) evita perder energía real. | `calidad.potencia_max_kw`, `calidad.margen_salto_wh` | `clean.energia_por_intervalo` |
| 7 | **Energía horaria.** El contador corregido se interpola linealmente en cada frontera de hora UTC; energía de la hora = diferencia. Solo horas completas entre la primera y la última lectura. | La energía sale del contador (acumulado), no de sumar potencias: no depende de la cobertura de lecturas. | — | `clean.energia_horaria` |
| 8 | **Hora reconstruida.** Si alguna frontera no tiene una lectura a menos de la distancia máxima, o la hora tiene un salto inválido, la hora es `reconstruida`. | La interpolación a través de un hueco largo es una estimación, no una medición. | `calidad.distancia_max_frontera_min` | `clean.energia_horaria` |
| 9 | **Cobertura.** Fracción de la hora cubierta por lecturas (cada lectura cubre hasta la siguiente, como máximo 1,5 × su intervalo de muestreo). | Mide si la hora tiene lecturas suficientes; justificación del umbral en `reports/umbrales_calidad.md`. | `calidad.factor_cobertura_intervalo` | `clean.cobertura_horaria` |
| 10 | **Saturación del sensor.** `fuera_rango_sensor` si alguna corriente supera 100 A; `frac_sobre_rango` = fracción de lecturas saturadas. Es informativa. | El PZEM-004T satura al mediodía laborable y subestima ~1–3 % (hasta ~11 % en el pico); excluir esas horas dejaría la línea base sin la franja del mediodía. | `calidad.corriente_max_sensor_a`, `calidad.frac_max_sobre_rango` | `clean.regularizar`, `clean.marcar_calidad` |
| 11 | **Eventos.** `evento` si la hora se cruza con un evento de `eventos.csv` con acción "marcar" o "excluir". | Cortes de energía, reinicios y mantenimiento no representan la operación normal. | `eventos.csv` | `clean.marcar_calidad` |
| 12 | **Calendario.** Conversión a `America/Bogota`, día operativo (de 06:00 a 06:00), festivos de Colombia, tipo de día, día de la semana (`dia_semana`: 0 = lunes … 6 = domingo, del día operativo, con el festivo como domingo) y ventana de los aires. | La madrugada pertenece a la noche en que empezó; un festivo se comporta como un domingo, tanto en `tipo_dia` como en `dia_semana` (y en la hora de la semana de la suficiencia), así que 5 y 6 son siempre no laborables (`no_laborable`). | `sitio.zona_horaria`, `sitio.inicio_dia_operativo`, `horario.*` | `features.agregar_calendario` |
| 13 | **Atípicos.** `atipico` por límite físico (energía > potencia máxima × 1 h, o negativa) o por filtro de Hampel (mediana de las otras horas del grupo hora × tipo de día, escala MAD del tipo de día). Informativo salvo que se configure lo contrario. | Puede haber picos reales; con grupos de 4–6 días, la variante con la hora fuera de su mediana y escala agrupada evita falsas alarmas (ver el docstring de `clean.marcar_atipicos`). | `calidad.potencia_max_kw`, `calidad.hampel_k`, `calidad.hampel_n_min`, `calidad.excluir_atipicos` | `clean.marcar_atipicos` |
| 14 | **Clima.** Se une la descarga de Open-Meteo más reciente registrada que cubra el dataset (sha256 verificado); valor de la hora [h, h+1) = promedio de h y h+1. | El clima es instantáneo en cada hora en punto; la energía es de la hora completa. | `clima.*` | `features.cargar_clima`, `features.unir_clima` |
| 15 | **Horas utilizables.** `usar_entrenamiento` = sin evento, no reconstruida, cobertura ≥ mínimo, fracción saturada ≤ máximo y, si se configura, no atípica. | Solo las horas confiables entran al entrenamiento y a las métricas; las demás se conservan y se reportan. | `calidad.cobertura_min_hora`, `calidad.frac_max_sobre_rango`, `calidad.excluir_atipicos` | `clean.marcar_calidad`, `clean.marcar_atipicos` |
| 16 | **Día válido.** Un día con menos de `horas_min_dia` horas utilizables no entra al CUSUM diario ni cuenta como día utilizable en la suficiencia. | Una suma diaria con pocas horas parece una desviación menor; justificación en `reports/umbrales_calidad.md`. | `disparadores.horas_min_dia` | `triggers.desviaciones_diarias`, `suficiencia.evaluar_suficiencia` |

## Salidas de control

- `reports/calidad_dataset.md`: horas por marca, cobertura por día, atípicos y avisos.
- `reports/umbrales_calidad.md`: sensibilidad de la cobertura mínima y justificación de los umbrales.
- `docs/diccionario_datos.md`: cada columna del dataset, su unidad, origen y regla.

## Pruebas (T16)

Cada caso tiene su prueba con datos sintéticos: desborde del contador y reinicio
(`test_sesion8.py`, `test_clean.py`), salto imposible y hueco de 30 min (`test_clean.py`),
lectura duplicada, lectura con nulos y zona horaria (`test_sesion8.py`), festivo y día operativo
(`test_features.py`).
