# Diccionario de datos: `data/processed/dataset_horario.parquet`

Una fila por hora UTC completa entre la primera y la última lectura de ARMSTRONG-001. Se genera con
`uv run python -m oe3.clean` (`clean.construir_dataset`) a partir del crudo vigente registrado en
`data/raw/MANIFEST.csv`; no se edita a mano. Los parámetros citados (`calidad.*`, `horario.*`,
`sitio.*`) están en `config.yaml`.

**Contador total**: `contador_wh = phase_a_total_active_energy_wh + phase_c_total_active_energy_wh`
(conductores de `sitio.conductores`). Cada incremento entre lecturas consecutivas se valida: si es
negativo (reinicio o desborde) o mayor que `potencia_max_kw × Δt + margen_salto_wh` (salto
imposible), no se usa y se sustituye por la potencia media de las dos lecturas × Δt. Con los
incrementos válidos se forma un contador corregido continuo, que es el que se interpola.

| Columna | Unidad | Origen | Regla de cálculo |
|---|---|---|---|
| `hora_utc` (índice) | fecha y hora UTC | rejilla | Inicio de la hora [h, h+1). |
| `energia_kwh` | kWh | contador total (T10) | Contador corregido interpolado linealmente en h+1 menos el interpolado en h, / 1000. |
| `n_saltos_invalidos` | número | contador total (T10) | Saltos negativos o imposibles cuyo intervalo entre lecturas toca la hora. |
| `reconstruida` | booleano | T10 | True si alguna de las fronteras h o h+1 no tiene una lectura a menos de `calidad.distancia_max_frontera_min` (5 min), o si la hora tiene saltos inválidos. Como una frontera es compartida, un hueco sobre ella marca las dos horas vecinas. |
| `p_media_kw` | kW | `phase_a_active_power_w + phase_c_active_power_w` | Promedio simple de las lecturas con marca de tiempo en la hora / 1000. Vacía si no hay lecturas. |
| `p_max_kw` | kW | ídem | Máximo de las lecturas de la hora. Depende del intervalo de muestreo: no es comparable antes y después del cambio de 5 s a 2 s (12 nov, ver `eventos.csv`). |
| `n_lecturas` | número | crudo | Lecturas con marca de tiempo en [h, h+1). |
| `cobertura` | fracción 0–1 | `measured_at`, `sampling_interval_ms` | Cada lectura cubre desde su marca hasta la lectura siguiente, sin pasar de `calidad.factor_cobertura_intervalo` (1,5) × su intervalo de muestreo; se suma lo cubierto dentro de la hora / 3600 s. Si falta el intervalo, se usa la mediana de Δt. |
| `fuera_rango_sensor` | booleano | `phase_a_current_a`, `phase_c_current_a` | True si alguna corriente de la hora supera `calidad.corriente_max_sensor_a` (100 A, saturación del PZEM-004T). Las corrientes ya incluyen el factor del firmware (A 1,02; C 1,022). **Marca informativa**: no excluye la hora del entrenamiento (ver la limitación al final). |
| `frac_sobre_rango` | fracción 0–1 | ídem | Lecturas de la hora en que alguna corriente supera `calidad.corriente_max_sensor_a`, divididas por `n_lecturas`. Vacía si la hora no tiene lecturas. |
| `energia_integral_kwh` | kWh | potencia de las lecturas | Integral de `phase_a_active_power_w + phase_c_active_power_w` sobre el tramo que cubre cada lectura (el mismo de la cobertura). Solo de control: con cobertura < 1 subestima; la energía de la hora sale del contador. |
| `atipico` | booleano | `energia_kwh` (T13) | True si la hora es atípica por límite físico o por el filtro de Hampel (ver `docs/procedimiento_depuracion.md`, regla 13). Informativa salvo `calidad.excluir_atipicos`. |
| `atipico_regla` | texto | T13 | `limite_fisico`, `negativa`, `hampel` o vacío. |
| `evento` | booleano | `eventos.csv` | True si la hora se cruza con un evento de acción "marcar" o "excluir" (un evento sin fin se toma como instantáneo). Los de acción "nota" no marcan. |
| `marca` | categoría | T11 | Condición de mayor prioridad: `evento` > `reconstruida` > `fuera_rango_sensor` > `ok`. |
| `usar_entrenamiento` | booleano | T11, T13 | Sin `evento`, no `reconstruida`, `cobertura >= calidad.cobertura_min_hora` (0,9), `frac_sobre_rango <= calidad.frac_max_sobre_rango` (1,0: ninguna hora se excluye por saturación) y, solo si `calidad.excluir_atipicos` es true, no `atipico`. |
| `ts_local` | fecha y hora `America/Bogota` | `hora_utc` (T15) | Inicio de la hora en hora local (`sitio.zona_horaria`). Única conversión de zona del proyecto. |
| `dia_operativo` | fecha | `ts_local` | Fecha de `ts_local − 06:00` (`sitio.inicio_dia_operativo`): la madrugada pertenece al día en que empezó la noche. |
| `festivo` | booleano | librería `holidays` | True si `dia_operativo` es festivo de Colombia. |
| `tipo_dia` | categoría | `dia_operativo` | `no_laborable` si `dia_operativo` es sábado, domingo o festivo; si no, `laborable`. |
| `dia_semana` | entero | `dia_operativo` | Día de la semana del día operativo: 0 = lunes … 6 = domingo; un festivo de Colombia cuenta como domingo (6). 5 y 6 son siempre `no_laborable`. Entrada de M1 y M2. |
| `hora` | 0–23 | `ts_local` | Hora local de inicio de la fila. |
| `ventana_aires` | booleano | `horario.*` | True si `ts_local` (inicio de la hora) cae en alguna franja del horario de su `tipo_dia`; franjas [inicio, fin), y si fin ≤ inicio la franja cruza la medianoche (p. ej. 20:00–03:00). |
| `temp_c` | °C | Open-Meteo `temperature_2m` (T07): la descarga `open-meteo*` más reciente de `MANIFEST.csv` que cubre el dataset, leída con `temperatura.leer_clima` tras verificar su sha256 | Promedio de los valores instantáneos en h y h+1 (UTC). Vacía si falta alguno de los dos; el reporte de calidad indica el archivo usado y cuántas horas quedan sin clima. |
| `punto_rocio_c` | °C | Open-Meteo `dew_point_2m` (T07) | Ídem. |

## Limitación: saturación del PZEM-004T

El PZEM-004T mide hasta 100 A y en los días laborables lo supera todos los días al mediodía
(12:00–14:00 local, uso de los aires). En esas lecturas subestima la corriente, y con ella la
potencia y la energía: entre ~1 % y ~3 %, y hasta ~11 % en el pico máximo, según la comparación con
el canal C del SHELLY-001 (conductor C).

Si esas horas se excluyeran, la línea base nunca vería la franja del mediodía laborable y no podría
predecirla. Por eso `fuera_rango_sensor` es solo informativa y las horas saturadas se usan para
entrenar, con su energía medida tal cual (ligeramente subestimada). `frac_sobre_rango` permite
excluirlas más adelante si se decide: basta bajar `calidad.frac_max_sobre_rango` (por ejemplo, a
0,5 para excluir las horas con más de la mitad de las lecturas saturadas).
