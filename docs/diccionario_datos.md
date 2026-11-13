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
| `fuera_rango_sensor` | booleano | `phase_a_current_a`, `phase_c_current_a` | True si alguna corriente de la hora supera `calidad.corriente_max_sensor_a` (100 A, saturación del PZEM-004T). Las corrientes ya incluyen el factor del firmware (A 1,02; C 1,022). |
| `evento` | booleano | `eventos.csv` | True si la hora se cruza con un evento de acción "marcar" o "excluir" (un evento sin fin se toma como instantáneo). Los de acción "nota" no marcan. |
| `marca` | categoría | T11 | Condición de mayor prioridad: `evento` > `reconstruida` > `fuera_rango_sensor` > `ok`. |
| `usar_entrenamiento` | booleano | T11 | `marca == "ok"` y `cobertura >= calidad.cobertura_min_hora` (0,9). |
| `ts_local` | fecha y hora `America/Bogota` | `hora_utc` (T15) | Inicio de la hora en hora local (`sitio.zona_horaria`). Única conversión de zona del proyecto. |
| `dia_operativo` | fecha | `ts_local` | Fecha de `ts_local − 06:00` (`sitio.inicio_dia_operativo`): la madrugada pertenece al día en que empezó la noche. |
| `festivo` | booleano | librería `holidays` | True si `dia_operativo` es festivo de Colombia. |
| `tipo_dia` | categoría | `dia_operativo` | `finde` si `dia_operativo` es sábado, domingo o festivo; si no, `laborable`. |
| `hora` | 0–23 | `ts_local` | Hora local de inicio de la fila. |
| `ventana_aires` | booleano | `horario.*` | True si `ts_local` (inicio de la hora) cae en alguna franja del horario de su `tipo_dia`; franjas [inicio, fin), y si fin ≤ inicio la franja cruza la medianoche (p. ej. 20:00–03:00). |
| `temp_c` | °C | Open-Meteo `temperature_2m` (T07): último registro `open-meteo*` de `MANIFEST.csv`, leído con `temperatura.leer_clima` tras verificar su sha256 | Promedio de los valores instantáneos en h y h+1 (UTC). Vacía si falta alguno de los dos; el reporte de calidad avisa cuántas horas quedan sin clima. |
| `punto_rocio_c` | °C | Open-Meteo `dew_point_2m` (T07) | Ídem. |
