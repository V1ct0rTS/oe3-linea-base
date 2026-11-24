# Especificación de la línea base v1 para el servidor

Versión del modelo: **v1** (M0). Origen: etiqueta `analisis-v1.2` (commit `d5195b5`) del repositorio
`oe3-linea-base`. Los valores numéricos están en `modelo_v1.json`; aquí solo se citan. Las reglas
salen del código del análisis (`src/oe3/clean.py`, `features.py`, `baseline.py`, `enpi.py`,
`triggers.py`, `registry.py`) y de `config.yaml`, sin cambios de método.

Archivos del paquete:

| archivo | contenido |
|---|---|
| `modelo_v1.json` | modelo, parámetros y listas (festivos, tabla de 48 valores, umbrales) |
| `especificacion_v1.md` | este documento: las reglas |
| `casos_prueba_v1.csv` | resultados del flujo con los datos del ensayo y tres casos sintéticos |

Convenciones: energía en kWh salvo que se diga Wh; «⌊x⌋» es la parte entera por debajo; los
nombres entre `comillas` son claves de `modelo_v1.json` o columnas de `casos_prueba_v1.csv`.
Los puntos marcados **[POR ACORDAR]** dependen de información que el servidor hoy no tiene o de
una decisión de operación; se resumen en la sección 11.

---

## 1. Tiempo y calendario

**Zona horaria.** Las marcas se guardan en UTC. La hora local se obtiene en
`tiempo.zona_horaria` (`America/Bogota`, UTC−5 todo el año, sin horario de verano).

**Convención de la hora.** Cada valor horario es el intervalo semiabierto [h, h + 1 h) y se
identifica por su **hora de inicio** (`tiempo.convencion_hora` = `inicio`). Las horas se
construyen en UTC; `hora_local` es la hora (0 a 23) del inicio en hora local. Como Bogotá no
cambia de horario, cada hora UTC corresponde a exactamente una hora local.

**Día operativo.** Empieza a las `tiempo.inicio_dia_operativo` (06:00) hora local:

  día operativo = fecha local de (inicio de la hora en hora local − 6 h).

Las horas de 00:00 a 05:59 pertenecen al día operativo **anterior** («la madrugada pertenece al
día en que empezó la noche»). Ejemplo: la hora que empieza el sábado 5 dic a las 04:00 es del
día operativo viernes 4 dic.

**Tipo de día.** Se evalúa sobre la fecha del **día operativo**, no sobre la fecha local de la
hora (`tipo_dia.fecha_que_define` = `dia_operativo`):

- `no_laborable` si el día operativo es sábado, domingo o festivo de Colombia;
- `laborable` en otro caso.

Así, las 02:00 del sábado son `laborable` (viernes) y las 04:00 del miércoles 9 dic de 2026 son
`no_laborable`, porque pertenecen al martes 8 dic, festivo.

**Festivos.** El servicio usa **la lista de `tipo_dia.festivos` de `modelo_v1.json` y ninguna
otra fuente** (ni una biblioteca de festivos ni un servicio externo): así el servidor clasifica
exactamente igual que el análisis. La lista son los festivos de Colombia de la biblioteca
`holidays` (versión fijada en `uv.lock` del análisis) desde el primer año de los datos hasta
`festivos.anio_hasta` de `config.yaml`. **Cubre hasta el 31 dic de 2027**
(`tipo_dia.festivos_cubren_hasta`): 19 festivos de 2026 y 19 de 2027. El último día operativo que
se puede clasificar con ella es el 31 dic de 2027, que llega hasta el 1 ene de 2028 a las 05:59.

**La lista se amplía cada año antes del 1 de enero**: el análisis sube `festivos.anio_hasta`,
regenera `modelo_vN.json` (el modelo no cambia) y lo entrega. Un día operativo de un año que la
lista no cubre no se puede clasificar: el servicio no debe suponer que es laborable.

Ejemplo del cambio de año: la hora que empieza el 1 ene de 2027 a las 05:00 pertenece al día
operativo jueves 31 dic de 2026 y es `laborable`; la de las 06:00 ya es del 1 ene de 2027, festivo,
y es `no_laborable`.

---

## 2. Energía horaria desde el contador

Medidor: `medidor.meter_id` = 1 (ARMSTRONG-001). Frontera: el tablero completo del sitio, que
tiene solo los conductores A y C (`medidor.conductores`); la fase B está deshabilitada y no se
usa. Los factores de corriente del firmware (A 1,02 y C 1,022) ya vienen aplicados en las
lecturas: no se vuelven a aplicar.

### 2.1 Lecturas que entran

1. Lecturas del medidor 1 ordenadas por `measured_at` (UTC). Si varias lecturas tienen la misma
   marca de tiempo, se conserva una sola y se descartan las demás (en el análisis, la primera en
   el orden del archivo exportado; en el ensayo hubo 7 marcas repetidas).
   **[POR ACORDAR]** En el servidor, cuál se conserva (por ejemplo, la de menor `received_at`).
2. Se descarta toda lectura con algún valor vacío en cualquiera de los seis campos
   `medidor.contador_wh`, `medidor.potencia_w` y `medidor.corriente_a` (contador, potencia y
   corriente de A y de C). Se descarta la lectura entera, no solo el campo.

Notación para las lecturas que quedan, i = 0, 1, …, n − 1:

- tᵢ: marca en segundos;
- Cᵢ = contador A + contador C (Wh);
- Pᵢ = potencia A + potencia C (W);
- Iᵢ = máx(corriente A, corriente C) (A);
- pasoᵢ = `sampling_interval_ms` / 1000 (s), de `extra_values`.

### 2.2 Validación del contador y contador corregido

Para i ≥ 1: Δtᵢ = tᵢ − tᵢ₋₁, incrementoᵢ = Cᵢ − Cᵢ₋₁ y topeᵢ = `potencia_max_kw` × 1000 × Δtᵢ /
3600 (Wh). El incremento se clasifica:

- **negativo** si incrementoᵢ < 0 (reinicio o desborde del contador del PZEM);
- **imposible** si incrementoᵢ > topeᵢ + `margen_salto_wh`;
- **válido** en otro caso.

El incremento usado es el incremento si es válido; si es negativo o imposible, se sustituye por
la estimación con la potencia media de las dos lecturas:

  usadoᵢ = mín(máx((Pᵢ + Pᵢ₋₁) / 2 × Δtᵢ / 3600, 0), topeᵢ)  (Wh; si la media no existe, 0).

**Lectura de referencia.** La primera lectura de la serie (i = 0) es la referencia: su
incremento usado es 0 y el contador corregido empieza en su valor, C̃₀ = C₀; después,
C̃ᵢ = C̃ᵢ₋₁ + usadoᵢ. Así un **reinicio del contador** (incremento negativo) no produce energía
negativa ni un salto espurio, y C̃ es continuo y no decreciente.

### 2.3 Energía de cada hora

Las fronteras son las horas en punto UTC desde la primera lectura redondeada hacia arriba a la
hora hasta la última lectura redondeada hacia abajo. En cada frontera b el contador corregido se
**interpola linealmente** entre la última lectura con t < b y la primera con t ≥ b (si hay una
lectura justo en b, se toma su valor). La energía de la hora [b, b + 1 h) es

  energía = (C̃(b + 1 h) − C̃(b)) / 1000  (kWh).

**Falta de lectura previa.** Solo existen las horas con ambas fronteras entre la primera y la
última lectura: sin una lectura anterior (o igual) a b y otra posterior (o igual) a b + 1 h la
hora no se calcula. Como la energía solo depende de los incrementos entre las lecturas que
rodean sus fronteras, el resultado no depende de dónde empiece la serie.
**[POR ACORDAR]** En operación continua, una hora solo puede cerrarse cuando llega la primera
lectura posterior a su fin; hay que acordar cuánto se espera y si una hora ya publicada se
recalcula cuando llegan lecturas atrasadas.

### 2.4 Hora reconstruida

Una frontera es **lejana** si la lectura más cercana (la última anterior o la primera igual o
posterior) está a más de `distancia_max_frontera_min` (5 min). Una hora es **reconstruida** si
alguna de sus dos fronteras es lejana, o si contiene un incremento negativo o imposible: el
incremento entre tᵢ₋₁ y tᵢ afecta a toda hora [h, h + 1 h) con h < tᵢ y h + 1 h > tᵢ₋₁. La
energía de una hora reconstruida se calcula igual (interpolada); solo cambia la marca.

### 2.5 Cobertura

Cada lectura cubre el tramo [tᵢ, mín(tᵢ₊₁, tᵢ + `factor_cobertura_intervalo` × pasoᵢ)); la última
cubre [tᵢ, tᵢ + factor × pasoᵢ). Si pasoᵢ falta o no es positivo, se usa la mediana de Δt de
la serie. La cobertura de una hora es el tiempo cubierto dentro de [h, h + 1 h) dividido entre
3600 s.
**[POR ACORDAR]** «La mediana de Δt de la serie» depende de qué lecturas tenga el servidor al
calcular; en el ensayo todas las lecturas traen `sampling_interval_ms` y la regla no se usó.
Conviene fijar un valor (por ejemplo, el último intervalo conocido del equipo).

### 2.6 Saturación del sensor

Una lectura está sobre el rango si Iᵢ > `corriente_max_sensor_a` (100 A). Para cada hora,
frac_sobre_rango = lecturas sobre el rango / lecturas con marca dentro de [h, h + 1 h) (vacía si
no hay lecturas). Con `frac_max_sobre_rango` = 1,0 ninguna hora se excluye por esto: los picos
del mediodía laborable quedan algo subestimados, pero se usan.

### 2.7 Atípicos

El análisis marca atípicos (límite físico, energía negativa y filtro de Hampel por hora × tipo
de día), pero son **informativos**: no cambian la hora utilizable (`calidad.excluir_atipicos` =
false en `config.yaml`). El servidor no necesita calcularlos para reproducir los resultados.

---

## 3. Horas y días utilizables

**Hora con evento.** Una hora tiene evento si se cruza con un evento de la bitácora cuya acción
es `marcar` o `excluir` (`calidad.acciones_de_evento_que_marcan`): [h, h + 1 h) ∩ [inicio, fin)
no vacío; un evento sin fin se toma como instantáneo en su inicio. Los eventos con acción `nota`
no marcan.
**[POR ACORDAR]** La bitácora (`eventos.csv` en el análisis) la escribe una persona: cortes de
energía confirmados, mantenimientos, etc. El servidor necesita una forma de recibirla. Sin ella,
las horas afectadas por un corte se tratan como utilizables si cumplen las demás condiciones.
En los días del reporte del ensayo (18 a 20 nov) no hay eventos.

**Hora utilizable** (`utilizable`): sin evento, no reconstruida, cobertura ≥
`cobertura_min_hora` (0,9) y frac_sobre_rango ≤ `frac_max_sobre_rango` (1,0).

Hay dos nociones de día, y se usan para cosas distintas:

- **Día completo (EnPI)**: tiene 24 horas, todas con energía esperada y todas utilizables. Solo
  es una marca del EnPI; un día incompleto también tiene EnPI.
- **Día incluido en el CUSUM**: tiene al menos `cusum.horas_min_dia` (20) horas utilizables con
  energía esperada. Los demás quedan como `incompleto` y no entran al CUSUM.

Ejemplo del ensayo: el 19 nov tiene 23 horas utilizables (la de las 16:00 tiene cobertura 0,36):
no es completo para el EnPI, pero sí entra al CUSUM.

---

## 4. Energía esperada y desviación horaria

**Modelo M0.** Tabla de 48 promedios: `energia_esperada_kwh.<tipo_dia>[hora_local]` (24 valores
por tipo de día, índice 0 a 23 = hora local de inicio). Es el promedio de la energía de las horas
utilizables del entrenamiento (días operativos del 7 al 17 nov de 2026) con esa hora y ese tipo
de día. No usa clima, ni rezagos del consumo, ni variables eléctricas.

  esperado = `energia_esperada_kwh`[tipo_dia][hora_local]
  desviación = medido − esperado  (kWh; positiva = se consumió más de lo esperado)

La esperada y la desviación se calculan para **todas** las horas, utilizables o no. Si faltara una
combinación hora × tipo de día, la esperada quedaría vacía (en v1 están las 48).

Banda informativa (no es un disparador): fuera_banda si |desviación| > `banda_horaria.umbral_sigma`
× `banda_horaria.sigma_horaria_kwh`.

---

## 5. Periodos y desviación acumulada horaria

Cada hora se asigna por su día operativo:

| periodo | días operativos |
|---|---|
| previo | antes del 7 nov de 2026 |
| entrenamiento | del 7 al 17 nov de 2026 (`periodos.entrenamiento`) |
| reporte | desde el 18 nov de 2026 (`periodos.reporte_desde`) |
| posterior | en el ensayo, después del 19 nov (`periodos.fin_datos_ensayo`) |

En el análisis el reporte termina en `datos.fin` de `config.yaml` (19 nov, el último día completo
de la exportación); por eso las 5 horas del 20 nov son `posterior` y no entran a la acumulada, al
CUSUM ni a los disparadores.
**[POR ACORDAR]** En el servidor el reporte no tiene fin: debería seguir hasta que entre otra
versión. Los casos de prueba conservan el 20 nov como `posterior` porque así lo produce el flujo.

**Desviación acumulada horaria** (`desviacion_acumulada_kwh` en las filas por hora; en el
análisis, `cusum_kwh`): suma, en orden temporal y desde la primera hora del reporte, del aporte de
cada hora del reporte; aporte = desviación si la hora es utilizable (0 si no tiene esperada) y 0
si no es utilizable. Así un corte no se confunde con un cambio de desempeño: la curva se queda
plana. Fuera del reporte queda vacía.

---

## 6. EnPI diarios

Por día operativo, sobre las horas que existen de ese día (un día puede tener menos de 24):

- energía medida = Σ medido de las horas **con energía esperada**;
- energía esperada = Σ esperado;
- **índice** = energía medida / energía esperada (vacío si la esperada es 0);
- desviación del día = Σ desviación de todas las horas (= medida − esperada);
- desviación utilizable = Σ desviación de las horas utilizables con esperada;
- desviación acumulada (`desviacion_acumulada_kwh` en las filas por día) = acumulado de la
  desviación utilizable desde el primer día del reporte; vacía fuera del reporte. Su último valor
  coincide con la desviación acumulada horaria.

**Desde qué día.** El índice y la desviación se calculan para **todo** día operativo con horas,
cualquiera que sea su periodo (en el ensayo, desde el 6 nov de 2026, que tiene 12 horas). La
desviación acumulada empieza el **primer día del reporte (18 nov de 2026)**. Un día con menos de
24 horas tiene índice sobre las horas disponibles y se marca `completo` = false.

---

## 7. CUSUM tabular diario

Escala diaria (reduce la autocorrelación de los residuos horarios). Solo días del reporte.

- Desviación diaria xₜ = desviación utilizable del día (sección 6).
- Días con menos de `cusum.horas_min_dia` (20) horas utilizables con esperada: estado
  `incompleto`; no entran (S⁺ y S⁻ no se actualizan ni se muestran) y no cortan la secuencia.
- Días incluidos, en orden de fecha, con k = `cusum.k_kwh` y h = `cusum.h_kwh`
  (k = 0,5 σ y h = 5 σ, σ = `cusum.sigma_diaria_kwh` = 10,07 kWh):

  S⁺ₜ = máx(0, S⁺ₜ₋₁ + xₜ − k)  (lado superior: consumo mayor que el esperado)
  S⁻ₜ = máx(0, S⁻ₜ₋₁ − xₜ − k)  (lado inferior: consumo menor que el esperado)

- **Inicio**: S⁺ = S⁻ = 0 antes del primer día incluido del reporte.
- **Alarma**: superior mientras S⁺ > h; inferior mientras S⁻ > h (desigualdad estricta). La
  alarma no reinicia el CUSUM: un sesgo sostenido da varios días seguidos en alarma.
- **Episodio**: días incluidos consecutivos en alarma del mismo lado. Un episodio genera una sola
  alerta y queda `abierto` hasta que lo explique un evento de tipo `factor_estatico`,
  `cambio_operativo` o `explicacion` cuyo intervalo se cruce con las fechas del episodio (del
  inicio del primer día operativo al fin del último; un evento sin fin vale desde su inicio en
  adelante). Entonces el episodio queda `explicado`.
- **Reinicio**: S⁺ = S⁻ = 0 antes de sumar el primer día incluido igual o posterior al día
  operativo en que empieza el evento que explicó un episodio. Como el reinicio cambia los
  episodios siguientes, se repite el cálculo (CUSUM → episodios → reinicios) hasta que no
  aparecen reinicios nuevos. También vuelve a 0 al entrar una versión nueva (su reporte empieza
  después de su entrenamiento).
  **[POR ACORDAR]** Explicar un episodio requiere el juicio de una persona (un evento en la
  bitácora); el servidor no puede decidirlo solo. Hay que acordar cómo se registra la explicación
  y que el CUSUM se recalcule cuando llega.

σ es la desviación estándar muestral (n − 1) de las 6 desviaciones diarias fuera de muestra de
los pliegues de validación de M0 (`cusum.desviaciones_usadas_kwh`). En el ensayo S⁺ y S⁻ quedan
en 0 los dos días del reporte y no hay alarmas.

---

## 8. Disparadores y acción sugerida

Se evalúan sobre el periodo de reporte de la versión vigente. **Ninguna alerta reentrena el
modelo**: solo se registra para que una persona decida. Cada alerta guarda fecha, disparador,
valor, umbral, acción y detalle.

| disparador | regla | acción sugerida |
|---|---|---|
| `sesgo_cusum` | un episodio del CUSUM (sección 7); valor = S máximo del episodio, umbral = h | investigar causa |
| `perdida_ajuste` | para cada día D del reporte, con las horas utilizables con esperada de los últimos `ventana_dias` (7) días del reporte hasta D (menos al principio): CV(RMSE) > `cv_rmse_max_pct` (30 %) o \|NMBE\| > `nmbe_max_pct` (10 %) | revisar datos |
| `fuera_rango` | desactivado: la línea base no usa clima | actualización |
| `factor_estatico` | evento de ese tipo con inicio dentro del reporte (cambio permanente) | actualización |
| `cambio_operativo` | evento de ese tipo con inicio dentro del reporte (cambio temporal) | ajuste |
| `revision_programada` | días utilizables acumulados del reporte = Σ horas utilizables / 24; alerta el día en que ⌊acumulado / `revision_programada_dias`⌋ aumenta (cada 14 días de datos utilizables) | actualización |

Fórmulas de la pérdida de ajuste (p = 0, n = horas de la ventana, ȳ = media de lo medido):
CV(RMSE) = √(Σ(medido − esperado)² / n) / ȳ × 100 y NMBE = Σ(medido − esperado) / (n · ȳ) × 100.

Acciones (categorías del Anexo de la Circular 088 de 2023): «revisar datos» = verificar primero
la calidad y completitud de los datos; «investigar causa» = buscar qué cambió antes de decidir;
«ajuste» = cambio temporal u operativo dentro de la frontera; «actualización» = evaluar una línea
base nueva por un cambio permanente.

**[POR ACORDAR]** `factor_estatico` y `cambio_operativo` dependen de eventos que declara una
persona (sección 3).

En el ensayo no hay alertas.

---

## 9. Versiones

- El servidor aplica la versión **vigente** sin reentrenarla. Una versión nueva no se produce en
  el servidor: la produce el análisis (regla de reemplazo de `registry.py`: se acepta solo si su
  CV(RMSE) fuera de muestra no es peor que el de la vigente y no hay episodios abiertos en los
  días añadidos) y se entrega como un paquete nuevo `modelo-vN`.
- **Las versiones anteriores se conservan**: en el registro una versión pasa a `reemplazada` o
  queda `rechazada`, nunca se borra; un reinicio del registro archiva el registro y los modelos
  anteriores, no los elimina. El servidor debe guardar igual cada versión recibida con su JSON.
- **Cada resultado guarda la versión que lo produjo**: toda energía esperada, desviación, EnPI,
  valor del CUSUM, episodio y alerta se guarda con el `version` del modelo con que se calculó.
  Los resultados de una versión no se sobrescriben al entrar otra. Al entrar una versión nueva
  su reporte empieza el día siguiente al fin de su entrenamiento y el CUSUM arranca en 0.
  Nota: en el análisis la versión queda en el registro y en el informe, no en cada fila de las
  tablas de resultados; en el servidor es un requisito por fila.

---

## 10. Casos de prueba (`casos_prueba_v1.csv`)

Una fila por hora (`nivel` = `hora`) o por día (`nivel` = `dia`); las columnas que no aplican van
vacías. Booleanos como `true`/`false`; reales con 6 decimales.

- `caso` = `ensayo`: lo que produce el flujo con los datos del ensayo (exportación del 20 nov de
  2026, registrada en `data/raw/MANIFEST.csv`) desde el 18 nov de 2026 a las 06:00 hora local:
  53 horas y 3 días (18, 19 y 20 nov). **Los datos terminan el 20 nov a las 11:00 hora local**
  (última hora: la que empieza a las 10:00): no hay horas del 20 nov posteriores ni del 21 nov.
- `sintetico_hueco`, `sintetico_cambio_dia`, `sintetico_festivo`: lecturas sintéticas descritas
  en la columna `lecturas` de la primera fila de cada caso, sin eventos y con todas las horas en
  periodo de reporte (la acumulada empieza en la primera hora del caso).
  - hueco: sin lecturas de 15:30 a 16:19 UTC; las horas de 10:00 y 11:00 hora local son
    reconstruidas (frontera de 16:00 UTC a más de 5 min de una lectura), tienen cobertura menor
    que 0,9, no son utilizables y aportan 0 a la acumulada; su energía sale de la interpolación;
  - cambio de día: 04:00 y 05:00 del sábado 5 dic son del viernes 4 dic (`laborable`);
  - festivo: 04:00 y 05:00 del miércoles 9 dic son del martes 8 dic, festivo (`no_laborable`).

Tolerancia sugerida: 1e-6 kWh en energía y 1e-6 en el índice. La prueba
`tests/test_entrega_modelo_v1.py` del repositorio implementa esta especificación sin el código del
análisis, solo con `modelo_v1.json`, y reproduce el archivo desde las lecturas crudas.

---

## 11. Puntos por acordar

1. **Festivos de 2028 en adelante** (sección 1): la lista cubre hasta el 31 dic de 2027 y se
   amplía cada año antes del 1 de enero; falta acordar quién la regenera y cómo se avisa al
   servidor.
2. **Lecturas con la misma marca de tiempo** (2.1): cuál se conserva.
3. **Cierre de la hora y lecturas atrasadas** (2.3): cuándo se publica una hora y si se recalcula.
4. **Intervalo de muestreo faltante** (2.5): fijar el valor de respaldo en lugar de la mediana.
5. **Bitácora de eventos** (3 y 8): cómo llegan al servidor los eventos que marcan horas
   (`marcar`/`excluir`) y los que generan alertas (`factor_estatico`, `cambio_operativo`).
6. **Explicación de episodios del CUSUM** (7): la decide una persona; cómo se registra y cuándo se
   recalcula el CUSUM con su reinicio.
7. **Fin del periodo de reporte** (5): en el servidor, sin `posterior`.
8. **Versión por resultado** (9): requisito del servidor que el análisis no aplica por fila.
