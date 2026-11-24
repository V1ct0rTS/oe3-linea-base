# Protocolo del análisis (T43)

Generado por `uv run python -m oe3.protocolo` a partir de `config.yaml` (2026-11-24). No editar a mano: los valores se actualizan solos.

## 1. Objetivo y frontera

Construir y mantener una línea base dinámica del consumo eléctrico y calcular indicadores de desempeño energético (EnPI), con un procedimiento reproducible e integrado a Armstrong Platform, según ISO 50006, ASHRAE Guideline 14 y el Anexo de la Circular 088 de 2023.

**Frontera:** el tablero completo del sitio medido por ARMSTRONG-001, con 2 conductores (A, C); la fase B está deshabilitada. El uso significativo son los aires acondicionados de 24 000 BTU/h a 220 V (cinco de habitaciones con horario y uno de gimnasio esporádico).

## 2. Datos y depuración

Datos guardados en UTC; conversión a America/Bogota en un solo lugar. Día operativo desde las 06:00. Periodo de análisis: 2026-11-07 a 2026-11-19; resolución 1h. Los crudos no se modifican y se registran con su sha256 en `data/raw/MANIFEST.csv`. Las reglas de depuración, su orden, su justificación y sus parámetros están en `docs/procedimiento_depuracion.md`; las columnas, en `docs/diccionario_datos.md`.

Una hora es utilizable si no tiene evento, no está reconstruida, su cobertura es ≥ 0.9 y su fracción de lecturas saturadas es ≤ 1.0; los atípicos son informativos. Un día es válido con ≥ 20 horas utilizables.

## 3. Variables candidatas y regla de inclusión

Calendario: hora local, tipo de día (laborable o no laborable = sábado, domingo y festivos de Colombia, evaluado sobre el día operativo), día de la semana del día operativo (un festivo cuenta como domingo) y ventana de los aires (laborable: 20:00–03:00, 12:00–14:00; no laborable: 20:00–05:00, 12:00–14:00). Clima: temp_c y punto_rocio_c (Open-Meteo, valor de la hora = promedio de h y h+1). La evidencia y la decisión de cada variable están en `reports/variables.md`.

**Regla de inclusión del clima:** un modelo con clima (M2) solo es candidato si temp_c o punto_rocio_c son significativas en la regresión de los residuos de M0 sobre el clima descontado del calendario, con OLS y con errores robustos a la autocorrelación (HAC), α = 0.05, y si no empeora fuera de muestra más de 2 puntos de CV(RMSE) frente al mejor modelo sin clima. No se aplica: la línea base excluye el clima (ver la decisión).

### Decisión: la línea base excluye el clima (`modelos.usar_clima = false`)

temp_c y punto_rocio_c no entran a la línea base: los candidatos M0, M1 y M2 usan solo calendario y horario (hora, tipo_dia, dia_semana, ventana_aires); MC, el modelo con clima, queda fuera de la selección. El código del clima se conserva: el análisis exploratorio sigue calculando su identificabilidad y su significancia como evidencia de esta decisión (`reports/variables.md`), y la decisión se revierte con `modelos.usar_clima: true`.

**Evidencia:**

- **Periodo 7–17 nov de 2026** (11 días operativos, exportación del 19 nov, 6 pliegues de validación; `reports/variables.md` y `reports/matriz_modelos.md`): en los residuos de M0, temp_c da +0,20 kWh/°C con IC95 de OLS de −0,20 a +0,59 (p OLS = 0,328; p HAC = 0,417; n = 103 horas de la ventana); la hora explica el 63 % de la varianza de la temperatura (R² = 0,63), así que su efecto se confunde con el perfil horario.
- punto_rocio_c, en el mismo periodo: +0,32 kWh/°C, p OLS = 0,062 y p HAC = 0,036. Es significativa con HAC pero no con OLS, así que **no cumple la regla, que exige ambas**.
- MC (OLS con hora × tipo de día y clima dentro de la ventana; se llamaba M1 antes de la sesión 13) no supera a M0 fuera de muestra: CV(RMSE) medio de prueba 22,14 % frente a 21,22 % de M0 (NMBE 2,89 % frente a 1,21 %), con los mismos 6 pliegues (evaluación con clima sobre el mismo dataset; MC no está en la matriz del flujo y se reproduce con `evaluate.evaluar(..., modelos={"M0": ..., "MC": ...})`).
- **El punto de rocío quedó cerca del umbral** (p OLS = 0,062 frente a α = 0,05): la decisión debe revisarse si se amplía el periodo de datos; el flujo avisa en `reports/variables.md` y en la selección del modelo si el clima resulta significativo.
- Antecedente, pre-análisis del 13 nov de 2026 (8 días operativos): temp_c +0,26 kWh/°C, IC95 de OLS de −0,02 a +0,55, p OLS = 0,067, p HAC = 0,002 (n = 61); punto_rocio_c p OLS = 0,482; R² de la hora sobre la temperatura = 0,62.

**Criterio aplicado:** ISO 50006 y el Anexo de la Circular 088 de 2023 piden incluir en la línea base solo las variables relevantes con significancia estadística: las variables que no son significativas se excluyen. Con α = 0.05, ninguna variable climática es significativa con OLS y con HAC a la vez, y el modelo con clima no mejora la predicción fuera de muestra.

**Consecuencias:** sin control del rango de aplicabilidad del clima (`fuera_de_rango`) ni disparador «fuera de rango del clima»; el flujo no necesita una descarga de clima nueva (si falta, solo la evidencia exploratoria queda incompleta).

**Limitación:** La línea base vale para las condiciones climáticas de noviembre y diciembre de 2026, las del periodo de datos. Un cambio climático sostenido (por ejemplo, de temporada) no se modela: aparecería como un sesgo en el CUSUM y se investigaría como cualquier episodio; si se confirma, es un motivo de actualización con clima (modelos.usar_clima = true).

## 4. Modelos candidatos y entradas permitidas

Solo entradas exógenas (calendario, horario establecido; el clima está excluido): **nada de rezagos del consumo ni variables eléctricas del mismo medidor**.

- **M0:** promedio de la energía horaria por hora × tipo de día.
- **M1:** mínimos cuadrados con un nivel por hora × tipo de día más un efecto constante por día de la semana, con suma cero dentro de cada tipo de día; un día de la semana sin datos en el entrenamiento recibe efecto 0 (el promedio de su tipo). p = 48 + (días de la semana presentes − tipos de día presentes).
- **M2:** gradient boosting (HistGradientBoostingRegressor) con hora, día de la semana (categóricas) y ventana de los aires, sin clima; hiperparámetros elegidos en una rejilla pequeña validando con el último día del entrenamiento de cada pliegue, nunca con el día de prueba; semilla 42.

Una combinación hora × tipo de día no vista en el entrenamiento queda sin predicción (no se rellena) y se cuenta.

**Fuera de la selección:** MC, OLS con hora × tipo de día y temp_c y punto_rocio_c solo dentro de la ventana de los aires (el M1 anterior a la sesión 13). Solo se usa para reproducir la evaluación del clima.

## 5. Validación y suficiencia

Validación por origen móvil (origen_movil) por día operativo: entrenamiento con todos los días anteriores (al menos 5), prueba con los 1 días siguientes; solo horas utilizables. **La validación, la suficiencia, la regla del clima, la selección del modelo y la σ del CUSUM usan solo los días hasta 2026-11-17** (el menor entre `datos.fin` y `linea_base.entrenamiento_fin`): los días del periodo de reporte no intervienen. Suficiencia (`reports/suficiencia.md`): días utilizables por tipo, completitud, pliegues posibles, cobertura del rango de temperatura y franjas con al menos 4 observaciones (para pasar de hora × tipo de día a hora de la semana). Sin pliegues, solo M0 es defendible.

## 6. Métricas y convenciones

- CV(RMSE) y NMBE según ASHRAE Guideline 14, en %, con **n − p** en el denominador (p = 0 fuera de muestra; en M2, sin corrección por p dentro de la muestra, indicado en la matriz).
- **NMBE positivo = el modelo subestima** (observado mayor que esperado).
- Residuos: rho1, Durbin-Watson, Ljung-Box (24 rezagos) y n efectivo = n(1 − ρ₁)/(1 + ρ₁). Con huecos, las sumas de pares se escalan por (n − k)/(pares válidos), **corrección de ρ₁ y DW por huecos**; sin huecos son las fórmulas habituales.

## 7. Regla de selección

Entre los modelos con pliegues válidos (y que cumplen la regla del clima), el más simple según M0 < M1 < M2 cuyo CV(RMSE) medio de prueba no supere al mejor en más de 2 puntos. Sin pliegues válidos, M0.

## 8. Línea base, CUSUM, episodios y EnPI

- **Periodos:** la primera versión entrena con los días 2026-11-07 a 2026-11-17; el reporte empieza el día operativo siguiente; los días anteriores son "previo".
- **Banda:** |desviación horaria| > 3 × desviación estándar de los residuos de entrenamiento.
- **CUSUM diario:** tabular de dos lados sobre la desviación diaria de las horas utilizables, solo días con ≥ 20 horas; k = 0.5 σ, h = 5 σ, con σ de las desviaciones diarias fuera de muestra de los pliegues si hay ≥ 5 pliegues (si no, del entrenamiento, subestimada, y el informe lo avisa).
- **Episodios:** días consecutivos en alarma del mismo lado; una alerta por episodio; abierto hasta que un evento factor_estatico, cambio_operativo o explicacion de `eventos.csv` cubra sus fechas. El CUSUM vuelve a 0 desde ese evento o al aceptar una versión nueva.
- **EnPI diario:** energía medida y esperada en las horas con predicción, índice observado/esperado y desviación acumulada con la misma regla que el CUSUM; un día es completo si tiene 24 horas utilizables con predicción.

## 9. Disparadores y acciones (Anexo de la Circular 088 de 2023)

| disparador | criterio | acción |
|---|---|---|
| sesgo sostenido | episodio del CUSUM | investigar causa |
| pérdida de ajuste | CV(RMSE) > 30 % o |NMBE| > 10 % en los últimos 7 días | revisar datos |
| fuera de rango del clima | desactivado: la línea base no usa clima | — |
| factor estático | evento factor_estatico (cambio permanente) | actualización |
| cambio operativo | evento cambio_operativo (cambio temporal) | ajuste |
| revisión programada | cada 14 días de datos utilizables | actualización (evaluar una candidata) |

**Ajuste:** cambio temporal u operativo dentro de la frontera. **Actualización:** nueva línea base por un cambio permanente de infraestructura, uso u ocupación, o de la forma de medición. **Ninguna alerta reentrena el modelo por sí sola.**

## 10. Registro de versiones y regla de reemplazo

`reports/versiones_lb.csv` registra cada versión (modelo, periodo, sha256 del dataset, métricas, σ y su origen, estado, motivo y la matriz con la que se eligió el modelo). El flujo predice con la versión vigente sin reentrenar. Cada matriz de modelos guarda sus metadatos (fin del periodo de selección, modelos habilitados, usar_clima, ventana inicial, horizonte, huella del dataset y commit); si no coinciden con la configuración y el dataset actuales, o faltan, el flujo se detiene con un error. Una candidata (`uv run python -m oe3.registry proponer --hasta AAAA-MM-DD --motivo "..."`) repite la validación por origen móvil de M0, M1 y M2 con los días hasta esa fecha (misma ventana inicial y misma rejilla de M2), elige el modelo con esa matriz (guardada como `reports/matriz_modelos_hasta_<fecha>.csv`, sin tocar `reports/matriz_modelos.csv`), se entrena con el periodo extendido y se acepta solo si (1) su CV(RMSE) fuera de muestra en los días añadidos (origen móvil) no es peor que el de la vigente y (2) esos días no tienen episodios abiertos. `--simular` evalúa sin escribir; `reiniciar` archiva el registro.

## 11. Limitaciones conocidas

- **Saturación del PZEM-004T** por encima de 100 A al mediodía laborable: subestima la corriente ~1–3 % (hasta ~11 % en el pico) frente al canal C del SHELLY-001; esas horas se usan (marca informativa).
- **Clima de modelo**, no medido: punto de malla de Open-Meteo a ~3,5 km del sitio.
- **Horario de los aires aproximado:** las franjas de `horario.*` son las declaradas por la sede; el encendido y el apagado son manuales y sin horas fijas, aunque la duración de las franjas es parecida entre días. M0 y M1 no usan la franja nominal: su perfil por hora y tipo de día toma de los datos el horario típico; con el clima excluido (`modelos.usar_clima: false`), solo M2 usa `ventana_aires`. Un corrimiento ocasional deja residuos en las horas de transición, donde caen los atípicos (reports/calidad_dataset.md), y aumenta la dispersión. Un corrimiento sostenido es un cambio de operación: aparece como desviación en el CUSUM y se trata con los disparadores.
- **Línea base sin clima, válida para noviembre y diciembre de 2026:** un cambio climático sostenido aparecería como sesgo en el CUSUM (ver la decisión de la sección 3).
- **Sigma estimada con pocos días:** mientras haya menos de 5 pliegues, σ sale del entrenamiento y está subestimada; la prueba de detección es optimista.
- El ciclo semanal tiene pocas repeticiones (1 o 2 por día de la semana): el perfil horario se estima por laborable o no laborable, y el día de la semana entra solo como un efecto constante por día en M1 (suma cero dentro de cada tipo) y como entrada de M2; con tan pocos días esos efectos son poco estables.

## 12. Resultado frente a prueba del flujo

**Es un resultado** una ejecución de `uv run python -m oe3` con `config.yaml` tal cual, con los crudos registrados en `data/raw/MANIFEST.csv`, con este protocolo congelado en una etiqueta de Git y con al menos 5 pliegues de validación.

**Es una prueba del flujo** cualquier ejecución con parámetros sobrescritos (por ejemplo, `--ventana-inicial`), sin pliegues suficientes o con un protocolo no congelado. Los reportes de una prueba del flujo lo dicen en su encabezado y sus cifras no se citan como resultado.

## 13. Parámetros de config.yaml

Estado: **justificado** (hay una justificación escrita, citada), **tentativo** (evidencia parcial o valor provisional), **convención del protocolo** (decisión de diseño declarada como tal, sin respaldo bibliográfico) o **por justificar** (sin justificación escrita).

| parámetro | valor | estado | justificación |
|---|---|---|---|
| `proyecto.nombre` | oe3-linea-base | justificado | Identificador del repositorio (README.md). |
| `proyecto.semilla` | 42 | justificado | Reproducibilidad: semilla fija en todo lo aleatorio (README.md, Convenciones). El valor es convencional. |
| `sitio.medidor` | ARMSTRONG-001 | justificado | Medidor del tablero completo (CLAUDE.md, Datos). |
| `sitio.zona_horaria` | America/Bogota | justificado | Hora local del sitio; datos en UTC con una sola conversión (CLAUDE.md, Convenciones). |
| `sitio.inicio_dia_operativo` | 06:00 | justificado | La madrugada pertenece al día en que empezó la noche (CLAUDE.md; docs/procedimiento_depuracion.md, regla 12). |
| `sitio.conductores` | [a, c] | justificado | El tablero tiene dos conductores, A y C; la fase B está deshabilitada (CLAUDE.md, Datos). |
| `sitio.latitud` | 10.9818 | justificado | Coordenadas del sitio; el punto de malla de Open-Meteo queda a ~3,5 km (data/raw/MANIFEST.csv). |
| `sitio.longitud` | -74.7853 | justificado | Ídem. |
| `datos.crudos` | data/raw | justificado | Estructura del repositorio (README.md). |
| `datos.procesados` | data/processed | justificado | Estructura del repositorio (README.md). |
| `datos.externos` | data/external | justificado | Estructura del repositorio (README.md). |
| `datos.inicio` | 2026-11-07 | justificado | Primer día operativo completo: el 6 nov tiene 12 horas (reports/calidad_dataset.md). |
| `datos.fin` | 2026-11-19 | justificado | Último día operativo completo de la exportación del 20 nov (T42), que llega al 20 nov 11:33 hora local; el análisis final se adelantó al 20 nov (docs/ensayo_21nov.md). Las horas posteriores quedan fuera del reporte. |
| `datos.resolucion` | 1h | justificado | Rejilla horaria (docs/procedimiento_depuracion.md, regla 7). |
| `horario.laborable.noche` | [20:00, 03:00] | justificado | Horario declarado por la sede; aproximado, encendido y apagado manuales sin horas fijas. |
| `horario.laborable.mediodia` | [12:00, 14:00] | justificado | Horario declarado por la sede; aproximado, encendido y apagado manuales sin horas fijas. |
| `horario.no_laborable.noche` | [20:00, 05:00] | justificado | Horario declarado por la sede; aproximado, encendido y apagado manuales sin horas fijas. |
| `horario.no_laborable.mediodia` | [12:00, 14:00] | justificado | Horario declarado por la sede; aproximado, encendido y apagado manuales sin horas fijas. |
| `calidad.cobertura_min_hora` | 0.9 | justificado | Sensibilidad y justificación en reports/umbrales_calidad.md. |
| `calidad.corriente_max_sensor_a` | 100 | justificado | Rango del PZEM-004T (CLAUDE.md; docs/diccionario_datos.md). |
| `calidad.frac_max_sobre_rango` | 1.0 | justificado | Excluir las horas saturadas dejaría la línea base sin el mediodía laborable (docs/diccionario_datos.md, limitación). |
| `calidad.potencia_max_kw` | 35 | tentativo | Tope por encima de la máxima observada (22,2 kW, config.yaml); no hay un dato de capacidad del tablero que lo respalde. |
| `calidad.margen_salto_wh` | 20 | tentativo | Resolución del contador (1 Wh por conductor) y desfase de marcas (config.yaml); sin análisis de sensibilidad. |
| `calidad.distancia_max_frontera_min` | 5 | convención del protocolo | Decisión de diseño: si no hay lectura a menos de 5 min de una frontera horaria, la energía de la hora se marca como reconstruida (T10). |
| `calidad.factor_cobertura_intervalo` | 1.5 | convención del protocolo | Decisión de diseño: cada lectura cubre hasta 1,5 veces su intervalo de muestreo al calcular la cobertura de la hora (T11). |
| `calidad.hampel_k` | 3 | justificado | Valor habitual del filtro de Hampel; con la variante usada, 0,4 % de falsas alarmas simuladas (docs/procedimiento_depuracion.md, regla 13, y docstring de clean.marcar_atipicos). |
| `calidad.hampel_n_min` | 4 | justificado | Con 4 horas por grupo se detecta un pico de 5 σ el 84 % de las veces en simulación (docstring de clean.marcar_atipicos). |
| `calidad.excluir_atipicos` | False | justificado | Puede haber picos reales; los atípicos encontrados caen en transiciones del horario (reports/calidad_dataset.md). |
| `suficiencia.obs_min_por_franja` | 4 | convención del protocolo | Decisión de diseño: mínimo de observaciones por franja para pasar de hora × tipo de día a hora de la semana; igual a calidad.hampel_n_min. |
| `modelos.usar_clima` | False | justificado | Decisión del pre-análisis: el clima no es significativo con OLS y HAC y MC no supera a M0 fuera de muestra; se excluye según ISO 50006 y el Anexo de la Circular 088 de 2023 (sección 3 de este protocolo; reports/variables.md). |
| `validacion.esquema` | origen_movil | justificado | Series temporales: cada pliegue entrena solo con días anteriores al de prueba (reports/matriz_modelos.md). |
| `validacion.ventana_inicial_dias` | 5 | convención del protocolo | Decisión de diseño: con el entrenamiento del ensayo (11 días) deja 6 pliegues, por encima de disparadores.pliegues_min_sigma, y el primer entrenamiento ya contiene los dos tipos de día (sábado y domingo, y tres laborables). |
| `validacion.horizonte_dias` | 1 | convención del protocolo | Decisión de diseño: el sistema evalúa el desempeño día a día (día operativo). |
| `seleccion.tolerancia_cvrmse_pp` | 2 | convención del protocolo | Decisión de diseño (parsimonia): un modelo más complejo solo se prefiere si mejora el CV(RMSE) de prueba en más de 2 puntos. |
| `seleccion.orden_complejidad` | [M0, M1, M2] | justificado | M2 no tiene un número de parámetros comparable; el orden reemplaza a p (reports/seleccion_modelo.md). |
| `seleccion.regla_clima.exigir_significancia` | True | justificado | Criterio de significancia de ISO 50006 y del Anexo de la Circular 088 de 2023 (reports/variables.md, reports/seleccion_modelo.md). |
| `seleccion.regla_clima.modelos_con_clima` | [M2] | justificado | M2 es el único candidato que puede usar clima (con modelos.usar_clima = true); M0 y M1 nunca lo usan y MC está siempre fuera de la selección (sección 4). |
| `linea_base.entrenamiento_inicio` | 2026-11-07 | justificado | Igual a datos.inicio, primer día completo (reports/calidad_dataset.md). |
| `linea_base.entrenamiento_fin` | 2026-11-17 | justificado | Fijado al congelar el protocolo; 6 pliegues. |
| `linea_base.umbral_sigma` | 3 | justificado | Límites de control de 3σ de Shewhart (Montgomery, 2020). Los residuos horarios están autocorrelacionados, así que la banda es una señal de revisión y no una prueba estadística. |
| `disparadores.cusum_k_sigma` | 0.5 | justificado | CUSUM tabular con k = 0,5σ, recomendado para detectar un cambio de 1σ (Montgomery, 2020). Se aplica a la desviación diaria para reducir la autocorrelación; la prueba de detección (reports/deteccion.csv) verifica su desempeño con los residuos reales. |
| `disparadores.cusum_h_sigma` | 5 | justificado | h = 5σ con k = 0,5σ: ARL₀ ≈ 465 observaciones sin cambio y ≈ 10 para un cambio de 1σ, con observaciones independientes (Montgomery, 2020). |
| `disparadores.ventana_dias` | 7 | convención del protocolo | Decisión de diseño: un ciclo semanal completo para la verificación móvil del ajuste. |
| `disparadores.cv_rmse_max_pct` | 30 | justificado | Criterio de ASHRAE Guideline 14 para modelos calibrados con datos horarios: CV(RMSE) ≤ 30 % (ASHRAE, 2014). |
| `disparadores.nmbe_max_pct` | 10 | justificado | Criterio de ASHRAE Guideline 14 para datos horarios: NMBE dentro de ±10 % (ASHRAE, 2014). |
| `disparadores.frac_fuera_rango_max` | 0.2 | convención del protocolo | Decisión de diseño: fracción de horas del reporte fuera del rango de aplicabilidad que dispara la revisión. |
| `disparadores.revision_programada_dias` | 14 | convención del protocolo | Decisión de diseño: dos ciclos semanales completos de datos utilizables. |
| `disparadores.horas_min_dia` | 20 | justificado | Justificación en reports/umbrales_calidad.md. |
| `disparadores.pliegues_min_sigma` | 5 | convención del protocolo | Decisión de diseño: pliegues mínimos para estimar σ fuera de muestra; con menos, σ sale del entrenamiento y el informe avisa que está subestimada. |
| `deteccion.magnitudes_pct` | [5, 10, 20] | convención del protocolo | Decisión de diseño: escalones simulados de 5, 10 y 20 % de la energía diaria media del entrenamiento (T39). |
| `deteccion.dia_escalon` | 3 | convención del protocolo | Decisión de diseño de la simulación (T39). |
| `deteccion.dias_simulados` | 14 | convención del protocolo | Decisión de diseño: dos semanas simuladas, igual que la revisión programada (T39). |
| `deteccion.repeticiones` | 500 | convención del protocolo | Decisión de diseño: repeticiones del remuestreo (T39), con semilla fija. |
| `exploratorio.percentil_carga_base` | 5 | convención del protocolo | Decisión de diseño: la carga base es el percentil 5 de la potencia media horaria del día, menos sensible que el mínimo a una hora anómala. |
| `exploratorio.alfa` | 0.05 | justificado | Criterio de significancia de ISO 50006 y del Anexo de la Circular 088 de 2023 (reports/variables.md). |
| `exploratorio.r2_max_identificable` | 0.8 | convención del protocolo | Decisión de diseño: si la hora explica más del 80 % de la temperatura, sus efectos no se separan con los datos disponibles. |
| `potencia.potencia_estadistica` | 0.8 | justificado | Potencia convencional de 0,80 (Cohen, 1988). |
| `potencia.fecha_corte` | 2026-11-19 | justificado | Último día operativo del análisis final del OE3 (20 nov 2026; docs/ensayo_21nov.md): los días disponibles son los reales, no una proyección. |
| `festivos.anio_hasta` | 2027 | convención del protocolo | Último año de la lista de festivos de Colombia (holidays, versión de uv.lock) que usan el tipo de día y la entrega al servidor; se amplía cada año antes del 1 de enero (entrega/modelo-v1/especificacion_v1.md). |
| `clima.fuente` | open-meteo | justificado | Descargas de Open-Meteo registradas en data/raw/MANIFEST.csv (T07). |
| `clima.zona_horaria_descarga` | GMT | justificado | Mismo formato que la descarga manual; los datos se guardan en UTC (docs/procedimiento_depuracion.md, regla 14). |
| `clima.inicio` | 2026-11-06 | justificado | Primer día con datos del medidor, 6 nov (reports/calidad_dataset.md). |
| `clima.variables` | [temperature_2m, relative_humidity_2m, apparent_temperature, dew_point_2m] | justificado | Las cuatro variables de la descarga manual; solo temp_c y punto_rocio_c son candidatas (reports/variables.md). |

**Por justificar (0):** ninguno.

## 14. Referencias

- ASHRAE (2014). Guideline 14-2014: Measurement of Energy, Demand, and Water Savings. ASHRAE. Criterios para modelos calibrados con datos horarios: NMBE dentro de ±10 % y CV(RMSE) ≤ 30 %. El anteproyecto cita la edición de 2023: verificar si los criterios cambiaron antes de citarla.
- Montgomery, D. C. (2020). Introduction to Statistical Quality Control (8.ª ed.). Wiley. CUSUM tabular con k = 0,5σ y h = 4σ o 5σ para detectar un cambio de 1σ (con h = 5σ, ARL₀ ≈ 465 y ≈ 10 observaciones para un cambio de 1σ, con observaciones independientes); límites de control de 3σ de Shewhart.
- Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (2.ª ed.). Lawrence Erlbaum. Potencia estadística convencional de 0,80.
- UPME (2023). Anexo de la Circular 088 de 2023: metodología para la línea base de consumo y el ahorro estimado. Ajuste y actualización de la línea base (numeral 7.8); significancia de las variables relevantes.
- ISO 50006:2014. Sistemas de gestión de la energía — Medición del desempeño energético utilizando líneas base de energía (LBE) e indicadores de desempeño energético (IDE). Versión consultada: NCh-ISO 50006:2015 (adopción chilena). El anteproyecto cita la edición de 2023.
- ISO 50001:2018. Sistemas de gestión de la energía — Requisitos con orientación para su uso.
