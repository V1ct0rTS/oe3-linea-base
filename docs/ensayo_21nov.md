# Guía del ensayo del 21 de noviembre de 2026

Ensayo del pre-análisis completo con datos reales: entrenamiento del **7 al 17 nov** (incluye dos
fines de semana, 7–8 y 14–15 nov, y el festivo del lunes 16) y reporte del **18 al 21 nov**. Al
final se congela el protocolo y se etiqueta el repositorio como `preanalisis-v1`.

Todos los comandos se ejecutan desde la raíz del repositorio (`C:\PROYECTOS\oe3-linea-base`).

## 0. Antes de empezar

- **Cuándo.** El día operativo del 21 nov termina el **22 nov a las 06:00** hora local: haga el
  ensayo después de esa hora. Si además quiere el clima de esa noche para la evidencia
  exploratoria (paso 2, opcional), hágalo **a partir del 22 nov a las 19:00 hora local** (00:00
  UTC del 23 nov): la descarga de clima solo trae horas pasadas.
- **Estado limpio.**

  ```
  git status          # sin cambios pendientes
  git pull
  uv sync
  uv run pytest
  uv run ruff check src tests
  ```

- **Periodo de validación (resuelto en la sesión 10).** La validación por origen móvil, la
  suficiencia, la regla del clima, la selección del modelo y la σ del CUSUM usan solo los días
  hasta el menor entre `datos.fin` y `linea_base.entrenamiento_fin`. Con `datos.fin: 2026-11-21`
  y entrenamiento hasta el 17 nov, los días 18–21 (reporte) no intervienen. Con
  `validacion.ventana_inicial_dias: 5` salen **6 pliegues** (pruebas del 12 al 17 nov), por
  encima de `disparadores.pliegues_min_sigma` = 5, así que σ sale fuera de muestra.
- **Modelos (sesión 13).** Compiten M0 (perfil hora × tipo de día), M1 (M0 más un efecto
  constante por día de la semana, con suma cero dentro de cada tipo) y M2 (gradient boosting
  con hora, día de la semana y ventana de los aires). MC, el modelo con clima, nunca entra en la
  selección; solo reproduce la evaluación del clima.
- **Matriz con metadatos (sesión 14).** `reports/matriz_modelos.csv` guarda con qué se evaluó:
  fin del periodo de selección, modelos habilitados, `usar_clima`, ventana inicial, horizonte,
  huella del dataset y commit. Si `config.yaml` o el dataset cambian después de generarla, el
  flujo se **detiene** con un error (`MatrizIncompatible`) en lugar de usarla; se resuelve
  regenerándola con el flujo completo (`uv run python -m oe3`).
- **Plazo.** La recolección continúa después del ensayo; el análisis definitivo tiene como fecha
  de corte el **10 dic 2026** (`potencia.fecha_corte`).

## 1. Nueva exportación de los datos y registro en `data/raw`

1. En Grafana (Explore), exporte la tabla de mediciones de **meter_id 1 y 2** con el rango
   **2026-11-06 00:00 a 2026-11-22 06:00 hora local** (el fin del día operativo del 21 nov; si
   exporta más, el reporte incluirá también esos días). Descargue el CSV.
2. Cópielo sin cambios a `data/raw/` (no lo renombre ni lo abra con Excel).
3. Calcule su sha256 y su número de filas. La exportación del 19 nov trae `measured_at` y
   `received_at` como texto en hora local (no en ms UTC); el lector lo detecta y, si el texto no
   trae zona, lo interpreta en la hora del sitio (`America/Bogota`). Por eso el comando le pasa
   la zona:

   ```
   uv run python -c "from oe3.extract import sha256, leer_exportacion_grafana as leer; f='data/raw/NOMBRE.csv'; d=leer(f,'America/Bogota'); print(sha256(f), len(d), d.index.min(), d.index.max())"
   ```

   Compruebe que el rango impreso (en UTC) va del 6 nov a las ~22:00 UTC al 22 nov a las
   ~11:00 UTC. Si sale corrido 5 horas, la exportación no estaba en hora local: avise antes de
   seguir.

4. Agregue una fila al final de `data/raw/MANIFEST.csv` (el flujo usa la **última** fila con
   origen `grafana-export`):

   ```
   NOMBRE.csv,<sha256>,grafana-export,<fecha y hora de la exportación con zona, p. ej. 2026-11-22T19:30:00-05:00>,<filas>,"meter_id 1 y 2; 2026-11-06 a 2026-11-22 06:00 hora local"
   ```

5. Revise los huecos de ARMSTRONG-001 mayores de 5 minutos y registre en `eventos.csv` los que
   tengan causa conocida (corte de energía, mantenimiento, cambio de configuración), con acción
   `marcar`:

   ```
   uv run python -c "from oe3 import extract, config; c=config.cargar_config(); l=extract.filtrar_medidor(extract.leer_crudos(c),'ARMSTRONG-001'); d=l.index.to_series().diff(); print(d[d>'5min'])"
   ```

   Candidatos de la bitácora reconstruida el 19 nov (hora local → UTC). Confírmelos contra la
   salida del comando anterior antes de agregarlos; decidir si se marcan es parte del ensayo:

   | hora local | causa | fila propuesta para `eventos.csv` |
   |---|---|---|
   | 14 nov 11:16–12:56 | desconexiones del broker con −43 dBm, cola llena, 27 huecos = 23 min | `2026-11-14T16:16:00Z,2026-11-14T17:56:00Z,corte_comunicacion,"Desconexiones del broker con señal de −43 dBm; cola llena, 27 huecos que suman 23 min",marcar` |
   | 15 nov 15:52–15:56 | reinicio por power_on (falta de energía), 4 min | `2026-11-15T20:52:00Z,2026-11-15T20:56:00Z,reinicio_power_on,"Reinicio por power_on; hueco de 4 min",marcar` |
   | 17 nov 13:32–14:27 | desconexión de 56 min con −47 dBm; hueco de 38 min (1 140 descartes de la cola) | `2026-11-17T18:32:00Z,2026-11-17T19:27:00Z,corte_comunicacion,"Desconexión de 56 min con señal de −47 dBm; hueco de 38 min por descarte de la cola",marcar` |

   Dos diferencias con `eventos.csv` actual: el corte del 11 nov quedó registrado de 20:25 a
   21:11 UTC y la bitácora reconstruida lo ubica de 15:24 a 16:16 hora local (20:24 a 21:16 UTC);
   y el reinicio por power_on del 13 nov de 10:19 a 10:22 hora local (2 min) no está registrado
   porque es menor de 5 min.

## 2. Nueva descarga del clima (opcional)

**Desde la sesión 12 este paso es opcional.** La línea base excluye el clima
(`modelos.usar_clima: false` en `config.yaml`; la decisión y su evidencia están en la sección 3
de `docs/protocolo.md`): los candidatos M0, M1 y M2 usan solo calendario y horario (MC, el
modelo con clima, nunca entra en la selección), sin control de rango ni disparador del clima. El flujo corre sin una descarga nueva, e incluso sin ningún
archivo de clima en `data/external`; en ese caso `reports/calidad_dataset.md` avisa de las horas
sin clima y solo la evidencia del análisis exploratorio (`reports/variables.md`: significancia
e identificabilidad del clima) queda con menos días. Haga la descarga si quiere esa evidencia
actualizada hasta el 21 nov.

Desde la sesión 10, `uv run python -m oe3.temperatura` descarga hasta el menor entre el día que
necesita el último día operativo (`datos.fin` + 1 en GMT, porque el día operativo del 21 nov
termina el 22 a las 06:00 hora local = 11:00 UTC) y ayer en UTC. Ejecutado desde el 22 nov a las
19:00 hora local (23 nov en UTC), cubre hasta el 22 nov completo:

```
uv run python -m oe3.temperatura
```

El archivo queda en `data/external` y se registra en `data/raw/MANIFEST.csv`. El flujo usa la
descarga registrada más reciente que cubra el dataset y lo indica en
`reports/calidad_dataset.md`.

## 3. Ajuste de periodos en `config.yaml`

`linea_base.entrenamiento_fin` ya está en `2026-11-17` (desde la sesión 12, para que los
reportes de main respaldaran la decisión sobre el clima). Lo único que cambia es `datos.fin`,
que hoy está en `2026-11-19` (la exportación del 19 nov):

```yaml
datos:
  fin: 2026-11-21                   # corte del pre-análisis (T42)
linea_base:
  entrenamiento_inicio: 2026-11-07
  entrenamiento_fin: 2026-11-17     # el reporte empieza el 18 nov
```

No cambie otros valores durante el ensayo. Como `datos.fin` cambia, la matriz que hay en
`reports/` deja de corresponder a la configuración: es lo esperado, el paso 5 la regenera (si
ejecuta un módulo suelto antes, por ejemplo `oe3.suficiencia`, se detendrá con
`MatrizIncompatible`). Mientras `config.yaml` no esté confirmado en Git, el commit de los
metadatos aparece con `+cambios`. Compruebe:

```
uv run pytest tests/test_config.py
```

## 4. Reinicio del registro de versiones

Archiva la v1 actual (entrenada del 7 al 17 nov con la exportación del 19 nov) para que el
flujo cree una v1 nueva con el mismo periodo y la exportación nueva (los eventos y las horas
utilizables pueden cambiar). Pide escribir `si`:

```
uv run python -m oe3.registry reiniciar --motivo "Ensayo del 21 nov: entrenamiento 7-17 nov, reporte 18-21 nov"
```

## 5. Ejecución completa

```
uv run python -m oe3
```

Debe terminar con la ruta del informe (`reports/informe_preanalisis.html`) y el protocolo
(`docs/protocolo.md`) regenerados. El paso 2 del flujo regenera `reports/matriz_modelos.csv` con
sus metadatos, y los pasos siguientes la verifican antes de usarla. Si el flujo se detiene con
`MatrizIncompatible`, lea el mensaje (dice qué metadato difiere) y vuelva a ejecutar el flujo
completo; no edite la matriz a mano.

## 6. Revisión del informe

Abra `reports/informe_preanalisis.html` (doble clic) y revise la lista de la sección 8.

## 7. Congelar el protocolo y etiquetar

```
uv run pytest
uv run ruff check src tests
git add -A
git status          # data/ no debe aparecer (salvo data/raw/MANIFEST.csv)
git commit -m "Ensayo del 21 nov: pre-análisis v1"
git tag -a preanalisis-v1 -m "Pre-análisis v1: entrenamiento 7-17 nov, reporte 18-21 nov"
git push origin main
git push origin preanalisis-v1
```

Desde la etiqueta, el protocolo (`docs/protocolo.md`), `config.yaml`, el registro de crudos y
el de versiones quedan fijos: cualquier cambio posterior es una versión nueva del análisis.

## 8. Qué revisar en el informe antes de etiquetar

- [ ] **No es una prueba del flujo:** ningún reporte dice "Corrida de prueba del flujo"
  (`reports/matriz_modelos.md`, `reports/residuos.md`).
- [ ] **Datos:** el rango llega al 22 nov 06:00 hora local; las horas por marca y los atípicos
  son razonables; los huecos nuevos están en `eventos.csv`. El aviso de "horas sin clima" no
  bloquea (la línea base no usa clima); si hizo la descarga del paso 2, "Clima tomado de …" es
  la descarga nueva.
- [ ] **Suficiencia:** días utilizables por tipo y por día de la semana hasta el 17 nov (debe
  haber finde, y el festivo del 16 cuenta como domingo), número de pliegues (6 si no se pierden
  días) y modelos admitidos (M0, M1 y M2).
- [ ] **Matriz y selección:** número de pliegues, candidatos M0, M1 y M2 (MC no aparece), modelo
  elegido y explicación (debe decir que la línea base excluye el clima); diagnóstico de residuos
  (rho1, DW) y curva de aprendizaje.
- [ ] **Metadatos de la matriz:** la sección "Metadatos" de `reports/matriz_modelos.md` dice fin
  del periodo de selección 2026-11-17, modelos M0,M1,M2, usar_clima false, ventana inicial 5 y
  horizonte 1.
- [ ] **Día de la semana:** el informe (Descriptores) muestra la energía diaria por día de la
  semana y su diferencia con el promedio de su tipo.
- [ ] **Clima como evidencia:** `reports/variables.md` sigue mostrando la significancia y la
  identificabilidad de temp_c y punto_rocio_c; el disparador "fuera de rango" aparece como
  desactivado.
- [ ] **Versión:** `reports/versiones_lb.csv` tiene una v1 nueva, vigente, con entrenamiento
  2026-11-07 a 2026-11-17, el modelo seleccionado, el origen de sigma y `matriz_seleccion` =
  `reports/matriz_modelos.csv`; el registro anterior está en `reports/archivo/`.
- [ ] **Línea base:** el periodo de reporte va del 18 al 21 nov (96 horas si los cuatro días
  están completos); horas sin predicción = 0; banda y CUSUM.
- [ ] **Disparadores:** alertas y episodios; si hay un episodio abierto, investigue la causa
  antes de etiquetar y regístrela en `eventos.csv` si corresponde.
- [ ] **Detección y potencia:** origen de sigma y avisos de estimación provisional.
- [ ] **Protocolo:** `docs/protocolo.md` regenerado con los valores del ensayo; revise los
  parámetros "por justificar" y decida si se justifican antes de etiquetar o se declaran como
  limitación.
- [ ] **Pruebas:** `uv run pytest` y `uv run ruff check src tests` sin errores.

## 9. Después del ensayo: proponer una versión nueva

Con más días de datos, una versión nueva solo entra con:

```
uv run python -m oe3.registry proponer --hasta AAAA-MM-DD --motivo "texto" --simular
uv run python -m oe3.registry proponer --hasta AAAA-MM-DD --motivo "texto"
```

`proponer` repite la validación por origen móvil de M0, M1 y M2 con los días hasta la fecha
indicada (misma ventana inicial, mismo horizonte y misma rejilla de M2), elige el modelo con esa
matriz y la guarda como `reports/matriz_modelos_hasta_<fecha>.csv`, con sus metadatos;
`reports/matriz_modelos.csv` (la del ensayo) no se lee ni se modifica. Después entrena la
candidata y la compara con la vigente en los días añadidos. La versión candidata registra en
`matriz_seleccion` qué matriz se usó. Con `--simular` no escribe nada.
