# Guía del análisis final (ensayo adelantado al 20 de noviembre de 2026)

**Cambio de plan (20 nov 2026).** El ensayo previsto para el 21 nov se adelantó al **20 nov** y es
el **análisis final** del OE3: no habrá análisis definitivo en diciembre. El archivo conserva su
nombre (`ensayo_21nov.md`) porque el protocolo y el código lo citan.

Entrenamiento del **7 al 17 nov** (incluye dos fines de semana, 7–8 y 14–15 nov, y el festivo del
lunes 16) y reporte del **18 al 19 nov** (`datos.fin`, el último día operativo completo de la
exportación). Al final se congela el protocolo y se etiqueta el repositorio como **`analisis-v1`**.

Todos los comandos se ejecutan desde la raíz del repositorio (`C:\PROYECTOS\oe3-linea-base`).

## 0. Antes de empezar

- **Cuándo.** El día operativo del 19 nov termina el **20 nov a las 06:00** hora local; la
  exportación se hizo el 20 nov a las 11:35, después de esa hora.
- **Estado limpio.**

  ```
  git status          # sin cambios pendientes
  git pull
  uv sync
  uv run pytest
  uv run ruff check src tests
  ```

- **Periodo de validación.** La validación por origen móvil, la suficiencia, la regla del clima,
  la selección del modelo y la σ del CUSUM usan solo los días hasta el menor entre `datos.fin` y
  `linea_base.entrenamiento_fin` (17 nov). Los días 18–19 (reporte) no intervienen. Con
  `validacion.ventana_inicial_dias: 5` salen **6 pliegues** (pruebas del 12 al 17 nov), por
  encima de `disparadores.pliegues_min_sigma` = 5, así que σ sale fuera de muestra.
- **Periodo de reporte (sesión 16).** El reporte termina en `datos.fin`. Las horas de la
  exportación posteriores a `datos.fin` (el día operativo del 20 nov, de 06:00 a 11:00) quedan
  en el periodo `posterior`: no entran al reporte, al CUSUM ni a los disparadores.
- **Modelos (sesión 13).** Compiten M0 (perfil hora × tipo de día), M1 (M0 más un efecto
  constante por día de la semana, con suma cero dentro de cada tipo) y M2 (gradient boosting
  con hora, día de la semana y ventana de los aires). MC, el modelo con clima, nunca entra en la
  selección; solo reproduce la evaluación del clima.
- **Matriz con metadatos (sesión 14).** `reports/matriz_modelos.csv` guarda con qué se evaluó.
  Si `config.yaml` o el dataset cambian después de generarla, el flujo se **detiene** con
  `MatrizIncompatible`; se resuelve regenerándola con el flujo completo (`uv run python -m oe3`).
- **Plazo.** El análisis termina el 20 nov 2026; `potencia.fecha_corte` = 2026-11-19, así que
  el análisis de potencia cuenta los días reales y no una proyección.

## 1. Exportación de los datos y registro en `data/raw`

1. Exportación de Grafana (Explore) de **meter_id 1 y 2**, hecha el **20 nov 2026 a las 11:35**
   hora local: `Explore-data-2026-11-20 11_35_39.csv`.
2. Copiada sin cambios a `data/raw/`.
3. sha256 y filas, con `measured_at` como texto en hora local (`America/Bogota`):

   ```
   uv run python -c "from oe3.extract import sha256, leer_exportacion_grafana as leer; f='data/raw/Explore-data-2026-11-20 11_35_39.csv'; d=leer(f,'America/Bogota'); print(sha256(f), len(d), d.index.min(), d.index.max())"
   ```

   Resultado: sha256 `9613aa11…8476948`, 444 693 filas, del **6 nov 22:14:02 UTC al 20 nov
   16:33:12 UTC** (11:33 hora local): cubre el día operativo del 19 nov. meter_id 1:
   415 397 filas; meter_id 2: 29 296 filas, **sin datos nuevos desde el 13 nov 21:13 UTC** (el
   SHELLY-001 dejó de reportar; no se usa en la línea base).
4. Fila agregada al final de `data/raw/MANIFEST.csv` (el flujo usa la **última** fila con
   origen `grafana-export`).
5. Huecos de ARMSTRONG-001 mayores de 5 minutos:

   ```
   uv run python -c "from oe3 import extract, config; c=config.cargar_config(); l=extract.filtrar_medidor(extract.leer_crudos(c),'ARMSTRONG-001'); d=l.index.to_series().diff(); print(d[d>'5min'])"
   ```

   Salieron 7 (hora local): 9 nov 13:32–14:10, 11 nov 15:39–16:06, 12 nov 22:36–23:46,
   13 nov 05:53–06:02 y 17 nov 13:31–14:09; todos con causa conocida.

   **Criterio de `eventos.csv` (sesión 16).** `marcar` solo para lo que altera el consumo real
   (cortes de energía del tablero). `nota` para desconexiones, reinicios del equipo y el
   traslado del router: sus huecos ya los detectan las marcas de cobertura y de hora
   reconstruida, así que las exclusiones salen de una regla medida y no de una decisión manual.
   Los reinicios por power_on se clasificaron con el contador de energía A+C (avance en el
   intervalo frente al esperado con la potencia media de la hora anterior):

   | evento (hora local) | contador | acción |
   |---|---|---|
   | 9 nov, reinicios por configuración | — | `nota` (antes `marcar`) |
   | 11 nov 15:24–16:16, cortes de comunicación | — | `nota` (antes `marcar`); intervalo corregido a 20:24–21:16 UTC según la bitácora reconstruida |
   | 12 nov, traslado del router | — | `nota` (antes `marcar`) |
   | 12 nov 22:36–23:46, corte de energía | 0,20 frente a 15,6 kWh | `marcar` (sin cambio) |
   | 13 nov 05:53, power_on | 0,57 frente a 1,49 kWh; el SHELLY-001 también reinició | `marcar`, tipo `corte_energia` |
   | 13 nov 10:19, power_on (2 min) | 1,72 frente a 1,75 kWh | `nota` (nuevo) |
   | 14 nov 11:16–12:56, desconexiones del broker | — | `nota` (nuevo) |
   | 15 nov 15:52, power_on (4 min) | 1,02 frente a 1,41 kWh; sin SHELLY-001 para confirmar | `marcar`, tipo `corte_energia` (nuevo): con 93 % de cobertura la regla no la excluiría |
   | 17 nov 13:32–14:27, desconexión | — | `nota` (nuevo) |

## 2. Descarga del clima (no se hizo)

Opcional desde la sesión 12: la línea base excluye el clima (`modelos.usar_clima: false`; la
decisión y su evidencia están en la sección 3 de `docs/protocolo.md`). En el análisis final
**no se descargó clima nuevo**: se usó la descarga del 19 nov (6 a 18 nov GMT), y
`reports/calidad_dataset.md` avisa de las horas sin clima desde el 18 nov 23:00 UTC. Solo afecta
a la evidencia del análisis exploratorio (`reports/variables.md`) y al análisis de potencia.

## 3. Periodos en `config.yaml`

Los valores de periodo no cambiaron; solo se actualizaron el comentario de `datos.fin` y
`potencia.fecha_corte`:

```yaml
datos:
  fin: 2026-11-19                   # último día operativo completo; análisis final del 20 nov (T42)
linea_base:
  entrenamiento_inicio: 2026-11-07
  entrenamiento_fin: 2026-11-17     # periodo del ensayo; el reporte empieza el 18 nov
potencia:
  fecha_corte: 2026-11-19           # antes 2026-12-10
```

```
uv run pytest tests/test_config.py
```

## 4. Reinicio del registro de versiones

Archiva la v1 anterior (exportación del 19 nov) para que el flujo cree una v1 nueva con el
mismo periodo y la exportación del 20 nov. Pide escribir `si`:

```
uv run python -m oe3.registry reiniciar --motivo "Análisis final del 20 nov: entrenamiento 7-17 nov, reporte 18-19 nov; exportación del 20 nov y eventos reclasificados"
```

## 5. Ejecución completa

```
uv run python -m oe3
```

Termina con `reports/informe_preanalisis.html` y `docs/protocolo.md` regenerados. Resultado:
6 pliegues, M0 seleccionado, v1 creada (entrenamiento 7–17 nov), 48 horas de reporte, 0 sin
predicción, 0 alertas y 0 episodios.

## 6. Propuesta simulada hasta el 19 nov

Evalúa, sin escribir nada, si extender el entrenamiento hasta el 19 nov daría una versión mejor:

```
uv run python -m oe3.registry proponer --hasta 2026-11-19 --motivo "Análisis final: extender el entrenamiento hasta el 19 nov" --simular > reports/propuesta_simulada_hasta_2026-11-19.txt
```

No modifica `reports/versiones_lb.csv` ni `reports/matriz_modelos.csv`, ni crea
`reports/matriz_modelos_hasta_2026-11-19.csv` (comprobado con sha256 antes y después). La
salida queda en `reports/propuesta_simulada_hasta_2026-11-19.txt`.

## 7. Congelar el protocolo y etiquetar

```
uv run pytest
uv run ruff check src tests
git add -A
git status          # data/ no debe aparecer (salvo data/raw/MANIFEST.csv)
git commit -m "Análisis final del 20 nov: análisis v1"
git tag -a analisis-v1 -m "Análisis v1: entrenamiento 7-17 nov, reporte 18-19 nov"
git push origin main
git push origin analisis-v1
```

Desde la etiqueta, el protocolo (`docs/protocolo.md`), `config.yaml`, el registro de crudos y
el de versiones quedan fijos: cualquier cambio posterior es una versión nueva del análisis.

## 8. Qué revisar en el informe antes de etiquetar

- [ ] **No es una prueba del flujo:** ningún reporte dice "Corrida de prueba del flujo"
  (`reports/matriz_modelos.md`, `reports/residuos.md`).
- [ ] **Datos:** el rango llega al 20 nov 11:33 hora local; el reporte termina el 19 nov; las
  horas por marca y los atípicos son razonables; los eventos siguen el criterio del paso 1.5.
- [ ] **Suficiencia:** días utilizables por tipo y por día de la semana hasta el 17 nov (el
  festivo del 16 cuenta como domingo), 6 pliegues y modelos admitidos (M0, M1 y M2).
- [ ] **Matriz y selección:** candidatos M0, M1 y M2 (MC no aparece), modelo elegido y
  explicación; diagnóstico de residuos (rho1, DW) y curva de aprendizaje.
- [ ] **Metadatos de la matriz:** fin del periodo de selección 2026-11-17, modelos M0,M1,M2,
  usar_clima false, ventana inicial 5 y horizonte 1.
- [ ] **Versión:** `reports/versiones_lb.csv` tiene una v1 nueva, vigente, con entrenamiento
  2026-11-07 a 2026-11-17; los registros anteriores están en `reports/archivo/`.
- [ ] **Línea base:** periodo de reporte del 18 al 19 nov (48 horas); horas sin predicción = 0.
- [ ] **Disparadores:** alertas y episodios.
- [ ] **Detección y potencia:** origen de sigma; días necesarios para detectar el efecto de
  temp_c (se cita en Limitaciones).
- [ ] **Protocolo:** `docs/protocolo.md` regenerado; parámetros "por justificar" = 0.
- [ ] **Pruebas:** `uv run pytest` y `uv run ruff check src tests` sin errores.
