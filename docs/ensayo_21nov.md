# Guía del ensayo del 21 de noviembre de 2026

Ensayo del pre-análisis completo con datos reales: entrenamiento del **7 al 17 nov** (incluye dos
fines de semana, 7–8 y 14–15 nov, y el festivo del lunes 16) y reporte del **18 al 21 nov**. Al
final se congela el protocolo y se etiqueta el repositorio como `preanalisis-v1`.

Todos los comandos se ejecutan desde la raíz del repositorio (`C:\PROYECTOS\oe3-linea-base`).

## 0. Antes de empezar

- **Cuándo.** El día operativo del 21 nov termina el **22 nov a las 06:00** hora local. Para
  tener ese día completo y el clima de esa noche, haga el ensayo **a partir del 22 nov a las
  19:00 hora local** (00:00 UTC del 23 nov): la descarga de clima solo trae horas pasadas.
- **Estado limpio.**

  ```
  git status          # sin cambios pendientes
  git pull
  uv sync
  uv run pytest
  uv run ruff check src tests
  ```

- **Decisión pendiente: periodo de validación.** La validación por origen móvil usa los días de
  `datos.inicio` a `datos.fin`. Con `datos.fin: 2026-11-21`, la selección del modelo y la sigma
  del CUSUM usan también los días 18–21, que son el periodo de reporte. Opciones:
  - **(a) Ensayo limpio:** `datos.fin: 2026-11-17` durante el ensayo. Habrá 11 días y 4 pliegues
    (< `disparadores.pliegues_min_sigma` = 5): sigma saldrá del entrenamiento y el informe lo avisará.
  - **(b) Más pliegues:** dejar `datos.fin: 2026-11-21` (8 pliegues, sigma fuera de muestra),
    aceptando que el reporte participa en la selección y en sigma, y anotarlo en el informe.

  La separación correcta (un fin de validación distinto de `datos.fin`) requiere un cambio de
  código que no se ha hecho.

## 1. Nueva exportación de los datos y registro en `data/raw`

1. En Grafana (Explore), exporte la tabla de mediciones de **meter_id 1 y 2** con el rango
   **2026-11-06 00:00 a 2026-11-22 06:00 hora local** (el fin del día operativo del 21 nov; si
   exporta más, el reporte incluirá también esos días). Descargue el CSV.
2. Cópielo sin cambios a `data/raw/` (no lo renombre ni lo abra con Excel).
3. Calcule su sha256 y su número de filas:

   ```
   uv run python -c "from oe3.extract import sha256, leer_exportacion_grafana as leer; f='data/raw/NOMBRE.csv'; print(sha256(f), len(leer(f)))"
   ```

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

## 2. Nueva descarga del clima

`uv run python -m oe3.temperatura` descarga hasta el menor entre `datos.fin` y ayer, lo que deja
sin clima la noche del último día operativo (del 21 nov a las ~18:00 al 22 nov a las 06:00).
Use la misma función con el fin explícito (22 nov), que guarda el CSV en `data/external` y lo
registra en `data/raw/MANIFEST.csv`:

```
uv run python -c "from oe3.config import cargar_config; from oe3.temperatura import descargar_clima; print(descargar_clima(cargar_config(), fin='2026-11-22'))"
```

Haga este paso **antes** de cambiar `datos.fin` si elige la opción (a). El flujo usa la descarga
registrada más reciente que cubra el dataset y lo indica en `reports/calidad_dataset.md`.

## 3. Ajuste de periodos en `config.yaml`

```yaml
linea_base:
  entrenamiento_inicio: 2026-11-07
  entrenamiento_fin: 2026-11-17     # el reporte empieza el 18 nov
```

Y `datos.fin` según la decisión del paso 0 (`2026-11-17` o `2026-11-21`). No cambie otros
valores durante el ensayo. Compruebe:

```
uv run pytest tests/test_config.py
```

## 4. Reinicio del registro de versiones

Archiva la v1 actual (entrenada del 7 al 11 nov) para que el flujo cree una v1 nueva con el
periodo del paso 3. Pide escribir `si`:

```
uv run python -m oe3.registry reiniciar --motivo "Ensayo del 21 nov: entrenamiento 7-17 nov, reporte 18-21 nov"
```

## 5. Ejecución completa

```
uv run python -m oe3
```

Debe terminar con la ruta del informe (`reports/informe_preanalisis.html`) y el protocolo
(`docs/protocolo.md`) regenerados.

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
- [ ] **Datos:** el rango llega al 22 nov 06:00 hora local; "Clima tomado de …" es la descarga
  nueva y no hay aviso de "horas sin clima"; las horas por marca y los atípicos son razonables;
  los huecos nuevos están en `eventos.csv`.
- [ ] **Suficiencia:** días utilizables por tipo (debe haber finde y el festivo del 16), número
  de pliegues y modelos admitidos.
- [ ] **Matriz y selección:** número de pliegues, modelo elegido y explicación (incluida la regla
  del clima); diagnóstico de residuos (rho1, DW) y curva de aprendizaje.
- [ ] **Versión:** `reports/versiones_lb.csv` tiene una v1 nueva, vigente, con entrenamiento
  2026-11-07 a 2026-11-17, el modelo seleccionado y el origen de sigma; el registro anterior
  está en `reports/archivo/`.
- [ ] **Línea base:** el periodo de reporte va del 18 al 21 nov (96 horas si los cuatro días
  están completos); horas sin predicción = 0; banda y CUSUM.
- [ ] **Disparadores:** alertas y episodios; si hay un episodio abierto, investigue la causa
  antes de etiquetar y regístrela en `eventos.csv` si corresponde.
- [ ] **Detección y potencia:** origen de sigma y avisos de estimación provisional.
- [ ] **Protocolo:** `docs/protocolo.md` regenerado con los valores del ensayo; revise los
  parámetros "por justificar" y decida si se justifican antes de etiquetar o se declaran como
  limitación.
- [ ] **Pruebas:** `uv run pytest` y `uv run ruff check src tests` sin errores.
