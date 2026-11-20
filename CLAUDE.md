# Contexto del proyecto para Claude Code

## Qué es

Repositorio del OE3 de la tesis de Victor: Armstrong Platform, un sistema de adquisición de datos
energéticos (IIoT) con análisis dinámico. Este repositorio es el componente analítico: preparar las
series, comparar modelos de línea base, implementar la línea base dinámica, calcular EnPI y aplicar
criterios de revisión de la línea base (ISO 50006, ASHRAE Guideline 14).

El foco es que el procedimiento sea reproducible y se integre al sistema, no una caracterización
energética exhaustiva del sitio.

## Datos

- ARMSTRONG-001 (ESP32 + PZEM-004T) mide el tablero completo del sitio: solo dos conductores, A y C
  (la fase B está deshabilitada). Factores de corriente aplicados en el firmware: A 1,02 y C 1,022.
- El PZEM-004T se satura por encima de 100 A (picos del mediodía laborable).
- SHELLY-001 (Shelly Pro 3EM) mide los mismos conductores: su canal C es válido; su canal B mide
  ≈ +7,8 % y no se usa como fuente. Se compara por conductor: PZEM A = Shelly B, PZEM C = Shelly C.
- Exportaciones de Grafana: el formato varía entre exportaciones y el lector
  (`extract.leer_exportacion_grafana`) lo detecta: UTF-16 con tabulaciones o UTF-8 con comas;
  `measured_at` en milisegundos UTC o como texto en hora local (`America/Bogota`), como en la
  exportación del 19 nov. Datos del equipo en JSON en `extra_values`; meter_id 1 = ARMSTRONG-001,
  meter_id 2 = SHELLY-001.
- Uso significativo: aires acondicionados convencionales de 24 000 BTU/h a 220 V; cinco de habitaciones
  con horario establecido (ver `config.yaml`) y uno de gimnasio de uso esporádico.

## Convenciones

- Datos guardados en UTC; conversión a `America/Bogota` en un solo lugar (`features.py`).
- Día operativo de 06:00 a 06:00: la madrugada pertenece al día en que empezó la noche.
- Tipo de día: laborable (lunes a viernes) o no laborable (`no_laborable`: sábado, domingo y festivos de Colombia).
- `data/raw` no se modifica nunca. Los problemas se marcan en el dataset depurado, no se borran;
  las exclusiones son reglas en `eventos.csv` o `config.yaml`.
- Ningún parámetro que dependa de los datos va fijo en el código: va en `config.yaml`.
- La línea base solo usa entradas exógenas (calendario, horario establecido, clima): nada de rezagos
  del consumo ni variables eléctricas del mismo medidor.

## Comandos

```
uv sync                      # entorno con las versiones de uv.lock
uv run pytest                # pruebas
uv run ruff check src tests  # estilo
uv add <paquete>             # nueva dependencia (actualiza pyproject.toml y uv.lock)
```

## Cómo trabajar en este repositorio

- Responde y documenta en español.
- Trabaja una tarea de la ruta a la vez (IDs T01–T47; ver la tabla de módulos del README) y no
  avances a otra sin que se pida.
- Cada función nueva lleva su prueba en `tests/`. No modifiques una prueba para que pase.
- No cambies versiones de dependencias ni valores de `config.yaml` sin preguntar.
- Explica brevemente las decisiones técnicas: Victor quiere entender y poder defender el código.
