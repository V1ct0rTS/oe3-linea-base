# OE3 — Líneas base dinámicas e indicadores de desempeño energético

Componente analítico de Armstrong Platform: a partir de las mediciones del tablero de ARMSTRONG-001,
construye la línea base energética, calcula los EnPI y aplica los criterios de revisión de la línea base.

## Requisitos

- [uv](https://docs.astral.sh/uv/), que instala Python 3.13 y las dependencias con las versiones exactas de `uv.lock`.
- Git.

Instalar uv:

```powershell
# Windows (PowerShell)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh
```

## Instalación y verificación

```bash
git clone <url-del-repositorio>
cd oe3-linea-base
uv sync            # crea .venv con las versiones fijadas en uv.lock
uv run pytest      # todas las pruebas deben pasar
```

Sin uv: `python -m venv .venv`, activar el entorno, `pip install -r requirements.txt` y `pip install -e .`.
`requirements.txt` se genera desde `uv.lock` con `uv export --no-hashes --no-dev -o requirements.txt`.

Para agregar una dependencia: `uv add <paquete>` (actualiza `pyproject.toml` y `uv.lock`; ambos se versionan).

## Estructura

```
config.yaml          parámetros del análisis (fechas, horarios, umbrales, validación)
eventos.csv          bitácora de eventos; toda exclusión sale de aquí (T09)
data/raw/            datos crudos congelados; nunca se modifican ni se versionan
data/raw/MANIFEST.csv  registro de cada archivo crudo con su hash SHA-256 (sí se versiona)
data/processed/      dataset depurado (se regenera)
data/external/       clima (Open-Meteo)
src/oe3/             código del análisis
notebooks/           exploración; la lógica definitiva va en src/oe3
reports/figuras/     figuras generadas (se regeneran)
tests/               pruebas (pytest)
```

## Módulos y tareas de la ruta

| Módulo | Tareas |
|---|---|
| `extract.py` | T05, T08 — extracción a Parquet congelado con hash |
| `temperatura.py` | T07 — clima exterior |
| `clean.py` | T10, T11, T13 — energía, rejilla regular, marcas de calidad |
| `features.py` | T15 — calendario, día operativo, ventana de los aires, clima |
| `suficiencia.py` | T24 — criterios de suficiencia |
| `evaluate.py` | T25 — validación por origen móvil |
| `models.py` | T26–T28 — M0, M1, M2 |
| `metrics.py` | T29 — CV(RMSE), NMBE |
| `diagnostics.py` | T30 — residuos |
| `baseline.py` | T34, T35 — energía esperada, CUSUM, rango de aplicabilidad |
| `enpi.py` | T36 — indicadores |
| `triggers.py` | T37 — disparadores de revisión |
| `registry.py` | T38 — versiones de la línea base |
| `entrega.py` | entrega del modelo al servidor: `entrega/modelo-v1/` (JSON, especificación y casos de prueba) |

Las funciones aún no implementadas lanzan `NotImplementedError` con la tarea pendiente.

## Convenciones

- Los datos se guardan en UTC; la conversión a `America/Bogota` se hace en un solo lugar (`features.py`).
- Día operativo de 06:00 a 06:00: la madrugada pertenece al día en que empezó la noche.
- Tipo de día: laborable (lunes a viernes) o no laborable (`no_laborable`: sábado, domingo y festivos de Colombia).
- Los datos crudos no se editan. Los problemas se marcan en el dataset depurado; las exclusiones son
  reglas escritas en `eventos.csv` o en `config.yaml`.
- Ningún parámetro que dependa de los datos va fijo en el código: va en `config.yaml`.
- Semilla fija (`proyecto.semilla`) en todo lo aleatorio.
- Notebooks: limpiar las salidas antes de hacer commit.
