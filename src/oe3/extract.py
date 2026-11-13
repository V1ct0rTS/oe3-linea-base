"""Extracción de datos crudos (T05, T08).

Toda fuente de datos (exportación de Grafana hoy, API de Grafana o base de datos después) debe
entregar el mismo "formato canónico", que es lo único que conoce el resto del código:

- índice ``measured_at``: marca de tiempo en UTC (tz-aware), ordenada y sin duplicados;
- ``meter_id`` y las columnas numéricas del medidor tal como vienen (``phase_*``, ``total_*``...);
- ``uptime_s`` y ``sampling_interval_ms`` extraídas del JSON de ``extra_values``.

Formato de la exportación de Grafana: ``measured_at`` en ms UTC y datos del equipo en JSON en
``extra_values``. La codificación varía entre exportaciones (UTF-16 con tabulaciones o UTF-8 con
comas), por eso se detecta en lugar de suponerla.
meter_id 1 = ARMSTRONG-001, meter_id 2 = SHELLY-001.
"""

import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from oe3.config import ruta_datos

# Identificadores de la base de Armstrong Platform (propiedad de la fuente, no del análisis).
METER_ID = {"ARMSTRONG-001": 1, "SHELLY-001": 2}

CAMPOS_JSON = ("uptime_s", "sampling_interval_ms")


def _decodificar(contenido: bytes) -> str:
    """Texto del archivo: UTF-16 si trae BOM de UTF-16; si no, UTF-8 (con o sin BOM)."""
    if contenido[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return contenido.decode("utf-16")
    return contenido.decode("utf-8-sig")


def _json_seguro(texto) -> dict:
    """JSON de extra_values como dict; vacío si falta o está mal formado."""
    try:
        datos = json.loads(texto)
    except (TypeError, ValueError):
        return {}
    return datos if isinstance(datos, dict) else {}


def leer_exportacion_grafana(ruta) -> pd.DataFrame:
    """Lee una exportación de Grafana y la devuelve en el formato canónico (índice en UTC)."""
    texto = _decodificar(Path(ruta).read_bytes())
    encabezado = texto.split("\n", 1)[0]
    sep = "\t" if "\t" in encabezado else ","
    df = pd.read_csv(io.StringIO(texto), sep=sep)

    df.index = pd.DatetimeIndex(pd.to_datetime(df.pop("measured_at"), unit="ms", utc=True),
                                name="measured_at")
    extra = df.pop("extra_values").map(_json_seguro)
    for campo in CAMPOS_JSON:
        df[campo] = pd.to_numeric(extra.map(lambda d, c=campo: d.get(c)), errors="coerce")
    return df.sort_index(kind="stable")


def sha256(ruta) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def leer_crudos(cfg) -> pd.DataFrame:
    """Lee el crudo vigente (última exportación de Grafana en MANIFEST.csv) tras verificar su hash.

    Es el único punto de entrada de los datos crudos: cuando la fuente pase a ser la API de
    Grafana, solo cambia esta función, que debe seguir devolviendo el formato canónico.
    """
    carpeta = ruta_datos(cfg, "crudos")
    manifiesto = pd.read_csv(carpeta / "MANIFEST.csv")
    registro = manifiesto[manifiesto["origen"] == "grafana-export"].iloc[-1]
    ruta = carpeta / registro["archivo"]
    if sha256(ruta) != registro["sha256"]:
        raise ValueError(f"El hash de {ruta.name} no coincide con MANIFEST.csv: el crudo cambió.")
    return leer_exportacion_grafana(ruta)


def filtrar_medidor(df: pd.DataFrame, medidor: str) -> pd.DataFrame:
    """Lecturas de un medidor, ordenadas y sin marcas de tiempo duplicadas (se conserva la primera)."""
    sub = df[df["meter_id"] == METER_ID[medidor]].sort_index(kind="stable")
    return sub[~sub.index.duplicated(keep="first")]


def extraer_base(cfg):
    """Consulta la base (solo lectura) y guarda un Parquet congelado con su hash."""
    raise NotImplementedError("Pendiente: T05")
