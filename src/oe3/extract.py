"""Extracción de datos crudos (T05, T08).

Toda fuente de datos (exportación de Grafana hoy, API de Grafana o base de datos después) debe
entregar el mismo "formato canónico", que es lo único que conoce el resto del código:

- índice ``measured_at``: marca de tiempo en UTC (tz-aware), ordenada y sin duplicados;
- ``meter_id`` y las columnas numéricas del medidor tal como vienen (``phase_*``, ``total_*``...);
- ``uptime_s`` y ``sampling_interval_ms`` extraídas del JSON de ``extra_values``;
- ``received_at`` (si viene): hora de recepción en el servidor, también en UTC.

Formato de la exportación de Grafana: datos del equipo en JSON en ``extra_values``. Varía entre
exportaciones, por eso se detecta en lugar de suponerlo:

- codificación y separador: UTF-16 con tabulaciones o UTF-8 con comas;
- marcas de tiempo: ms desde la época en UTC (exportaciones hasta el 13 nov de 2026) o texto con
  fecha y hora (exportación del 19 nov de 2026, con ``received_at`` y ``source_message_id``). El
  texto sin zona está en la hora local del panel de Grafana, que es la del sitio
  (sitio.zona_horaria; verificado contra la página de estado del equipo); el texto con zona se
  respeta tal cual.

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


def marcas_utc(serie: pd.Series, zona_texto: str | None = None) -> pd.Series:
    """Marcas de tiempo de una exportación, en UTC.

    - Números (o texto con solo dígitos): milisegundos desde la época, en UTC.
    - Texto con zona (``Z`` o ``-05:00``): se convierte a UTC.
    - Texto sin zona: se interpreta en ``zona_texto`` (la hora local del panel de Grafana) y se
      convierte a UTC; sin ``zona_texto`` es un error, porque no se puede adivinar la zona.
    """
    numeros = pd.to_numeric(serie, errors="coerce")
    if numeros.notna().sum() == serie.notna().sum():
        return pd.to_datetime(numeros, unit="ms", utc=True)
    texto = serie.astype("string").str.strip()
    con_zona = texto.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True, na=False)
    if con_zona.all():
        return pd.to_datetime(texto, format="ISO8601", utc=True)
    if con_zona.any():
        raise ValueError("La exportación mezcla marcas de tiempo con y sin zona horaria.")
    if not zona_texto:
        raise ValueError("Las marcas de tiempo vienen como texto sin zona horaria: indique la "
                         "zona del panel de Grafana (sitio.zona_horaria).")
    locales = pd.to_datetime(texto, format="ISO8601")
    return locales.dt.tz_localize(zona_texto, ambiguous="raise",
                                  nonexistent="raise").dt.tz_convert("UTC")


def leer_exportacion_grafana(ruta, zona_texto: str | None = None) -> pd.DataFrame:
    """Lee una exportación de Grafana y la devuelve en el formato canónico (índice en UTC).

    ``zona_texto`` es la zona de las marcas de tiempo que vienen como texto sin zona (la del
    panel de Grafana); no se usa si vienen en milisegundos.
    """
    texto = _decodificar(Path(ruta).read_bytes())
    encabezado = texto.split("\n", 1)[0]
    sep = "\t" if "\t" in encabezado else ","
    df = pd.read_csv(io.StringIO(texto), sep=sep)

    df.index = pd.DatetimeIndex(marcas_utc(df.pop("measured_at"), zona_texto),
                                name="measured_at")
    if "received_at" in df:
        df["received_at"] = marcas_utc(df["received_at"], zona_texto).to_numpy()
    extra = (df.pop("extra_values").map(_json_seguro) if "extra_values" in df
             else pd.Series([{}] * len(df), index=df.index))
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
    return leer_exportacion_grafana(ruta, cfg.get("sitio", {}).get("zona_horaria"))


def filtrar_medidor(df: pd.DataFrame, medidor: str) -> pd.DataFrame:
    """Lecturas de un medidor, ordenadas y sin marcas de tiempo duplicadas (se conserva la primera)."""
    sub = df[df["meter_id"] == METER_ID[medidor]].sort_index(kind="stable")
    return sub[~sub.index.duplicated(keep="first")]


def extraer_base(cfg):
    """Consulta la base (solo lectura) y guarda un Parquet congelado con su hash."""
    raise NotImplementedError("Pendiente: T05")
