"""Clima exterior desde Open-Meteo (T07).

Formato del CSV que descarga la página de Open-Meteo:

    latitude,longitude,elevation,utc_offset_seconds,timezone,timezone_abbreviation
    11.001758,-74.76065,24.0,0,GMT,GMT
    <línea en blanco>
    time,temperature_2m (°C),relative_humidity_2m (%),apparent_temperature (°C),dew_point_2m (°C)
    2026-11-06T00:00,27.1,89,33.0,25.1

Los valores son instantáneos en cada hora en punto; ``time`` está en la zona de la consulta,
cuyo desfase respecto a UTC viene en ``utc_offset_seconds``.
"""

import io
from pathlib import Path

import pandas as pd

# Variable de Open-Meteo → columna del proyecto.
COLUMNAS_CLIMA = {
    "temperature_2m": "temp_c",
    "relative_humidity_2m": "hr_pct",
    "apparent_temperature": "temp_aparente_c",
    "dew_point_2m": "punto_rocio_c",
}


def leer_clima(ruta) -> pd.DataFrame:
    """Lee un CSV de Open-Meteo: índice horario en UTC (tz-aware) y columnas temp_c, hr_pct,
    temp_aparente_c y punto_rocio_c."""
    texto = Path(ruta).read_text(encoding="utf-8-sig")
    meta_txt, _, tabla_txt = texto.partition("\n\n")
    meta = pd.read_csv(io.StringIO(meta_txt)).iloc[0]
    tabla = pd.read_csv(io.StringIO(tabla_txt.lstrip("\n")))

    # "temperature_2m (°C)" → "temperature_2m"
    tabla.columns = [c.split(" (")[0].strip() for c in tabla.columns]
    faltan = set(COLUMNAS_CLIMA) - set(tabla.columns)
    if faltan:
        raise ValueError(f"Faltan variables en {Path(ruta).name}: {sorted(faltan)}")

    local = pd.to_datetime(tabla["time"], format="%Y-%m-%dT%H:%M")
    utc = (local - pd.Timedelta(seconds=int(meta["utc_offset_seconds"]))).dt.tz_localize("UTC")
    clima = tabla[list(COLUMNAS_CLIMA)].rename(columns=COLUMNAS_CLIMA).astype(float)
    clima.index = pd.DatetimeIndex(utc, name="hora_utc")
    if not clima.index.is_unique:
        raise ValueError(f"Horas duplicadas en {Path(ruta).name}")
    return clima.sort_index()


def descargar_clima(cfg):
    """Descarga la serie horaria y la guarda en data/external con la consulta usada."""
    raise NotImplementedError("Pendiente: T07 (automatizar la descarga antes del 21 nov)")
