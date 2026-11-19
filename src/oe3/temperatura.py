"""Clima exterior desde Open-Meteo (T07).

Formato del CSV que descarga la página de Open-Meteo:

    latitude,longitude,elevation,utc_offset_seconds,timezone,timezone_abbreviation
    11.001758,-74.76065,24.0,0,GMT,GMT
    <línea en blanco>
    time,temperature_2m (°C),relative_humidity_2m (%),apparent_temperature (°C),dew_point_2m (°C)
    2026-11-06T00:00,27.1,89,33.0,25.1

Los valores son instantáneos en cada hora en punto; ``time`` está en la zona de la consulta,
cuyo desfase respecto a UTC viene en ``utc_offset_seconds``.\n"""

import csv
import io
import os
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

from oe3.config import cargar_config, ruta_datos

URL_API = "https://api.open-meteo.com/v1/forecast"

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


def url_consulta(cfg: dict, inicio: date, fin: date) -> str:
    """URL de la API de Open-Meteo construida desde config.yaml (sitio y clima)."""
    parametros = [
        ("latitude", cfg["sitio"]["latitud"]),
        ("longitude", cfg["sitio"]["longitud"]),
        ("hourly", ",".join(cfg["clima"]["variables"])),
        ("start_date", inicio.isoformat()),
        ("end_date", fin.isoformat()),
        ("timezone", cfg["clima"]["zona_horaria_descarga"]),
        ("format", "csv"),
    ]
    return f"{URL_API}?{urlencode(parametros, safe=',')}"


def fin_necesario(cfg: dict) -> date:
    """Último día, en la zona de la descarga, que necesita el clima del último día operativo.

    El día operativo datos.fin termina al día siguiente a la hora de sitio.inicio_dia_operativo
    (06:00 hora local = 11:00 UTC en Bogotá), y el clima de una hora es el promedio de h y h+1,
    así que hace falta la hora en que termina. Con la descarga en GMT es datos.fin + 1 día.
    """
    sitio = cfg.get("sitio", {})
    zona = sitio.get("zona_horaria", "UTC")
    inicio_dia = sitio.get("inicio_dia_operativo", "00:00")
    fin_local = pd.Timestamp(f"{pd.Timestamp(cfg['datos']['fin']).date()} {inicio_dia}",
                             tz=zona) + pd.Timedelta(days=1)
    zona_descarga = cfg.get("clima", {}).get("zona_horaria_descarga", "UTC")
    return fin_local.tz_convert(zona_descarga).date()


def rango_por_defecto(cfg: dict, hoy: date) -> tuple[date, date]:
    """inicio = clima.inicio; fin = el menor entre ``fin_necesario`` (cubre el último día
    operativo completo) y ayer (UTC), para que todas las horas descargadas sean pasadas y
    ninguna sea pronóstico."""
    inicio = pd.Timestamp(cfg["clima"]["inicio"]).date()
    fin = min(fin_necesario(cfg), hoy - timedelta(days=1))
    return inicio, fin


def _registrar(manifiesto: Path, fila: list) -> None:
    """Agrega una fila a MANIFEST.csv (con las comillas que haga falta)."""
    contenido = manifiesto.read_bytes()
    with open(manifiesto, "a", encoding="utf-8", newline="") as f:
        if contenido and not contenido.endswith(b"\n"):
            f.write("\n")
        csv.writer(f, lineterminator="\n").writerow(fila)


def descargar_clima(cfg, inicio=None, fin=None, ahora=None) -> Path:
    """Descarga la serie horaria de Open-Meteo, la guarda sin modificar en data/external y la
    registra en data/raw/MANIFEST.csv (sha256, origen "open-meteo-api", URL en notas).

    ``ahora`` (UTC) solo se pasa en pruebas; define "ayer" y la fecha de descarga del nombre.
    """
    from oe3.extract import sha256

    ahora = pd.Timestamp.now(tz="UTC") if ahora is None else pd.Timestamp(ahora)
    inicio_def, fin_def = rango_por_defecto(cfg, ahora.date())
    inicio = pd.Timestamp(inicio).date() if inicio is not None else inicio_def
    fin = pd.Timestamp(fin).date() if fin is not None else fin_def
    if fin < inicio:
        raise ValueError(f"Rango vacío: {inicio} a {fin}.")

    url = url_consulta(cfg, inicio, fin)
    respuesta = requests.get(url, timeout=60)
    respuesta.raise_for_status()

    externos = ruta_datos(cfg, "externos")
    externos.mkdir(parents=True, exist_ok=True)
    ruta = externos / f"open-meteo_{inicio}_{fin}_descarga-{ahora:%Y%m%dT%H%M%SZ}.csv"
    ruta.write_bytes(respuesta.content)
    try:
        filas = len(leer_clima(ruta))  # valida el formato antes de registrar
    except Exception:
        ruta.unlink()
        raise

    crudos = ruta_datos(cfg, "crudos")
    _registrar(crudos / "MANIFEST.csv", [
        Path(os.path.relpath(ruta, crudos)).as_posix(), sha256(ruta), "open-meteo-api",
        ahora.strftime("%Y-%m-%dT%H:%M:%SZ"), filas,
        f"{inicio} a {fin} (GMT). URL de la consulta: {url}",
    ])
    return ruta


def main():
    ruta = descargar_clima(cargar_config())
    clima = leer_clima(ruta)
    print(f"Clima: {ruta} ({len(clima)} horas, {clima.index[0]} a {clima.index[-1]})")


if __name__ == "__main__":
    main()
