"""Variables de calendario, horario y clima (T15).

Único lugar del proyecto donde se convierte de UTC a la hora local del sitio.
"""

from datetime import time

import holidays
import numpy as np
import pandas as pd

from oe3.config import ruta_datos

# Nombres de las variables de Open-Meteo (config clima.variables) → columnas del dataset.
VARIABLES_CLIMA = {"temperature_2m": "temp_c", "dew_point_2m": "punto_rocio_c"}


def _minutos(hhmm: str) -> int:
    t = time.fromisoformat(hhmm)
    return t.hour * 60 + t.minute


def dia_operativo(ts_local: pd.Series, inicio: str) -> pd.Series:
    """Fecha del día operativo: un día empieza a la hora ``inicio`` (p. ej. "06:00") y la
    madrugada pertenece al día en que empezó la noche."""
    return (ts_local - pd.Timedelta(minutes=_minutos(inicio))).dt.date


def es_festivo(dias: pd.Series) -> pd.Series:
    """True si la fecha es festivo de Colombia."""
    anios = sorted({d.year for d in dias})
    festivos = holidays.Colombia(years=anios)
    return dias.map(lambda d: d in festivos).astype(bool)


def tipo_dia(dias: pd.Series) -> pd.Series:
    """"laborable" (lunes a viernes) o "finde" (sábado, domingo o festivo de Colombia)."""
    finde = dias.map(lambda d: d.weekday() >= 5).astype(bool) | es_festivo(dias)
    return pd.Series(np.where(finde, "finde", "laborable"), index=dias.index)


def en_franja(minuto: int, inicio: str, fin: str) -> bool:
    """True si el minuto del día está en [inicio, fin); si fin <= inicio la franja cruza la
    medianoche (p. ej. 20:00–03:00)."""
    a, b = _minutos(inicio), _minutos(fin)
    return a <= minuto < b if a < b else (minuto >= a or minuto < b)


def en_ventana(hora_local, tipo: str, horario: dict) -> bool:
    """True si la hora local (datetime/time) cae en alguna franja del horario de su tipo de día."""
    minuto = hora_local.hour * 60 + hora_local.minute
    return any(en_franja(minuto, ini, fin) for ini, fin in horario[tipo].values())


def agregar_calendario(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """ts_local, dia_operativo, festivo, tipo_dia, hora y ventana_aires para un índice horario UTC.

    El tipo de día se evalúa sobre el día operativo (las 02:00 del sábado son del viernes), y la
    ventana de los aires usa el horario de ese tipo de día con la hora local de inicio de la fila.
    """
    out = df.copy()
    ts_local = pd.Series(df.index.tz_convert(cfg["sitio"]["zona_horaria"]), index=df.index)
    out["ts_local"] = ts_local
    out["dia_operativo"] = dia_operativo(ts_local, cfg["sitio"]["inicio_dia_operativo"])
    out["festivo"] = es_festivo(out["dia_operativo"])
    out["tipo_dia"] = tipo_dia(out["dia_operativo"])
    out["hora"] = ts_local.dt.hour
    out["ventana_aires"] = [
        en_ventana(t, tipo, cfg["horario"]) for t, tipo in zip(ts_local, out["tipo_dia"])
    ]
    return out


def cargar_clima(cfg: dict) -> pd.DataFrame | None:
    """Clima horario de data/external (producido por T07), o None si aún no existe.

    Se espera un archivo ``clima*.parquet`` o ``clima*.csv`` con una columna ``time`` en UTC y las
    variables de config clima.variables.
    """
    carpeta = ruta_datos(cfg, "externos")
    archivos = sorted(carpeta.glob("clima*.parquet")) + sorted(carpeta.glob("clima*.csv"))
    if not archivos:
        return None
    ruta = archivos[-1]
    clima = pd.read_parquet(ruta) if ruta.suffix == ".parquet" else pd.read_csv(ruta)
    clima.index = pd.DatetimeIndex(pd.to_datetime(clima.pop("time"), utc=True), name="time")
    return clima


def unir_clima(df: pd.DataFrame, clima: pd.DataFrame | None) -> pd.DataFrame:
    """Une temp_c y punto_rocio_c al dataset horario.

    Open-Meteo da valores instantáneos en cada hora en punto; para la hora [h, h+1) se usa el
    promedio de los valores en h y h+1. Sin clima, las columnas quedan vacías (NaN).
    """
    out = df.copy()
    for col in VARIABLES_CLIMA.values():
        out[col] = np.nan
    if clima is None:
        return out
    instantaneo = clima.rename(columns=VARIABLES_CLIMA)[list(VARIABLES_CLIMA.values())]
    instantaneo = instantaneo[~instantaneo.index.duplicated()].sort_index()
    h = instantaneo.reindex(df.index)
    h1 = instantaneo.reindex(df.index + pd.Timedelta(hours=1))
    for col in VARIABLES_CLIMA.values():
        out[col] = (h[col].to_numpy() + h1[col].to_numpy()) / 2
    return out

