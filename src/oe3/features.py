"""Variables de calendario, horario y clima (T15).

Único lugar del proyecto donde se convierte de UTC a la hora local del sitio.
"""

from datetime import time

import holidays
import numpy as np
import pandas as pd

from oe3.config import ruta_datos

# Nombres de las variables de Open-Meteo (config clima.variables) → columnas del dataset.
# Si el clima ya viene con los nombres del proyecto (temperatura.leer_clima), el cambio no hace nada.
VARIABLES_CLIMA = {"temperature_2m": "temp_c", "dew_point_2m": "punto_rocio_c"}


def _minutos(hhmm: str) -> int:
    t = time.fromisoformat(hhmm)
    return t.hour * 60 + t.minute


def dia_operativo(ts_local: pd.Series, inicio: str) -> pd.Series:
    """Fecha del día operativo: un día empieza a la hora ``inicio`` (p. ej. "06:00") y la
    madrugada pertenece al día en que empezó la noche."""
    return (ts_local - pd.Timedelta(minutes=_minutos(inicio))).dt.date


def anio_hasta_festivos(cfg: dict | None) -> int | None:
    """festivos.anio_hasta de config.yaml, o None si la clave no está."""
    return ((cfg or {}).get("festivos") or {}).get("anio_hasta")


def anios_festivos(dias, anio_hasta: int | None = None) -> list[int]:
    """Años de la lista de festivos: del primer año de ``dias`` a ``anio_hasta``
    (festivos.anio_hasta). Sin ``anio_hasta``, los años presentes en ``dias``. Si algún día es de
    un año posterior a ``anio_hasta``, se detiene: la lista no lo cubre y ese día se clasificaría
    mal."""
    anios = sorted({d.year for d in dias})
    if not anios:
        return []
    if anio_hasta is None:
        return anios
    if anios[-1] > anio_hasta:
        raise ValueError(f"festivos.anio_hasta = {anio_hasta} no cubre el año {anios[-1]} de los "
                         "datos: amplíe la lista de festivos en config.yaml.")
    return list(range(anios[0], int(anio_hasta) + 1))


def es_festivo(dias: pd.Series, anio_hasta: int | None = None) -> pd.Series:
    """True si la fecha es festivo de Colombia (biblioteca holidays, versión fijada en uv.lock,
    con los años de anios_festivos)."""
    festivos = holidays.Colombia(years=anios_festivos(dias, anio_hasta))
    return dias.map(lambda d: d in festivos).astype(bool)


DOMINGO = 6
LABORABLE, NO_LABORABLE = "laborable", "no_laborable"
TIPOS_DIA = (LABORABLE, NO_LABORABLE)
ETIQUETAS_TIPO_DIA = {LABORABLE: "Laborable (lunes a viernes)",
                      NO_LABORABLE: "No laborable (sábado, domingo y festivo)"}
ETIQUETAS_CORTAS_TIPO_DIA = {LABORABLE: "Laborable", NO_LABORABLE: "No laborable"}
NOMBRES_DIA_SEMANA = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado",
                      "domingo o festivo"]


def dia_semana(dias: pd.Series, anio_hasta: int | None = None) -> pd.Series:
    """Día de la semana del día operativo: 0 = lunes … 6 = domingo; un festivo de Colombia
    cuenta como domingo (6), igual que en tipo_dia. Así 5 y 6 son siempre "no_laborable" y 0–4
    "laborable"."""
    semana = dias.map(lambda d: d.weekday()).astype(int)
    return semana.where(~es_festivo(dias, anio_hasta), DOMINGO).astype(int)


def tipo_dia(dias: pd.Series, anio_hasta: int | None = None) -> pd.Series:
    """"laborable" (lunes a viernes) o "no_laborable" (sábado, domingo o festivo de Colombia)."""
    no_laborable = (dias.map(lambda d: d.weekday() >= 5).astype(bool)
                    | es_festivo(dias, anio_hasta))
    return pd.Series(np.where(no_laborable, NO_LABORABLE, LABORABLE), index=dias.index)


def etiqueta_tipo_dia(tipo: str, corta: bool = False) -> str:
    """Etiqueta de un valor de tipo_dia para figuras y reportes: "Laborable (lunes a viernes)"
    y "No laborable (sábado, domingo y festivo)", o "Laborable" y "No laborable" donde no cabe.
    Un valor desconocido se devuelve tal cual."""
    return (ETIQUETAS_CORTAS_TIPO_DIA if corta else ETIQUETAS_TIPO_DIA).get(tipo, tipo)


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
    """ts_local, dia_operativo, festivo, tipo_dia, dia_semana, hora y ventana_aires para un
    índice horario UTC.

    El tipo y el día de la semana se evalúan sobre el día operativo (las 02:00 del sábado son
    del viernes; un festivo es domingo), y la
    ventana de los aires usa el horario de ese tipo de día con la hora local de inicio de la fila.
    """
    out = df.copy()
    ts_local = pd.Series(df.index.tz_convert(cfg["sitio"]["zona_horaria"]), index=df.index)
    out["ts_local"] = ts_local
    out["dia_operativo"] = dia_operativo(ts_local, cfg["sitio"]["inicio_dia_operativo"])
    anio_hasta = anio_hasta_festivos(cfg)
    out["festivo"] = es_festivo(out["dia_operativo"], anio_hasta)
    out["tipo_dia"] = tipo_dia(out["dia_operativo"], anio_hasta)
    out["dia_semana"] = dia_semana(out["dia_operativo"], anio_hasta)
    out["hora"] = ts_local.dt.hour
    out["ventana_aires"] = [
        en_ventana(t, tipo, cfg["horario"]) for t, tipo in zip(ts_local, out["tipo_dia"])
    ]
    return out


def cargar_clima(cfg: dict, horas: pd.DatetimeIndex | None = None,
                 omitir_faltantes: bool = False) -> pd.DataFrame | None:
    """Clima horario (T07) registrado en data/raw/MANIFEST.csv, o None si no hay ninguno.

    Considera los registros cuyo origen empieza por "open-meteo" (ruta relativa a data/raw), del
    más reciente al más antiguo según fecha_extraccion. Con ``horas`` (índice horario UTC del
    dataset) elige la descarga más reciente que tenga los valores en h y h+1 de todas ellas; si
    ninguna los cubre, usa la más reciente y lo avisa. Cada archivo se verifica con su sha256
    antes de leerlo.

    Con ``omitir_faltantes`` (línea base sin clima, modelos.usar_clima = false) un archivo
    registrado que no está en disco se salta en lugar de dar error; si no queda ninguno, devuelve
    None. Un hash que no coincide sigue siendo un error: el crudo registrado cambió.

    El archivo usado queda en ``clima.attrs["archivo"]`` y, si no cubre todo, el aviso en
    ``clima.attrs["aviso"]``.
    """
    from oe3.extract import sha256
    from oe3.temperatura import leer_clima

    carpeta = ruta_datos(cfg, "crudos")
    manifiesto = carpeta / "MANIFEST.csv"
    if not manifiesto.exists():
        return None
    registros = pd.read_csv(manifiesto)
    registros = registros[registros["origen"].astype(str).str.startswith("open-meteo")]
    if registros.empty:
        return None
    fecha = pd.to_datetime(registros["fecha_extraccion"], utc=True, errors="coerce",
                           format="ISO8601")
    orden = registros.assign(_fecha=fecha, _pos=range(len(registros))).sort_values(
        ["_fecha", "_pos"], ascending=False, na_position="last")

    necesarias = None if horas is None else horas.union(horas + pd.Timedelta(hours=1))
    primero = None
    for _, registro in orden.iterrows():
        ruta = (carpeta / registro["archivo"]).resolve()
        if omitir_faltantes and not ruta.exists():
            continue
        if sha256(ruta) != registro["sha256"]:
            raise ValueError(f"El hash de {ruta.name} no coincide con MANIFEST.csv: el archivo "
                             "cambió.")
        clima = leer_clima(ruta)
        clima.attrs["archivo"] = ruta.name
        if primero is None:
            primero = clima
        if necesarias is None or necesarias.isin(clima.index).all():
            return clima
    if primero is None:
        return None
    primero.attrs["aviso"] = (f"Ninguna descarga de clima registrada cubre todo el dataset; se "
                              f"usó la más reciente ({primero.attrs['archivo']}).")
    return primero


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

