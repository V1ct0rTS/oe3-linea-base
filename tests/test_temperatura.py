"""Lectura del CSV de Open-Meteo (T07) con archivos sintéticos del mismo formato."""

from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from oe3 import temperatura

ENCABEZADO = ("time,temperature_2m (°C),relative_humidity_2m (%),apparent_temperature (°C),"
              "dew_point_2m (°C)")


def _csv(ruta, offset_s=0, zona="GMT", encabezado=ENCABEZADO):
    ruta.write_text(
        "latitude,longitude,elevation,utc_offset_seconds,timezone,timezone_abbreviation\n"
        f"11.001758,-74.76065,24.0,{offset_s},{zona},{zona}\n"
        "\n"
        f"{encabezado}\n"
        "2026-11-06T00:00,27.1,89,33.0,25.1\n"
        "2026-11-06T01:00,26.8,90,32.5,24.9\n"
        "2026-11-06T02:00,26.5,92,32.1,25.0\n",
        encoding="utf-8",
    )
    return ruta


def test_leer_clima_gmt(tmp_path):
    c = temperatura.leer_clima(_csv(tmp_path / "om.csv"))
    assert list(c.columns) == ["temp_c", "hr_pct", "temp_aparente_c", "punto_rocio_c"]
    assert str(c.index.tz) == "UTC"
    assert c.index[0] == pd.Timestamp("2026-11-06 00:00", tz="UTC")
    assert (c.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    assert c["temp_c"].tolist() == [27.1, 26.8, 26.5]
    assert c["hr_pct"].iloc[2] == 92.0
    assert c["punto_rocio_c"].iloc[1] == 24.9


def test_leer_clima_convierte_hora_local_a_utc(tmp_path):
    c = temperatura.leer_clima(_csv(tmp_path / "om.csv", offset_s=-18000, zona="America/Bogota"))
    assert c.index[0] == pd.Timestamp("2026-11-06 05:00", tz="UTC")


def test_leer_clima_falla_si_falta_una_variable(tmp_path):
    ruta = _csv(tmp_path / "om.csv", encabezado=ENCABEZADO.replace("dew_point_2m", "otra"))
    with pytest.raises(ValueError, match="dew_point_2m"):
        temperatura.leer_clima(ruta)



# ------------------------------------------------------- descarga (sin internet: requests simulado)

CSV_API = (
    "latitude,longitude,elevation,utc_offset_seconds,timezone,timezone_abbreviation\n"
    "11.001758,-74.76065,24.0,0,GMT,GMT\n"
    "\n"
    f"{ENCABEZADO}\n"
    "2026-11-06T00:00,27.1,89,33.0,25.1\n"
    "2026-11-06T01:00,26.8,90,32.5,24.9\n"
).encode()


class _Respuesta:
    def __init__(self, contenido):
        self.content = contenido

    def raise_for_status(self):
        pass


def _cfg_descarga(tmp_path):
    crudos, externos = tmp_path / "raw", tmp_path / "external"
    crudos.mkdir()
    (crudos / "MANIFEST.csv").write_text(
        "archivo,sha256,origen,fecha_extraccion,filas,notas\n", encoding="utf-8")
    return {
        "sitio": {"latitud": 10.9818, "longitud": -74.7853},
        "datos": {"crudos": str(crudos), "externos": str(externos),
                  "fin": date(2026, 11, 21)},
        "clima": {"inicio": date(2026, 11, 6), "zona_horaria_descarga": "GMT",
                  "variables": ["temperature_2m", "relative_humidity_2m",
                                "apparent_temperature", "dew_point_2m"]},
    }


@pytest.fixture
def descarga(tmp_path, monkeypatch):
    urls = []

    def get_simulado(url, timeout=None):
        urls.append(url)
        return _Respuesta(CSV_API)

    monkeypatch.setattr(temperatura.requests, "get", get_simulado)
    cfg = _cfg_descarga(tmp_path)
    ruta = temperatura.descargar_clima(cfg, ahora=pd.Timestamp("2026-11-13 19:59:48", tz="UTC"))
    return cfg, ruta, urls


def test_url_toma_coordenadas_variables_zona_y_formato_de_config(descarga):
    _, _, urls = descarga
    assert len(urls) == 1
    consulta = parse_qs(urlparse(urls[0]).query)
    assert urls[0].startswith("https://api.open-meteo.com/v1/forecast?")
    assert consulta["latitude"] == ["10.9818"]
    assert consulta["longitude"] == ["-74.7853"]
    assert consulta["hourly"] == [
        "temperature_2m,relative_humidity_2m,apparent_temperature,dew_point_2m"]
    assert consulta["timezone"] == ["GMT"]
    assert consulta["format"] == ["csv"]
    # por defecto: desde clima.inicio hasta ayer (12 nov), porque ayer < datos.fin
    assert consulta["start_date"] == ["2026-11-06"]
    assert consulta["end_date"] == ["2026-11-12"]


def test_fin_por_defecto_cubre_el_ultimo_dia_operativo_completo():
    # Sesión 10: el día operativo del 21 nov termina el 22 a las 06:00 hora local (11:00 UTC);
    # la descarga en GMT debe llegar al 22 nov, pero no más allá.
    cfg = {"sitio": {"zona_horaria": "America/Bogota", "inicio_dia_operativo": "06:00"},
           "clima": {"inicio": date(2026, 11, 6), "zona_horaria_descarga": "GMT"},
           "datos": {"fin": date(2026, 11, 21)}}
    assert temperatura.fin_necesario(cfg) == date(2026, 11, 22)
    assert temperatura.rango_por_defecto(cfg, date(2026, 12, 5)) == (
        date(2026, 11, 6), date(2026, 11, 22))
    # el 22 nov a las 19:00 hora local ya es 23 nov en UTC: ayer = 22 nov, se descarga completo
    assert temperatura.rango_por_defecto(cfg, date(2026, 11, 23))[1] == date(2026, 11, 22)
    # antes de eso solo se descarga hasta ayer (sin pronósticos)
    assert temperatura.rango_por_defecto(cfg, date(2026, 11, 22))[1] == date(2026, 11, 21)


def test_archivo_guardado_sin_cambios_y_registrado_con_su_hash(descarga):
    from oe3.extract import sha256

    cfg, ruta, urls = descarga
    assert ruta.read_bytes() == CSV_API
    assert ruta.name == "open-meteo_2026-11-06_2026-11-12_descarga-20261113T195948Z.csv"
    manifiesto = pd.read_csv(Path(cfg["datos"]["crudos"]) / "MANIFEST.csv")
    fila = manifiesto.iloc[-1]
    assert fila["archivo"] == f"../external/{ruta.name}"
    assert fila["sha256"] == sha256(ruta)
    assert fila["origen"] == "open-meteo-api"
    assert fila["filas"] == 2
    assert urls[0] in fila["notas"]


def test_leer_clima_lee_el_archivo_descargado(descarga):
    _, ruta, _ = descarga
    c = temperatura.leer_clima(ruta)
    assert c["temp_c"].tolist() == [27.1, 26.8]
    assert c.index[0] == pd.Timestamp("2026-11-06 00:00", tz="UTC")


def test_respuesta_con_formato_invalido_no_se_guarda_ni_registra(tmp_path, monkeypatch):
    monkeypatch.setattr(temperatura.requests, "get",
                        lambda url, timeout=None: _Respuesta(b'{"error": true}'))
    cfg = _cfg_descarga(tmp_path)
    with pytest.raises(Exception):  # noqa: B017 - cualquier error de lectura sirve
        temperatura.descargar_clima(cfg, ahora=pd.Timestamp("2026-11-13", tz="UTC"))
    assert not list(Path(cfg["datos"]["externos"]).glob("*.csv"))
    assert len(pd.read_csv(Path(cfg["datos"]["crudos"]) / "MANIFEST.csv")) == 0
