"""Lectura del CSV de Open-Meteo (T07) con archivos sintéticos del mismo formato."""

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


def test_descargar_clima_sigue_pendiente():
    with pytest.raises(NotImplementedError):
        temperatura.descargar_clima({})
