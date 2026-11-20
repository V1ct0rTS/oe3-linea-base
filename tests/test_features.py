"""Calendario, ventana de los aires y clima (T15)."""

from datetime import date, time

import numpy as np
import pandas as pd
import pytest
from sinteticos import cfg

from oe3 import features

HORARIO = cfg()["horario"]


def _calendario(*locales):
    """Filas horarias cuyo inicio local es cada una de las horas dadas (America/Bogota)."""
    idx = pd.DatetimeIndex(
        [pd.Timestamp(s, tz="America/Bogota").tz_convert("UTC") for s in locales], name="hora_utc")
    return features.agregar_calendario(pd.DataFrame(index=idx), cfg())


def test_madrugada_pertenece_al_dia_operativo_anterior():
    c = _calendario("2026-11-14 02:00", "2026-11-16 02:00", "2026-11-14 06:00")
    # 02:00 del sábado 14 → viernes 13 (laborable); 02:00 del lunes 16 → domingo 15 (no_laborable)
    assert c["dia_operativo"].tolist() == [date(2026, 11, 13), date(2026, 11, 15),
                                           date(2026, 11, 14)]
    assert c["tipo_dia"].tolist() == ["laborable", "no_laborable", "no_laborable"]
    assert c["hora"].tolist() == [2, 2, 6]


def test_16_nov_2026_es_festivo_y_no_laborable():
    c = _calendario("2026-11-16 10:00", "2026-11-17 10:00")
    assert c["festivo"].tolist() == [True, False]
    assert c["tipo_dia"].tolist() == ["no_laborable", "laborable"]


@pytest.mark.parametrize("hora,tipo,esperado", [
    (time(23, 0), "laborable", True),
    (time(4, 0), "laborable", False),
    (time(4, 0), "no_laborable", True),
    (time(12, 30), "laborable", True),
    (time(3, 0), "laborable", False),   # el fin de la franja es abierto
    (time(20, 0), "laborable", True),
    (time(15, 0), "no_laborable", False),
])
def test_ventana_aires(hora, tipo, esperado):
    assert features.en_ventana(hora, tipo, HORARIO) is esperado


def test_ventana_en_el_dataset_usa_el_tipo_del_dia_operativo():
    # 04:00 del sábado 14: día operativo viernes (laborable) → fuera de la ventana (termina 03:00)
    # 04:00 del domingo 15: día operativo sábado (no_laborable) → dentro (termina 05:00)
    c = _calendario("2026-11-14 04:00", "2026-11-15 04:00", "2026-11-13 23:00")
    assert c["ventana_aires"].tolist() == [False, True, True]


def test_unir_clima_promedia_h_y_h_mas_1():
    idx = pd.date_range("2026-11-10 00:00", periods=3, freq="h", tz="UTC", name="hora_utc")
    clima = pd.DataFrame(
        {"temperature_2m": [20.0, 22.0, 24.0, 26.0], "dew_point_2m": [15.0, 15.0, 17.0, 19.0]},
        index=pd.date_range("2026-11-10 00:00", periods=4, freq="h", tz="UTC"))
    out = features.unir_clima(pd.DataFrame(index=idx), clima)
    assert out["temp_c"].tolist() == [21.0, 23.0, 25.0]
    assert out["punto_rocio_c"].tolist() == [15.0, 16.0, 18.0]


def test_unir_clima_sin_dato_en_h_mas_1_deja_vacio():
    idx = pd.date_range("2026-11-10 00:00", periods=2, freq="h", tz="UTC")
    clima = pd.DataFrame({"temperature_2m": [20.0, 22.0], "dew_point_2m": [15.0, 15.0]},
                         index=pd.date_range("2026-11-10 00:00", periods=2, freq="h", tz="UTC"))
    out = features.unir_clima(pd.DataFrame(index=idx), clima)
    assert out["temp_c"].iloc[0] == 21.0 and np.isnan(out["temp_c"].iloc[1])


def test_unir_clima_sin_descarga_deja_columnas_vacias():
    idx = pd.date_range("2026-11-10 00:00", periods=2, freq="h", tz="UTC")
    out = features.unir_clima(pd.DataFrame(index=idx), None)
    assert out[["temp_c", "punto_rocio_c"]].isna().all().all()


# ---------------------------------------------------------------- cargar_clima desde MANIFEST.csv

CSV_OPEN_METEO = (
    "latitude,longitude,elevation,utc_offset_seconds,timezone,timezone_abbreviation\n"
    "11.001758,-74.76065,24.0,0,GMT,GMT\n"
    "\n"
    "time,temperature_2m (°C),relative_humidity_2m (%),apparent_temperature (°C),"
    "dew_point_2m (°C)\n"
    "2026-11-10T00:00,20.0,89,33.0,15.0\n"
    "2026-11-10T01:00,22.0,90,32.5,17.0\n"
    "2026-11-10T02:00,24.0,92,32.1,19.0\n"
)


def _cfg_clima(tmp_path, registrar=True, hash_=None):
    from oe3.extract import sha256

    crudos, externos = tmp_path / "raw", tmp_path / "external"
    crudos.mkdir()
    externos.mkdir()
    (externos / "om (2).csv").write_text(CSV_OPEN_METEO, encoding="utf-8")
    filas = "archivo,sha256,origen,fecha_extraccion,filas,notas\nexp.csv,abc,grafana-export,x,1,\n"
    if registrar:
        h = hash_ or sha256(externos / "om (2).csv")
        filas += f"../external/om (2).csv,{h},open-meteo-manual,x,3,\n"
    (crudos / "MANIFEST.csv").write_text(filas, encoding="utf-8")
    return {"datos": {"crudos": str(crudos), "externos": str(externos)}}


def test_cargar_clima_lee_el_registro_de_open_meteo(tmp_path):
    clima = features.cargar_clima(_cfg_clima(tmp_path))
    assert clima["temp_c"].tolist() == [20.0, 22.0, 24.0]
    assert clima.index[0] == pd.Timestamp("2026-11-10 00:00", tz="UTC")


def test_cargar_clima_sin_registro_devuelve_none(tmp_path):
    assert features.cargar_clima(_cfg_clima(tmp_path, registrar=False)) is None


def test_cargar_clima_verifica_el_hash(tmp_path):
    with pytest.raises(ValueError, match="hash"):
        features.cargar_clima(_cfg_clima(tmp_path, hash_="0" * 64))


def test_clima_cargado_se_une_al_dataset(tmp_path):
    from sinteticos import lecturas, sin_eventos

    from oe3 import clean
    from oe3.temperatura import leer_clima

    ruta = tmp_path / "om.csv"
    ruta.write_text(CSV_OPEN_METEO, encoding="utf-8")
    ds, avisos = clean.construir_dataset(cfg(), crudos=lecturas(horas=3), eventos=sin_eventos(),
                                         clima=leer_clima(ruta))
    # [00,01) y [01,02) tienen h y h+1; [02,03) no tiene el valor de las 03:00
    assert ds["temp_c"].tolist()[:2] == [21.0, 23.0]
    assert ds["punto_rocio_c"].tolist()[:2] == [16.0, 18.0]
    assert np.isnan(ds["temp_c"].iloc[2])
    assert any("1 horas sin clima" in a for a in avisos)


def _registrar_clima(tmp_path, nombre, csv_texto, fecha):
    from oe3.extract import sha256

    ruta = tmp_path / "external" / nombre
    ruta.write_text(csv_texto, encoding="utf-8")
    with open(tmp_path / "raw" / "MANIFEST.csv", "a", encoding="utf-8") as f:
        f.write(f"../external/{nombre},{sha256(ruta)},open-meteo-api,{fecha},1,\n")


def test_cargar_clima_usa_la_descarga_mas_reciente_que_cubre_el_dataset(tmp_path):
    c = _cfg_clima(tmp_path)  # registra om (2).csv: 10 nov 00:00 a 02:00, fecha "x"
    corto = CSV_OPEN_METEO.rsplit("\n", 2)[0] + "\n"  # sin la fila de las 02:00
    _registrar_clima(tmp_path, "nuevo_corto.csv", corto, "2026-11-14T00:00:00Z")
    _registrar_clima(tmp_path, "viejo.csv", CSV_OPEN_METEO, "2026-11-13T10:00:00-05:00")
    horas = pd.date_range("2026-11-10 00:00", periods=2, freq="h", tz="UTC")

    # sin rango: la más reciente
    assert features.cargar_clima(c).attrs["archivo"] == "nuevo_corto.csv"
    # el dataset necesita 00:00, 01:00 y 02:00: la más reciente no llega, se usa la siguiente
    clima = features.cargar_clima(c, horas)
    assert clima.attrs["archivo"] == "viejo.csv"
    assert "aviso" not in clima.attrs
    # si ninguna cubre, usa la más reciente y lo avisa
    lejos = pd.date_range("2026-11-20 00:00", periods=2, freq="h", tz="UTC")
    clima = features.cargar_clima(c, lejos)
    assert clima.attrs["archivo"] == "nuevo_corto.csv"
    assert "Ninguna descarga" in clima.attrs["aviso"]


def test_etiqueta_tipo_dia_larga_corta_y_desconocida():
    # sesión 17: el valor es no_laborable; la etiqueta de figuras y reportes, «No laborable»
    assert features.etiqueta_tipo_dia("no_laborable") == "No laborable (sábado, domingo y festivo)"
    assert features.etiqueta_tipo_dia("no_laborable", corta=True) == "No laborable"
    assert features.etiqueta_tipo_dia("laborable") == "Laborable (lunes a viernes)"
    assert features.etiqueta_tipo_dia("otro") == "otro"
