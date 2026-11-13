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
    # 02:00 del sábado 14 → viernes 13 (laborable); 02:00 del lunes 16 → domingo 15 (finde)
    assert c["dia_operativo"].tolist() == [date(2026, 11, 13), date(2026, 11, 15),
                                           date(2026, 11, 14)]
    assert c["tipo_dia"].tolist() == ["laborable", "finde", "finde"]
    assert c["hora"].tolist() == [2, 2, 6]


def test_16_nov_2026_es_festivo_y_finde():
    c = _calendario("2026-11-16 10:00", "2026-11-17 10:00")
    assert c["festivo"].tolist() == [True, False]
    assert c["tipo_dia"].tolist() == ["finde", "laborable"]


@pytest.mark.parametrize("hora,tipo,esperado", [
    (time(23, 0), "laborable", True),
    (time(4, 0), "laborable", False),
    (time(4, 0), "finde", True),
    (time(12, 30), "laborable", True),
    (time(3, 0), "laborable", False),   # el fin de la franja es abierto
    (time(20, 0), "laborable", True),
    (time(15, 0), "finde", False),
])
def test_ventana_aires(hora, tipo, esperado):
    assert features.en_ventana(hora, tipo, HORARIO) is esperado


def test_ventana_en_el_dataset_usa_el_tipo_del_dia_operativo():
    # 04:00 del sábado 14: día operativo viernes (laborable) → fuera de la ventana (termina 03:00)
    # 04:00 del domingo 15: día operativo sábado (finde) → dentro (termina 05:00)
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
