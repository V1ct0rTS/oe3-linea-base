"""Festivos de Colombia hasta festivos.anio_hasta (config.yaml) en el tipo de día y en la entrega."""

import json

import pandas as pd
import pytest

from oe3 import entrega, features
from oe3.config import RAIZ, cargar_config

FESTIVOS_2027 = ["2027-01-01", "2027-03-25", "2027-03-26", "2027-07-12"]


def _horas_locales(*textos):
    """Índice horario UTC de horas dadas en hora local de Bogotá."""
    locales = pd.DatetimeIndex(pd.to_datetime(list(textos))).tz_localize("America/Bogota")
    return pd.DataFrame(index=locales.tz_convert("UTC"))


def test_config_tiene_anio_hasta():
    assert features.anio_hasta_festivos(cargar_config()) == 2027
    assert features.anio_hasta_festivos({}) is None


def test_anios_festivos_desde_el_primer_anio_de_los_datos():
    dias = [pd.Timestamp("2026-11-07").date(), pd.Timestamp("2026-11-20").date()]
    assert features.anios_festivos(dias, 2027) == [2026, 2027]
    assert features.anios_festivos(dias) == [2026]  # sin parámetro: años de los datos
    assert features.anios_festivos([], 2027) == []
    with pytest.raises(ValueError, match="anio_hasta"):
        features.anios_festivos([pd.Timestamp("2028-01-03").date()], 2027)


def test_2027_tiene_19_festivos():
    f = entrega.festivos_del_analisis([pd.Timestamp("2026-11-07")], 2027)
    de_2027 = [x["fecha"] for x in f if x["fecha"].startswith("2027")]
    assert len(de_2027) == 19
    assert set(FESTIVOS_2027) <= set(de_2027)


def test_tipo_de_dia_el_1_de_enero_de_2027():
    """05:00 del 1 ene 2027 es del día operativo 31 dic 2026 (jueves, laborable); 06:00 ya es
    del 1 ene 2027, festivo."""
    out = features.agregar_calendario(_horas_locales("2027-01-01 05:00", "2027-01-01 06:00"),
                                      cargar_config())
    assert [str(d) for d in out["dia_operativo"]] == ["2026-12-31", "2027-01-01"]
    assert list(out["tipo_dia"]) == ["laborable", "no_laborable"]
    assert list(out["festivo"]) == [False, True]


def test_festivos_2027_en_el_tipo_de_dia():
    horas = _horas_locales(*(f"{d} 12:00" for d in FESTIVOS_2027))
    out = features.agregar_calendario(horas, cargar_config())
    assert (out["tipo_dia"] == "no_laborable").all() and out["festivo"].all()


def test_modelo_json_cubre_2027():
    m = json.loads((RAIZ / "entrega" / "modelo-v1" / "modelo_v1.json").read_text(encoding="utf-8"))
    assert m["version"] == "v1"
    t = m["tipo_dia"]
    assert t["festivos_cubren_hasta"] == "2027-12-31"
    fechas = [x["fecha"] for x in t["festivos"]]
    assert len([x for x in fechas if x.startswith("2027")]) == 19
    assert set(FESTIVOS_2027) <= set(fechas)
    assert "ninguna otra fuente" in t["uso"] and "1 de enero" in t["uso"]
    assert len(m["origen"]["commit_regeneracion"]) >= 7
    assert m["origen"]["commit_regeneracion"] != "PENDIENTE"
