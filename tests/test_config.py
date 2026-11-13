"""Verifica que config.yaml esté completo y sea coherente."""

from datetime import datetime
from zoneinfo import ZoneInfo

from oe3.config import cargar_config

SECCIONES = {"proyecto", "sitio", "datos", "horario", "calidad", "suficiencia",
             "validacion", "seleccion", "clima"}


def test_config_tiene_todas_las_secciones():
    assert SECCIONES <= cargar_config().keys()


def test_zona_horaria_valida():
    ZoneInfo(cargar_config()["sitio"]["zona_horaria"])


def test_periodo_coherente():
    datos = cargar_config()["datos"]
    assert datos["inicio"] < datos["fin"]


def test_horarios_en_formato_hh_mm():
    for franjas in cargar_config()["horario"].values():
        for ini, fin in franjas.values():
            datetime.strptime(ini, "%H:%M")
            datetime.strptime(fin, "%H:%M")
