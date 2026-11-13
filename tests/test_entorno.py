"""Verifica que el entorno esté completo y que los archivos de datos base se puedan leer."""

import importlib

import pandas as pd

from oe3.config import RAIZ

COLUMNAS_EVENTOS = ["inicio_utc", "fin_utc", "tipo", "descripcion", "accion"]


def test_dependencias_principales():
    for modulo in ["holidays", "numpy", "pyarrow", "sklearn", "sqlalchemy", "statsmodels"]:
        importlib.import_module(modulo)


def test_festivos_de_colombia():
    import holidays

    assert pd.Timestamp("2026-11-16").date() in holidays.Colombia(years=2026)


def test_eventos_csv_legible_y_coherente():
    ev = pd.read_csv(RAIZ / "eventos.csv")
    assert list(ev.columns) == COLUMNAS_EVENTOS
    ini = pd.to_datetime(ev["inicio_utc"], utc=True)
    fin = pd.to_datetime(ev["fin_utc"], utc=True)
    assert (fin.isna() | (fin >= ini)).all()
    assert ev["accion"].isin(["marcar", "excluir", "nota"]).all()
