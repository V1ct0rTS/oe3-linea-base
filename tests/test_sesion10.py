"""Sesión 10: la validación, la selección del modelo y sigma no usan el periodo de reporte."""

import warnings
from datetime import date

import numpy as np
import pandas as pd
from sinteticos import cfg as cfg_base

from oe3 import baseline, evaluate, features, triggers

FIN_ENTRENAMIENTO = date(2026, 11, 13)


def cfg():
    c = cfg_base()
    c["proyecto"] = {"semilla": 42}
    c["datos"] = {"inicio": date(2026, 11, 2), "fin": date(2026, 11, 19)}
    c["validacion"] = {"ventana_inicial_dias": 5, "horizonte_dias": 1}
    c["seleccion"] = {"tolerancia_cvrmse_pp": 2, "orden_complejidad": ["M0", "M1", "M2"],
                      "regla_clima": {"exigir_significancia": True,
                                      "modelos_con_clima": ["M1", "M2"]}}
    c["exploratorio"] = {"alfa": 0.05}
    c["linea_base"] = {"entrenamiento_inicio": date(2026, 11, 2),
                       "entrenamiento_fin": FIN_ENTRENAMIENTO, "umbral_sigma": 3}
    c["disparadores"] = {"cusum_k_sigma": 0.5, "cusum_h_sigma": 5, "ventana_dias": 7,
                         "cv_rmse_max_pct": 30, "nmbe_max_pct": 10, "frac_fuera_rango_max": 0.2,
                         "revision_programada_dias": 14, "horas_min_dia": 20,
                         "pliegues_min_sigma": 5}
    return c


def dataset(dias=18, semilla=3):
    """Días operativos del 2 al 19 nov: entrenamiento hasta el 13 y reporte del 14 al 19."""
    idx = pd.date_range(pd.Timestamp("2026-11-02 06:00", tz="America/Bogota").tz_convert("UTC"),
                        periods=24 * dias, freq="h", name="hora_utc")
    df = features.agregar_calendario(pd.DataFrame(index=idx), cfg())
    rng = np.random.default_rng(semilla)
    df["temp_c"] = 28 + 4 * np.sin(2 * np.pi * (df["hora"] - 9) / 24) + rng.normal(0, 1.5, len(df))
    df["punto_rocio_c"] = 24 + rng.normal(0, 1.0, len(df))
    df["energia_kwh"] = (5 + 0.25 * df["hora"] + 3.0 * (df["tipo_dia"] == "laborable")
                         + 6.0 * df["ventana_aires"] + rng.normal(0, 0.6, len(df)))
    df["usar_entrenamiento"] = True
    return df


def alterar_reporte(df):
    """Cambia por completo el periodo de reporte: más consumo, ruido y un efecto fuerte del
    clima que, si se colara en la selección, favorecería a M1 o M2."""
    out = df.copy()
    rng = np.random.default_rng(99)
    rep = (pd.to_datetime(out["dia_operativo"]) > pd.Timestamp(FIN_ENTRENAMIENTO)).to_numpy()
    out.loc[rep, "energia_kwh"] = (1.5 * out.loc[rep, "energia_kwh"]
                                   + 2.0 * out.loc[rep, "ventana_aires"] * out.loc[rep, "temp_c"]
                                   + rng.normal(0, 3.0, rep.sum()))
    return out


def seleccion_y_sigma(df, c):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matriz, detalle, pred, _ = evaluate.evaluar(df, c)
        matriz = evaluate.anotar_clima(matriz, df, c)
    modelo, _ = evaluate.seleccionar_modelo(matriz, c)
    lb, _ = baseline.aplicar(df, c, baseline.entrenar(df, c, modelo))
    return modelo, triggers.estimar_sigma(lb, c, pred, modelo), matriz, detalle


def test_fin_de_seleccion_es_el_menor_entre_datos_y_entrenamiento():
    c = cfg()
    assert evaluate.fin_seleccion(c) == pd.Timestamp(FIN_ENTRENAMIENTO)
    c["datos"]["fin"] = date(2026, 11, 10)
    assert evaluate.fin_seleccion(c) == pd.Timestamp("2026-11-10")
    c.pop("linea_base")
    c["datos"]["fin"] = None
    assert evaluate.fin_seleccion(c) is None


def test_los_pliegues_no_llegan_al_periodo_de_reporte():
    pl = evaluate.pliegues_origen_movil(dataset(), cfg())
    assert len(pl) == 7  # 12 días de selección (2 al 13 nov) con ventana de 5: pruebas 7 al 13
    assert max(d for p in pl for d in p.dias_prueba) == FIN_ENTRENAMIENTO
    assert all(p.prueba.index.max() < pd.Timestamp("2026-11-14 11:00", tz="UTC") for p in pl)


def test_alterar_el_reporte_no_cambia_el_modelo_ni_sigma():
    c = cfg()
    df = dataset()
    modelo, sigma, matriz, detalle = seleccion_y_sigma(df, c)
    modelo2, sigma2, matriz2, detalle2 = seleccion_y_sigma(alterar_reporte(df), c)

    assert sigma["origen"] == triggers.ORIGEN_PLIEGUES  # 7 pliegues ≥ pliegues_min_sigma
    assert modelo2 == modelo
    assert sigma2["sigma"] == sigma["sigma"]
    pd.testing.assert_frame_equal(matriz2, matriz)
    pd.testing.assert_frame_equal(detalle2, detalle)


def test_el_reporte_si_cambia_la_linea_base_aplicada():
    # control: la alteración llega a la línea base (si no, la prueba anterior no probaría nada)
    c = cfg()
    df = dataset()
    art = baseline.entrenar(df, c, "M0")
    lb, _ = baseline.aplicar(df, c, art)
    lb2, _ = baseline.aplicar(alterar_reporte(df), c, art)
    rep = (lb["periodo"] == "reporte").to_numpy()
    assert not np.allclose(lb.loc[rep, "desviacion_kwh"], lb2.loc[rep, "desviacion_kwh"])
    assert np.allclose(lb.loc[~rep, "desviacion_kwh"], lb2.loc[~rep, "desviacion_kwh"])
