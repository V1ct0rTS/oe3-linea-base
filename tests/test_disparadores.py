"""Disparadores de revisión (T37) y prueba de detección (T39) con datos sintéticos."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sinteticos import cfg as cfg_base

from oe3 import baseline, deteccion, features, informe, triggers


def cfg():
    c = cfg_base()
    c["proyecto"] = {"semilla": 42}
    c["linea_base"] = {"entrenamiento_inicio": date(2026, 11, 3),
                       "entrenamiento_fin": date(2026, 11, 9), "umbral_sigma": 3}
    c["disparadores"] = {"cusum_k_sigma": 0.5, "cusum_h_sigma": 5, "ventana_dias": 7,
                         "cv_rmse_max_pct": 30, "nmbe_max_pct": 10, "frac_fuera_rango_max": 0.2,
                         "revision_programada_dias": 14, "horas_min_dia": 20,
                         "pliegues_min_sigma": 5}
    c["deteccion"] = {"magnitudes_pct": [5, 10, 20], "dia_escalon": 3, "dias_simulados": 14,
                      "repeticiones": 200}
    return c


def dataset(dias=12, escalon_desde=None, escalon_kwh=0.0, semilla=7):
    """Dataset horario sintético desde el 2 nov (día operativo); escalón opcional por hora."""
    idx = pd.date_range(pd.Timestamp("2026-11-02 06:00", tz="America/Bogota").tz_convert("UTC"),
                        periods=24 * dias, freq="h", name="hora_utc")
    df = features.agregar_calendario(pd.DataFrame(index=idx), cfg())
    rng = np.random.default_rng(semilla)
    df["temp_c"] = 28 + rng.normal(0, 1, len(df))
    df["punto_rocio_c"] = 24 + rng.normal(0, 0.5, len(df))
    df["energia_kwh"] = 5 + 0.25 * df["hora"] + rng.normal(0, 0.5, len(df))
    if escalon_desde is not None:
        df.loc[pd.to_datetime(df["dia_operativo"]) >= pd.Timestamp(escalon_desde),
               "energia_kwh"] += escalon_kwh
    df["p_media_kw"] = df["energia_kwh"]
    df["usar_entrenamiento"] = True
    df["fuera_rango_sensor"] = False
    return df


def _sin_eventos():
    return pd.DataFrame({"inicio_utc": pd.Series([], dtype="datetime64[ns, UTC]"),
                         "fin_utc": pd.Series([], dtype="datetime64[ns, UTC]"),
                         "tipo": [], "descripcion": [], "accion": []})


# -------------------------------------------------------------------------------- CUSUM tabular


def test_cusum_tabular_detecta_un_escalon_conocido():
    # sigma = 1, k = 0,5, h = 5; escalón +2 desde el día 10: S⁺ sube 1,5 por día
    x = np.r_[np.zeros(10), np.full(10, 2.0)]
    cs = triggers.cusum_tabular(x, k=0.5, h=5)
    assert cs["s_superior"].iloc[10:13].tolist() == [1.5, 3.0, 4.5]
    assert np.flatnonzero(cs["alarma_superior"])[0] == 13  # 6,0 > 5 en el 4.º día del escalón
    assert not cs["alarma_inferior"].any()
    cs = triggers.cusum_tabular(-x, k=0.5, h=5)
    assert np.flatnonzero(cs["alarma_inferior"])[0] == 13


def test_cusum_con_ruido_puro_casi_no_alarma_y_con_escalon_si():
    rng = np.random.default_rng(1)
    ruido = rng.normal(0, 1, size=(2000, 30))  # varianza conocida: sigma = 1
    sup, inf = deteccion.alarmas_cusum(ruido, k=0.5, h=5)
    # ARL₀ de dos lados ≈ 465 días: en 30 días, ~6 % de series con alguna falsa alarma
    assert (sup | inf).any(axis=1).mean() < 0.12
    sup, _ = deteccion.alarmas_cusum(ruido + 2.0, k=0.5, h=5)
    assert sup.any(axis=1).mean() > 0.99


def test_cusum_vectorizado_coincide_con_el_tabular():
    x = np.random.default_rng(3).normal(0.4, 1, 60)
    cs = triggers.cusum_tabular(x, k=0.5, h=3)
    sup, inf = deteccion.alarmas_cusum(x, k=0.5, h=3)
    assert sup[0].tolist() == cs["alarma_superior"].tolist()
    assert inf[0].tolist() == cs["alarma_inferior"].tolist()


# --------------------------------------------------------------------------- ventana móvil


def test_cv_rmse_y_nmbe_de_la_ventana_movil_a_mano():
    lb = pd.DataFrame({
        "dia_operativo": [date(2026, 11, d) for d in (9, 10, 10, 11, 11, 12, 12)],
        "periodo": ["entrenamiento"] + ["reporte"] * 6,
        "usar_entrenamiento": [True, True, True, True, False, True, True],
        "energia_kwh": [50.0, 10.0, 12.0, 14.0, 99.0, 16.0, 18.0],
        "esperado_kwh": [1.0, 11.0, 11.0, 13.0, 1.0, 15.0, np.nan],
    })
    aj = triggers.ajuste_ventana_movil(lb, ventana_dias=2)
    assert aj["dia_operativo"].tolist() == [date(2026, 11, d) for d in (10, 11, 12)]
    # día 12, ventana = días 11 y 12; horas utilizables con predicción: (14, 13) y (16, 15)
    # residuos 1 y 1; ȳ = 15 → CV(RMSE) = sqrt(2/2)/15·100 = 6,667 %; NMBE = 2/(2·15)·100 = 6,667 %
    assert aj["horas"].tolist() == [2, 3, 2]
    assert aj["cv_rmse"].iloc[2] == pytest.approx(100 / 15)
    assert aj["nmbe"].iloc[2] == pytest.approx(100 / 15)
    # día 11, ventana = días 10 y 11: y = 10, 12, 14; ŷ = 11, 11, 13; e = −1, 1, 1; ȳ = 12
    assert aj["cv_rmse"].iloc[1] == pytest.approx(np.sqrt(3 / 3) / 12 * 100)
    assert aj["nmbe"].iloc[1] == pytest.approx(1 / (3 * 12) * 100)


# ------------------------------------------------------------------------------ disparadores


def test_evento_factor_estatico_genera_alerta_de_actualizacion():
    lb, _ = baseline.construir_linea_base(dataset(dias=12), cfg(), "M0")
    eventos = pd.DataFrame({
        "inicio_utc": pd.to_datetime(["2026-11-11T15:00:00Z", "2026-11-05T15:00:00Z"]),
        "fin_utc": pd.to_datetime([None, None], utc=True),
        "tipo": ["factor_estatico", "factor_estatico"],
        "descripcion": ["Se instaló un aire adicional", "antes del reporte: no cuenta"],
        "accion": ["nota", "nota"],
    })
    alertas, estado = triggers.evaluar_disparadores(lb, eventos, cfg())
    fe = alertas[alertas["disparador"] == "factor_estatico"]
    assert len(fe) == 1
    assert fe["accion"].iloc[0] == "actualización"
    assert fe["fecha"].iloc[0] == date(2026, 11, 11)
    assert "aire adicional" in fe["detalle"].iloc[0]
    assert set(estado["disparador"]) == set(triggers.ACCIONES)


def test_escalon_sostenido_dispara_sesgo_y_sin_cambio_no():
    c = cfg()
    lb, _ = baseline.construir_linea_base(dataset(dias=20), c, "M0")
    alertas, _ = triggers.evaluar_disparadores(lb, _sin_eventos(), c)
    assert not (alertas["disparador"] == "sesgo_cusum").any()
    lb, _ = baseline.construir_linea_base(
        dataset(dias=20, escalon_desde="2026-11-13", escalon_kwh=1.0), c, "M0")  # +24 kWh/día
    alertas, _ = triggers.evaluar_disparadores(lb, _sin_eventos(), c)
    sesgo = alertas[alertas["disparador"] == "sesgo_cusum"]
    assert len(sesgo) >= 1
    assert sesgo["fecha"].min() >= date(2026, 11, 13)
    assert (sesgo["accion"] == "investigar causa").all()


def test_revision_programada_cada_n_dias_utilizables():
    c = cfg()
    lb, _ = baseline.construir_linea_base(dataset(dias=40), c, "M0")  # reporte: 31 días
    alertas, _ = triggers.evaluar_disparadores(lb, _sin_eventos(), c)
    rp = alertas[alertas["disparador"] == "revision_programada"]
    assert rp["fecha"].tolist() == [date(2026, 11, 23), date(2026, 12, 7)]  # días 14 y 28
    assert (rp["accion"] == "actualización").all()  # ajuste 0a de la sesión 5


# ---------------------------------------------------------------------------------- detección


def test_simulacion_reproducible_con_la_misma_semilla():
    lb, _ = baseline.construir_linea_base(dataset(dias=12), cfg(), "M0")
    t1, _ = deteccion.prueba_deteccion(lb, cfg())
    t2, _ = deteccion.prueba_deteccion(lb, cfg())
    pd.testing.assert_frame_equal(t1, t2)
    c = cfg()
    c["proyecto"]["semilla"] = 43
    t3, _ = deteccion.prueba_deteccion(lb, c)
    assert not t1.equals(t3)


def test_deteccion_crece_con_la_magnitud():
    lb, _ = baseline.construir_linea_base(dataset(dias=12), cfg(), "M0")
    tabla, info = deteccion.prueba_deteccion(lb, cfg())
    assert tabla["magnitud_pct"].tolist() == [5, 10, 20]
    assert tabla["probabilidad_deteccion"].is_monotonic_increasing
    assert tabla["probabilidad_deteccion"].iloc[-1] > 0.9
    assert info["dias_entrenamiento"] == 7


def test_informe_incluye_disparadores_y_deteccion(tmp_path):
    from oe3 import enpi, figuras

    c = cfg()
    c["validacion"] = {"ventana_inicial_dias": 7, "horizonte_dias": 1}
    lb, info = baseline.construir_linea_base(dataset(dias=12), c, "M0")
    tabla_enpi = enpi.calcular_enpi(lb)
    rutas = figuras.guardar_figuras(lb, tabla_enpi, c, "M0", tmp_path)
    det = deteccion.prueba_deteccion(lb, c)
    fig = deteccion.figura_deteccion(*det)
    rutas["f_deteccion"] = tmp_path / "f.png"
    fig.savefig(rutas["f_deteccion"])
    matriz = pd.DataFrame({"n_pliegues": [0]})
    salida = informe.generar_informe(
        tmp_path / "i.html", cfg=c, calidad_md="# C\n", matriz=matriz, matriz_md="# M\n",
        seleccion_md="# S\n", lb=lb, info=info, enpi=tabla_enpi, figuras=rutas,
        disparadores=triggers.evaluar_disparadores(lb, _sin_eventos(), c), deteccion=det)
    html = salida.read_text(encoding="utf-8")
    assert "Disparadores de revisión" in html and "Prueba de detección" in html
    assert "Resultado provisional" in html and html.count("data:image/png;base64,") == 6
