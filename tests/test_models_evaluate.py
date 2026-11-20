"""Modelos M0 y MC (T26, T27; MC era M1 antes de la sesión 13) y validación por origen móvil
(T25) con datos sintéticos."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sinteticos import cfg as cfg_base

from oe3 import evaluate, features, models


def cfg(ventana=3, horizonte=1):
    c = cfg_base()
    c["validacion"] = {"ventana_inicial_dias": ventana, "horizonte_dias": horizonte}
    c["proyecto"] = {"semilla": 42}
    c["datos"] = {"inicio": None, "fin": None}
    return c


def perfil(hora, tipo):
    """Perfil conocido de energía por hora × tipo de día."""
    return 5 + hora * 0.25 + (3.0 if tipo == "laborable" else 0.0)


def dataset(dias=10, inicio="2026-11-02 06:00", ruido=0.0, beta_t=0.0, beta_r=0.0, semilla=42):
    """Dataset horario sintético: días operativos completos desde ``inicio`` (hora local)."""
    idx = pd.date_range(pd.Timestamp(inicio, tz="America/Bogota").tz_convert("UTC"),
                        periods=24 * dias, freq="h", name="hora_utc")
    df = features.agregar_calendario(pd.DataFrame(index=idx), cfg())
    rng = np.random.default_rng(semilla)
    df["temp_c"] = 28 + 4 * np.sin(2 * np.pi * (df["hora"] - 9) / 24) + rng.normal(0, 1.5, len(df))
    df["punto_rocio_c"] = 24 + rng.normal(0, 1.0, len(df))
    base = np.array([perfil(h, t) for h, t in zip(df["hora"], df["tipo_dia"])])
    clima = df["ventana_aires"] * (beta_t * df["temp_c"] + beta_r * df["punto_rocio_c"])
    df["energia_kwh"] = base + clima + rng.normal(0, ruido, len(df))
    df["usar_entrenamiento"] = True
    return df


# ---------------------------------------------------------------------------------- pliegues


def test_pliegues_no_se_solapan_y_respetan_orden_y_ventana():
    df = dataset(dias=10)
    pl = evaluate.pliegues_origen_movil(df, cfg(ventana=3))
    assert len(pl) == 7  # días 4 a 10 como prueba
    pruebas = [d for p in pl for d in p.dias_prueba]
    assert len(pruebas) == len(set(pruebas))  # sin solape
    for p in pl:
        assert len(p.dias_entrenamiento) >= 3
        assert max(p.dias_entrenamiento) < min(p.dias_prueba)
        assert p.entrenamiento.index.max() < p.prueba.index.min()
        assert set(p.prueba["dia_operativo"]) == set(p.dias_prueba)


def test_horizonte_de_dos_dias_avanza_dos_dias():
    pl = evaluate.pliegues_origen_movil(dataset(dias=10), cfg(ventana=4, horizonte=2))
    assert [len(p.dias_prueba) for p in pl] == [2, 2, 2]
    assert [len(p.dias_entrenamiento) for p in pl] == [4, 6, 8]


def test_ventana_se_sobrescribe_por_argumento_sin_tocar_cfg():
    c = cfg(ventana=7)
    assert len(evaluate.pliegues_origen_movil(dataset(dias=10), c, ventana_inicial_dias=4)) == 6
    assert c["validacion"]["ventana_inicial_dias"] == 7


def test_sin_dias_suficientes_avisa_y_no_falla():
    with pytest.warns(UserWarning, match="Sin pliegues"):
        pl = evaluate.pliegues_origen_movil(dataset(dias=5), cfg(ventana=7))
    assert pl == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matriz, _detalle, _pred, avisos = evaluate.evaluar(dataset(dias=5), cfg(ventana=7))
    assert matriz["n_pliegues"].tolist() == [0, 0, 0]  # M0, M1 y M2 (sesión 6)
    assert avisos and "Sin pliegues" in avisos[0]
    assert matriz["horas_muestra"].notna().all()  # el ajuste dentro de la muestra sí se calcula
    assert matriz["p"].notna().tolist() == [True, True, False]  # M2 no tiene p comparable


def test_periodo_de_analisis_de_config_filtra_dias():
    c = cfg(ventana=3)
    c["datos"] = {"inicio": pd.Timestamp("2026-11-04").date(),
                  "fin": pd.Timestamp("2026-11-09").date()}
    pl = evaluate.pliegues_origen_movil(dataset(dias=10), c)
    assert len(pl) == 3  # 6 días en el periodo (4 al 9 nov): pruebas 7, 8 y 9 nov
    assert str(pl[0].dias_entrenamiento[0]) == "2026-11-04"


def test_horas_no_usables_no_entran_al_entrenamiento_ni_a_las_metricas():
    df = dataset(dias=6)
    excluidas = df.index[::5]
    df.loc[excluidas, "usar_entrenamiento"] = False
    df.loc[excluidas, "energia_kwh"] = 1e6  # si entraran, arruinarían el ajuste
    for p in evaluate.pliegues_origen_movil(df, cfg(ventana=3)):
        assert p.entrenamiento["usar_entrenamiento"].all()
        assert not p.entrenamiento.index.isin(excluidas).any()
    _matriz, detalle, _pred, _ = evaluate.evaluar(df, cfg(ventana=3), modelos={"M0": models.ajustar_m0})
    assert detalle["mae"].max() < 1e-9
    assert detalle["horas_prueba"].tolist() == [
        int(df.loc[df["dia_operativo"] == d, "usar_entrenamiento"].sum())
        for d in sorted(df["dia_operativo"].unique())[3:]]


# ------------------------------------------------------------------------------------ modelos


def test_m0_recupera_un_perfil_conocido():
    df = dataset(dias=14)
    m = models.ajustar_m0(df)
    assert m.p == 48
    for (hora, tipo), valor in m.perfil.items():
        assert valor == pytest.approx(perfil(hora, tipo))
    assert m.predecir(df).to_numpy() == pytest.approx(df["energia_kwh"].to_numpy())


def test_mc_recupera_coeficientes_de_clima_conocidos():
    df = dataset(dias=21, ruido=0.3, beta_t=0.5, beta_r=0.2)
    m = models.ajustar_mc(df)
    params = m.resultado.params
    assert params["ventana_aires:temp_c"] == pytest.approx(0.5, abs=0.05)
    assert params["ventana_aires:punto_rocio_c"] == pytest.approx(0.2, abs=0.08)
    assert m.p == 48 + 2
    assert not m.predecir(df).isna().any()


def test_mc_el_clima_fuera_de_la_ventana_no_afecta():
    df = dataset(dias=14, ruido=0.3, beta_t=0.5)
    m = models.ajustar_mc(df)
    fuera = df[~df["ventana_aires"]].copy()
    p1 = m.predecir(fuera)
    fuera["temp_c"] = np.nan
    fuera["punto_rocio_c"] += 10
    assert m.predecir(fuera).to_numpy() == pytest.approx(p1.to_numpy())


NOMBRES = {models.ajustar_m0: "M0", models.ajustar_m1: "M1", models.ajustar_m2: "M2",
           models.ajustar_mc: "MC"}


@pytest.mark.parametrize("ajustar", list(NOMBRES))
def test_combinaciones_no_vistas_dan_nan_y_se_cuentan(ajustar):
    df = dataset(dias=14, ruido=0.1)
    train = df[df["tipo_dia"] == "laborable"]
    pred = evaluate.entrenar_modelo(ajustar, train, cfg()).predecir(df)
    no_laborable = (df["tipo_dia"] == "no_laborable").to_numpy()
    assert pred[no_laborable].isna().all()
    assert pred[~no_laborable].notna().all()

    # en la evaluación: días 1–5 laborables (lun–vie) para entrenar; sábado como prueba
    datos = dataset(dias=6, inicio="2026-11-09 06:00", ruido=0.1)
    nombre = NOMBRES[ajustar]
    _, detalle, pred, _ = evaluate.evaluar(datos, cfg(ventana=5), modelos={nombre: ajustar})
    assert detalle["horas_sin_prediccion"].tolist() == [24]
    assert pred["predicho"].isna().sum() == 24
    assert np.isnan(detalle["cv_rmse"].iloc[0])


def test_evaluar_produce_matriz_y_predicciones():
    df = dataset(dias=10, ruido=0.3, beta_t=0.5)
    matriz, detalle, pred, avisos = evaluate.evaluar(df, cfg(ventana=7))
    assert matriz["modelo"].tolist() == ["M0", "M1", "M2"]  # M2 desde la sesión 6
    assert matriz["n_pliegues"].tolist() == [3, 3, 3]
    assert list(pred.columns[:5]) == ["modelo", "pliegue", "ts_utc", "observado", "predicho"]
    assert len(pred) == 3 * 3 * 24
    for col in ["cv_rmse_prueba_media", "cv_rmse_prueba_de", "nmbe_muestra", "r2_muestra",
                "mae_muestra", "p", "horas_sin_prediccion"]:
        assert col in matriz.columns
    texto = evaluate.informe_matriz(matriz, detalle, {**cfg(ventana=7), "datos": {
        "inicio": "a", "fin": "b"}}, 4, avisos)
    assert "no es un resultado" in texto


def test_mc_avisa_si_el_clima_no_es_identificable_y_no_por_celdas_vacias():
    df = dataset(dias=14, ruido=0.3, beta_t=0.5)
    sin_no_laborable_noche = df[~((df["tipo_dia"] == "no_laborable") & (df["hora"] < 2))]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = models.ajustar_mc(sin_no_laborable_noche)  # 2 celdas vacías: no avisa
    assert m.p == 46 + 2
    nunca = df.assign(ventana_aires=False)
    with pytest.warns(UserWarning, match="no son identificables"):
        models.ajustar_mc(nunca)
