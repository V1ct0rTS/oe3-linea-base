"""Análisis exploratorio y selección de variables (T18–T22) con datos sintéticos."""

import numpy as np
import pandas as pd
import pytest
from sinteticos import cfg as cfg_base

from oe3 import exploratorio, features


def cfg():
    c = cfg_base()
    c["exploratorio"] = {"percentil_carga_base": 5, "alfa": 0.05,
                         "umbral_r2_identificabilidad": 0.8}
    return c


def dataset(dias=14, temp=None, beta_temp=0.0, ruido=0.0, semilla=4, inicio="2026-11-02"):
    """Dataset horario desde el día operativo 2 nov. Energía: 2 kWh de 06:00 a 17:59 y 4 kWh de
    18:00 a 05:59 (hora local); p_media = energía y p_max = energía + 1."""
    idx = pd.date_range(pd.Timestamp(f"{inicio} 06:00", tz="America/Bogota").tz_convert("UTC"),
                        periods=24 * dias, freq="h", name="hora_utc")
    df = features.agregar_calendario(pd.DataFrame(index=idx), cfg())
    rng = np.random.default_rng(semilla)
    base = np.where((df["hora"] >= 6) & (df["hora"] < 18), 2.0, 4.0)
    df["temp_c"] = (28 + 3 * np.sin(2 * np.pi * (df["hora"] - 9) / 24)
                    + (rng.normal(0, 1.5, len(df)) if temp is None else 0.0))
    df["punto_rocio_c"] = 24 + rng.normal(0, 0.7, len(df))
    df["energia_kwh"] = (base + beta_temp * df["ventana_aires"] * df["temp_c"]
                         + rng.normal(0, ruido, len(df)) if ruido else
                         base + beta_temp * df["ventana_aires"] * df["temp_c"])
    df["p_media_kw"] = df["energia_kwh"]
    df["p_max_kw"] = df["energia_kwh"] + 1
    df["usar_entrenamiento"] = True
    df["fuera_rango_sensor"] = False
    return df


def test_descriptores_de_un_perfil_conocido():
    por_dia, por_tipo = exploratorio.descriptores(dataset(dias=3), cfg())
    assert len(por_dia) == 3
    d = por_dia.iloc[0]
    assert d["energia_kwh"] == pytest.approx(12 * 2 + 12 * 4)  # 72 kWh
    assert d["carga_base_kw"] == pytest.approx(2.0)  # percentil 5 de 12 × 2 y 12 × 4
    assert d["pico_kw"] == pytest.approx(5.0)
    assert d["factor_carga"] == pytest.approx(72 / (24 * 5))
    assert d["pico_base"] == pytest.approx(2.5)
    assert not d["pico_subestimado"]
    assert set(por_tipo["tipo_dia"]) == set(por_dia["tipo_dia"])


def test_dias_incompletos_no_entran_y_el_pico_saturado_se_marca():
    df = dataset(dias=3)
    df.loc[df.index[30], "fuera_rango_sensor"] = True
    por_dia, _ = exploratorio.descriptores(df.iloc[:-5], cfg())
    assert len(por_dia) == 2  # el tercer día quedó con 19 horas
    assert por_dia["pico_subestimado"].tolist() == [False, True]


def test_r2_de_hora_a_temperatura_es_1_si_la_temperatura_solo_depende_de_la_hora():
    df = dataset(dias=7, temp="solo_hora")
    assert exploratorio.r2_hora_temperatura(df) == pytest.approx(1.0)
    con_ruido = dataset(dias=7)
    assert exploratorio.r2_hora_temperatura(con_ruido) < 0.9


def test_vif_con_clima_independiente_es_cercano_a_1():
    assert exploratorio.vif_clima(dataset(dias=14)) == pytest.approx(1.0, abs=0.1)


def test_regresion_de_residuos_detecta_un_efecto_de_temperatura_conocido():
    df = dataset(dias=21, beta_temp=0.5, ruido=0.2)
    ef = exploratorio.efecto_clima(df, cfg()).set_index("variable")
    assert ef.loc["temp_c", "coef_kwh_por_c"] == pytest.approx(0.5, abs=0.1)
    assert ef.loc["temp_c", "ic95_inf"] < 0.5 < ef.loc["temp_c", "ic95_sup"]
    assert ef.loc["temp_c", "p_decision"] < 0.05
    assert ef.loc["punto_rocio_c", "p_decision"] > 0.05  # sin efecto en el rocío
    sin = exploratorio.efecto_clima(dataset(dias=21, ruido=0.2), cfg()).set_index("variable")
    assert sin.loc["temp_c", "p_decision"] > 0.05


def test_tabla_de_variables_y_ejecucion_completa(tmp_path):
    df = dataset(dias=14, beta_temp=0.5, ruido=0.2)
    r = exploratorio.ejecutar(df, cfg(), tmp_path, corr_hr=-0.93)
    tabla = r["variables"].set_index("variable")
    for v in ["hora", "tipo_dia", "festivo", "ventana_aires", "temp_c", "punto_rocio_c",
              "humedad relativa", "temperatura aparente", "variables eléctricas del medidor",
              "número de jóvenes"]:
        assert v in tabla.index
    assert tabla.loc["temp_c", "decisión"] == "incluida"
    assert tabla.loc["humedad relativa", "decisión"].startswith("descartada")
    assert "-0.93" in tabla.loc["humedad relativa", "evidencia"]
    # el 2 nov de 2026 es festivo (Todos los Santos trasladado)
    assert tabla.loc["festivo", "decisión"] == "incluida (a través de tipo_dia)"
    assert "| variable | hipótesis física | evidencia | decisión |" in r["variables_md"]
    assert len(r["figuras"]) == 6 and all(p.exists() for p in r["figuras"].values())
    assert r["estructura"]["semanas"] == pytest.approx(2.0)


def test_sin_festivos_en_los_datos_festivo_no_es_identificable(tmp_path):
    df = dataset(dias=7, inicio="2026-11-09", beta_temp=0.5, ruido=0.2)  # 9 al 15 nov
    r = exploratorio.ejecutar(df, cfg(), tmp_path)
    decision = r["variables"].set_index("variable").loc["festivo", "decisión"]
    assert decision == "no identificable con los datos actuales"
