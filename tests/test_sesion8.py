"""Atípicos (T13), umbrales (T14), casos de depuración (T16), suficiencia (T24), potencia (T41)
y regla de inclusión del clima, con datos sintéticos."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sinteticos import cfg as cfg_base
from sinteticos import lecturas, sin_eventos
from test_exploratorio import dataset

from oe3 import clean, evaluate, extract, features, potencia, suficiencia


def _hora(s):
    return pd.Timestamp(s, tz="UTC")


def cfg():
    c = cfg_base()
    c["exploratorio"] = {"percentil_carga_base": 5, "alfa": 0.05, "r2_max_identificable": 0.8}
    c["validacion"] = {"ventana_inicial_dias": 3, "horizonte_dias": 1}
    c["datos"] = {"inicio": date(2026, 11, 2), "fin": date(2026, 11, 30)}
    c["disparadores"] = {"horas_min_dia": 20, "pliegues_min_sigma": 5}
    c["seleccion"] = {"tolerancia_cvrmse_pp": 2, "orden_complejidad": ["M0", "M1", "M2"],
                      "regla_clima": {"exigir_significancia": True,
                                      "modelos_con_clima": ["M1", "M2"]}}
    c["suficiencia"] = {"obs_min_por_franja": 4}
    c["potencia"] = {"potencia_estadistica": 0.8, "fecha_corte": date(2026, 12, 10)}
    return c


# ------------------------------------------------------------------------------- T16: casos


def test_desborde_del_contador_no_genera_energia_negativa():
    df = lecturas(horas=3)
    # el contador de la fase C llega al máximo y vuelve a contar desde 0 a las 01:20
    desde = df.index >= _hora("2026-11-10 01:20")
    df.loc[~desde, "phase_c_total_active_energy_wh"] += 9_999_000
    e = clean.energia_por_intervalo(df, cfg())
    assert e.loc[_hora("2026-11-10 01:20"), "salto"] == "negativo"
    h = clean.regularizar(df, cfg())
    assert h["energia_kwh"].to_numpy() == pytest.approx([3.0, 3.0, 3.0])


def test_lectura_duplicada_se_descarta():
    df = lecturas(horas=2)
    dup = df.iloc[[100]].copy()
    dup["phase_a_total_active_energy_wh"] += 500  # mismo instante, valor distinto
    con_dup = pd.concat([df, dup])
    sub = extract.filtrar_medidor(con_dup, "ARMSTRONG-001")
    assert len(sub) == len(df) and sub.index.is_unique
    assert clean.regularizar(sub, cfg())["energia_kwh"].to_numpy() == pytest.approx([3.0, 3.0])


def test_lectura_con_nulos_se_descarta_sin_vaciar_la_energia():
    df = lecturas(horas=3)
    df.iloc[200, df.columns.get_loc("phase_a_total_active_energy_wh")] = np.nan
    df.iloc[400, df.columns.get_loc("phase_c_active_power_w")] = np.nan
    h = clean.regularizar(df, cfg())
    assert h.attrs["lecturas_nulas"] == 2
    assert h["energia_kwh"].notna().all()
    assert h["energia_kwh"].to_numpy() == pytest.approx([3.0, 3.0, 3.0])
    _, avisos = clean.construir_dataset(cfg(), crudos=df, eventos=sin_eventos(), clima=None)
    assert any("2 lecturas con valores nulos" in a for a in avisos)


def test_zona_horaria_utc_a_bogota():
    idx = pd.DatetimeIndex([_hora("2026-11-10 05:00"), _hora("2026-11-10 11:00")],
                           name="hora_utc")
    c = features.agregar_calendario(pd.DataFrame(index=idx), cfg())
    assert c["ts_local"].iloc[0] == pd.Timestamp("2026-11-10 00:00", tz="America/Bogota")
    assert c["hora"].tolist() == [0, 6]  # UTC − 5 h
    assert c["dia_operativo"].tolist() == [date(2026, 11, 9), date(2026, 11, 10)]


# ----------------------------------------------------------------------------- T13: atípicos


def _con_atipicos():
    df = dataset(dias=8, ruido=0.1)
    df.loc[df.index[50], "energia_kwh"] = 40.0   # supera 35 kWh en 1 h
    df.loc[df.index[60], "energia_kwh"] = -1.0   # negativa
    df.loc[df.index[100], "energia_kwh"] += 5.0  # pico dentro de su grupo hora × tipo
    df["marca"] = "ok"
    c = cfg()
    c["calidad"]["potencia_max_kw"] = 35
    return df, c


def test_atipicos_por_limite_fisico_negativa_y_hampel():
    df, c = _con_atipicos()
    m = clean.marcar_atipicos(df, c)
    assert m.loc[df.index[50], "atipico_regla"] == "limite_fisico"
    assert m.loc[df.index[60], "atipico_regla"] == "negativa"
    assert m.loc[df.index[100], "atipico_regla"] == "hampel"
    # método estadístico: alguna falsa alarma es posible (≈ 0,4 % de las horas evaluadas)
    assert m["atipico"].sum() <= 3 + 2
    assert m["usar_entrenamiento"].all()  # informativos: no excluyen


def test_atipicos_se_excluyen_solo_si_se_configura():
    df, c = _con_atipicos()
    c["calidad"]["excluir_atipicos"] = True
    m = clean.marcar_atipicos(df, c)
    assert not m.loc[m["atipico"], "usar_entrenamiento"].any()
    assert m.loc[~m["atipico"], "usar_entrenamiento"].all()


def test_hampel_no_evalua_grupos_sin_dispersion():
    df = dataset(dias=8)  # sin ruido: cada grupo hora × tipo es constante (MAD = 0)
    assert not clean.marcar_atipicos(df, cfg())["atipico"].any()


def test_hampel_con_ruido_gaussiano_casi_no_da_falsos():
    df = dataset(dias=30, ruido=0.3, semilla=9)
    tasa = clean.marcar_atipicos(df, cfg())["atipico"].mean()
    assert tasa < 0.015  # teórico ≈ 0,3 % con k = 3


# ------------------------------------------------------------------------------ T14: umbrales


def test_sensibilidad_de_cobertura_y_contador_frente_a_integral():
    df = lecturas(horas=4)
    hueco = (df.index > _hora("2026-11-10 01:15")) & (df.index < _hora("2026-11-10 01:45"))
    h = clean.marcar_calidad(clean.regularizar(df[~hueco], cfg()), sin_eventos(), cfg())
    sens = clean.sensibilidad_cobertura(h, [0.5, 0.9, 1.0])
    # la hora 01:00 tiene cobertura ≈ 0,5: se excluye con 0,9 pero no con 0,5
    assert sens["horas_excluidas"].tolist()[:2] == [0, 1]
    comp = clean.contador_frente_a_integral(h).set_index("tramo")
    # potencia constante: con cobertura completa el contador y la integral coinciden
    assert comp.loc["[0.99, 1.00]", "dif_bruta_mediana_pct"] == pytest.approx(0, abs=0.5)
    # con la mitad de la hora sin lecturas, la integral bruta subestima ~50 %, la escalada no
    assert comp.loc["[0.50, 0.80)", "dif_bruta_mediana_pct"] == pytest.approx(50, abs=3)
    assert comp.loc["[0.50, 0.80)", "dif_escalada_mediana_pct"] == pytest.approx(0, abs=3)


# --------------------------------------------------------------------------- T24: suficiencia


def test_suficiencia_cuenta_dias_franjas_y_modelos():
    c = cfg()
    df = dataset(dias=14, ruido=0.2)
    r = suficiencia.evaluar_suficiencia(df, c, clima_significativo=False)
    assert r["dias_utilizables"] == 14 and r["completitud"] == pytest.approx(1.0)
    assert r["pliegues"] == 11
    assert r["granularidad"].startswith("hora × tipo de día")
    assert r["franjas_hsem_ok"] == 0  # 2 semanas: ≤ 2 observaciones por hora de la semana
    assert r["modelos"]["M0"] == "admitido"
    assert "no es significativo" in r["modelos"]["M1"]
    r = suficiencia.evaluar_suficiencia(df, c, clima_significativo=True)
    assert r["modelos"]["M1"] == "admitido"
    assert "sobreajuste" not in r["modelos"]["M2"]  # 11 pliegues ≥ 5
    assert "| pliegues posibles" in suficiencia.informe_suficiencia(r)


def test_suficiencia_sin_pliegues_solo_admite_m0():
    c = cfg()
    c["validacion"]["ventana_inicial_dias"] = 20
    r = suficiencia.evaluar_suficiencia(dataset(dias=7), c, clima_significativo=True)
    assert r["pliegues"] == 0
    assert r["modelos"]["M0"] == "admitido"
    assert r["modelos"]["M1"].startswith("no admitido")


def test_hora_de_la_semana_se_admite_con_suficientes_semanas():
    # Fechas sin festivos (12 ene – 15 feb 2027): desde la sesión 13 un festivo cuenta como
    # domingo en la hora de la semana, y aquí solo se verifica el umbral de 4 observaciones.
    c = cfg()
    c["datos"] = {"inicio": date(2027, 1, 12), "fin": date(2027, 2, 28)}
    r = suficiencia.evaluar_suficiencia(dataset(dias=35, inicio="2027-01-12"), c)
    assert r["granularidad"] == "hora de la semana"  # 5 semanas ≥ 4 observaciones


# ------------------------------------------------------------------------------ T41: potencia


def test_dias_necesarios_a_mano():
    r = potencia.dias_necesarios(b=0.5, sigma=1.0, s_x=1.0, rho=0.0, horas_por_dia=10,
                                 alfa=0.05, potencia=0.8)
    n = ((1.959964 + 0.841621) * 1.0 / (0.5 * 1.0)) ** 2  # 31,4 horas
    assert r["horas"] == pytest.approx(n, rel=1e-4)
    assert r["dias"] == pytest.approx(n / 10, rel=1e-4)
    r2 = potencia.dias_necesarios(b=0.5, sigma=1.0, s_x=1.0, rho=0.5, horas_por_dia=10,
                                  alfa=0.05, potencia=0.8)
    assert r2["horas"] == pytest.approx(3 * n, rel=1e-4)  # (1 + 0,5)/(1 − 0,5) = 3
    assert np.isinf(potencia.dias_necesarios(0.0, 1, 1, 0, 10, 0.05, 0.8)["dias"])


def test_analisis_de_potencia_con_un_efecto_conocido():
    c = cfg()
    r = potencia.analisis_potencia(dataset(dias=14, beta_temp=0.5, ruido=0.3), c)
    assert r["b"] == pytest.approx(0.5, abs=0.1)
    assert r["dias_pot"] < 14  # con este efecto y este ruido, 14 días sobran
    assert r["dias_calendario_corte"] == (date(2026, 12, 10) - date(2026, 11, 2)).days + 1
    assert "Estimación, no certeza" in potencia.informe_potencia(r)


# ------------------------------------------------------------------- regla de inclusión clima


def _matriz(cv, clima):
    return pd.DataFrame({"modelo": ["M0", "M1", "M2"], "n_pliegues": [3, 3, 3],
                         "p": [46, 48, np.nan], "cv_rmse_prueba_media": cv,
                         "clima_significativo": clima})


def test_regla_de_clima_excluye_modelos_con_clima_si_no_es_significativo():
    c = cfg()
    m, texto = evaluate.seleccionar_modelo(_matriz([20.0, 15.0, 14.0], False), c)
    assert m == "M0" and "Clima no significativo" in texto
    # significativo: M1 (15 %) queda dentro de 2 puntos del mejor (M2, 14 %) y es más simple
    assert evaluate.seleccionar_modelo(_matriz([20.0, 15.0, 14.0], True), c)[0] == "M1"
    # sin la columna (matrices antiguas) la regla no se aplica
    assert evaluate.seleccionar_modelo(
        _matriz([20.0, 15.0, 14.0], True).drop(columns="clima_significativo"), c)[0] == "M1"


def test_regla_de_clima_excluye_el_modelo_que_empeora_mas_que_la_tolerancia():
    c = cfg()
    m, texto = evaluate.seleccionar_modelo(_matriz([15.0, 18.0, 15.5], True), c)
    assert m == "M0" and "M1" in texto and "empeoran" in texto
