"""Energía por hora, rejilla horaria y marcas de calidad (T10, T11) con datos sintéticos."""

import numpy as np
import pandas as pd
import pytest
from sinteticos import cfg, lecturas, sin_eventos

from oe3 import clean


def _hora(s):
    return pd.Timestamp(s, tz="UTC")


def test_datos_limpios_dan_energia_exacta_y_cobertura_completa():
    h = clean.regularizar(lecturas(horas=3), cfg())
    assert len(h) == 3
    assert h["energia_kwh"].to_numpy() == pytest.approx([3.0, 3.0, 3.0])
    assert h["p_media_kw"].to_numpy() == pytest.approx([3.0, 3.0, 3.0])
    assert h["cobertura"].to_numpy() == pytest.approx([1.0, 1.0, 1.0])
    assert not h["reconstruida"].any()
    assert h["n_lecturas"].tolist() == [360, 360, 360]


def test_reinicio_y_salto_imposible_quedan_marcados_sin_energia_negativa_ni_excesiva():
    df = lecturas(horas=3)
    # reinicio del contador de la fase A a las 00:30 y salto espurio de +5000 Wh a las 01:30
    reinicio = df.index >= _hora("2026-11-10 00:30")
    df.loc[reinicio, "phase_a_total_active_energy_wh"] -= 1000 + 1800 * 0.5
    espurio = df.index >= _hora("2026-11-10 01:30")
    df.loc[espurio, "phase_c_total_active_energy_wh"] += 5000

    e = clean.energia_por_intervalo(df, cfg())
    assert e.loc[_hora("2026-11-10 00:30"), "salto"] == "negativo"
    assert e.loc[_hora("2026-11-10 01:30"), "salto"] == "imposible"
    assert (e["salto"].isin(["negativo", "imposible"])).sum() == 2

    h = clean.regularizar(df, cfg())
    assert (h["energia_kwh"] >= 0).all()
    assert (h["energia_kwh"] <= cfg()["calidad"]["potencia_max_kw"]).all()
    # el salto inválido se sustituye por potencia × Δt: la energía sigue siendo la real
    assert h["energia_kwh"].to_numpy() == pytest.approx([3.0, 3.0, 3.0])
    assert h["reconstruida"].tolist() == [True, True, False]
    assert h["n_saltos_invalidos"].tolist() == [1, 1, 0]


def test_hueco_de_30_min_sobre_una_frontera_produce_hora_reconstruida():
    df = lecturas(horas=3)
    hueco = (df.index > _hora("2026-11-10 00:45")) & (df.index < _hora("2026-11-10 01:15"))
    h = clean.regularizar(df[~hueco], cfg())
    # la frontera de las 01:00 queda a 15 min de la lectura más cercana: las dos horas que la
    # comparten son reconstruidas
    assert h["reconstruida"].tolist() == [True, True, False]
    assert h["energia_kwh"].to_numpy() == pytest.approx([3.0, 3.0, 3.0])
    assert h["cobertura"].iloc[0] == pytest.approx(0.75 + 15 / 3600, abs=1e-3)


def test_hueco_dentro_de_la_hora_baja_la_cobertura_pero_no_reconstruye():
    df = lecturas(horas=2)
    hueco = (df.index > _hora("2026-11-10 00:15")) & (df.index < _hora("2026-11-10 00:45"))
    h = clean.regularizar(df[~hueco], cfg())
    assert not h["reconstruida"].any()
    assert h["cobertura"].iloc[0] == pytest.approx(0.5 + 15 / 3600, abs=1e-3)
    assert h["energia_kwh"].iloc[0] == pytest.approx(3.0)


def test_hora_sin_lecturas_queda_reconstruida_con_cero_lecturas():
    df = lecturas(horas=3)
    hueco = (df.index > _hora("2026-11-10 00:50")) & (df.index < _hora("2026-11-10 02:10"))
    h = clean.regularizar(df[~hueco], cfg())
    assert h["n_lecturas"].iloc[1] == 0
    assert np.isnan(h["p_media_kw"].iloc[1])
    assert h["cobertura"].iloc[1] == pytest.approx(0.0)
    assert h["reconstruida"].all()


def test_fuera_rango_sensor():
    df = lecturas(horas=2)
    df.loc[_hora("2026-11-10 01:20"), "phase_c_current_a"] = 101.5
    h = clean.regularizar(df, cfg())
    assert h["fuera_rango_sensor"].tolist() == [False, True]


def test_marcas_eventos_y_usar_entrenamiento():
    df = lecturas(horas=5)
    hueco = (df.index > _hora("2026-11-10 03:10")) & (df.index < _hora("2026-11-10 03:40"))
    df.loc[_hora("2026-11-10 02:20"), "phase_a_current_a"] = 105
    h = clean.regularizar(df[~hueco], cfg())
    eventos = pd.DataFrame({
        "inicio_utc": pd.to_datetime(["2026-11-10 00:10", "2026-11-10 01:00", "2026-11-10 04:30"],
                                     utc=True),
        # el segundo termina justo en la frontera de las 02:00: no toca la hora de las 02:00
        "fin_utc": pd.to_datetime(["2026-11-10 00:20", "2026-11-10 02:00", None], utc=True),
        "tipo": ["a", "b", "c"],
        "descripcion": ["", "", ""],
        "accion": ["marcar", "excluir", "nota"],
    })
    m = clean.marcar_calidad(h, eventos, cfg())
    assert m["marca"].tolist() == ["evento", "evento", "fuera_rango_sensor", "ok", "ok"]
    # la saturación del sensor es informativa: la hora de las 02:00 sí se usa;
    # la de las 03:00 no, por cobertura baja
    assert m["usar_entrenamiento"].tolist() == [False, False, True, False, True]


def test_hora_con_lecturas_sobre_rango_es_informativa_y_se_usa():
    df = lecturas(horas=2)  # 10 s: 360 lecturas por hora
    sobre = (df.index >= _hora("2026-11-10 01:10")) & (df.index < _hora("2026-11-10 01:40"))
    df.loc[sobre, "phase_c_current_a"] = 104.0  # 180 lecturas saturadas: la mitad de la hora
    df.loc[_hora("2026-11-10 00:30"), "phase_a_current_a"] = 100.0  # justo en el límite: no
    h = clean.marcar_calidad(clean.regularizar(df, cfg()), sin_eventos(), cfg())
    assert h["fuera_rango_sensor"].tolist() == [False, True]
    assert h["frac_sobre_rango"].to_numpy() == pytest.approx([0.0, 180 / 360])
    assert h["marca"].tolist() == ["ok", "fuera_rango_sensor"]
    assert h["usar_entrenamiento"].tolist() == [True, True]


def test_umbral_de_fraccion_saturada_excluye_si_se_baja():
    df = lecturas(horas=2)
    sobre = (df.index >= _hora("2026-11-10 01:10")) & (df.index < _hora("2026-11-10 01:40"))
    df.loc[sobre, "phase_c_current_a"] = 104.0
    c = cfg()
    c["calidad"]["frac_max_sobre_rango"] = 0.25
    h = clean.marcar_calidad(clean.regularizar(df, c), sin_eventos(), c)
    assert h["usar_entrenamiento"].tolist() == [True, False]


def test_energia_diaria_coincide_con_el_contador_entre_medianoches():
    df = lecturas(inicio="2026-11-10 00:00", horas=48, paso_s=60)
    # potencia variable para que la prueba no sea trivial; el contador se integra a partir de ella
    rng = np.random.default_rng(42)
    p = rng.uniform(500, 9000, len(df))
    df["phase_a_active_power_w"] = p * 0.6
    df["phase_c_active_power_w"] = p * 0.4
    e = np.concatenate([[0], np.cumsum(p[1:] * 60 / 3600)])
    df["phase_a_total_active_energy_wh"] = 1000 + 0.6 * e
    df["phase_c_total_active_energy_wh"] = 500 + 0.4 * e
    ds, _ = clean.construir_dataset(cfg(), crudos=df, eventos=sin_eventos(), clima=None)

    contador = df["phase_a_total_active_energy_wh"] + df["phase_c_total_active_energy_wh"]
    dia = ds.loc[_hora("2026-11-10 00:00"):_hora("2026-11-10 23:00"), "energia_kwh"].sum()
    esperado = contador[_hora("2026-11-11 00:00")] - contador[_hora("2026-11-10 00:00")]
    assert len(ds.loc["2026-11-10"]) == 24
    assert dia == pytest.approx(esperado / 1000)


def test_construir_dataset_produce_columnas_completas():
    ds, avisos = clean.construir_dataset(cfg(), crudos=lecturas(horas=2), eventos=sin_eventos(),
                                         clima=None)
    for col in ["energia_kwh", "p_media_kw", "p_max_kw", "n_lecturas", "cobertura",
                "fuera_rango_sensor", "marca", "usar_entrenamiento", "ts_local", "dia_operativo",
                "tipo_dia", "hora", "ventana_aires", "temp_c", "punto_rocio_c"]:
        assert col in ds.columns
    assert ds["temp_c"].isna().all()
    assert avisos and "clima" in avisos[0]
    texto = clean.informe_calidad(ds, cfg(), avisos)
    assert "Horas totales: 2" in texto
