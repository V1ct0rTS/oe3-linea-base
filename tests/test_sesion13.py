"""Sesión 13: día de la semana, M1 con efecto por día de la semana y M2 con dia_semana."""

import warnings
from datetime import date

import numpy as np
import pandas as pd
import pytest
from test_models_evaluate import cfg, dataset, perfil

from oe3 import evaluate, features, models

# Efectos por día de la semana con suma cero dentro de cada tipo de día.
EFECTOS = {0: 1.0, 1: -0.5, 2: 0.2, 3: -0.4, 4: -0.3,  # laborable: suma 0
           5: 0.8, 6: -0.8}                              # finde: suma 0


def con_efectos(df, efectos=EFECTOS):
    """Energía exacta = perfil[hora, tipo_dia] + efecto[dia_semana] (sin ruido)."""
    df = df.copy()
    base = np.array([perfil(h, t) for h, t in zip(df["hora"], df["tipo_dia"])])
    df["energia_kwh"] = base + df["dia_semana"].map(efectos).to_numpy()
    return df


# ------------------------------------------------------------------------------- dia_semana


def test_dia_semana_del_dia_operativo_con_festivo_como_domingo():
    dias = pd.Series([date(2026, 11, 13), date(2026, 11, 14), date(2026, 11, 15),
                      date(2026, 11, 16), date(2026, 11, 17)])
    # viernes, sábado, domingo, lunes festivo (Independencia de Cartagena) → domingo, martes
    assert features.dia_semana(dias).tolist() == [4, 5, 6, 6, 1]


def test_madrugada_del_sabado_es_viernes_y_tipo_coincide_con_dia_semana():
    df = dataset(dias=28)
    sabado_2am = df[df["ts_local"] == pd.Timestamp("2026-11-14 02:00", tz="America/Bogota")]
    assert sabado_2am["dia_semana"].item() == 4 and sabado_2am["tipo_dia"].item() == "laborable"
    # 5 y 6 son siempre finde; 0–4 siempre laborable (incluidos los festivos del 2 y el 16)
    assert ((df["dia_semana"] >= 5) == (df["tipo_dia"] == "finde")).all()
    lunes_festivos = df["dia_operativo"].isin([date(2026, 11, 2), date(2026, 11, 16)])
    assert (df.loc[lunes_festivos, "dia_semana"] == 6).all()


# --------------------------------------------------------------------------------------- M1


def test_m1_recupera_efectos_por_dia_conocidos():
    df = con_efectos(dataset(dias=28))
    m = models.ajustar_m1(df)
    for (hora, tipo), valor in m.nivel.items():
        assert valor == pytest.approx(perfil(hora, tipo))
    assert m.efecto.to_dict() == pytest.approx(EFECTOS)
    assert m.p == 48 + (7 - 2)
    assert m.predecir(df).to_numpy() == pytest.approx(df["energia_kwh"].to_numpy())


def test_m1_suma_cero_dentro_de_cada_tipo():
    rng = np.random.default_rng(1)
    df = con_efectos(dataset(dias=28))
    df["energia_kwh"] += rng.normal(0, 0.5, len(df))
    m = models.ajustar_m1(df)
    assert m.efecto.loc[[0, 1, 2, 3, 4]].sum() == pytest.approx(0, abs=1e-9)
    assert m.efecto.loc[[5, 6]].sum() == pytest.approx(0, abs=1e-9)


def test_m1_asigna_efecto_0_a_un_dia_no_visto():
    df = con_efectos(dataset(dias=28))
    miercoles = (df["dia_semana"] == 2).to_numpy()
    m = models.ajustar_m1(df[~miercoles])
    assert 2 not in m.efecto.index
    assert m.p == 48 + (6 - 2)
    assert m.efecto.loc[[0, 1, 3, 4]].sum() == pytest.approx(0, abs=1e-9)
    # el miércoles recibe el nivel de su hora × tipo: el promedio de los laborables vistos
    pred = m.predecir(df[miercoles])
    nivel = m.nivel.reindex(pd.MultiIndex.from_frame(df.loc[miercoles, ["hora", "tipo_dia"]]))
    assert pred.to_numpy() == pytest.approx(nivel.to_numpy())
    assert pred.notna().all()


def test_m1_coincide_con_m0_con_un_solo_dia_por_tipo():
    rng = np.random.default_rng(2)
    df = dataset(dias=28)
    df = df[df["dia_semana"].isin([2, 5])].copy()  # solo miércoles y sábados
    df["energia_kwh"] += rng.normal(0, 0.7, len(df))
    m1, m0 = models.ajustar_m1(df), models.ajustar_m0(df)
    assert m1.p == m0.p == 48
    assert (m1.efecto == 0).all()
    assert m1.predecir(df).to_numpy() == pytest.approx(m0.predecir(df).to_numpy())


def test_m1_no_lee_el_clima_y_compite_en_la_evaluacion():
    df = con_efectos(dataset(dias=10)).drop(columns=["temp_c", "punto_rocio_c"])
    c = cfg(ventana=7)
    c["modelos"] = {"usar_clima": False}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        matriz, *_ = evaluate.evaluar(df, c)
    assert matriz["modelo"].tolist() == ["M0", "M1", "M2"]
    assert "MC" not in set(matriz["modelo"])


# --------------------------------------------------------------------------------------- M2


def test_m2_usa_dia_semana_en_lugar_de_tipo_dia():
    c = cfg()
    c["modelos"] = {"usar_clima": False}
    df = con_efectos(dataset(dias=14))
    x = models._matriz_m2(df, con_clima=False)
    assert x.shape[1] == 3
    assert x[:, 1] == pytest.approx(df["dia_semana"].to_numpy(float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m2 = models.ajustar_m2(df, c)
    assert m2.estimador.n_features_in_ == 3
    assert list(m2.estimador.is_categorical_) == [True, True, False]
    c["modelos"]["usar_clima"] = True
    assert models._matriz_m2(df, con_clima=True).shape[1] == 5
