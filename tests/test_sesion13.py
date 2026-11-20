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
           5: 0.8, 6: -0.8}                              # no_laborable: suma 0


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
    # 5 y 6 son siempre no_laborable; 0–4 siempre laborable (incluidos los festivos del 2 y el 16)
    assert ((df["dia_semana"] >= 5) == (df["tipo_dia"] == "no_laborable")).all()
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


# ----------------------------------------------------------- descriptor y suficiencia por día


def test_descriptor_por_dia_semana_a_mano():
    from test_exploratorio import cfg as cfg_exploratorio
    from test_exploratorio import dataset as dataset_exploratorio

    from oe3 import exploratorio

    df = dataset_exploratorio(dias=14)  # 2–15 nov; el lunes 2 es festivo (domingo)
    # sumar a cada día operativo una energía conocida según su día de la semana
    extra = {0: 24.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0, 6: 12.0}
    df["energia_kwh"] = df["energia_kwh"] + df["dia_semana"].map(extra) / 24
    por_dia, por_tipo = exploratorio.descriptores(df, cfg_exploratorio())
    t = exploratorio.descriptores_dia_semana(por_dia).set_index("dia_semana")
    assert t.index.tolist() == list(range(7))
    assert t.loc[6, "dia"] == "domingo o festivo"
    # días completos: lunes solo el 9 (el 2 es festivo), domingos 8 y 15 más el festivo 2
    assert t["dias"].tolist() == [1, 2, 2, 2, 2, 2, 3]
    base = 12 * 2.0 + 12 * 4.0  # 72 kWh por día sin el extra
    assert t.loc[0, "energia_kwh"] == pytest.approx(base + 24)
    assert t.loc[6, "energia_kwh"] == pytest.approx(base + 12)
    prom_lab = (base + 24 + 8 * base) / 9
    assert t.loc[0, "promedio_tipo_kwh"] == pytest.approx(prom_lab)
    assert t.loc[0, "diferencia_kwh"] == pytest.approx(base + 24 - prom_lab)
    assert t.loc[3, "diferencia_kwh"] == pytest.approx(base - prom_lab)
    prom_no_laborable = por_tipo.set_index("tipo_dia").loc["no_laborable", "energia_kwh"]
    assert t.loc[5, "diferencia_kwh"] == pytest.approx(base - prom_no_laborable)


def test_descriptor_por_dia_semana_sin_datos_lista_los_siete_dias():
    from oe3 import exploratorio

    t = exploratorio.descriptores_dia_semana(pd.DataFrame())
    assert t["dias"].tolist() == [0] * 7 and t["energia_kwh"].isna().all()


def test_suficiencia_cuenta_dias_utilizables_por_dia_semana():
    from test_sesion8 import cfg as cfg_sesion8

    from oe3 import suficiencia

    c = cfg_sesion8()
    c["datos"] = {"inicio": None, "fin": None}
    c["linea_base"] = {"entrenamiento_fin": None}
    df = dataset(dias=14)  # 2–15 nov: lunes 2 festivo
    df.loc[df["dia_operativo"] == date(2026, 11, 11), "usar_entrenamiento"] = False  # miércoles
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = suficiencia.evaluar_suficiencia(df, c)
    assert r["dias_por_dia_semana"] == {0: 1, 1: 2, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3}
    md = suficiencia.informe_suficiencia(r)
    assert "lunes 1, martes 2, miércoles 1" in md and "domingo o festivo 3" in md


def test_informe_muestra_el_descriptor_por_dia_semana(tmp_path):
    from test_exploratorio import cfg as cfg_exploratorio
    from test_exploratorio import dataset as dataset_exploratorio

    from oe3 import exploratorio, informe

    c = cfg_exploratorio()
    c["datos"] = {"inicio": None, "fin": None}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = exploratorio.ejecutar(dataset_exploratorio(dias=14), c, tmp_path)
    html = informe._seccion_exploratorio(r)
    assert "Por día de la semana" in html and "domingo o festivo" in html
    assert "diferencia_kwh" in html


def test_hora_de_la_semana_con_lunes_festivos_no_es_suficiente():
    """Especificación de la sesión 13: en la hora de la semana un festivo cuenta como domingo.
    Del 2 nov al 6 dic de 2026 hay 5 lunes, pero el 2 y el 16 son festivos: los lunes quedan
    con 3 observaciones por hora (< 4) y la hora de la semana no es suficiente; los domingos
    reciben 5 + 2 = 7."""
    from test_exploratorio import dataset as dataset_exploratorio
    from test_sesion8 import cfg as cfg_sesion8

    from oe3 import suficiencia

    c = cfg_sesion8()
    c["datos"]["fin"] = date(2027, 1, 31)
    df = dataset_exploratorio(dias=35)  # días operativos 2 nov – 6 dic 2026
    lunes = df[pd.to_datetime(df["dia_operativo"]).dt.day_of_week == 0]
    assert sorted(set(lunes["dia_operativo"])) == [date(2026, 11, d) for d in (2, 9, 16, 23, 30)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = suficiencia.evaluar_suficiencia(df, c)
    assert r["franjas_hsem_ok"] == 168 - 24  # las 24 horas del lunes, con 3 observaciones
    assert r["granularidad"] != "hora de la semana"
    assert r["dias_por_dia_semana"][0] == 3 and r["dias_por_dia_semana"][6] == 7
