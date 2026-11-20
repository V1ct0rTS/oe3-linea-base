"""Selección (T33), línea base (T34, T35), EnPI (T36), figuras e informe, con datos sintéticos."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sinteticos import cfg as cfg_base

from oe3 import baseline, enpi, evaluate, features, figuras, informe


def cfg():
    c = cfg_base()
    c["validacion"] = {"ventana_inicial_dias": 3, "horizonte_dias": 1}
    c["datos"] = {"inicio": None, "fin": None}
    c["seleccion"] = {"tolerancia_cvrmse_pp": 2, "orden_complejidad": ["M0", "M1", "M2"]}
    c["proyecto"] = {"semilla": 42}
    c["linea_base"] = {"entrenamiento_inicio": date(2026, 11, 3),
                       "entrenamiento_fin": date(2026, 11, 9), "umbral_sigma": 3}
    return c


def dataset(dias=10, inicio="2026-11-02 06:00", semilla=42):
    """Dataset horario sintético con las columnas que usan la línea base y el informe."""
    idx = pd.date_range(pd.Timestamp(inicio, tz="America/Bogota").tz_convert("UTC"),
                        periods=24 * dias, freq="h", name="hora_utc")
    df = features.agregar_calendario(pd.DataFrame(index=idx), cfg())
    rng = np.random.default_rng(semilla)
    df["temp_c"] = 28 + 4 * np.sin(2 * np.pi * (df["hora"] - 9) / 24) + rng.normal(0, 1, len(df))
    df["punto_rocio_c"] = 24 + rng.normal(0, 0.8, len(df))
    df["energia_kwh"] = (5 + 0.25 * df["hora"] + 3 * (df["tipo_dia"] == "laborable")
                         + rng.normal(0, 0.4, len(df)))
    df["p_media_kw"] = df["energia_kwh"]
    df["usar_entrenamiento"] = True
    df["fuera_rango_sensor"] = False
    return df


def _matriz(filas):
    return pd.DataFrame(filas, columns=["modelo", "n_pliegues", "p", "cv_rmse_prueba_media"])


# --------------------------------------------------------------------------------- selección


def test_seleccion_elige_el_mas_simple_dentro_de_la_tolerancia():
    m = _matriz([["M0", 3, 46, 20.0], ["M1", 3, 48, 18.5]])
    assert evaluate.seleccionar_modelo(m, cfg())[0] == "M0"  # 1,5 pp del mejor: dentro
    m = _matriz([["M0", 3, 46, 20.6], ["M1", 3, 48, 18.5]])
    assert evaluate.seleccionar_modelo(m, cfg())[0] == "M1"  # 2,1 pp: fuera


def test_seleccion_ignora_modelos_sin_pliegues_y_sin_pliegues_usa_m0():
    m = _matriz([["M0", 0, 46, np.nan], ["M1", 3, 48, 18.5]])
    assert evaluate.seleccionar_modelo(m, cfg())[0] == "M1"
    modelo, texto = evaluate.seleccionar_modelo(
        _matriz([["M0", 0, 46, np.nan], ["M1", 0, 48, np.nan]]), cfg())
    assert modelo == "M0" and "No hay pliegues" in texto
    assert "**M0**" in evaluate.informe_seleccion(modelo, texto, cfg())


# -------------------------------------------------------------------------------- línea base


def test_periodos_por_dia_operativo():
    df = dataset(dias=10)  # días operativos 2 a 11 nov
    p = baseline.asignar_periodo(df, cfg())
    por_dia = pd.Series(p.to_numpy(), index=df["dia_operativo"]).groupby(level=0).first()
    assert por_dia[date(2026, 11, 2)] == "previo"
    assert por_dia[date(2026, 11, 3)] == "entrenamiento"
    assert por_dia[date(2026, 11, 9)] == "entrenamiento"
    assert por_dia[date(2026, 11, 10)] == "reporte"


def test_dias_despues_de_datos_fin_quedan_fuera_del_reporte():
    # sesión 16: la exportación trae horas del día siguiente a datos.fin; no entran al reporte
    c = cfg()
    c["datos"]["fin"] = date(2026, 11, 10)
    df = dataset(dias=10)  # días operativos 2 a 11 nov
    p = baseline.asignar_periodo(df, c)
    por_dia = pd.Series(p.to_numpy(), index=df["dia_operativo"]).groupby(level=0).first()
    assert por_dia[date(2026, 11, 10)] == "reporte"
    assert por_dia[date(2026, 11, 11)] == "posterior"
    art = baseline.entrenar(df, c, "M0")
    lb, _ = baseline.aplicar(df, c, art)
    assert lb.loc[lb["periodo"] == "posterior", "cusum_kwh"].isna().all()


class _ModeloFijo:
    """Predice un valor constante, salvo NaN en las posiciones indicadas."""

    def __init__(self, valor, nan_en=()):
        self.valor, self.nan_en = valor, nan_en

    def predecir(self, df):
        pred = pd.Series(self.valor, index=df.index, dtype=float)
        pred.iloc[list(self.nan_en)] = np.nan
        return pred


def test_cusum_es_la_suma_acumulada_de_las_desviaciones_del_reporte():
    df = pd.DataFrame({
        "energia_kwh": [5.0, 6.0, 7.0, 4.0, 9.0, 5.5],
        "periodo": ["entrenamiento", "entrenamiento", "reporte", "reporte", "reporte", "reporte"],
        "usar_entrenamiento": [True] * 6,
    })
    out = baseline.energia_esperada(_ModeloFijo(5.0, nan_en=[4]), df, umbral_sigma=3, sigma=0.5)
    assert out["desviacion_kwh"].tolist()[:4] == [0.0, 1.0, 2.0, -1.0]
    # reporte: 2, −1, (sin predicción → 0), 0,5 → acumulado 2, 1, 1, 1,5
    assert out["cusum_kwh"].tolist()[2:] == [2.0, 1.0, 1.0, 1.5]
    assert out["cusum_kwh"].iloc[:2].isna().all()
    assert out["fuera_banda"].tolist() == [False, False, True, False, False, False]


def test_cusum_solo_acumula_horas_utilizables():
    df = pd.DataFrame({
        "energia_kwh": [7.0, 0.2, 4.0, 5.5],  # la segunda hora es un corte de energía
        "periodo": ["reporte"] * 4,
        "usar_entrenamiento": [True, False, True, True],
    })
    out = baseline.energia_esperada(_ModeloFijo(5.0), df, umbral_sigma=3, sigma=0.5)
    assert out["desviacion_kwh"].iloc[1] == pytest.approx(-4.8)  # se conserva la desviación
    # reporte: 2, (no utilizable → 0), −1, 0,5 → acumulado 2, 2, 1, 1,5
    assert out["cusum_kwh"].tolist() == pytest.approx([2.0, 2.0, 1.0, 1.5])


def test_fuera_de_rango_marca_valores_fuera_del_90_110():
    train = pd.DataFrame({"temp_c": [20.0, 30.0], "punto_rocio_c": [20.0, 25.0]})
    rango = baseline.rango_aplicabilidad(train)
    assert rango["temp_c"] == pytest.approx((18.0, 33.0))
    df = pd.DataFrame({"temp_c": [17.9, 18.0, 33.0, 33.1, 25.0, np.nan],
                       "punto_rocio_c": [22.0] * 6})
    assert baseline.marcar_fuera_de_rango(df, rango).tolist() == [
        True, False, False, True, False, False]


def test_construir_linea_base_entrena_solo_con_horas_utilizables_del_entrenamiento():
    df = dataset(dias=10)
    df.loc[df.index[40], "energia_kwh"] = 1e6
    df.loc[df.index[40], "usar_entrenamiento"] = False
    lb, info = baseline.construir_linea_base(df, cfg(), "M0")
    assert info["horas_entrenamiento"] == 7 * 24 - 1
    assert info["horas_reporte"] == 2 * 24
    assert lb["esperado_kwh"].max() < 100  # la hora extrema no entró al modelo
    for col in ["esperado_kwh", "desviacion_kwh", "periodo", "cusum_kwh", "fuera_banda",
                "fuera_de_rango"]:
        assert col in lb.columns


# --------------------------------------------------------------------------------------- EnPI


def test_suma_de_enpi_diarios_coincide_con_la_suma_horaria():
    df = dataset(dias=10)
    lb, _ = baseline.construir_linea_base(df, cfg(), "M0")
    lb.loc[lb.index[230], "esperado_kwh"] = np.nan  # una hora sin predicción en el reporte
    lb["desviacion_kwh"] = lb["energia_kwh"] - lb["esperado_kwh"]
    d = enpi.calcular_enpi(lb)
    assert d["desviacion_kwh"].sum() == pytest.approx(np.nansum(lb["desviacion_kwh"]))
    assert d["energia_esperada_kwh"].sum() == pytest.approx(np.nansum(lb["esperado_kwh"]))
    assert d["energia_medida_total_kwh"].sum() == pytest.approx(lb["energia_kwh"].sum())
    con_pred = lb["esperado_kwh"].notna()
    assert d["energia_medida_kwh"].sum() == pytest.approx(lb.loc[con_pred, "energia_kwh"].sum())
    assert d["desviacion_acumulada_kwh"].dropna().iloc[-1] == pytest.approx(
        np.nansum(lb.loc[lb["periodo"] == "reporte", "desviacion_kwh"]))
    assert d.loc[date(2026, 11, 11), "completo"] == np.False_  # tiene una hora sin predicción
    assert d.loc[date(2026, 11, 10), "completo"] == np.True_


def test_desviacion_acumulada_del_enpi_coincide_con_el_cusum():
    df = dataset(dias=10)
    no_util = df.index[(df["dia_operativo"] >= date(2026, 11, 10)).to_numpy()][::7]
    df.loc[no_util, "usar_entrenamiento"] = False
    df.loc[no_util, "energia_kwh"] = 0.1  # p. ej. un corte de energía
    lb, _ = baseline.construir_linea_base(df, cfg(), "M0")
    d = enpi.calcular_enpi(lb)
    reporte = lb[lb["periodo"] == "reporte"]
    assert d["desviacion_acumulada_kwh"].dropna().iloc[-1] == pytest.approx(
        reporte["cusum_kwh"].iloc[-1])
    # la desviación del día sigue incluyendo todas las horas con predicción
    assert d["desviacion_kwh"].sum() == pytest.approx(np.nansum(lb["desviacion_kwh"]))
    assert (d.loc[d["periodo"] == "reporte", "desviacion_kwh"]
            < d.loc[d["periodo"] == "reporte", "desviacion_utilizable_kwh"]).all()


# ------------------------------------------------------------------------- figuras e informe


def test_md_a_html_convierte_tablas_listas_y_negritas():
    texto = informe.md_a_html("# T\n\n- uno **dos**\n\n| a | b |\n|---|---:|\n| 1 | 2 |\n")
    assert "<li>uno <strong>dos</strong></li>" in texto
    assert "<th>a</th>" in texto and "<td>2</td>" in texto and "---" not in texto
    assert "<h" not in texto.split("<ul>")[0]  # el título principal se omite


def test_informe_se_genera_en_carpeta_temporal(tmp_path):
    c = cfg()
    lb, info = baseline.construir_linea_base(dataset(dias=10), c, "M0")
    tabla = enpi.calcular_enpi(lb)
    rutas = figuras.guardar_figuras(lb, tabla, c, "M0", tmp_path / "figuras")
    assert len(rutas) == 5 and all(r.exists() and r.stat().st_size > 0 for r in rutas.values())
    matriz = _matriz([["M0", 0, 46, np.nan], ["M1", 0, 48, np.nan]])
    salida = informe.generar_informe(
        tmp_path / "informe.html", cfg=c, calidad_md="# Calidad\n\n- Horas totales: 240\n",
        matriz=matriz, matriz_md="# Matriz\n\n| modelo | p |\n|---|---:|\n| M0 | 46 |\n",
        seleccion_md="# Selección\n\n**M0**. Sin pliegues.\n", lb=lb, info=info, enpi=tabla,
        figuras=rutas)
    html = salida.read_text(encoding="utf-8")
    assert html.count("data:image/png;base64,") == 5
    for titulo in ["Datos y calidad", "Modelos y matriz comparativa", "Modelo seleccionado",
                   "Línea base y CUSUM", "EnPI diario", "Limitaciones"]:
        assert titulo in html
    # sesión 17 (análisis v1.1): el informe ya no declara el análisis como provisional
    assert "Resultados provisionales" not in html
    assert "src=\"figuras/" not in html  # nada enlazado por ruta: todo incrustado
