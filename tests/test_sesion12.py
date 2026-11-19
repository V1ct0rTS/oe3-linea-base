"""Sesión 12: línea base sin clima (modelos.usar_clima = false).

Con false, ningún modelo candidato lee columnas de clima, se desactivan el rango de
aplicabilidad y su disparador, y el flujo corre sin archivo de clima. El clima sigue siendo
evidencia del análisis exploratorio.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sinteticos import cfg as cfg_sinteticos
from sinteticos import lecturas, sin_eventos
from test_sesion10 import cfg as cfg_sesion10
from test_sesion10 import dataset

from oe3 import baseline, clean, evaluate, models, protocolo, registry, suficiencia, triggers
from oe3.config import cargar_config

CLIMA = ["temp_c", "punto_rocio_c"]


def cfg(usar_clima=False):
    c = cfg_sesion10()
    c["modelos"] = {"usar_clima": usar_clima}
    c["suficiencia"] = {"obs_min_por_franja": 4}
    return c


def _sin_avisos(funcion, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return funcion(*args, **kwargs)


# ------------------------------------------------------------------------- opción y candidatos


def test_config_del_repositorio_excluye_el_clima():
    assert models.usar_clima(cargar_config()) is False


def test_sin_la_clave_se_conserva_el_comportamiento_con_clima():
    assert models.usar_clima({}) is True
    assert models.usar_clima(None) is True
    assert list(evaluate.modelos_candidatos(cfg_sesion10())) == ["M0", "M1", "M2"]


def test_candidatos_m0_m1_m2_y_nunca_mc():
    # sesión 13: M1 es de calendario (no usa clima); MC, el modelo con clima, nunca compite
    for c in (cfg(), cfg(usar_clima=True)):
        assert list(evaluate.modelos_candidatos(c)) == ["M0", "M1", "M2"]


# ------------------------------------------------------- ningún candidato recibe columnas de clima


def test_ningun_candidato_lee_columnas_de_clima():
    """Sin las columnas de clima en el dataset, cualquier lectura daría KeyError."""
    c = cfg()
    df = dataset().drop(columns=CLIMA)
    matriz, *_ = _sin_avisos(evaluate.evaluar, df, c)
    assert matriz["modelo"].tolist() == ["M0", "M1", "M2"]
    assert (matriz["n_pliegues"] == 7).all()  # días 2–13 nov con ventana inicial de 5
    assert (matriz["horas_sin_prediccion"] == 0).all()
    for nombre in evaluate.modelos_candidatos(c):
        art = _sin_avisos(baseline.entrenar, df, c, nombre)
        _, info = baseline.aplicar(df, c, art)
        assert info["horas_sin_prediccion"] == 0, nombre


def test_m2_sin_clima_usa_solo_calendario_y_horario():
    c = cfg()
    df = dataset()
    m2 = _sin_avisos(models.ajustar_m2, df, c)
    assert m2.con_clima is False
    assert m2.estimador.n_features_in_ == 3
    assert models.entradas_m2(False) == ["hora", "dia_semana", "ventana_aires"]
    # el clima no cambia la predicción: con valores absurdos o vacíos da lo mismo
    alterado = df.copy()
    alterado["temp_c"] = 1000.0
    alterado["punto_rocio_c"] = np.nan
    pd.testing.assert_series_equal(m2.predecir(df), m2.predecir(alterado))
    pd.testing.assert_series_equal(m2.predecir(df), m2.predecir(df.drop(columns=CLIMA)))


def test_con_clima_m2_sigue_usando_el_clima():
    m2 = _sin_avisos(models.ajustar_m2, dataset(), cfg(usar_clima=True))
    assert m2.con_clima is True and m2.estimador.n_features_in_ == 5


def test_seleccion_sin_clima_no_aplica_la_regla_del_clima_ni_admite_mc():
    c = cfg()
    matriz = pd.DataFrame({
        "modelo": ["M0", "M1", "M2", "MC"], "n_pliegues": [6, 6, 6, 6],
        "cv_rmse_prueba_media": [21.0, 22.5, 22.0, 15.0],  # MC sería el mejor si se admitiera
        "clima_significativo": [False] * 4})
    modelo, explicacion = evaluate.seleccionar_modelo(matriz, c)
    assert modelo == "M0"
    assert "excluye el clima" in explicacion and "candidatos M0, M1, M2," in explicacion
    # M2 sin clima no se excluye por la regla del clima aunque el clima no sea significativo
    matriz["cv_rmse_prueba_media"] = [30.0, 25.0, 20.0, 15.0]
    assert evaluate.seleccionar_modelo(matriz, c)[0] == "M2"


def test_suficiencia_sin_clima_no_condiciona_m2_al_clima():
    r = _sin_avisos(suficiencia.evaluar_suficiencia, dataset(), cfg(), clima_significativo=False)
    assert r["modelos"]["M1"] == r["modelos"]["M2"] == "admitido (solo calendario y horario)"
    assert "MC" not in r["modelos"]


# --------------------------------------------------------------- rango y disparador desactivados


def test_sin_clima_no_hay_rango_ni_disparador_del_clima():
    c = cfg()
    df = dataset()
    # reporte con clima muy fuera del entrenamiento: con clima dispararía la alerta
    rep = (pd.to_datetime(df["dia_operativo"]) > pd.Timestamp("2026-11-13")).to_numpy()
    df.loc[rep, "temp_c"] = 60.0
    art = _sin_avisos(baseline.entrenar, df, c, "M0")
    assert art["rango"] == {}
    lb, info = baseline.aplicar(df, c, art)
    assert not lb["fuera_de_rango"].any() and info["rango"] == {}
    r = triggers.evaluar_todo(lb, sin_eventos(), c, {"sigma": 5.0, "origen": "prueba"})
    assert "fuera_rango" not in set(r["alertas"]["disparador"])
    fila = r["estado"].set_index("disparador").loc["fuera_rango"]
    assert not fila["en_alerta"] and "desactivado" in fila["detalle"]

    # una versión entrenada antes de la decisión (con rango) tampoco marca horas
    c_clima = cfg(usar_clima=True)
    art_clima = _sin_avisos(baseline.entrenar, df, c_clima, "M0")
    assert art_clima["rango"]
    assert not baseline.aplicar(df, c, art_clima)[0]["fuera_de_rango"].any()
    lb_clima, _ = baseline.aplicar(df, c_clima, art_clima)
    assert lb_clima.loc[rep, "fuera_de_rango"].all()
    r_clima = triggers.evaluar_todo(lb_clima, sin_eventos(), c_clima, {"sigma": 5.0,
                                                                       "origen": "prueba"})
    assert "fuera_rango" in set(r_clima["alertas"]["disparador"])


# ----------------------------------------------------------------- el flujo corre sin clima


def _cfg_manifiesto_sin_archivo(tmp_path, usar_clima):
    """MANIFEST.csv que registra una descarga de clima que no está en disco (como en un clon
    nuevo, donde data/ no se versiona)."""
    crudos, externos = tmp_path / "raw", tmp_path / "external"
    crudos.mkdir(parents=True)
    externos.mkdir(parents=True)
    (crudos / "MANIFEST.csv").write_text(
        "archivo,sha256,origen,fecha_extraccion,filas,notas\n"
        "exp.csv,abc,grafana-export,x,1,\n"
        f"../external/no_esta.csv,{'0' * 64},open-meteo-api,2026-11-13T20:02:09Z,168,\n",
        encoding="utf-8")
    c = cfg_sinteticos()
    c["datos"] = {"crudos": str(crudos), "externos": str(externos)}
    c["modelos"] = {"usar_clima": usar_clima}
    return c


def test_depuracion_sin_archivo_de_clima(tmp_path):
    c = _cfg_manifiesto_sin_archivo(tmp_path, usar_clima=False)
    ds, avisos = clean.construir_dataset(c, crudos=lecturas(horas=3), eventos=sin_eventos())
    assert ds["temp_c"].isna().all() and ds["punto_rocio_c"].isna().all()
    assert ds["energia_kwh"].notna().all()
    assert any("no usa clima" in a for a in avisos)
    # con clima en la línea base, el archivo faltante sigue siendo un error
    c_clima = _cfg_manifiesto_sin_archivo(tmp_path / "con", usar_clima=True)
    with pytest.raises(FileNotFoundError):
        clean.construir_dataset(c_clima, crudos=lecturas(horas=3), eventos=sin_eventos())


def test_flujo_completo_con_clima_vacio():
    """Lo que produce la depuración sin archivo de clima: columnas de clima vacías. Validación,
    selección, línea base, disparadores y registro funcionan y predicen todas las horas."""
    c = cfg()
    df = dataset()
    df[CLIMA] = np.nan
    matriz, _, pred, _ = _sin_avisos(evaluate.evaluar, df, c)
    matriz = _sin_avisos(evaluate.anotar_clima, matriz, df, c)
    modelo, explicacion = evaluate.seleccionar_modelo(matriz, c)
    assert modelo in ("M0", "M1", "M2") and "excluye el clima" in explicacion
    art = _sin_avisos(baseline.entrenar, df, c, modelo)
    lb, info = baseline.aplicar(df, c, art)
    assert info["horas_reporte"] == 6 * 24 and info["horas_sin_prediccion"] == 0
    sigma = triggers.estimar_sigma(lb, c, pred, modelo)
    r = triggers.evaluar_todo(lb, sin_eventos(), c, sigma)
    assert r["estado"]["disparador"].tolist().count("fuera_rango") == 1


def test_formula_y_aviso_del_registro():
    c = cfg()
    df = dataset()
    art = _sin_avisos(baseline.entrenar, df, c, "M2")
    art["modelo_nombre"] = "M2"
    assert "sin clima" in registry.formula(art)
    art_mc = _sin_avisos(baseline.entrenar, df, cfg(usar_clima=True), "MC")
    assert registry.formula(art_mc) == registry.FORMULAS["MC"]
    assert registry._usa_clima(art_mc) and not registry._usa_clima(art)
    art_m1 = _sin_avisos(baseline.entrenar, df, cfg(usar_clima=True), "M1")
    assert "dia_semana" in registry.formula(art_m1) and not registry._usa_clima(art_m1)


# --------------------------------------------------------------------------------- protocolo


def test_protocolo_documenta_la_decision_solo_sin_clima():
    md = protocolo.generar(cargar_config())
    decision = md[md.index("### Decisión: la línea base excluye el clima"):md.index("## 4.")]
    for texto in ("p OLS = 0,328", "p OLS = 0,062 y p HAC = 0,036", "no cumple la regla",
                  "MC (OLS con hora", "22,14 %", "21,22 %", "6 pliegues", "cerca del umbral", "revisarse",
                  "Antecedente", "p OLS = 0,067", "ISO 50006", "Circular 088 de 2023",
                  "se excluyen", "noviembre y diciembre de 2026", "sesgo en el CUSUM"):
        assert texto in decision, texto
    # la evidencia principal (7–17 nov) va antes que el antecedente del 13 nov
    assert decision.index("p OLS = 0,328") < decision.index("Antecedente")
    assert "| fuera de rango del clima | desactivado" in md
    filas = {f["clave"]: f for f in protocolo.tabla_parametros(cargar_config())}
    assert filas["modelos.usar_clima"]["estado"] == protocolo.JUSTIFICADO

    con_clima = cargar_config()
    con_clima["modelos"]["usar_clima"] = True
    md_clima = protocolo.generar(con_clima)
    assert "### Decisión: la línea base excluye el clima" not in md_clima
    assert "| fuera de rango del clima | > 20%" in md_clima


def test_evidencia_del_clima_sin_datos_no_detiene_el_flujo():
    """Sin horas con clima, el efecto y la potencia quedan sin estimación (NaN) en lugar de
    fallar, y la regla del clima lo registra."""
    from oe3 import exploratorio, potencia

    c = cfg()
    c["exploratorio"].update(percentil_carga_base=5, r2_max_identificable=0.8)
    c["potencia"] = {"potencia_estadistica": 0.8, "fecha_corte": "2026-12-10"}
    df = dataset()
    df[CLIMA] = np.nan
    ef = exploratorio.efecto_clima(df, c)
    assert ef["variable"].tolist() == CLIMA and ef["p_decision"].isna().all()
    assert (ef["n"] == 0).all()
    assert np.isnan(exploratorio.r2_hora_temperatura(df))
    assert np.isnan(exploratorio.vif_clima(df))
    matriz = evaluate.anotar_clima(pd.DataFrame({"modelo": ["M0"]}), df, c)
    assert not matriz["clima_significativo"].iloc[0]
    assert "sin estimación" in matriz["clima_detalle"].iloc[0]
    r = potencia.analisis_potencia(df, c)
    assert "Sin estimación" in potencia.informe_potencia(r)
    # con clima, la evidencia se sigue calculando aunque la línea base no lo use
    assert exploratorio.efecto_clima(dataset(), c)["p_decision"].notna().all()


def test_sin_clima_avisa_si_el_clima_resulta_significativo():
    """La decisión no se aplica a ciegas: si el clima sale significativo, la selección y la
    tabla de variables lo dicen en lugar de marcarlo como incluido."""
    matriz = pd.DataFrame({"modelo": ["M0", "M2"], "n_pliegues": [6, 6],
                           "cv_rmse_prueba_media": [21.0, 30.0],
                           "clima_significativo": [True, True],
                           "clima_detalle": ["punto_rocio_c: p OLS 0.028, p HAC 0.002"] * 2})
    modelo, explicacion = evaluate.seleccionar_modelo(matriz, cfg())
    assert modelo == "M0" and "revisar la decisión" in explicacion and "0.028" in explicacion
    sin_aviso = matriz.assign(clima_significativo=False)
    assert "revisar" not in evaluate.seleccionar_modelo(sin_aviso, cfg())[1]
