"""M2 (T28), diagnóstico de residuos (T30), curva de aprendizaje (T32), selección por orden de
complejidad y ajustes al registro y al CUSUM, con datos sintéticos."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from test_registro import cfg as cfg_registro
from test_registro import dataset, eventos

from oe3 import baseline, diagnostics, evaluate, models, registry, triggers


def cfg():
    c = cfg_registro()
    c["seleccion"]["orden_complejidad"] = ["M0", "M1", "M2"]
    c["validacion"] = {"ventana_inicial_dias": 4, "horizonte_dias": 1}
    c["datos"] = {"inicio": None, "fin": None}
    return c


def con_clima(df, beta=0.4):
    """Agrega un efecto del clima dentro de la ventana para que M2 tenga algo que aprender."""
    df = df.copy()
    df["energia_kwh"] += beta * df["ventana_aires"] * (df["temp_c"] - 28)
    return df


# ------------------------------------------------------------------------------------------- M2


def test_m2_mismo_resultado_con_la_misma_semilla():
    df = con_clima(dataset(dias=10))
    m1 = models.ajustar_m2(df, cfg())
    m2 = models.ajustar_m2(df, cfg())
    assert m1.params == m2.params
    pd.testing.assert_series_equal(m1.predecir(df), m2.predecir(df))
    assert m1.p is None and models.p_metricas(m1) == 0


def test_m2_elige_hiperparametros_sin_ver_el_dia_de_prueba():
    c = cfg()
    df = con_clima(dataset(dias=10))
    pliegue = evaluate.pliegues_origen_movil(df, c)[0]
    m = models.ajustar_m2(pliegue.entrenamiento, c)
    # se valida con el último día del entrenamiento, anterior al día de prueba
    assert m.dia_validacion == max(pliegue.dias_entrenamiento)
    assert m.dia_validacion < min(pliegue.dias_prueba)
    # alterar el día de prueba no cambia la elección
    alterado = df.copy()
    prueba = alterado["dia_operativo"].isin(pliegue.dias_prueba)
    alterado.loc[prueba, "energia_kwh"] *= 5
    pliegue_b = evaluate.pliegues_origen_movil(alterado, c)[0]
    m_b = models.ajustar_m2(pliegue_b.entrenamiento, c)
    assert m_b.params == m.params and m_b.rmse_validacion == m.rmse_validacion


def test_matriz_incluye_m2_sin_correccion_por_p():
    c = cfg()
    matriz, detalle, _pred, _ = evaluate.evaluar(con_clima(dataset(dias=8)), c)
    fila = matriz.set_index("modelo").loc["M2"]
    assert fila["n_pliegues"] > 0 and np.isnan(fila["p"])
    assert fila["correccion_p"].startswith("no")
    for col in evaluate.DIAGNOSTICOS:
        assert col in matriz.columns
    assert "corrección p" in evaluate.informe_matriz(matriz, detalle, {**c, "datos": {
        "inicio": "a", "fin": "b"}}, 4)


# ------------------------------------------------------------------------- selección por orden


def test_seleccion_usa_orden_complejidad():
    m = pd.DataFrame({"modelo": ["M0", "M1", "M2"], "n_pliegues": [3, 3, 3],
                      "p": [46, 48, np.nan], "cv_rmse_prueba_media": [20.0, 19.5, 18.6]})
    c = cfg()
    assert evaluate.seleccionar_modelo(m, c)[0] == "M0"  # todos dentro de 2 pp; M0 primero
    c["seleccion"]["orden_complejidad"] = ["M2", "M1", "M0"]
    assert evaluate.seleccionar_modelo(m, c)[0] == "M2"
    c["seleccion"]["orden_complejidad"] = ["M0", "M1", "M2"]
    m.loc[0, "cv_rmse_prueba_media"] = 21.0  # M0 queda fuera (2,4 pp)
    assert evaluate.seleccionar_modelo(m, c)[0] == "M1"


# ----------------------------------------------------------------------------- residuos


def _ar1(n=500, rho=0.6, semilla=3):
    rng = np.random.default_rng(semilla)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = rho * e[t - 1] + rng.normal()
    return e


def test_durbin_watson_rho1_y_n_efectivo_a_mano_en_ar1():
    e = _ar1()
    est = diagnostics.estadisticos_residuos(pd.Series(e))
    d = e - e.mean()
    rho1 = np.sum(d[1:] * d[:-1]) / np.sum(d ** 2)
    dw = np.sum(np.diff(e) ** 2) / np.sum(e ** 2)
    assert est["rho1"] == pytest.approx(rho1)
    assert est["durbin_watson"] == pytest.approx(dw)
    assert est["n_efectivo"] == pytest.approx(500 * (1 - rho1) / (1 + rho1))
    assert est["rho1"] == pytest.approx(0.6, abs=0.1)  # recupera el rho de la serie
    assert est["ljung_box_p"] < 0.001  # hay autocorrelación


def test_residuos_independientes_no_rechazan_ljung_box():
    e = np.random.default_rng(5).normal(size=500)
    est = diagnostics.estadisticos_residuos(pd.Series(e))
    assert abs(est["rho1"]) < 0.1 and est["durbin_watson"] == pytest.approx(2, abs=0.2)
    assert est["ljung_box_p"] > 0.01


def test_huecos_no_emparejan_horas_no_consecutivas():
    e = np.array([1.0, 2.0, np.nan, 5.0, 6.0])
    est = diagnostics.estadisticos_residuos(pd.Series(e))
    # pares consecutivos: (1, 2) y (5, 6); el salto 2 → 5 cruza el hueco y no cuenta.
    # DW = Σ(Δe)²/Σe² × (n − 1)/pares = 2/66 × 3/2 (corrección por los pares perdidos)
    assert est["durbin_watson"] == pytest.approx((1 + 1) / (1 + 4 + 25 + 36) * 3 / 2)


def test_acf_con_huecos_no_se_sesga_hacia_cero():
    # misma serie AR(1) con un tercio de las horas borradas: rho1 debe seguir cerca de 0,6
    e = _ar1(n=3000)
    con_huecos = e.copy()
    con_huecos[np.random.default_rng(1).random(3000) < 0.33] = np.nan
    completo = diagnostics.estadisticos_residuos(pd.Series(e))
    hueco = diagnostics.estadisticos_residuos(pd.Series(con_huecos))
    assert hueco["rho1"] == pytest.approx(completo["rho1"], abs=0.05)
    assert hueco["durbin_watson"] == pytest.approx(completo["durbin_watson"], abs=0.1)


def test_serie_residuos_es_horaria_regular():
    ts = pd.to_datetime(["2026-11-10 00:00", "2026-11-10 01:00", "2026-11-10 04:00"], utc=True)
    pred = pd.DataFrame({"ts_utc": ts, "observado": [5.0, 6.0, 7.0], "predicho": [4.0, 6.5, np.nan],
                         "usar_entrenamiento": [True, True, True]})
    s = diagnostics.serie_residuos(pred)
    assert len(s) == 2 and s.tolist() == [1.0, -0.5]  # la última no tiene predicción


# ------------------------------------------------------------------------ curva de aprendizaje


def test_curva_de_aprendizaje_por_dias_de_entrenamiento():
    c = cfg()
    _, detalle, _, _ = evaluate.evaluar(con_clima(dataset(dias=8)), c)
    curva = evaluate.curva_aprendizaje(detalle)
    assert set(curva["modelo"]) == {"M0", "M1", "M2"}
    assert sorted(curva["dias_entrenamiento"].unique()) == [4, 5, 6, 7]
    assert (curva["pliegues"] == 1).all()
    assert evaluate.curva_aprendizaje(None).empty


# ---------------------------------------------------------------------- registro: simular


def _archivos(carpeta):
    return sorted(p.name for p in carpeta.rglob("*")) if carpeta.exists() else []


def test_proponer_simular_no_escribe_nada(tmp_path):
    c = cfg()
    df = dataset(dias=16)
    csv, carpeta = tmp_path / "v.csv", tmp_path / "m"
    # sin versión vigente: ni siquiera crea v1
    r = registry.proponer_actualizacion(c, "2026-11-15", "x", df=df, eventos=eventos(),
                                        csv=csv, carpeta=carpeta, simular=True)
    assert r["simulada"] and not csv.exists() and _archivos(carpeta) == []
    # con v1 creada: el registro y los modelos quedan idénticos
    registry.obtener_vigente(c, df, csv=csv, carpeta=carpeta)
    antes_csv, antes_mod = csv.read_bytes(), _archivos(carpeta)
    r = registry.proponer_actualizacion(c, "2026-11-15", "x", df=df, eventos=eventos(),
                                        csv=csv, carpeta=carpeta, simular=True)
    assert r["decision"] in ("aceptada", "rechazada") and r["id"] == "v2"
    assert csv.read_bytes() == antes_csv and _archivos(carpeta) == antes_mod


def test_reiniciar_archiva_y_permite_una_v1_nueva(tmp_path):
    c = cfg()
    df = dataset(dias=12)
    csv, carpeta = tmp_path / "reports" / "v.csv", tmp_path / "proc" / "versiones_lb"
    arch_rep, arch_dat = tmp_path / "reports" / "archivo", tmp_path / "proc" / "archivo"
    registry.obtener_vigente(c, df, csv=csv, carpeta=carpeta)
    # sin confirmar no hace nada
    assert registry.reiniciar(c, "prueba", entrada=lambda _: "no", csv=csv, carpeta=carpeta,
                              archivo_reportes=arch_rep, archivo_datos=arch_dat) is None
    assert csv.exists()
    r = registry.reiniciar(c, "cambio de periodo", entrada=lambda _: "si", csv=csv,
                           carpeta=carpeta, archivo_reportes=arch_rep, archivo_datos=arch_dat)
    assert not csv.exists() and not carpeta.exists()
    assert r["registro"].parent == arch_rep and r["registro"].name.startswith("versiones_lb_")
    assert (r["modelos"] / "v1.pkl").exists()
    archivado = registry.leer_registro(r["registro"])
    assert archivado["id"].tolist() == ["v1", "reinicio"]
    assert "cambio de periodo" in archivado["motivo"].iloc[-1]
    v1, avisos = registry.obtener_vigente(c, df, csv=csv, carpeta=carpeta)
    assert v1["id"] == "v1" and "Se creó la versión v1." in avisos


# ------------------------------------------------------------------ CUSUM: vuelve a 0


def test_cusum_vuelve_a_cero_desde_el_evento_que_explica_un_episodio():
    c = cfg()
    df = dataset(dias=16, cambio_desde="2026-11-12", cambio_kwh_hora=0.8)  # +19,2 kWh/día
    lb, _ = baseline.construir_linea_base(df, c, "M0")
    sigma = triggers.estimar_sigma(lb, c)
    k = triggers.parametros_cusum(sigma, c)["k"]
    sin = triggers.evaluar_todo(lb, eventos(), c, sigma)
    assert not sin["cusum"]["reinicio"].any()
    # evento de explicación el 14 nov (día operativo): el CUSUM vuelve a 0 ese día
    ev = eventos(("2026-11-14T15:00:00Z", None, "explicacion"))
    con = triggers.evaluar_todo(lb, ev, c, sigma)
    cs = con["cusum"]
    d = date(2026, 11, 14)
    assert cs.loc[d, "reinicio"]
    assert cs.loc[d, "s_superior"] == pytest.approx(max(0.0, cs.loc[d, "desviacion_kwh"] - k))
    assert cs.loc[d, "s_superior"] < sin["cusum"].loc[d, "s_superior"]
    assert (con["episodios"]["estado"] == "explicado").all()
    assert set(con["episodios"]["cusum_a_cero_desde"]) == {d}


def test_version_aceptada_arranca_el_cusum_en_cero(tmp_path):
    c = cfg()
    df = dataset(dias=16, cambio_desde="2026-11-10", cambio_kwh_hora=-0.6)
    csv, carpeta = tmp_path / "v.csv", tmp_path / "m"
    registry.obtener_vigente(c, df, csv=csv, carpeta=carpeta)
    ev = eventos(("2026-11-10T11:00:00Z", None, "factor_estatico"))
    r = registry.proponer_actualizacion(c, "2026-11-13", "cambio", df=df, eventos=ev, csv=csv,
                                        carpeta=carpeta)
    assert r["decision"] == "aceptada"
    v2, _ = registry.obtener_vigente(c, df, csv=csv, carpeta=carpeta)
    lb, info = baseline.aplicar(df, c, v2)
    cs = triggers.evaluar_todo(lb, ev, c, info["sigma_cusum"])["cusum"]
    assert cs.index.min() == date(2026, 11, 14)  # el reporte empieza tras el nuevo entrenamiento
    primero = cs.iloc[0]
    k = triggers.parametros_cusum(info["sigma_cusum"], c)["k"]
    assert primero["s_superior"] == pytest.approx(max(0.0, primero["desviacion_kwh"] - k))
