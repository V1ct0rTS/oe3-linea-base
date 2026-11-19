"""Registro de versiones (T38), episodios del CUSUM y días incompletos, con datos sintéticos."""

from datetime import date

import numpy as np
import pandas as pd
import pytest
from sinteticos import cfg as cfg_base

from oe3 import baseline, evaluate, features, registry, triggers


def cfg():
    c = cfg_base()
    c["proyecto"] = {"semilla": 42}
    c["linea_base"] = {"entrenamiento_inicio": date(2026, 11, 3),
                       "entrenamiento_fin": date(2026, 11, 9), "umbral_sigma": 3}
    c["disparadores"] = {"cusum_k_sigma": 0.5, "cusum_h_sigma": 5, "ventana_dias": 7,
                         "cv_rmse_max_pct": 30, "nmbe_max_pct": 10, "frac_fuera_rango_max": 0.2,
                         "revision_programada_dias": 14, "horas_min_dia": 20,
                         "pliegues_min_sigma": 5}
    c["seleccion"] = {"tolerancia_cvrmse_pp": 2, "orden_complejidad": ["M0", "M1", "M2"]}
    # desde la sesión 14, proponer repite la validación por origen móvil
    c["validacion"] = {"ventana_inicial_dias": 3, "horizonte_dias": 1}
    return c


def dataset(dias=16, cambio_desde=None, cambio_kwh_hora=0.0, semilla=11):
    """Dataset horario desde el día operativo 2 nov; opcionalmente, a partir de
    ``cambio_desde`` el consumo cambia ``cambio_kwh_hora`` por hora (cambio permanente)."""
    idx = pd.date_range(pd.Timestamp("2026-11-02 06:00", tz="America/Bogota").tz_convert("UTC"),
                        periods=24 * dias, freq="h", name="hora_utc")
    df = features.agregar_calendario(pd.DataFrame(index=idx), cfg())
    rng = np.random.default_rng(semilla)
    df["temp_c"] = 28 + rng.normal(0, 1, len(df))
    df["punto_rocio_c"] = 24 + rng.normal(0, 0.5, len(df))
    df["energia_kwh"] = 6 + 0.25 * df["hora"] + rng.normal(0, 0.5, len(df))
    if cambio_desde is not None:
        df.loc[pd.to_datetime(df["dia_operativo"]) >= pd.Timestamp(cambio_desde),
               "energia_kwh"] += cambio_kwh_hora
    df["p_media_kw"] = df["energia_kwh"]
    df["usar_entrenamiento"] = True
    df["fuera_rango_sensor"] = False
    return df


def eventos(*filas):
    """Eventos con columnas de eventos.csv; filas = (inicio_utc, fin_utc o None, tipo)."""
    return pd.DataFrame({
        "inicio_utc": pd.to_datetime([f[0] for f in filas], utc=True),
        "fin_utc": pd.to_datetime([f[1] for f in filas], utc=True),
        "tipo": [f[2] for f in filas],
        "descripcion": [f"evento {f[2]}" for f in filas],
        "accion": ["nota"] * len(filas),
    })


SIN_EVENTOS = eventos()


class ModeloMalo:
    """Predice 0 siempre (a nivel de módulo para que se pueda serializar con pickle)."""

    p = 1

    def predecir(self, d):
        return pd.Series(0.0, index=d.index)


# ----------------------------------------------------------------------- versión vigente


def test_primera_ejecucion_crea_v1_y_la_segunda_la_reutiliza_sin_reentrenar(tmp_path,
                                                                           monkeypatch):
    c, df = cfg(), dataset(dias=12)
    csv, carpeta = tmp_path / "versiones_lb.csv", tmp_path / "modelos"
    v1, avisos = registry.obtener_vigente(c, df, csv=csv, carpeta=carpeta)
    assert v1["id"] == "v1" and "Se creó la versión v1." in avisos
    assert (carpeta / "v1.pkl").exists()
    reg = registry.leer_registro(csv)
    assert reg[["id", "estado", "modelo"]].values.tolist() == [["v1", "vigente", "M0"]]
    assert reg["sigma_origen"].iloc[0] == triggers.ORIGEN_ENTRENAMIENTO
    assert list(reg.columns) == registry.COLUMNAS

    def no_reentrenar(train):
        raise AssertionError("la segunda ejecución no debe reentrenar")

    monkeypatch.setitem(evaluate.MODELOS, "M0", no_reentrenar)
    v1b, avisos = registry.obtener_vigente(c, df, csv=csv, carpeta=carpeta)
    assert v1b["id"] == "v1" and avisos == []
    lb1, _ = baseline.aplicar(df, c, v1)
    lb2, _ = baseline.aplicar(df, c, v1b)
    pd.testing.assert_series_equal(lb1["esperado_kwh"], lb2["esperado_kwh"])
    assert len(registry.leer_registro(csv)) == 1


def test_dataset_nuevo_se_avisa_pero_no_reentrena(tmp_path):
    c = cfg()
    csv, carpeta = tmp_path / "v.csv", tmp_path / "m"
    registry.obtener_vigente(c, dataset(dias=12), csv=csv, carpeta=carpeta)
    _, avisos = registry.obtener_vigente(c, dataset(dias=13), csv=csv, carpeta=carpeta)
    assert any("dataset cambió" in a for a in avisos)
    assert len(registry.leer_registro(csv)) == 1


# ------------------------------------------------------------------------- actualización


def test_candidata_se_rechaza_si_los_dias_anadidos_tienen_un_episodio_abierto(tmp_path):
    c = cfg()
    df = dataset(dias=16, cambio_desde="2026-11-10", cambio_kwh_hora=-0.6)  # −14,4 kWh/día
    csv, carpeta = tmp_path / "v.csv", tmp_path / "m"
    registry.obtener_vigente(c, df, csv=csv, carpeta=carpeta)
    r = registry.proponer_actualizacion(c, "2026-11-15", "prueba", df=df, eventos=SIN_EVENTOS,
                                        csv=csv, carpeta=carpeta)
    assert r["decision"] == "rechazada" and r["episodios_abiertos"] >= 1
    assert "episodios abiertos" in r["razon"]
    reg = registry.leer_registro(csv)
    assert reg[["id", "estado"]].values.tolist() == [["v1", "vigente"], ["v2", "rechazada"]]
    assert "prueba | rechazada" in reg["motivo"].iloc[1]


def test_candidata_se_acepta_si_mejora_y_el_episodio_esta_explicado(tmp_path):
    c = cfg()
    df = dataset(dias=16, cambio_desde="2026-11-10", cambio_kwh_hora=-0.6)
    csv, carpeta = tmp_path / "v.csv", tmp_path / "m"
    registry.obtener_vigente(c, df, csv=csv, carpeta=carpeta)
    ev = eventos(("2026-11-10T11:00:00Z", None, "factor_estatico"))  # cambio permanente
    r = registry.proponer_actualizacion(c, "2026-11-15", "cambio de equipos", df=df, eventos=ev,
                                        csv=csv, carpeta=carpeta)
    assert r["decision"] == "aceptada", r["razon"]
    assert r["cv_candidata"] <= r["cv_vigente"]
    reg = registry.leer_registro(csv)
    assert reg[["id", "estado"]].values.tolist() == [["v1", "reemplazada"], ["v2", "vigente"]]
    v2, _ = registry.obtener_vigente(c, df, csv=csv, carpeta=carpeta)
    assert v2["id"] == "v2" and v2["entrenamiento_fin"] == date(2026, 11, 15)


def test_candidata_se_rechaza_si_su_cv_es_peor(tmp_path, monkeypatch):
    c = cfg()
    df = dataset(dias=16)
    csv, carpeta = tmp_path / "v.csv", tmp_path / "m"
    registry.obtener_vigente(c, df, csv=csv, carpeta=carpeta)
    monkeypatch.setitem(evaluate.MODELOS, "M0", lambda train: ModeloMalo())
    # solo M0 habilitado: la prueba es sobre la regla de comparación, no sobre la selección
    r = registry.proponer_actualizacion(c, "2026-11-15", "x", df=df, eventos=SIN_EVENTOS,
                                        csv=csv, carpeta=carpeta, modelos=["M0"])
    assert r["decision"] == "rechazada" and "peor" in r["razon"]


# ------------------------------------------------------------------- episodios y días incompletos


def _cusum_con_cambio(c, ev):
    df = dataset(dias=16, cambio_desde="2026-11-12", cambio_kwh_hora=0.8)  # +19,2 kWh/día
    lb, _ = baseline.construir_linea_base(df, c, "M0")
    return triggers.evaluar_todo(lb, ev, c)


def test_alarmas_consecutivas_forman_un_episodio_con_una_alerta():
    r = _cusum_con_cambio(cfg(), SIN_EVENTOS)
    ep = r["episodios"]
    assert len(ep) == 1 and ep["lado"].iloc[0] == "superior"
    assert ep["dias_alarma"].iloc[0] >= 2 and ep["estado"].iloc[0] == "abierto"
    sesgo = r["alertas"][r["alertas"]["disparador"] == "sesgo_cusum"]
    assert len(sesgo) == 1 and "abierto" in sesgo["detalle"].iloc[0]


def test_evento_explicacion_cierra_el_episodio():
    ev = eventos(("2026-11-12T12:00:00Z", "2026-11-13T12:00:00Z", "explicacion"))
    ep = _cusum_con_cambio(cfg(), ev)["episodios"]
    assert ep["estado"].tolist() == ["explicado"]
    assert "explicacion" in ep["explicado_por"].iloc[0]
    ev_lejos = eventos(("2026-11-03T12:00:00Z", "2026-11-03T13:00:00Z", "explicacion"))
    assert _cusum_con_cambio(cfg(), ev_lejos)["episodios"]["estado"].tolist() == ["abierto"]


def test_cambio_operativo_genera_alerta_de_ajuste():
    ev = eventos(("2026-11-12T15:00:00Z", "2026-11-12T20:00:00Z", "cambio_operativo"))
    al = _cusum_con_cambio(cfg(), ev)["alertas"]
    co = al[al["disparador"] == "cambio_operativo"]
    assert co["accion"].tolist() == ["ajuste"]


def test_dias_con_pocas_horas_utilizables_quedan_fuera_del_cusum():
    c = cfg()
    df = dataset(dias=14)
    dia = pd.to_datetime(df["dia_operativo"]) == pd.Timestamp("2026-11-12")
    horas = df.index[dia.to_numpy()][:6]  # 18 horas utilizables < 20
    df.loc[horas, "usar_entrenamiento"] = False
    df.loc[df.index[dia.to_numpy()][6:], "energia_kwh"] += 50  # desviación enorme ese día
    lb, _ = baseline.construir_linea_base(df, c, "M0")
    cs = triggers.cusum_diario(lb, c, triggers.estimar_sigma(lb, c))
    assert cs.loc[date(2026, 11, 12), "estado"] == "incompleto"
    assert np.isnan(cs.loc[date(2026, 11, 12), "s_superior"])
    assert (cs.drop(index=date(2026, 11, 12))["estado"] == "incluido").all()
    assert not cs["alarma_superior"].any()  # el día incompleto no disparó el CUSUM


def test_sigma_sale_de_los_pliegues_si_hay_suficientes():
    c = cfg()
    lb, _ = baseline.construir_linea_base(dataset(dias=12), c, "M0")
    filas = []
    for pliegue, dia in enumerate(pd.date_range("2026-11-10 11:00", periods=6, freq="D",
                                                tz="UTC"), start=1):
        for h in range(24):
            filas.append({"modelo": "M0", "pliegue": pliegue, "ts_utc": dia + pd.Timedelta(hours=h),
                          "observado": 10.0 + pliegue * 0.1, "predicho": 10.0,
                          "usar_entrenamiento": True})
    pred = pd.DataFrame(filas)
    s = triggers.estimar_sigma(lb, c, pred, "M0")
    assert s["origen"] == triggers.ORIGEN_PLIEGUES and s["n_pliegues"] == 6
    assert s["sigma"] == pytest.approx(np.std([2.4 * k for k in range(1, 7)], ddof=1))
    s = triggers.estimar_sigma(lb, c, pred[pred["pliegue"] <= 4], "M0")
    assert s["origen"] == triggers.ORIGEN_ENTRENAMIENTO and "subestimada" in s["aviso"]
