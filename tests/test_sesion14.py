"""Sesión 14: proponer repite la selección con los días hasta X y las matrices llevan metadatos
que se verifican antes de usarlas."""

import warnings
from datetime import date

import numpy as np
import pandas as pd
import pytest
from test_registro import SIN_EVENTOS, dataset
from test_registro import cfg as cfg_registro

from oe3 import evaluate, registry, suficiencia

HASTA = date(2026, 11, 12)
METRICAS = ["modelo", "n_pliegues", "horas_prueba", "cv_rmse_prueba_media", "nmbe_prueba_media"]


def cfg():
    c = cfg_registro()
    c["suficiencia"] = {"obs_min_por_franja": 4}
    return c


def _sin_avisos(funcion, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return funcion(*args, **kwargs)


def _con_v1(tmp_path, df, c):
    csv, carpeta = tmp_path / "reports" / "versiones_lb.csv", tmp_path / "modelos"
    _sin_avisos(registry.obtener_vigente, c, df, csv=csv, carpeta=carpeta)
    return csv, carpeta


def alterar_despues(df, dia):
    """Cambia por completo los días posteriores a ``dia``: si se colaran en la selección, la
    matriz cambiaría."""
    out = df.copy()
    despues = (pd.to_datetime(out["dia_operativo"]) > pd.Timestamp(dia)).to_numpy()
    rng = np.random.default_rng(5)
    out.loc[despues, "energia_kwh"] = 3 * out.loc[despues, "energia_kwh"] + rng.normal(
        0, 4, despues.sum())
    return out


# ---------------------------------------------- (a) con --hasta X, la selección usa días hasta X


def test_seleccion_hasta_x_no_usa_dias_posteriores(tmp_path):
    c, df = cfg(), dataset(dias=16)  # días operativos 2–17 nov; v1 entrenada del 3 al 9
    csv, carpeta = _con_v1(tmp_path, df, c)
    r = _sin_avisos(registry.proponer_actualizacion, c, HASTA, "x", df=df, eventos=SIN_EVENTOS,
                    csv=csv, carpeta=carpeta, simular=True)
    r_alt = _sin_avisos(registry.proponer_actualizacion, c, HASTA, "x", df=alterar_despues(df, HASTA),
                        eventos=SIN_EVENTOS, csv=csv, carpeta=carpeta, simular=True)
    m, m_alt = r["matriz"], r_alt["matriz"]
    assert m["modelo"].tolist() == ["M0", "M1", "M2"]  # MC nunca entra
    assert (m["meta_fin_seleccion"] == str(HASTA)).all()
    assert (m["n_pliegues"] == 11 - 3).all()  # días 2–12 nov, ventana inicial 3
    pd.testing.assert_frame_equal(m[METRICAS], m_alt[METRICAS])
    assert r["modelo"] == r_alt["modelo"]

    sel = _sin_avisos(registry.seleccion_hasta, df, c, HASTA)
    dias_prueba = df.loc[pd.DatetimeIndex(sel["predicciones"]["ts_utc"]), "dia_operativo"]
    assert dias_prueba.max() == HASTA
    # la configuración original no cambia
    assert "fin" not in c.get("datos", {}) and c["linea_base"]["entrenamiento_fin"] == date(
        2026, 11, 9)


def test_seleccion_hasta_x_usa_la_misma_ventana_y_la_matriz_del_flujo_si_x_es_el_fin():
    c, df = cfg(), dataset(dias=16)
    c["datos"] = {"inicio": None, "fin": HASTA}
    c["linea_base"]["entrenamiento_fin"] = HASTA
    flujo, *_ = _sin_avisos(evaluate.evaluar, df, c)
    sel = _sin_avisos(registry.seleccion_hasta, df, cfg(), HASTA)
    pd.testing.assert_frame_equal(flujo[METRICAS], sel["matriz"][METRICAS])


# --------------------------------------------- (b) metadatos distintos o ausentes detienen el flujo


def _matriz_con_metadatos(df, c):
    matriz, *_ = _sin_avisos(evaluate.evaluar, df, c)
    return evaluate.anotar_metadatos(matriz, df, c)


def test_matriz_con_metadatos_correctos_se_lee(tmp_path):
    c, df = cfg(), dataset(dias=12)
    ruta = tmp_path / "matriz_modelos.csv"
    _matriz_con_metadatos(df, c).to_csv(ruta, index=False)  # ida y vuelta por CSV
    m = evaluate.leer_matriz(c, df, ruta=ruta)
    assert m["modelo"].tolist() == ["M0", "M1", "M2"]
    assert set(evaluate.META) <= set(m.columns)


def test_matriz_sin_metadatos_detiene(tmp_path):
    c, df = cfg(), dataset(dias=12)
    ruta = tmp_path / "matriz_modelos.csv"
    _matriz_con_metadatos(df, c).drop(columns=evaluate.META).to_csv(ruta, index=False)
    with pytest.raises(evaluate.MatrizIncompatible, match="no tiene metadatos"):
        evaluate.leer_matriz(c, df, ruta=ruta)


@pytest.mark.parametrize("cambio, texto", [
    (lambda c, df: (c["linea_base"].update(entrenamiento_fin=date(2026, 11, 8)), df),
     "fin seleccion"),
    (lambda c, df: (c.update(modelos={"usar_clima": False}), df), "usar clima"),
    (lambda c, df: (c["validacion"].update(ventana_inicial_dias=4), df), "ventana inicial"),
    (lambda c, df: (None, df.assign(energia_kwh=df["energia_kwh"] + 0.01)), "huella dataset"),
])
def test_matriz_con_metadatos_distintos_detiene(tmp_path, cambio, texto):
    c, df = cfg(), dataset(dias=12)
    ruta = tmp_path / "matriz_modelos.csv"
    _matriz_con_metadatos(df, c).to_csv(ruta, index=False)
    _, df_nuevo = cambio(c, df)
    with pytest.raises(evaluate.MatrizIncompatible, match=texto):
        evaluate.leer_matriz(c, df_nuevo, ruta=ruta)


def test_el_flujo_se_detiene_con_una_matriz_desactualizada(tmp_path, monkeypatch):
    """suficiencia.main (paso 7 del flujo) usa la matriz: con una matriz sin metadatos o de otra
    configuración se detiene con un error, no con un aviso."""
    c, df = cfg(), dataset(dias=12)
    procesados, reportes = tmp_path / "processed", tmp_path / "reports"
    procesados.mkdir()
    reportes.mkdir()
    df.to_parquet(procesados / "dataset_horario.parquet")
    c["datos"] = {"procesados": str(procesados)}
    ruta = reportes / "matriz_modelos.csv"
    monkeypatch.setattr(suficiencia, "cargar_config", lambda: c)
    monkeypatch.setattr(suficiencia, "RAIZ", tmp_path)
    monkeypatch.setattr(evaluate, "RUTA_MATRIZ", ruta)

    _matriz_con_metadatos(df, c).drop(columns=evaluate.META).to_csv(ruta, index=False)
    with pytest.raises(evaluate.MatrizIncompatible):
        _sin_avisos(suficiencia.main)
    assert not (reportes / "suficiencia.md").exists()

    _matriz_con_metadatos(df, c).to_csv(ruta, index=False)
    c["validacion"]["ventana_inicial_dias"] = 4  # la configuración cambió después de evaluar
    with pytest.raises(evaluate.MatrizIncompatible, match="ventana inicial"):
        _sin_avisos(suficiencia.main)

    c["validacion"]["ventana_inicial_dias"] = 3
    _sin_avisos(suficiencia.main)  # coincide: sigue
    assert (reportes / "suficiencia.md").exists()


# -------------------------------------------------- (c) proponer no modifica la matriz del ensayo


def test_proponer_no_modifica_la_matriz_del_ensayo(tmp_path, monkeypatch):
    c, df = cfg(), dataset(dias=16)
    csv, carpeta = _con_v1(tmp_path, df, c)
    ensayo = csv.parent / "matriz_modelos.csv"
    # una matriz del ensayo sin metadatos: proponer no la lee (si la leyera, se detendría)
    ensayo.write_text("modelo,n_pliegues,cv_rmse_prueba_media\nM0,6,21.2\n", encoding="utf-8")
    monkeypatch.setattr(evaluate, "RUTA_MATRIZ", ensayo)
    monkeypatch.setattr(registry, "RUTA_MATRIZ", ensayo)
    antes = ensayo.read_bytes()

    _sin_avisos(registry.proponer_actualizacion, c, HASTA, "x", df=df, eventos=SIN_EVENTOS,
                csv=csv, carpeta=carpeta, simular=True)
    hasta = csv.parent / f"matriz_modelos_hasta_{HASTA}.csv"
    assert not hasta.exists()  # simular no escribe nada

    r = _sin_avisos(registry.proponer_actualizacion, c, HASTA, "x", df=df, eventos=SIN_EVENTOS,
                    csv=csv, carpeta=carpeta)
    assert ensayo.read_bytes() == antes
    assert hasta.exists()
    guardada = evaluate.leer_matriz(registry.cfg_hasta(c, HASTA), df, ruta=hasta)
    assert (guardada["meta_fin_seleccion"] == str(HASTA)).all()
    reg = registry.leer_registro(csv)
    assert reg["matriz_seleccion"].iloc[-1].endswith(f"matriz_modelos_hasta_{HASTA}.csv")
    assert r["matriz_seleccion"] == reg["matriz_seleccion"].iloc[-1]
    assert list(reg.columns) == registry.COLUMNAS


def test_registro_anterior_sin_columna_matriz_se_conserva(tmp_path):
    c, df = cfg(), dataset(dias=16)
    csv, carpeta = _con_v1(tmp_path, df, c)
    viejo = registry.leer_registro(csv).drop(columns="matriz_seleccion")
    viejo.to_csv(csv, index=False)  # como los registros anteriores a la sesión 14
    _sin_avisos(registry.proponer_actualizacion, c, HASTA, "x", df=df, eventos=SIN_EVENTOS,
                csv=csv, carpeta=carpeta)
    reg = registry.leer_registro(csv)
    assert reg["id"].tolist() == ["v1", "v2"] and pd.isna(reg["matriz_seleccion"].iloc[0])
