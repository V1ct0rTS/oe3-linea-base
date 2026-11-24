"""Entrega del modelo v1 (entrega/modelo-v1/).

La parte central es una implementación de referencia, independiente del código del análisis:
solo lee modelo_v1.json y aplica especificacion_v1.md (con numpy y pandas, sin las funciones de
cálculo de oe3). Con las lecturas del ensayo y con las de los casos sintéticos debe reproducir
casos_prueba_v1.csv. De oe3 solo se usa la lectura de la exportación de Grafana (ingesta, fuera
de la especificación: el servidor lee sus lecturas de su propia base) y las definiciones de las
lecturas sintéticas.
"""

import json

import numpy as np
import pandas as pd
import pytest

from oe3 import entrega
from oe3.config import RAIZ

CARPETA = RAIZ / "entrega" / "modelo-v1"
TOL_KWH = 1e-6
TOL_INDICE = 1e-6


@pytest.fixture(scope="module")
def modelo():
    return json.loads((CARPETA / "modelo_v1.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def casos():
    return entrega.leer_casos(CARPETA / "casos_prueba_v1.csv")


# ============================================================ implementación de referencia


def ref_energia_horaria(lecturas: pd.DataFrame, m: dict) -> pd.DataFrame:
    """Especificación, sección 2: energía, cobertura y marcas por hora UTC desde las lecturas."""
    q, med = m["calidad"], m["medidor"]
    campos = med["contador_wh"] + med["potencia_w"] + med["corriente_a"]
    lect = lecturas[~lecturas[campos].isna().any(axis=1)]
    t = np.asarray((lect.index - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1), float)
    contador = lect[med["contador_wh"]].sum(axis=1).to_numpy(float)
    potencia = lect[med["potencia_w"]].sum(axis=1).to_numpy(float)

    # 2.2 incrementos válidos e inválidos; contador corregido
    corregido = np.empty(len(t))
    corregido[0] = contador[0]
    invalido = np.zeros(len(t), bool)
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        inc = contador[i] - contador[i - 1]
        tope = q["potencia_max_kw"] * 1000 * dt / 3600
        if inc < 0 or inc > tope + q["margen_salto_wh"]:
            invalido[i] = True
            p_media = (potencia[i] + potencia[i - 1]) / 2
            inc = min(max(0.0 if np.isnan(p_media) else p_media * dt / 3600, 0.0), tope)
        corregido[i] = corregido[i - 1] + inc

    # 2.3 fronteras de hora entre la primera y la última lectura
    primera = lect.index[0].ceil("h")
    ultima = lect.index[-1].floor("h")
    fronteras = pd.date_range(primera, ultima, freq="h")
    b = np.asarray((fronteras - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1), float)
    contador_b = np.interp(b, t, corregido)
    horas = fronteras[:-1]
    hs = b[:-1]

    # 2.4 frontera lejana y saltos inválidos → reconstruida
    lejos = np.zeros(len(b), bool)
    for j, x in enumerate(b):
        k = np.searchsorted(t, x, side="left")
        d = min(abs(x - t[k - 1]) if k > 0 else np.inf, abs(t[k] - x) if k < len(t) else np.inf)
        lejos[j] = d > q["distancia_max_frontera_min"] * 60
    con_salto = np.zeros(len(horas), bool)
    for i in np.flatnonzero(invalido):
        con_salto |= (hs < t[i]) & (hs + 3600 > t[i - 1])
    reconstruida = lejos[:-1] | lejos[1:] | con_salto

    # 2.5 cobertura: cada lectura cubre [t_i, min(t_i+1, t_i + factor × paso_i))
    paso = lect["sampling_interval_ms"].to_numpy(float) / 1000
    mediana = np.median(np.diff(t))
    paso = np.where(np.isfinite(paso) & (paso > 0), paso, mediana)
    fin = np.minimum(np.append(t[1:], np.inf), t + q["factor_cobertura_intervalo"] * paso)
    cubierto = np.zeros(len(horas))
    for ini_s, fin_s in zip(t, fin):
        j = max(np.searchsorted(hs, ini_s, side="right") - 1, 0)  # hora del inicio
        while j < len(hs) and hs[j] < fin_s:
            cubierto[j] += max(0.0, min(fin_s, hs[j] + 3600) - max(ini_s, hs[j]))
            j += 1

    # 2.6 fracción de lecturas con corriente sobre el rango del sensor
    i_max = lect[med["corriente_a"]].max(axis=1)
    sobre = (i_max > q["corriente_max_sensor_a"]).astype(float)
    frac = sobre.groupby(lect.index.floor("h")).mean().reindex(horas)

    return pd.DataFrame({"energia_kwh": np.diff(contador_b) / 1000, "reconstruida": reconstruida,
                         "cobertura": cubierto / 3600, "frac_sobre_rango": frac.to_numpy()},
                        index=horas)


def ref_utilizable(h: pd.DataFrame, eventos: pd.DataFrame, m: dict) -> pd.DataFrame:
    """Especificación, sección 3: evento y hora utilizable."""
    q = m["calidad"]
    out = h.copy()
    evento = np.zeros(len(h), bool)
    for _, e in eventos[eventos["accion"].isin(q["acciones_de_evento_que_marcan"])].iterrows():
        ini = pd.Timestamp(e["inicio_utc"])
        fin = pd.Timestamp(e["fin_utc"]) if pd.notna(e["fin_utc"]) else ini + pd.Timedelta(1, "ns")
        evento |= np.asarray((h.index < fin) & (h.index + pd.Timedelta(hours=1) > ini))
    out["evento"] = evento
    saturada = (h["frac_sobre_rango"] > q["frac_max_sobre_rango"]).fillna(False).to_numpy()
    out["utilizable"] = (~evento & ~h["reconstruida"].to_numpy()
                         & (h["cobertura"] >= q["cobertura_min_hora"]).to_numpy() & ~saturada)
    return out


def ref_calendario_y_esperado(h: pd.DataFrame, m: dict, fin_datos=None) -> pd.DataFrame:
    """Especificación, secciones 1, 4 y 5: hora local, día operativo, tipo de día, periodo,
    energía esperada, desviación y desviación acumulada del reporte."""
    tz, ini = m["tiempo"]["zona_horaria"], m["tiempo"]["inicio_dia_operativo"]
    hh, mm = (int(x) for x in ini.split(":"))
    festivos = {pd.Timestamp(f["fecha"]).date() for f in m["tipo_dia"]["festivos"]}
    out = h.copy()
    local = h.index.tz_convert(tz)
    out["ts_local"] = local
    out["dia_operativo"] = (local - pd.Timedelta(hours=hh, minutes=mm)).date
    out["hora"] = local.hour
    out["tipo_dia"] = ["no_laborable" if d.weekday() >= 5 or d in festivos else "laborable"
                       for d in out["dia_operativo"]]
    tabla = m["energia_esperada_kwh"]
    out["esperado_kwh"] = [tabla[t][hr] for t, hr in zip(out["tipo_dia"], out["hora"])]
    out["desviacion_kwh"] = out["energia_kwh"] - out["esperado_kwh"]

    e_ini, e_fin = (pd.Timestamp(x).date() for x in m["periodos"]["entrenamiento"])
    fin_d = pd.Timestamp(fin_datos).date() if fin_datos else None
    out["periodo"] = ["previo" if d < e_ini else "entrenamiento" if d <= e_fin
                      else "posterior" if fin_d and d > fin_d else "reporte"
                      for d in out["dia_operativo"]]
    rep = (out["periodo"] == "reporte").to_numpy()
    aporte = np.where(out["utilizable"], out["desviacion_kwh"].fillna(0), 0.0)
    acum = np.full(len(out), np.nan)
    acum[rep] = np.cumsum(aporte[rep])
    out["desviacion_acumulada_kwh"] = acum
    return out


def ref_dias(h: pd.DataFrame, m: dict) -> pd.DataFrame:
    """Especificación, secciones 6 y 7: EnPI diario y CUSUM tabular del reporte (sin reinicios:
    el ensayo no tiene eventos explicativos, lo verifica la prueba)."""
    filas = []
    for dia, g in h.groupby("dia_operativo", sort=True):
        con_pred = g["esperado_kwh"].notna()
        util = g["utilizable"] & con_pred
        med = g.loc[con_pred, "energia_kwh"].sum()
        esp = g["esperado_kwh"].sum()
        filas.append({
            "dia_operativo": str(dia), "periodo": g["periodo"].iloc[0], "horas": len(g),
            "horas_utilizables": int(g["utilizable"].sum()),
            "completo": len(g) == 24 and con_pred.all() and g["utilizable"].all(),
            "energia_medida_kwh": med, "energia_esperada_kwh": esp,
            "indice": med / esp if esp != 0 else np.nan,
            "desviacion_kwh": g["desviacion_kwh"].sum(),
            "desviacion_utilizable_kwh": g.loc[util, "desviacion_kwh"].sum(),
            "horas_util_cusum": int(util.sum()),
        })
    d = pd.DataFrame(filas)
    rep = d["periodo"] == "reporte"
    d["desviacion_acumulada_kwh"] = d["desviacion_utilizable_kwh"].where(rep).cumsum().where(rep)
    k, hh = m["cusum"]["k_kwh"], m["cusum"]["h_kwh"]
    s_sup = s_inf = 0.0
    for col in ("estado_cusum", "s_superior_kwh", "s_inferior_kwh", "alarma_superior",
                "alarma_inferior"):
        d[col] = None
    for i in d.index[rep]:
        if d.at[i, "horas_util_cusum"] < m["cusum"]["horas_min_dia"]:
            d.at[i, "estado_cusum"] = "incompleto"
            continue
        x = d.at[i, "desviacion_utilizable_kwh"]
        s_sup, s_inf = max(0.0, s_sup + x - k), max(0.0, s_inf - x - k)
        d.loc[i, ["estado_cusum", "s_superior_kwh", "s_inferior_kwh", "alarma_superior",
                  "alarma_inferior"]] = ["incluido", s_sup, s_inf, s_sup > hh, s_inf > hh]
    return d


# ============================================================================ comparaciones


def _comparar_horas(ref: pd.DataFrame, esperado: pd.DataFrame):
    esperado = esperado.set_index(pd.to_datetime(esperado["ts_utc_inicio"], utc=True))
    ref = ref.reindex(esperado.index)
    assert ref["energia_kwh"].notna().all(), "faltan horas en la implementación de referencia"
    assert (ref["dia_operativo"].astype(str) == esperado["dia_operativo"]).all()
    assert (ref["tipo_dia"] == esperado["tipo_dia"]).all()
    assert (ref["hora"] == esperado["hora_local"]).all()
    assert (ref["periodo"] == esperado["periodo"]).all()
    for col in ("reconstruida", "evento", "utilizable"):
        assert (ref[col].astype(bool) == esperado[col].astype(bool)).all(), col
    np.testing.assert_allclose(ref["energia_kwh"], esperado["medido_kwh"], atol=TOL_KWH)
    np.testing.assert_allclose(ref["cobertura"], esperado["cobertura"], atol=1e-6)
    np.testing.assert_allclose(ref["esperado_kwh"], esperado["esperado_kwh"], atol=TOL_KWH)
    np.testing.assert_allclose(ref["desviacion_kwh"], esperado["desviacion_kwh"], atol=TOL_KWH)
    np.testing.assert_allclose(ref["desviacion_acumulada_kwh"].astype(float),
                               esperado["desviacion_acumulada_kwh"], atol=TOL_KWH)


def _comparar_dias(ref: pd.DataFrame, esperado: pd.DataFrame):
    ref = ref.set_index("dia_operativo").reindex(esperado["dia_operativo"])
    esperado = esperado.set_index("dia_operativo")
    for col in ("periodo", "horas", "horas_utilizables"):
        assert (ref[col].to_numpy() == esperado[col].to_numpy()).all(), col
    assert (ref["completo"].astype(bool) == esperado["completo"].astype(bool)).all()
    for col in ("energia_medida_kwh", "energia_esperada_kwh", "desviacion_kwh",
                "desviacion_utilizable_kwh", "desviacion_acumulada_kwh", "s_superior_kwh",
                "s_inferior_kwh"):
        np.testing.assert_allclose(ref[col].astype(float), esperado[col], atol=TOL_KWH,
                                   err_msg=col)
    np.testing.assert_allclose(ref["indice"], esperado["indice"], atol=TOL_INDICE)
    assert (ref["estado_cusum"].fillna("") == esperado["estado_cusum"].fillna("")).all()
    for col in ("alarma_superior", "alarma_inferior"):
        e = esperado[col]
        assert (ref[col][e.notna()].astype(bool) == e[e.notna()].astype(bool)).all(), col


# ================================================================================== pruebas


def test_valores_del_modelo(modelo):
    """Los valores del registro de versiones que pidió la entrega."""
    r = modelo["valores_redondeados"]
    assert (r["sigma_diaria_kwh"], r["k_kwh"], r["h_kwh"]) == (10.07, 5.03, 50.33)
    assert (r["cv_rmse_pct"], r["nmbe_pct"]) == (21.27, 1.23)
    c = modelo["cusum"]
    assert c["sigma_diaria_kwh"] == pytest.approx(c["sigma_registro_kwh"], abs=5e-5)
    assert c["k_kwh"] == pytest.approx(0.5 * c["sigma_diaria_kwh"])
    assert c["h_kwh"] == pytest.approx(5 * c["sigma_diaria_kwh"])
    assert modelo["tipo"] == "M0" and modelo["version"] == "v1" and modelo["p"] == 48
    assert modelo["medidor"]["meter_id"] == 1 and modelo["medidor"]["conductores"] == ["a", "c"]
    assert modelo["tiempo"]["convencion_hora"] == "inicio"
    assert modelo["tipo_dia"]["fecha_que_define"] == "dia_operativo"
    tabla = modelo["energia_esperada_kwh"]
    assert all(len(tabla[t]) == 24 and all(np.isfinite(tabla[t])) for t in
               ("laborable", "no_laborable"))


def test_festivos_y_cobertura(modelo):
    festivos = [f["fecha"] for f in modelo["tipo_dia"]["festivos"]]
    assert "2026-11-16" in festivos and "2026-12-08" in festivos and "2026-12-25" in festivos
    assert modelo["tipo_dia"]["festivos_cubren_hasta"] == "2027-12-31"  # festivos.anio_hasta
    assert max(festivos) <= modelo["tipo_dia"]["festivos_cubren_hasta"]


def test_casos_sinteticos_con_la_especificacion(modelo, casos):
    """La implementación de referencia reproduce los tres casos sintéticos."""
    sin_eventos = pd.DataFrame(columns=["inicio_utc", "fin_utc", "tipo", "descripcion", "accion"])
    for caso, definicion in entrega.SINTETICOS.items():
        h = ref_energia_horaria(entrega.lecturas_sinteticas(definicion), modelo)
        h = ref_calendario_y_esperado(ref_utilizable(h, sin_eventos, modelo), modelo)
        _comparar_horas(h, casos[casos["caso"] == caso])


def test_casos_sinteticos_muestran_cada_regla(casos):
    hueco = casos[casos["caso"] == "sintetico_hueco"]
    assert list(hueco["utilizable"]) == [True, False, False]  # reconstruidas y cobertura baja
    assert hueco["desviacion_acumulada_kwh"].iloc[1:].eq(
        hueco["desviacion_acumulada_kwh"].iloc[0]).all()  # aportan 0 a la acumulada
    cambio = casos[casos["caso"] == "sintetico_cambio_dia"]
    assert list(cambio["dia_operativo"]) == ["2026-12-04"] * 2 + ["2026-12-05"] * 2
    assert list(cambio["tipo_dia"]) == ["laborable"] * 2 + ["no_laborable"] * 2
    festivo = casos[casos["caso"] == "sintetico_festivo"]
    assert list(festivo["tipo_dia"]) == ["no_laborable", "no_laborable", "laborable"]


def test_casos_sinteticos_salen_del_flujo(casos):
    """casos_prueba_v1.csv tiene lo que producen las funciones del flujo (requiere el artefacto
    de la versión, que no se versiona)."""
    from oe3 import registry
    from oe3.config import cargar_config

    cfg = cargar_config()
    if not (registry.rutas(cfg)[1] / "v1.pkl").exists():
        pytest.skip("falta data/processed/versiones_lb/v1.pkl")
    art = registry.cargar_version("v1", cfg)
    nuevos = entrega.casos_sinteticos(cfg, art)
    viejos = casos[casos["caso"].str.startswith("sintetico")].reset_index(drop=True)
    for col in ("medido_kwh", "esperado_kwh", "desviacion_kwh", "desviacion_acumulada_kwh"):
        np.testing.assert_allclose(nuevos[col].astype(float), viejos[col], atol=1e-6)


def test_casos_del_ensayo_con_la_especificacion(modelo, casos):
    """Desde las lecturas crudas del ensayo, la implementación de referencia reproduce las horas
    y los días de casos_prueba_v1.csv (requiere data/raw, que no se versiona)."""
    from oe3 import extract
    from oe3.config import cargar_config

    cfg = cargar_config()
    try:
        crudos = extract.leer_crudos(cfg)
    except FileNotFoundError:
        pytest.skip("faltan los crudos del ensayo en data/raw")
    lecturas = extract.filtrar_medidor(crudos, modelo["medidor"]["nombre"])
    eventos = pd.read_csv(RAIZ / "eventos.csv")
    eventos["inicio_utc"] = pd.to_datetime(eventos["inicio_utc"], utc=True)
    eventos["fin_utc"] = pd.to_datetime(eventos["fin_utc"], utc=True)
    explicativos = eventos[eventos["tipo"].isin(modelo["disparadores"]["eventos_explicativos"])]
    assert explicativos.empty  # la referencia no implementa los reinicios del CUSUM

    h = ref_energia_horaria(lecturas, modelo)
    h = ref_calendario_y_esperado(ref_utilizable(h, eventos, modelo), modelo,
                                  modelo["periodos"]["fin_datos_ensayo"])
    ensayo = casos[casos["caso"] == "ensayo"]
    _comparar_horas(h, ensayo[ensayo["nivel"] == "hora"])
    _comparar_dias(ref_dias(h, modelo), ensayo[ensayo["nivel"] == "dia"])


def test_ensayo_cubre_el_reporte_y_coincide_con_los_reportes(casos):
    """Las horas empiezan el 18 nov a las 06:00 y los días coinciden con reports/."""
    ensayo = casos[casos["caso"] == "ensayo"]
    horas = ensayo[ensayo["nivel"] == "hora"]
    assert horas["ts_local_inicio"].iloc[0] == "2026-11-18T06:00:00-05:00"
    dias = ensayo[ensayo["nivel"] == "dia"].set_index("dia_operativo")
    enpi = pd.read_csv(RAIZ / "reports" / "enpi_diario.csv", index_col="dia_operativo")
    cusum = pd.read_csv(RAIZ / "reports" / "cusum_diario.csv", index_col="dia_operativo")
    for d in dias.index:
        assert dias.at[d, "indice"] == pytest.approx(enpi.at[d, "indice"], abs=1e-4)
        assert dias.at[d, "desviacion_kwh"] == pytest.approx(enpi.at[d, "desviacion_kwh"],
                                                             abs=1e-4)
        if d in cusum.index:
            assert dias.at[d, "s_superior_kwh"] == pytest.approx(cusum.at[d, "s_superior"],
                                                                 abs=1e-4)
            assert dias.at[d, "desviacion_utilizable_kwh"] == pytest.approx(
                cusum.at[d, "desviacion_kwh"], abs=1e-4)


def test_modelo_json_sale_del_registro(modelo):
    """modelo_v1.json es lo que produce modelo_json con el registro y el artefacto v1."""
    from oe3 import registry
    from oe3.config import cargar_config, ruta_datos

    cfg = cargar_config()
    ruta_df = ruta_datos(cfg, "procesados") / "dataset_horario.parquet"
    if not (registry.rutas(cfg)[1] / "v1.pkl").exists() or not ruta_df.exists():
        pytest.skip("faltan el artefacto v1 o el dataset procesado")
    reg = registry.leer_registro(registry.rutas(cfg)[0])
    fila = reg[reg["id"] == "v1"].iloc[0]
    dias = pd.read_parquet(ruta_df, columns=["dia_operativo"])["dia_operativo"].unique()
    nuevo = entrega.modelo_json(cfg, registry.cargar_version("v1", cfg), fila, dias)
    assert json.loads(json.dumps(nuevo, ensure_ascii=False)) == modelo


def test_escribir_y_leer_casos(tmp_path):
    import csv

    casos = pd.DataFrame([{"caso": "x", "nivel": "hora", "hora_local": 5, "utilizable": True,
                           "medido_kwh": 1.25},
                          {"caso": "x", "nivel": "dia", "horas": 24, "completo": False}])
    entrega.escribir_casos(casos.reindex(columns=entrega.COLUMNAS_CASOS), tmp_path / "c.csv")
    with open(tmp_path / "c.csv", encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    assert filas[0]["hora_local"] == "5" and filas[0]["utilizable"] == "true"
    assert filas[0]["medido_kwh"] == "1.250000" and filas[1]["completo"] == "false"
    assert filas[1]["utilizable"] == "" and filas[1]["horas"] == "24"
    leidos = entrega.leer_casos(tmp_path / "c.csv")
    assert bool(leidos.loc[0, "utilizable"]) and pd.isna(leidos.loc[1, "utilizable"])


def test_festivos_del_analisis():
    f = entrega.festivos_del_analisis(pd.Series([pd.Timestamp("2026-11-16").date()]))
    fechas = [x["fecha"] for x in f]
    assert "2026-11-16" in fechas and all(x.startswith("2026") for x in fechas)


def test_lecturas_sinteticas_con_hueco():
    lect = entrega.lecturas_sinteticas(entrega.SINTETICOS["sintetico_hueco"])
    assert not ((lect.index >= "2026-12-01T15:30:00Z") & (lect.index < "2026-12-01T16:20:00Z")).any()
    assert lect["phase_a_total_active_energy_wh"].iloc[-1] == 100_000 + 60 * 180
