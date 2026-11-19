"""Disparadores de revisión de la línea base (T37).

Se evalúan sobre el periodo de reporte de la línea base vigente. Cada alerta lleva fecha,
disparador, valor, umbral y una acción sugerida con las categorías del Anexo de la Circular 088
de 2023:

- "revisar datos": verificar primero la calidad y completitud de los datos;
- "investigar causa": buscar qué cambió antes de decidir;
- "ajuste": cambio temporal u operativo dentro de la frontera;
- "actualización": nueva línea base por un cambio permanente de infraestructura, uso u
  ocupación, o de la forma de medición; se evalúa una candidata con la regla de reemplazo
  (registry.proponer_actualizacion).

| disparador | acción |
|---|---|
| sesgo_cusum (un episodio) | investigar causa |
| perdida_ajuste | revisar datos |
| fuera_rango (clima) | actualización |
| factor_estatico (evento, cambio permanente) | actualización |
| cambio_operativo (evento, cambio temporal) | ajuste |
| revision_programada | actualización |

Ninguna alerta reentrena el modelo: solo se registra para que una persona decida.

Tipos de eventos.csv que usa este módulo: "factor_estatico", "cambio_operativo" y
"explicacion". Los tres explican (cierran) un episodio del CUSUM cuyas fechas cubren; un evento
sin fin_utc se toma como vigente desde inicio_utc en adelante.

CUSUM: tabular de dos lados sobre la desviación diaria de las horas utilizables (escala diaria
para reducir la autocorrelación de los residuos horarios). Los días con menos de
disparadores.horas_min_dia horas utilizables no entran (quedan como "incompleto"). La alarma está
activa mientras S > h; los días consecutivos en alarma del mismo lado forman un episodio, que
genera una sola alerta y queda "abierto" hasta que un evento lo explique.

El CUSUM vuelve a 0 desde el día de un evento que explica un episodio (la desviación ya tiene
causa) y al aceptar una versión nueva de la línea base (su periodo de reporte empieza después de
su entrenamiento, así que el CUSUM arranca en 0).

Ejecutar ``uv run python -m oe3.triggers``.
"""

import numpy as np
import pandas as pd

from oe3.config import RAIZ, cargar_config
from oe3.metrics import cv_rmse, nmbe
from oe3.models import usar_clima

ACCIONES = {
    "sesgo_cusum": "investigar causa",
    "perdida_ajuste": "revisar datos",
    "fuera_rango": "actualización",
    "factor_estatico": "actualización",
    "cambio_operativo": "ajuste",
    "revision_programada": "actualización",
}
EVENTOS_CON_ALERTA = ("factor_estatico", "cambio_operativo")
EVENTOS_EXPLICATIVOS = ("factor_estatico", "cambio_operativo", "explicacion")
COLUMNAS_ALERTA = ["fecha", "disparador", "valor", "umbral", "accion", "detalle"]
COLUMNAS_EPISODIO = ["episodio", "lado", "inicio", "fin", "dias_alarma", "s_max_kwh", "umbral_kwh",
                     "estado", "explicado_por", "cusum_a_cero_desde"]

ORIGEN_PLIEGUES = "pliegues de validación (fuera de muestra)"
ORIGEN_ENTRENAMIENTO = "entrenamiento (dentro de muestra)"


# --------------------------------------------------------------------- desviaciones diarias


def desviaciones_diarias(lb: pd.DataFrame, horas_min_dia: int = 0) -> pd.DataFrame:
    """Desviación diaria (kWh) sumando las horas utilizables con predicción, por día operativo.

    Columnas: periodo, desviacion_kwh, horas_utilizables, energia_kwh (energía medida de todas
    las horas del día) y completo (horas_utilizables >= horas_min_dia).
    """
    util = lb["usar_entrenamiento"].astype(bool) & lb["desviacion_kwh"].notna()
    datos = pd.DataFrame({
        "dia_operativo": lb["dia_operativo"], "periodo": lb["periodo"],
        "desv": lb["desviacion_kwh"].where(util), "util": util, "energia": lb["energia_kwh"],
    })
    d = datos.groupby("dia_operativo", sort=True).agg(
        periodo=("periodo", "first"), desviacion_kwh=("desv", "sum"),
        horas_utilizables=("util", "sum"), energia_kwh=("energia", "sum"))
    d["completo"] = d["horas_utilizables"] >= horas_min_dia
    return d


def desviaciones_pliegues(predicciones: pd.DataFrame, modelo: str, cfg: dict):
    """Desviaciones diarias fuera de muestra de los pliegues de validación de ``modelo``.

    Devuelve (desviaciones, n_pliegues): solo días con al menos horas_min_dia horas utilizables
    con predicción.
    """
    from oe3.features import dia_operativo

    p = predicciones[(predicciones["modelo"] == modelo)
                     & predicciones["usar_entrenamiento"].astype(bool)
                     & predicciones["predicho"].notna()]
    if p.empty:
        return np.array([]), 0
    ts = pd.to_datetime(p["ts_utc"], utc=True).dt.tz_convert(cfg["sitio"]["zona_horaria"])
    datos = pd.DataFrame({
        "pliegue": p["pliegue"].to_numpy(),
        "dia": dia_operativo(ts, cfg["sitio"]["inicio_dia_operativo"]).to_numpy(),
        "desv": (p["observado"] - p["predicho"]).to_numpy(),
    })
    d = datos.groupby(["pliegue", "dia"]).agg(desv=("desv", "sum"), horas=("desv", "size"))
    d = d[d["horas"] >= cfg["disparadores"]["horas_min_dia"]]
    return d["desv"].to_numpy(float), int(p["pliegue"].nunique())


def estimar_sigma(lb: pd.DataFrame, cfg: dict, predicciones=None, modelo=None) -> dict:
    """Sigma de la desviación diaria para el CUSUM.

    Usa las desviaciones diarias fuera de muestra de los pliegues de validación si hay al menos
    disparadores.pliegues_min_sigma pliegues; si no, las de los días completos del entrenamiento
    (dentro de muestra), que subestiman sigma. Devuelve sigma, origen, n_dias, n_pliegues,
    desviaciones (las usadas, también para el remuestreo de T39) y aviso.
    """
    d = cfg["disparadores"]
    n_pliegues = 0
    if predicciones is not None and modelo is not None and len(predicciones):
        desv, n_pliegues = desviaciones_pliegues(predicciones, modelo, cfg)
        if n_pliegues >= d["pliegues_min_sigma"] and len(desv) >= 2:
            return {"sigma": float(np.std(desv, ddof=1)), "origen": ORIGEN_PLIEGUES,
                    "n_dias": len(desv), "n_pliegues": n_pliegues,
                    "desviaciones": desv.tolist(), "aviso": ""}
    diarias = desviaciones_diarias(lb, d["horas_min_dia"])
    ent = diarias[(diarias["periodo"] == "entrenamiento") & diarias["completo"]]
    desv = ent["desviacion_kwh"].to_numpy(float)
    return {
        "sigma": float(np.std(desv, ddof=1)) if len(desv) >= 2 else np.nan,
        "origen": ORIGEN_ENTRENAMIENTO, "n_dias": len(desv), "n_pliegues": n_pliegues,
        "desviaciones": desv.tolist(),
        "aviso": (f"Sigma sale de {len(desv)} días del entrenamiento (dentro de muestra) porque "
                  f"hay {n_pliegues} pliegues de validación y se necesitan "
                  f"{d['pliegues_min_sigma']}: está subestimada, así que el CUSUM puede dar "
                  "falsas alarmas y la prueba de detección es optimista."),
    }


def parametros_cusum(sigma_info: dict, cfg: dict) -> dict:
    """k = cusum_k_sigma × sigma y h = cusum_h_sigma × sigma."""
    d = cfg["disparadores"]
    s = sigma_info["sigma"]
    return {"sigma": s, "k": d["cusum_k_sigma"] * s, "h": d["cusum_h_sigma"] * s}


# ------------------------------------------------------------------------------ CUSUM tabular


def cusum_tabular(x, k: float, h: float, reinicios=None) -> pd.DataFrame:
    """CUSUM tabular de dos lados con objetivo 0.

    S⁺ₜ = max(0, S⁺ₜ₋₁ + xₜ − k) y S⁻ₜ = max(0, S⁻ₜ₋₁ − xₜ − k). La alarma superior (consumo
    mayor que el esperado) está activa mientras S⁺ > h, y la inferior mientras S⁻ > h. No se
    reinicia por sí solo: un sesgo sostenido da días consecutivos en alarma (un episodio).
    ``reinicios`` (booleanos, uno por día) pone S⁺ y S⁻ en 0 antes de sumar ese día.
    """
    x = np.asarray(x, dtype=float)
    reinicios = np.zeros(len(x), bool) if reinicios is None else np.asarray(reinicios, bool)
    sup, inf = np.zeros(len(x)), np.zeros(len(x))
    s_sup = s_inf = 0.0
    for t, v in enumerate(x):
        if reinicios[t]:
            s_sup = s_inf = 0.0
        s_sup = max(0.0, s_sup + v - k)
        s_inf = max(0.0, s_inf - v - k)
        sup[t], inf[t] = s_sup, s_inf
    return pd.DataFrame({"s_superior": sup, "s_inferior": inf, "alarma_superior": sup > h,
                         "alarma_inferior": inf > h})


def cusum_diario(lb: pd.DataFrame, cfg: dict, sigma_info: dict, reinicios=()) -> pd.DataFrame:
    """CUSUM diario del periodo de reporte. Los días incompletos (menos de horas_min_dia horas
    utilizables) se registran con estado "incompleto" y no entran al CUSUM.

    ``reinicios``: días operativos desde los que el CUSUM vuelve a 0 (si caen en un día
    incompleto, el reinicio se aplica en el siguiente día incluido)."""
    par = parametros_cusum(sigma_info, cfg)
    diarias = desviaciones_diarias(lb, cfg["disparadores"]["horas_min_dia"])
    rep = diarias[diarias["periodo"] == "reporte"].copy()
    rep["estado"] = np.where(rep["completo"], "incluido", "incompleto")
    for col in ("s_superior", "s_inferior"):
        rep[col] = np.nan
    for col in ("alarma_superior", "alarma_inferior"):
        rep[col] = False
    rep["reinicio"] = False
    incl = rep["completo"].to_numpy(bool)
    if incl.any():
        dias_incl = rep.index[incl]
        marca = np.zeros(len(dias_incl), bool)
        for d in reinicios:
            pos = np.searchsorted(np.array(dias_incl, dtype=object), d)  # primer día incluido >= d
            if pos < len(dias_incl):
                marca[pos] = True
        cs = cusum_tabular(rep.loc[incl, "desviacion_kwh"], par["k"], par["h"], marca)
        for col in cs.columns:
            rep.loc[incl, col] = cs[col].to_numpy()
        rep.loc[incl, "reinicio"] = marca
    return rep[["desviacion_kwh", "horas_utilizables", "estado", "reinicio", "s_superior",
                "s_inferior", "alarma_superior", "alarma_inferior"]]


# --------------------------------------------------------------------------------- episodios


def dia_de_evento(ts_utc, cfg):
    """Día operativo en que ocurre un instante UTC."""
    local = pd.Timestamp(ts_utc).tz_convert(cfg["sitio"]["zona_horaria"])
    hh, mm = (int(v) for v in cfg["sitio"]["inicio_dia_operativo"].split(":"))
    return (local - pd.Timedelta(hours=hh, minutes=mm)).date()


def cusum_con_reinicios(lb, eventos, cfg, sigma_info, max_iter=20):
    """CUSUM diario y episodios, con el CUSUM en 0 desde el día de cada evento que explica un
    episodio.

    Se itera porque reiniciar el CUSUM cambia los episodios: se calcula el CUSUM, se buscan los
    episodios explicados, se agregan los días de sus eventos como reinicios y se repite hasta
    que no aparecen reinicios nuevos. Devuelve (cusum, episodios).
    """
    h = parametros_cusum(sigma_info, cfg)["h"]
    reinicios = set()
    for _ in range(max_iter):
        cs = cusum_diario(lb, cfg, sigma_info, sorted(reinicios))
        ep = episodios(cs, eventos, cfg, h)
        nuevos = {d for d in ep["cusum_a_cero_desde"].dropna()} - reinicios
        if not nuevos:
            break
        reinicios |= nuevos
    return cs, ep


def _intervalo_dias(inicio, fin, cfg) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Intervalo UTC de los días operativos de ``inicio`` a ``fin`` (inclusive)."""
    tz = cfg["sitio"]["zona_horaria"]
    hh, mm = (int(v) for v in cfg["sitio"]["inicio_dia_operativo"].split(":"))
    desde = pd.Timestamp(inicio).tz_localize(tz) + pd.Timedelta(hours=hh, minutes=mm)
    hasta = pd.Timestamp(fin).tz_localize(tz) + pd.Timedelta(days=1, hours=hh, minutes=mm)
    return desde.tz_convert("UTC"), hasta.tz_convert("UTC")


def episodios(cusum: pd.DataFrame, eventos: pd.DataFrame, cfg: dict, h: float) -> pd.DataFrame:
    """Agrupa los días consecutivos en alarma del mismo lado (entre días incluidos) en
    episodios. Un episodio queda "explicado" si un evento factor_estatico, cambio_operativo o
    explicacion se cruza con sus fechas; si no, "abierto"."""
    incl = cusum[cusum["estado"] == "incluido"]
    explicativos = eventos[eventos["tipo"].isin(EVENTOS_EXPLICATIVOS)]
    filas = []
    for lado in ("superior", "inferior"):
        alarma = incl[f"alarma_{lado}"].to_numpy(bool)
        dias = list(incl.index)
        i = 0
        while i < len(dias):
            if not alarma[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(dias) and alarma[j + 1]:
                j += 1
            desde, hasta = _intervalo_dias(dias[i], dias[j], cfg)
            fin_ev = explicativos["fin_utc"]
            cubre = explicativos[(explicativos["inicio_utc"] < hasta)
                                 & (fin_ev.isna() | (fin_ev > desde))]  # sin fin: en adelante
            filas.append({
                "lado": lado, "inicio": dias[i], "fin": dias[j], "dias_alarma": j - i + 1,
                "s_max_kwh": float(incl[f"s_{lado}"].iloc[i:j + 1].max()), "umbral_kwh": h,
                "estado": "explicado" if len(cubre) else "abierto",
                "explicado_por": "; ".join(f"{e.tipo}: {e.descripcion}"
                                           for e in cubre.itertuples()),
                "cusum_a_cero_desde": (min(dia_de_evento(t, cfg) for t in cubre["inicio_utc"])
                                       if len(cubre) else None),
            })
            i = j + 1
    ep = pd.DataFrame(filas, columns=[c for c in COLUMNAS_EPISODIO if c != "episodio"])
    ep = ep.sort_values("inicio", kind="stable").reset_index(drop=True)
    ep.insert(0, "episodio", [f"E{i + 1}" for i in range(len(ep))])
    return ep


# ------------------------------------------------------------------------- ventana móvil


def ajuste_ventana_movil(lb: pd.DataFrame, ventana_dias: int) -> pd.DataFrame:
    """CV(RMSE) y NMBE (%, p = 0) de las horas utilizables del reporte en los últimos
    ``ventana_dias`` días operativos, para cada día del reporte."""
    rep = lb[(lb["periodo"] == "reporte") & lb["usar_entrenamiento"].astype(bool)
             & lb["esperado_kwh"].notna()]
    dias = sorted(lb.loc[lb["periodo"] == "reporte", "dia_operativo"].unique())
    filas = []
    for i, dia in enumerate(dias):
        ventana = dias[max(0, i - ventana_dias + 1): i + 1]
        h = rep[rep["dia_operativo"].isin(ventana)]
        filas.append({"dia_operativo": dia, "dias_ventana": len(ventana), "horas": len(h),
                      "cv_rmse": cv_rmse(h["energia_kwh"], h["esperado_kwh"]),
                      "nmbe": nmbe(h["energia_kwh"], h["esperado_kwh"])})
    return pd.DataFrame(filas)


# ------------------------------------------------------------------------------ evaluación


def _alerta(fecha, disparador, valor, umbral, detalle):
    return {"fecha": fecha, "disparador": disparador, "valor": valor, "umbral": umbral,
            "accion": ACCIONES[disparador], "detalle": detalle}


def evaluar_todo(lb: pd.DataFrame, eventos: pd.DataFrame, cfg: dict, sigma_info=None) -> dict:
    """Evalúa los disparadores. ``sigma_info`` viene de la versión vigente de la línea base;
    si falta, se estima con el entrenamiento de ``lb``.

    Devuelve un dict con alertas, estado (último valor de cada disparador), episodios,
    cusum (diario del reporte) y sigma (sigma_info usado).
    """
    d = cfg["disparadores"]
    sigma_info = sigma_info or estimar_sigma(lb, cfg)
    par = parametros_cusum(sigma_info, cfg)
    rep = lb[lb["periodo"] == "reporte"]
    vacio = {"alertas": pd.DataFrame(columns=COLUMNAS_ALERTA),
             "estado": pd.DataFrame([{"disparador": k, "valor": np.nan, "umbral": np.nan,
                                      "en_alerta": False, "accion": v,
                                      "detalle": "sin periodo de reporte"}
                                     for k, v in ACCIONES.items()]),
             "episodios": pd.DataFrame(columns=COLUMNAS_EPISODIO),
             "cusum": pd.DataFrame(), "sigma": sigma_info}
    if rep.empty:
        return vacio
    alertas, estado = [], []
    ultimo_dia = rep["dia_operativo"].max()

    # 1. Sesgo sostenido: un episodio = una alerta
    cs, ep = cusum_con_reinicios(lb, eventos, cfg, sigma_info)
    for e in ep.itertuples():
        signo = "más" if e.lado == "superior" else "menos"
        alertas.append(_alerta(
            e.inicio, "sesgo_cusum", e.s_max_kwh, par["h"],
            f"Episodio {e.episodio}: consumo sostenido {signo} que lo esperado del {e.inicio} al "
            f"{e.fin} ({e.dias_alarma} días); {e.estado}"
            + (f" por {e.explicado_por}" if e.explicado_por else "")))
    incl = cs[cs["estado"] == "incluido"]
    u = incl.iloc[-1] if len(incl) else None
    estado.append({
        "disparador": "sesgo_cusum",
        "valor": max(u["s_superior"], u["s_inferior"]) if u is not None else np.nan,
        "umbral": par["h"], "en_alerta": bool((ep["estado"] == "abierto").any()),
        "detalle": (f"S⁺ = {u['s_superior']:.2f}, S⁻ = {u['s_inferior']:.2f} kWh; "
                    if u is not None else "ningún día completo en el reporte; ")
                   + f"{len(incl)} días incluidos, {int((cs['estado'] == 'incompleto').sum())} "
                     f"incompletos; episodios abiertos: {int((ep['estado'] == 'abierto').sum())}"})

    # 2. Pérdida de ajuste: ventana móvil
    aj = ajuste_ventana_movil(lb, d["ventana_dias"])
    for _, r in aj.iterrows():
        if r["cv_rmse"] > d["cv_rmse_max_pct"]:
            alertas.append(_alerta(r["dia_operativo"], "perdida_ajuste", r["cv_rmse"],
                                   d["cv_rmse_max_pct"], f"CV(RMSE) % en {r['dias_ventana']} días"))
        if abs(r["nmbe"]) > d["nmbe_max_pct"]:
            alertas.append(_alerta(r["dia_operativo"], "perdida_ajuste", r["nmbe"],
                                   d["nmbe_max_pct"], f"NMBE % en {r['dias_ventana']} días"))
    ua = aj.iloc[-1]
    estado.append({"disparador": "perdida_ajuste", "valor": ua["cv_rmse"],
                   "umbral": d["cv_rmse_max_pct"],
                   "en_alerta": bool((aj["cv_rmse"] > d["cv_rmse_max_pct"]).any()
                                     or (aj["nmbe"].abs() > d["nmbe_max_pct"]).any()),
                   "detalle": f"CV(RMSE) {ua['cv_rmse']:.1f} % y NMBE {ua['nmbe']:+.1f} % "
                              f"(umbral ±{d['nmbe_max_pct']} %) en {ua['dias_ventana']} días, "
                              f"{ua['horas']} horas"})

    # 3. Fuera del rango de aplicabilidad del clima (solo si la línea base usa clima)
    if usar_clima(cfg):
        frac = float(rep["fuera_de_rango"].mean())
        if frac > d["frac_fuera_rango_max"]:
            alertas.append(_alerta(ultimo_dia, "fuera_rango", frac, d["frac_fuera_rango_max"],
                                   "fracción de horas del reporte fuera del rango del "
                                   "entrenamiento"))
        estado.append({"disparador": "fuera_rango", "valor": frac,
                       "umbral": d["frac_fuera_rango_max"],
                       "en_alerta": frac > d["frac_fuera_rango_max"],
                       "detalle": f"{int(rep['fuera_de_rango'].sum())} de {len(rep)} horas"})
    else:
        estado.append({"disparador": "fuera_rango", "valor": np.nan, "umbral": np.nan,
                       "en_alerta": False,
                       "detalle": "desactivado: la línea base no usa clima "
                                  "(modelos.usar_clima = false)"})

    # 4. Eventos declarados: factor estático (permanente) y cambio operativo (temporal)
    ini_rep = rep.index.min()
    fin_rep = rep.index.max() + pd.Timedelta(hours=1)
    for tipo in EVENTOS_CON_ALERTA:
        ev = eventos[(eventos["tipo"] == tipo) & (eventos["inicio_utc"] >= ini_rep)
                     & (eventos["inicio_utc"] < fin_rep)]
        for _, e in ev.iterrows():
            alertas.append(_alerta(
                e["inicio_utc"].tz_convert(cfg["sitio"]["zona_horaria"]).date(), tipo, 1, 0,
                str(e["descripcion"])))
        estado.append({"disparador": tipo, "valor": len(ev), "umbral": 0, "en_alerta": len(ev) > 0,
                       "detalle": f"eventos tipo {tipo} en el reporte"})

    # 5. Revisión programada: cada N días de datos utilizables nuevos
    util = rep["usar_entrenamiento"].astype(bool)
    dias_util = util.groupby(rep["dia_operativo"]).sum().cumsum() / 24
    n = d["revision_programada_dias"]
    cruces = np.floor(dias_util / n)
    for dia in dias_util.index[cruces.diff().fillna(cruces).to_numpy() > 0]:
        alertas.append(_alerta(dia, "revision_programada", dias_util[dia], n,
                               f"{dias_util[dia]:.1f} días de datos utilizables en el reporte: "
                               "evaluar una candidata con la regla de reemplazo"))
    estado.append({"disparador": "revision_programada", "valor": float(dias_util.iloc[-1]),
                   "umbral": n, "en_alerta": bool((cruces > 0).any()),
                   "detalle": "días de datos utilizables (horas utilizables / 24)"})

    estado = pd.DataFrame(estado)
    estado["accion"] = estado["disparador"].map(ACCIONES)
    alertas = pd.DataFrame(alertas, columns=COLUMNAS_ALERTA)
    return {"alertas": alertas.sort_values("fecha", kind="stable").reset_index(drop=True),
            "estado": estado, "episodios": ep, "cusum": cs, "sigma": sigma_info}


def evaluar_disparadores(lb: pd.DataFrame, eventos: pd.DataFrame, cfg: dict, sigma_info=None):
    """(alertas, estado) de evaluar_todo."""
    r = evaluar_todo(lb, eventos, cfg, sigma_info)
    return r["alertas"], r["estado"]


def main(lb=None, sigma_info=None):
    from oe3.clean import leer_eventos

    cfg = cargar_config()
    if lb is None or sigma_info is None:
        from oe3 import baseline
        lb, info = baseline.main()
        sigma_info = info["sigma_cusum"]
    r = evaluar_todo(lb, leer_eventos(), cfg, sigma_info)
    reportes = RAIZ / "reports"
    r["alertas"].to_csv(reportes / "disparadores.csv", index=False, float_format="%.4f")
    r["episodios"].to_csv(reportes / "episodios.csv", index=False, float_format="%.4f")
    r["cusum"].to_csv(reportes / "cusum_diario.csv", float_format="%.4f")
    print(f"Disparadores: {len(r['alertas'])} alertas, {len(r['episodios'])} episodios; sigma "
          f"{r['sigma']['sigma']:.2f} kWh de {r['sigma']['origen']}")
    return r


if __name__ == "__main__":
    main()
