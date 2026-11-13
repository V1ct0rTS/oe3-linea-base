"""Disparadores de revisión de la línea base (T37).

Se evalúan sobre el periodo de reporte de data/processed/linea_base.parquet. Cada alerta lleva
fecha, disparador, valor, umbral y una acción sugerida con las categorías del Anexo de la
Circular 088 de 2023:

- "revisar datos": verificar primero la calidad y completitud de los datos;
- "investigar causa": buscar qué cambió antes de decidir;
- "ajuste": cambio temporal u operativo dentro de la frontera (ajuste no rutinario);
- "actualización": nueva línea base por un cambio permanente de infraestructura, uso u
  ocupación, o de la forma de medición.

Asignación propuesta (por confirmar en el protocolo):

| disparador | acción | razón |
|---|---|---|
| sesgo_cusum | investigar causa | un sesgo sostenido puede ser operativo o permanente |
| perdida_ajuste | investigar causa | el modelo dejó de describir el consumo |
| fuera_rango | ajuste | condiciones fuera del rango del entrenamiento |
| factor_estatico | actualización | cambio declarado de un factor estático |
| revision_programada | revisar datos | revisión periódica, empieza por los datos |

Ninguna alerta reentrena el modelo: solo se registra para que una persona decida.

Eventos: además de los tipos existentes, eventos.csv acepta el tipo "factor_estatico" (cambio
de infraestructura, uso, ocupación o forma de medición); su fecha es inicio_utc.

Ejecutar ``uv run python -m oe3.triggers``.
"""

import numpy as np
import pandas as pd

from oe3.config import RAIZ, cargar_config, ruta_datos
from oe3.metrics import cv_rmse, nmbe

ACCIONES = {
    "sesgo_cusum": "investigar causa",
    "perdida_ajuste": "investigar causa",
    "fuera_rango": "ajuste",
    "factor_estatico": "actualización",
    "revision_programada": "revisar datos",
}
COLUMNAS_ALERTA = ["fecha", "disparador", "valor", "umbral", "accion", "detalle"]


# ------------------------------------------------------------------------------ CUSUM tabular


def desviaciones_diarias(lb: pd.DataFrame) -> pd.DataFrame:
    """Desviación diaria (kWh) sumando las horas utilizables con predicción, por día operativo.

    Columnas: periodo, desviacion_kwh, horas_utilizables, energia_kwh (energía medida de todas
    las horas del día).
    """
    util = lb["usar_entrenamiento"].astype(bool) & lb["desviacion_kwh"].notna()
    datos = pd.DataFrame({
        "dia_operativo": lb["dia_operativo"], "periodo": lb["periodo"],
        "desv": lb["desviacion_kwh"].where(util), "util": util, "energia": lb["energia_kwh"],
    })
    return datos.groupby("dia_operativo", sort=True).agg(
        periodo=("periodo", "first"), desviacion_kwh=("desv", "sum"),
        horas_utilizables=("util", "sum"), energia_kwh=("energia", "sum"))


def parametros_cusum(diarias: pd.DataFrame, cfg: dict) -> dict:
    """sigma = desviación estándar de las desviaciones diarias del entrenamiento; k y h en
    múltiplos de sigma."""
    d = cfg["disparadores"]
    sigma = float(diarias.loc[diarias["periodo"] == "entrenamiento", "desviacion_kwh"].std(ddof=1))
    return {"sigma": sigma, "k": d["cusum_k_sigma"] * sigma, "h": d["cusum_h_sigma"] * sigma}


def cusum_tabular(x, k: float, h: float) -> pd.DataFrame:
    """CUSUM tabular de dos lados con objetivo 0.

    S⁺ₜ = max(0, S⁺ₜ₋₁ + xₜ − k) y S⁻ₜ = max(0, S⁻ₜ₋₁ − xₜ − k). Hay alarma superior (consumo
    mayor que el esperado) si S⁺ > h e inferior si S⁻ > h; tras una alarma, ese lado vuelve a 0.
    """
    x = np.asarray(x, dtype=float)
    sup, inf = np.zeros(len(x)), np.zeros(len(x))
    al_sup, al_inf = np.zeros(len(x), bool), np.zeros(len(x), bool)
    s_sup = s_inf = 0.0
    for t, v in enumerate(x):
        s_sup = max(0.0, s_sup + v - k)
        s_inf = max(0.0, s_inf - v - k)
        sup[t], inf[t] = s_sup, s_inf
        if s_sup > h:
            al_sup[t], s_sup = True, 0.0
        if s_inf > h:
            al_inf[t], s_inf = True, 0.0
    return pd.DataFrame({"s_superior": sup, "s_inferior": inf, "alarma_superior": al_sup,
                         "alarma_inferior": al_inf})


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


def evaluar_disparadores(lb: pd.DataFrame, eventos: pd.DataFrame, cfg: dict):
    """Evalúa los cinco disparadores sobre el periodo de reporte.

    Devuelve (alertas, estado): alertas con COLUMNAS_ALERTA y una tabla de estado con el último
    valor de cada disparador, su umbral y si está en alerta.
    """
    d = cfg["disparadores"]
    rep = lb[lb["periodo"] == "reporte"]
    alertas, estado = [], []
    if rep.empty:
        return pd.DataFrame(columns=COLUMNAS_ALERTA), pd.DataFrame(
            [{"disparador": k, "valor": np.nan, "umbral": np.nan, "en_alerta": False,
              "accion": v, "detalle": "sin periodo de reporte"} for k, v in ACCIONES.items()])
    ultimo_dia = rep["dia_operativo"].max()

    # 1. Sesgo sostenido: CUSUM tabular diario
    diarias = desviaciones_diarias(lb)
    par = parametros_cusum(diarias, cfg)
    dr = diarias[diarias["periodo"] == "reporte"]
    cs = cusum_tabular(dr["desviacion_kwh"], par["k"], par["h"])
    cs.index = dr.index
    for dia, r in cs.iterrows():
        for lado, col, signo in [("superior", "s_superior", "más"), ("inferior", "s_inferior",
                                                                      "menos")]:
            if r[f"alarma_{lado}"]:
                alertas.append(_alerta(dia, "sesgo_cusum", r[col], par["h"],
                                       f"CUSUM {lado}: consumo sostenido {signo} que lo esperado "
                                       f"(k = {par['k']:.2f}, h = {par['h']:.2f} kWh/día)"))
    ultimo = cs.iloc[-1]
    estado.append({"disparador": "sesgo_cusum",
                   "valor": max(ultimo["s_superior"], ultimo["s_inferior"]), "umbral": par["h"],
                   "en_alerta": bool(cs[["alarma_superior", "alarma_inferior"]].any().any()),
                   "detalle": f"S⁺ = {ultimo['s_superior']:.2f}, S⁻ = {ultimo['s_inferior']:.2f}"
                              f" kWh; sigma diaria = {par['sigma']:.2f} kWh"})

    # 2. Pérdida de ajuste: ventana móvil
    aj = ajuste_ventana_movil(lb, d["ventana_dias"])
    for _, r in aj.iterrows():
        if r["cv_rmse"] > d["cv_rmse_max_pct"]:
            alertas.append(_alerta(r["dia_operativo"], "perdida_ajuste", r["cv_rmse"],
                                   d["cv_rmse_max_pct"], f"CV(RMSE) % en {r['dias_ventana']} días"))
        if abs(r["nmbe"]) > d["nmbe_max_pct"]:
            alertas.append(_alerta(r["dia_operativo"], "perdida_ajuste", r["nmbe"],
                                   d["nmbe_max_pct"], f"NMBE % en {r['dias_ventana']} días"))
    u = aj.iloc[-1]
    estado.append({"disparador": "perdida_ajuste", "valor": u["cv_rmse"],
                   "umbral": d["cv_rmse_max_pct"],
                   "en_alerta": bool((aj["cv_rmse"] > d["cv_rmse_max_pct"]).any()
                                     or (aj["nmbe"].abs() > d["nmbe_max_pct"]).any()),
                   "detalle": f"CV(RMSE) {u['cv_rmse']:.1f} % y NMBE {u['nmbe']:+.1f} % "
                              f"(umbral ±{d['nmbe_max_pct']} %) en {u['dias_ventana']} días, "
                              f"{u['horas']} horas"})

    # 3. Fuera del rango de aplicabilidad
    frac = float(rep["fuera_de_rango"].mean())
    if frac > d["frac_fuera_rango_max"]:
        alertas.append(_alerta(ultimo_dia, "fuera_rango", frac, d["frac_fuera_rango_max"],
                               "fracción de horas del reporte fuera del rango del entrenamiento"))
    estado.append({"disparador": "fuera_rango", "valor": frac, "umbral": d["frac_fuera_rango_max"],
                   "en_alerta": frac > d["frac_fuera_rango_max"],
                   "detalle": f"{int(rep['fuera_de_rango'].sum())} de {len(rep)} horas"})

    # 4. Cambio de factor estático declarado en eventos.csv
    ini_rep = rep.index.min()
    fin_rep = rep.index.max() + pd.Timedelta(hours=1)
    fe = eventos[(eventos["tipo"] == "factor_estatico") & (eventos["inicio_utc"] >= ini_rep)
                 & (eventos["inicio_utc"] < fin_rep)]
    for _, e in fe.iterrows():
        alertas.append(_alerta(e["inicio_utc"].tz_convert(cfg["sitio"]["zona_horaria"]).date(),
                               "factor_estatico", 1, 0, str(e["descripcion"])))
    estado.append({"disparador": "factor_estatico", "valor": len(fe), "umbral": 0,
                   "en_alerta": len(fe) > 0, "detalle": "eventos tipo factor_estatico en el reporte"})

    # 5. Revisión programada: cada N días de datos utilizables nuevos
    util = rep["usar_entrenamiento"].astype(bool)
    dias_util = util.groupby(rep["dia_operativo"]).sum().cumsum() / 24
    n = d["revision_programada_dias"]
    cruces = np.floor(dias_util / n)
    for dia in dias_util.index[cruces.diff().fillna(cruces).to_numpy() > 0]:
        alertas.append(_alerta(dia, "revision_programada", dias_util[dia], n,
                               f"{dias_util[dia]:.1f} días de datos utilizables en el reporte"))
    estado.append({"disparador": "revision_programada", "valor": float(dias_util.iloc[-1]),
                   "umbral": n, "en_alerta": bool((cruces > 0).any()),
                   "detalle": "días de datos utilizables (horas utilizables / 24)"})

    estado = pd.DataFrame(estado)
    estado["accion"] = estado["disparador"].map(ACCIONES)
    alertas = pd.DataFrame(alertas, columns=COLUMNAS_ALERTA)
    return alertas.sort_values("fecha", kind="stable").reset_index(drop=True), estado


def main():
    from oe3.clean import leer_eventos

    cfg = cargar_config()
    lb = pd.read_parquet(ruta_datos(cfg, "procesados") / "linea_base.parquet")
    alertas, estado = evaluar_disparadores(lb, leer_eventos(), cfg)
    salida = RAIZ / "reports" / "disparadores.csv"
    alertas.to_csv(salida, index=False, float_format="%.4f")
    print(f"Disparadores: {len(alertas)} alertas en el periodo de reporte -> {salida}")
    return alertas, estado


if __name__ == "__main__":
    main()
