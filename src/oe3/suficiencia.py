"""Criterios de suficiencia de datos (T24).

Indica qué modelos y qué granularidad de calendario admite el dataset:

- días utilizables por tipo de día (al menos disparadores.horas_min_dia horas utilizables);
- completitud (horas utilizables / horas del dataset);
- pliegues posibles con validacion.ventana_inicial_dias;
- cobertura del rango de temperatura en las horas utilizables de la ventana de los aires
  (franjas de 1 °C con al menos suficiencia.obs_min_por_franja horas);
- franjas hora × tipo de día y hora de la semana con al menos suficiencia.obs_min_por_franja
  observaciones: solo si todas las franjas de hora de la semana la cumplen se puede pasar de
  hora × tipo de día a hora de la semana.

Ejecutar ``uv run python -m oe3.suficiencia``.
"""

import warnings

import numpy as np
import pandas as pd

from oe3 import features
from oe3.config import RAIZ, cargar_config, ruta_datos
from oe3.features import LABORABLE, NO_LABORABLE, NOMBRES_DIA_SEMANA, TIPOS_DIA


def evaluar_suficiencia(df: pd.DataFrame, cfg: dict, clima_significativo=None) -> dict:
    """Indica qué modelos admite el dataset y con qué granularidad de calendario.

    ``clima_significativo`` (de evaluate.anotar_clima) decide si se admiten los modelos con
    clima; si es None, no se evalúa ese criterio. Devuelve un dict con los indicadores, la
    granularidad, los modelos admitidos (modelo → motivo) y los avisos.
    """
    from oe3.evaluate import periodo_seleccion, pliegues_origen_movil
    from oe3.models import usar_clima

    obs_min = cfg["suficiencia"]["obs_min_por_franja"]
    hmin = cfg["disparadores"]["horas_min_dia"]
    periodo = periodo_seleccion(df, cfg)  # la suficiencia decide qué modelos se comparan
    u = periodo[periodo["usar_entrenamiento"].astype(bool)]
    avisos = []

    util_dia = periodo.groupby("dia_operativo").agg(
        tipo_dia=("tipo_dia", "first"), util=("usar_entrenamiento", "sum"),
        **({"dia_semana": ("dia_semana", "first")} if "dia_semana" in periodo else {}))
    dias_ok = util_dia[util_dia["util"] >= hmin]
    dias_por_tipo = dias_ok.groupby("tipo_dia").size().reindex(list(TIPOS_DIA), fill_value=0)
    # días utilizables por día de la semana (festivo = domingo): datos de cada efecto de M1
    dias_por_dia_semana = (dias_ok.groupby("dia_semana").size().reindex(range(7), fill_value=0)
                           if "dia_semana" in dias_ok else None)
    completitud = len(u) / len(periodo) if len(periodo) else np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pliegues = len(pliegues_origen_movil(df, cfg))

    # franjas de calendario
    hxt = u.groupby(["hora", "tipo_dia"]).size().reindex(
        pd.MultiIndex.from_product([range(24), list(TIPOS_DIA)]), fill_value=0)
    # Hora de la semana con el festivo como domingo, igual que dia_semana, M1 y M2 (sesión 13):
    # un lunes festivo aporta a las horas del domingo, no a las del lunes.
    semana = (u["dia_semana"].to_numpy() if "dia_semana" in u
              else features.dia_semana(u["dia_operativo"],
                                       features.anio_hasta_festivos(cfg)).to_numpy())
    hora_semana = semana * 24 + u["hora"].to_numpy()
    hsem = pd.Series(hora_semana).value_counts().reindex(range(168), fill_value=0)
    if (hsem >= obs_min).all():
        granularidad = "hora de la semana"
    elif (hxt >= obs_min).all():
        granularidad = "hora × tipo de día"
    else:
        granularidad = "hora × tipo de día (con franjas por debajo del mínimo)"
        avisos.append(f"{int((hxt < obs_min).sum())} de 48 franjas hora × tipo de día tienen "
                      f"menos de {obs_min} observaciones: sus promedios son poco estables.")
    avisos.append(f"Hora de la semana: {int((hsem >= obs_min).sum())} de 168 franjas con al "
                  f"menos {obs_min} observaciones; hacen falta todas para pasar a esa "
                  "granularidad.")

    # rango de temperatura en la ventana de los aires
    v = u[u["ventana_aires"].astype(bool)].dropna(subset=["temp_c"])
    if len(v):
        franjas_t = np.floor(v["temp_c"]).value_counts()
        rango_t = {"min": float(v["temp_c"].min()), "max": float(v["temp_c"].max()),
                   "p5": float(v["temp_c"].quantile(0.05)),
                   "p95": float(v["temp_c"].quantile(0.95)),
                   "franjas_1c": len(franjas_t),
                   "franjas_suficientes": int((franjas_t >= obs_min).sum())}
    else:
        rango_t = None
        avisos.append("No hay horas utilizables con clima dentro de la ventana de los aires.")

    # modelos admitidos
    modelos = {}
    vacias = int((hxt == 0).sum())
    modelos["M0"] = ("admitido" if vacias == 0 else
                      f"admitido con {vacias} franjas hora × tipo de día sin datos (sin "
                      "predicción en ellas)")
    if pliegues == 0:
        avisos.append("Sin pliegues de validación: no se puede comparar modelos fuera de "
                      f"muestra (ventana inicial {cfg['validacion']['ventana_inicial_dias']} "
                      "días). Solo M0, el más simple, es defendible.")
    # M1 y M2 necesitan pliegues. Sin clima solo usan calendario y horario y la significancia
    # del clima no decide su admisión (sigue siendo evidencia); con clima, la regla de abajo
    # decide para los modelos de seleccion.regla_clima.modelos_con_clima.
    for m in ("M1", "M2"):
        modelos[m] = ("no admitido: sin pliegues para validarlo fuera de muestra"
                      if pliegues == 0 else "admitido"
                      + ("" if usar_clima(cfg) else " (solo calendario y horario)"))
    for m in (cfg["seleccion"].get("regla_clima", {}).get("modelos_con_clima", ["M1", "M2"])
              if usar_clima(cfg) else []):
        if pliegues == 0:
            modelos[m] = "no admitido: sin pliegues para validarlo fuera de muestra"
        elif clima_significativo is False:
            modelos[m] = "no admitido: el clima no es significativo (OLS y HAC)"
        else:
            modelos[m] = "admitido" + ("" if clima_significativo else
                                      " (sin evaluar la significancia del clima)")
    if "M2" in modelos and modelos["M2"].startswith("admitido") and \
            pliegues < cfg["disparadores"]["pliegues_min_sigma"]:
        modelos["M2"] += f"; con solo {pliegues} pliegues, alto riesgo de sobreajuste"

    return {"dias_por_tipo": dias_por_tipo.to_dict(),
            "dias_por_dia_semana": (None if dias_por_dia_semana is None
                                    else {int(k): int(v) for k, v in dias_por_dia_semana.items()}),
            "dias_utilizables": len(dias_ok),
            "dias_periodo": int(util_dia.shape[0]), "completitud": completitud,
            "pliegues": pliegues, "franjas_hxt_min": int(hxt.min()),
            "franjas_hxt_bajo_min": int((hxt < obs_min).sum()),
            "franjas_hsem_ok": int((hsem >= obs_min).sum()), "rango_temperatura": rango_t,
            "granularidad": granularidad, "modelos": modelos, "avisos": avisos,
            "obs_min": obs_min, "horas_min_dia": hmin}


def informe_suficiencia(r: dict) -> str:
    rt = r["rango_temperatura"]
    lineas = [
        "# Suficiencia de datos (T24)",
        "",
        ("Generado por `uv run python -m oe3.suficiencia`, sobre el periodo de selección "
        "(datos.inicio al menor entre datos.fin y linea_base.entrenamiento_fin): el periodo de "
        "reporte de la línea base no interviene en la decisión de qué modelos se comparan."),
        "",
        "| criterio | valor |",
        "|---|---|",
        (f"| días utilizables (≥ {r['horas_min_dia']} horas utilizables) | {r['dias_utilizables']} "
        f"de {r['dias_periodo']}: laborable {r['dias_por_tipo'].get(LABORABLE, 0)}, no laborable "
        f"(sábado, domingo y festivo) {r['dias_por_tipo'].get(NO_LABORABLE, 0)} |"),
        *(["| días utilizables por día de la semana (festivo = domingo) | "
           + ", ".join(f"{NOMBRES_DIA_SEMANA[d]} {n}" for d, n in r["dias_por_dia_semana"].items())
           + " |"] if r.get("dias_por_dia_semana") else []),
        f"| completitud (horas utilizables / horas) | {r['completitud']:.1%} |",
        f"| pliegues posibles con la ventana inicial | {r['pliegues']} |",
        (f"| franjas hora × tipo de día con < {r['obs_min']} observaciones | "
        f"{r['franjas_hxt_bajo_min']} de 48 (mínimo {r['franjas_hxt_min']}) |"),
        (f"| franjas hora de la semana con ≥ {r['obs_min']} observaciones | "
        f"{r['franjas_hsem_ok']} de 168 |"),
    ]
    if rt:
        lineas.append(
            f"| temperatura en la ventana de los aires | {rt['min']:.1f} a {rt['max']:.1f} °C "
            f"(p5–p95: {rt['p5']:.1f}–{rt['p95']:.1f}); {rt['franjas_suficientes']} de "
            f"{rt['franjas_1c']} franjas de 1 °C con ≥ {r['obs_min']} horas |")
    lineas += [
        "",
        f"**Granularidad admitida:** {r['granularidad']}.",
        "",
        "**Modelos:**",
        "",
        *[f"- {m}: {motivo}" for m, motivo in r["modelos"].items()],
        "",
        "**Avisos:**",
        "",
        *[f"- {a}" for a in r["avisos"]],
    ]
    return "\n".join(lineas) + "\n"


def main():
    cfg = cargar_config()
    df = pd.read_parquet(ruta_datos(cfg, "procesados") / "dataset_horario.parquet")
    from oe3.evaluate import RUTA_MATRIZ, leer_matriz

    clima = None
    if RUTA_MATRIZ.exists():
        m = leer_matriz(cfg, df)  # se detiene si no corresponde a la configuración y el dataset
        if "clima_significativo" in m:
            clima = bool(m["clima_significativo"].iloc[0])
    r = evaluar_suficiencia(df, cfg, clima)
    md = informe_suficiencia(r)
    (RAIZ / "reports" / "suficiencia.md").write_text(md, encoding="utf-8")
    print(f"Suficiencia: granularidad {r['granularidad']}; "
          + "; ".join(f"{m}: {v}" for m, v in r["modelos"].items()))
    return r, md


if __name__ == "__main__":
    main()
