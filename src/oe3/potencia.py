"""Análisis de potencia reducido (T41): días de datos necesarios para que el efecto de temp_c
en las horas de ventana sea significativo.

Con el coeficiente estimado b (kWh/°C, sobre la temperatura descontada del calendario), la
desviación de los residuos σ, la desviación de la temperatura descontada s y la autocorrelación
de orden 1 de los residuos ρ, el número de horas de ventana necesario es

    n = ((z₁₋α/₂ + z_potencia) · σ / (|b| · s))² · (1 + ρ)/(1 − ρ)

donde el último factor convierte horas efectivas en horas reales (ASHRAE Guideline 14). Los días
salen de dividir n por las horas de ventana utilizables por día observadas. Supone que el
efecto, la variabilidad y la proporción de horas utilizables se mantienen: es una estimación,
no una certeza.

Ejecutar ``uv run python -m oe3.potencia``.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from oe3.config import RAIZ, cargar_config, ruta_datos


def dias_necesarios(b, sigma, s_x, rho, horas_por_dia, alfa, potencia) -> dict:
    """Horas efectivas, horas reales y días necesarios para detectar b con ``potencia``."""
    if not (np.isfinite(b) and b != 0 and s_x > 0 and horas_por_dia > 0):
        return {"horas_efectivas": np.inf, "horas": np.inf, "dias": np.inf}
    z = norm.ppf(1 - alfa / 2) + norm.ppf(potencia)
    n_ef = (z * sigma / (abs(b) * s_x)) ** 2
    rho = min(max(rho if np.isfinite(rho) else 0.0, 0.0), 0.95)  # solo infla, nunca reduce
    n = n_ef * (1 + rho) / (1 - rho)
    return {"horas_efectivas": n_ef, "horas": n, "dias": n / horas_por_dia}


def analisis_potencia(df: pd.DataFrame, cfg: dict) -> dict:
    from oe3.exploratorio import efecto_clima

    alfa = cfg["exploratorio"]["alfa"]
    pot = cfg["potencia"]["potencia_estadistica"]
    ef = efecto_clima(df, cfg).set_index("variable").loc["temp_c"]
    horas_por_dia = ef["n"] / ef["dias"] if ef["dias"] else 0.0
    base = {"b": float(ef["coef_kwh_por_c"]), "sigma": float(ef["desv_residuo"]),
            "s_x": float(ef["desv_x"]), "rho": float(ef["rho1"]),
            "horas_por_dia": float(horas_por_dia)}
    r50 = dias_necesarios(**base, alfa=alfa, potencia=0.5)
    rpot = dias_necesarios(**base, alfa=alfa, potencia=pot)

    # días disponibles hasta la fecha de corte, al ritmo de días utilizables observado
    ini = pd.Timestamp(cfg["datos"]["inicio"])
    corte = pd.Timestamp(cfg["potencia"]["fecha_corte"])
    dias_calendario = (corte - ini).days + 1
    periodo = df[(pd.to_datetime(df["dia_operativo"]) >= ini)]
    util = periodo.groupby("dia_operativo")["usar_entrenamiento"].sum()
    frac_util = float((util >= cfg["disparadores"]["horas_min_dia"]).mean()) if len(util) else 0
    disponibles = dias_calendario * frac_util
    return {**base, "p_actual": float(ef["p_decision"]), "n_actual": int(ef["n"]),
            "dias_actuales": int(ef["dias"]), "alfa": alfa, "potencia": pot,
            "dias_50": r50["dias"], "dias_pot": rpot["dias"], "horas_pot": rpot["horas"],
            "dias_calendario_corte": dias_calendario, "frac_dias_utilizables": frac_util,
            "dias_disponibles_corte": disponibles, "fecha_corte": corte.date()}


def informe_potencia(r: dict) -> str:
    def d(v):
        return "más de 10 000" if not np.isfinite(v) or v > 1e4 else f"{v:.0f}"

    alcanza = np.isfinite(r["dias_pot"]) and r["dias_disponibles_corte"] >= r["dias_pot"]
    if not np.isfinite(r["p_actual"]):
        return "\n".join([
            "# Análisis de potencia para el efecto de la temperatura (T41)",
            "",
            (f"Generado por `uv run python -m oe3.potencia`. **Sin estimación:** hay "
             f"{r['n_actual']} horas utilizables con clima en la ventana de los aires, no "
             "alcanzan para estimar el efecto de temp_c. La línea base no usa clima "
             "(`modelos.usar_clima`); este análisis es solo evidencia de esa decisión y se "
             "calcula cuando haya una descarga de clima registrada."),
        ]) + "\n"
    return "\n".join([
        "# Análisis de potencia para el efecto de la temperatura (T41)",
        "",
        ("Generado por `uv run python -m oe3.potencia`. **Estimación, no certeza**: supone que el "
        "efecto, la variabilidad de los residuos, la variación de la temperatura y la proporción "
        "de días utilizables se mantienen como en los datos actuales."),
        "",
        "| dato | valor |",
        "|---|---|",
        (f"| efecto estimado de temp_c (horas de ventana, descontado el calendario) | "
        f"{r['b']:+.3f} kWh/°C |"),
        f"| desviación de los residuos σ | {r['sigma']:.2f} kWh |",
        f"| desviación de la temperatura descontada s | {r['s_x']:.2f} °C |",
        f"| autocorrelación de orden 1 de los residuos ρ | {r['rho']:.2f} |",
        f"| horas de ventana utilizables por día | {r['horas_por_dia']:.1f} |",
        (f"| datos actuales | {r['n_actual']} horas en {r['dias_actuales']} días; p de decisión "
        f"{r['p_actual']:.3f} |"),
        f"| días para que el efecto sea apenas significativo (potencia 50 %) | {d(r['dias_50'])} |",
        (f"| días para detectarlo con potencia {r['potencia']:.0%} | {d(r['dias_pot'])} "
        f"({d(r['horas_pot'])} horas de ventana) |"),
        (f"| días utilizables esperados hasta el {r['fecha_corte']} | "
        f"{r['dias_disponibles_corte']:.0f} ({r['dias_calendario_corte']} días de calendario × "
        f"{r['frac_dias_utilizables']:.0%} utilizables) |"),
        "",
        ("**Conclusión provisional:** con los datos esperados hasta el "
         f"{r['fecha_corte']} " + ("**alcanzaría** para detectar el efecto con la potencia "
                                  "indicada, si el efecto real es del tamaño estimado."
                                  if alcanza else
                                  "**no alcanzaría** para detectar el efecto con la potencia "
                                  "indicada, si el efecto real es del tamaño estimado.")),
        "",
        ("Fórmula: n = ((z₁₋α/₂ + z_potencia) · σ / (|b| · s))² · (1 + ρ)/(1 − ρ); días = n / "
        f"horas por día; α = {r['alfa']}. El factor (1 + ρ)/(1 − ρ) corrige por autocorrelación "
        "(n efectivo, ASHRAE Guideline 14). Si el efecto real es menor que el estimado, harán "
        "falta más días; el estimado con una semana tiene un intervalo de confianza amplio."),
    ]) + "\n"


def main():
    cfg = cargar_config()
    df = pd.read_parquet(ruta_datos(cfg, "procesados") / "dataset_horario.parquet")
    r = analisis_potencia(df, cfg)
    md = informe_potencia(r)
    (RAIZ / "reports" / "potencia.md").write_text(md, encoding="utf-8")
    if not np.isfinite(r["p_actual"]):
        print(f"Potencia: sin estimación ({r['n_actual']} horas con clima en la ventana)")
    else:
        print(f"Potencia: {r['dias_pot']:.0f} días para detectar el efecto de temp_c con "
              f"potencia {r['potencia']:.0%}; disponibles hasta {r['fecha_corte']}: "
              f"{r['dias_disponibles_corte']:.0f}")
    return r, md


if __name__ == "__main__":
    main()
