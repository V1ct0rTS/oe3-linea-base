"""Indicadores de desempeño energético por día operativo (T36).

Para que medido y esperado sean comparables, los totales del día se calculan sobre las horas que
tienen predicción. La energía medida de todas las horas se reporta aparte.

Ejecutar ``uv run python -m oe3.enpi``.
"""

import numpy as np
import pandas as pd

from oe3.config import RAIZ, cargar_config, ruta_datos


def calcular_enpi(lb: pd.DataFrame) -> pd.DataFrame:
    """EnPI diario a partir de la línea base horaria (salida de baseline.construir_linea_base).

    Columnas: periodo, horas, horas_sin_prediccion, horas_no_utilizables, completo,
    energia_medida_total_kwh (todas las horas), energia_medida_kwh y energia_esperada_kwh (horas
    con predicción), indice (medida / esperada), desviacion_kwh (medida − esperada, igual a la
    suma de las desviaciones horarias), desviacion_utilizable_kwh (suma de las desviaciones de
    las horas utilizables) y desviacion_acumulada_kwh (acumulado de desviacion_utilizable_kwh
    desde el inicio del periodo de reporte; vacía en los demás periodos). La acumulada sigue la
    misma regla que el CUSUM horario de la línea base, así que su último valor coincide con él.

    Un día es completo si tiene 24 horas, todas con predicción y utilizables.
    """
    con_pred = lb["esperado_kwh"].notna()
    datos = pd.DataFrame({
        "dia_operativo": lb["dia_operativo"],
        "periodo": lb["periodo"],
        "medida_total": lb["energia_kwh"],
        "medida": lb["energia_kwh"].where(con_pred),
        "esperada": lb["esperado_kwh"],
        "desviacion": lb["desviacion_kwh"],
        "desviacion_util": lb["desviacion_kwh"].where(lb["usar_entrenamiento"].astype(bool)),
        "sin_pred": ~con_pred,
        "no_util": ~lb["usar_entrenamiento"].astype(bool),
    })
    d = datos.groupby("dia_operativo", sort=True).agg(
        periodo=("periodo", "first"),
        horas=("medida_total", "size"),
        horas_sin_prediccion=("sin_pred", "sum"),
        horas_no_utilizables=("no_util", "sum"),
        energia_medida_total_kwh=("medida_total", "sum"),
        energia_medida_kwh=("medida", "sum"),
        energia_esperada_kwh=("esperada", "sum"),
        desviacion_kwh=("desviacion", "sum"),
        desviacion_utilizable_kwh=("desviacion_util", "sum"),
    )
    d["completo"] = (d["horas"] == 24) & (d["horas_sin_prediccion"] == 0) & (
        d["horas_no_utilizables"] == 0)
    d["indice"] = d["energia_medida_kwh"] / d["energia_esperada_kwh"].replace(0, np.nan)
    reporte = d["periodo"] == "reporte"
    d["desviacion_acumulada_kwh"] = (d["desviacion_utilizable_kwh"].where(reporte).cumsum()
                                     .where(reporte))
    return d[["periodo", "horas", "horas_sin_prediccion", "horas_no_utilizables", "completo",
              "energia_medida_total_kwh", "energia_medida_kwh", "energia_esperada_kwh", "indice",
              "desviacion_kwh", "desviacion_utilizable_kwh", "desviacion_acumulada_kwh"]]


def main():
    cfg = cargar_config()
    lb = pd.read_parquet(ruta_datos(cfg, "procesados") / "linea_base.parquet")
    enpi = calcular_enpi(lb)
    salida = RAIZ / "reports" / "enpi_diario.csv"
    enpi.to_csv(salida, float_format="%.4f")
    print(f"EnPI diario: {salida} ({len(enpi)} días)")
    return enpi


if __name__ == "__main__":
    main()
