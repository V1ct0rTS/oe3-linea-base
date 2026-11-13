"""Línea base dinámica: energía esperada, desviación, CUSUM y rango (T34, T35).

El modelo seleccionado (T33) se entrena con las horas utilizables (usar_entrenamiento) de los
días operativos de linea_base.entrenamiento_inicio a linea_base.entrenamiento_fin y predice
todas las horas del dataset. Cada hora queda en un periodo:

- "previo": días operativos anteriores al inicio del entrenamiento;
- "entrenamiento": días del periodo de entrenamiento (todas sus horas, utilizables o no);
- "reporte": días posteriores al fin del entrenamiento.

Ejecutar ``uv run python -m oe3.baseline``.
"""

import numpy as np
import pandas as pd

from oe3.config import RAIZ, cargar_config, ruta_datos
from oe3.evaluate import MODELOS, seleccionar_modelo

VARIABLES_RANGO = ("temp_c", "punto_rocio_c")
FACTOR_MIN, FACTOR_MAX = 0.9, 1.1


def asignar_periodo(df: pd.DataFrame, cfg: dict) -> pd.Series:
    lb = cfg["linea_base"]
    dia = pd.to_datetime(df["dia_operativo"])
    ini = pd.Timestamp(lb["entrenamiento_inicio"])
    fin = pd.Timestamp(lb["entrenamiento_fin"])
    periodo = np.select([dia < ini, dia <= fin], ["previo", "entrenamiento"], default="reporte")
    return pd.Series(periodo, index=df.index, name="periodo")


def energia_esperada(modelo, df: pd.DataFrame, umbral_sigma: float, sigma: float) -> pd.DataFrame:
    """Energía esperada, desviación (observado − esperado), CUSUM y banda.

    ``df`` debe traer las columnas ``periodo`` y ``usar_entrenamiento``. El CUSUM acumula, en
    orden temporal, las desviaciones de las horas utilizables del periodo de reporte; una hora
    no utilizable (evento, reconstruida, sensor fuera de rango o cobertura baja) o sin predicción
    aporta 0 (el CUSUM se mantiene), y las horas fuera del periodo de reporte quedan vacías.
    Así un corte de energía o una saturación del sensor no se confunden con un cambio de
    desempeño. fuera_banda es
    |desviación| > umbral_sigma × sigma, con sigma la desviación estándar de los residuos de
    entrenamiento.
    """
    out = df.copy()
    out["esperado_kwh"] = modelo.predecir(df).to_numpy()
    out["desviacion_kwh"] = out["energia_kwh"] - out["esperado_kwh"]
    reporte = (out["periodo"] == "reporte").to_numpy()
    cusum = np.full(len(out), np.nan)
    utilizable = out["usar_entrenamiento"].astype(bool).to_numpy()
    aporte = np.where(utilizable, np.nan_to_num(out["desviacion_kwh"].to_numpy()), 0.0)
    cusum[reporte] = np.cumsum(aporte[reporte])
    out["cusum_kwh"] = cusum
    out["fuera_banda"] = (out["desviacion_kwh"].abs() > umbral_sigma * sigma).to_numpy()
    return out


def rango_aplicabilidad(train: pd.DataFrame, variables=VARIABLES_RANGO) -> dict:
    """Límites por variable: del 90 % del mínimo al 110 % del máximo observado en el
    entrenamiento."""
    return {v: (FACTOR_MIN * train[v].min(), FACTOR_MAX * train[v].max()) for v in variables}


def marcar_fuera_de_rango(df: pd.DataFrame, rango: dict) -> pd.Series:
    """True si alguna variable sale de sus límites (un valor vacío no se marca)."""
    fuera = pd.Series(False, index=df.index)
    for v, (lo, hi) in rango.items():
        fuera |= (df[v] < lo) | (df[v] > hi)
    return fuera.rename("fuera_de_rango")


def construir_linea_base(df: pd.DataFrame, cfg: dict, modelo_nombre: str):
    """Devuelve (linea_base, info): el dataset con las columnas de la línea base y un dict con el
    modelo, sigma, rango de aplicabilidad y conteos."""
    out = df.copy()
    out["periodo"] = asignar_periodo(out, cfg)
    entrenamiento = out[(out["periodo"] == "entrenamiento") & out["usar_entrenamiento"]]
    if entrenamiento.empty:
        raise ValueError("No hay horas utilizables en el periodo de entrenamiento de la línea base.")
    modelo = MODELOS[modelo_nombre](entrenamiento)
    residuos = entrenamiento["energia_kwh"] - modelo.predecir(entrenamiento)
    sigma = float(residuos.std(ddof=1))

    out = energia_esperada(modelo, out, cfg["linea_base"]["umbral_sigma"], sigma)
    rango = rango_aplicabilidad(entrenamiento)
    out["fuera_de_rango"] = marcar_fuera_de_rango(out, rango)
    info = {
        "modelo": modelo_nombre,
        "p": modelo.p,
        "sigma_kwh": sigma,
        "rango": rango,
        "horas_entrenamiento": len(entrenamiento),
        "horas_reporte": int((out["periodo"] == "reporte").sum()),
        "horas_sin_prediccion": int(out["esperado_kwh"].isna().sum()),
    }
    return out, info


def main():
    cfg = cargar_config()
    procesados = ruta_datos(cfg, "procesados")
    df = pd.read_parquet(procesados / "dataset_horario.parquet")
    matriz = pd.read_csv(RAIZ / "reports" / "matriz_modelos.csv")
    modelo, _ = seleccionar_modelo(matriz, cfg)
    lb, info = construir_linea_base(df, cfg, modelo)
    lb.to_parquet(procesados / "linea_base.parquet")
    print(f"Línea base: {modelo} (p = {info['p']}), {info['horas_entrenamiento']} horas de "
          f"entrenamiento, {info['horas_reporte']} horas de reporte, "
          f"{info['horas_sin_prediccion']} horas sin predicción.")
    return lb, info


if __name__ == "__main__":
    main()
