"""Línea base dinámica: energía esperada, desviación, CUSUM y rango (T34, T35).

La línea base se entrena una vez (``entrenar``) con las horas utilizables (usar_entrenamiento)
de un periodo de días operativos y se guarda como versión (registry.py, T38). Cada ejecución
del flujo carga la versión vigente y predice con ella todas las horas del dataset
(``aplicar``); no se reentrena. Cada hora queda en un periodo, según el periodo de entrenamiento
de la versión:

- "previo": días operativos anteriores al inicio del entrenamiento;
- "entrenamiento": días del periodo de entrenamiento (todas sus horas, utilizables o no);
- "reporte": días posteriores al fin del entrenamiento.

El rango de aplicabilidad (``fuera_de_rango``) se refiere al clima: con modelos.usar_clima =
false la línea base no usa clima, el rango queda vacío y ninguna hora se marca.

La primera versión usa linea_base.entrenamiento_inicio y linea_base.entrenamiento_fin de
config.yaml. Ejecutar ``uv run python -m oe3.baseline``.
"""

import numpy as np
import pandas as pd

from oe3.config import cargar_config, ruta_datos
from oe3.evaluate import MODELOS, entrenar_modelo
from oe3.models import usar_clima

VARIABLES_RANGO = ("temp_c", "punto_rocio_c")
FACTOR_MIN, FACTOR_MAX = 0.9, 1.1


def asignar_periodo(df: pd.DataFrame, cfg: dict, ini=None, fin=None) -> pd.Series:
    """Periodo de cada hora; por defecto, el entrenamiento de linea_base en config.yaml.

    previo (antes del entrenamiento), entrenamiento, reporte (hasta datos.fin inclusive) y
    posterior (días después de datos.fin: una exportación suele traer horas del día siguiente,
    que no forman parte del análisis y no entran al reporte, al CUSUM ni a los disparadores).
    """
    lb = cfg["linea_base"]
    dia = pd.to_datetime(df["dia_operativo"])
    ini = pd.Timestamp(lb["entrenamiento_inicio"] if ini is None else ini)
    fin = pd.Timestamp(lb["entrenamiento_fin"] if fin is None else fin)
    fin_datos = cfg.get("datos", {}).get("fin")
    posterior = (dia > pd.Timestamp(fin_datos)) if fin_datos is not None else np.zeros(len(dia), bool)
    periodo = np.select([dia < ini, dia <= fin, posterior],
                        ["previo", "entrenamiento", "posterior"], default="reporte")
    return pd.Series(periodo, index=df.index, name="periodo")


def energia_esperada(modelo, df: pd.DataFrame, umbral_sigma: float, sigma: float) -> pd.DataFrame:
    """Energía esperada, desviación (observado − esperado), CUSUM y banda.

    ``df`` debe traer las columnas ``periodo`` y ``usar_entrenamiento``. El CUSUM acumula, en
    orden temporal, las desviaciones de las horas utilizables del periodo de reporte; una hora
    no utilizable (evento, reconstruida o cobertura baja; ver clean.marcar_calidad) o sin
    predicción aporta 0 (el CUSUM se mantiene), y las horas fuera del periodo de reporte quedan
    vacías. Así un corte de energía no se confunde con un cambio de desempeño. fuera_banda es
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


def entrenar(df: pd.DataFrame, cfg: dict, modelo_nombre: str, ini=None, fin=None) -> dict:
    """Entrena el modelo con las horas utilizables de los días operativos ``ini`` a ``fin``
    (por defecto, los de config.yaml). Devuelve el artefacto de la línea base: modelo, periodo,
    sigma horaria de los residuos (banda) y rango de aplicabilidad."""
    periodo = asignar_periodo(df, cfg, ini, fin)
    entrenamiento = df[(periodo == "entrenamiento").to_numpy() & df["usar_entrenamiento"]]
    if entrenamiento.empty:
        raise ValueError("No hay horas utilizables en el periodo de entrenamiento de la línea base.")
    modelo = entrenar_modelo(MODELOS[modelo_nombre], entrenamiento, cfg)
    residuos = entrenamiento["energia_kwh"] - modelo.predecir(entrenamiento)
    lb_cfg = cfg["linea_base"]
    return {
        "modelo_nombre": modelo_nombre,
        "modelo": modelo,
        "entrenamiento_inicio": pd.Timestamp(lb_cfg["entrenamiento_inicio"] if ini is None
                                             else ini).date(),
        "entrenamiento_fin": pd.Timestamp(lb_cfg["entrenamiento_fin"] if fin is None
                                          else fin).date(),
        "sigma_horaria": float(residuos.std(ddof=1)),
        "rango": rango_aplicabilidad(entrenamiento) if usar_clima(cfg) else {},
        "horas_entrenamiento": len(entrenamiento),
    }


def aplicar(df: pd.DataFrame, cfg: dict, artefacto: dict):
    """Predice con un artefacto ya entrenado. Devuelve (linea_base, info)."""
    out = df.copy()
    out["periodo"] = asignar_periodo(out, cfg, artefacto["entrenamiento_inicio"],
                                     artefacto["entrenamiento_fin"])
    modelo = artefacto["modelo"]
    out = energia_esperada(modelo, out, cfg["linea_base"]["umbral_sigma"],
                           artefacto["sigma_horaria"])
    # Sin clima en la línea base, el control de rango del clima no aplica (aunque la versión
    # se haya entrenado antes de la decisión y traiga un rango).
    rango = artefacto["rango"] if usar_clima(cfg) else {}
    out["fuera_de_rango"] = marcar_fuera_de_rango(out, rango)
    info = {
        "version": artefacto.get("id"),
        "modelo": artefacto["modelo_nombre"],
        "p": modelo.p,
        "sigma_kwh": artefacto["sigma_horaria"],
        "rango": rango,
        "entrenamiento_inicio": artefacto["entrenamiento_inicio"],
        "entrenamiento_fin": artefacto["entrenamiento_fin"],
        "horas_entrenamiento": artefacto["horas_entrenamiento"],
        "horas_reporte": int((out["periodo"] == "reporte").sum()),
        "horas_sin_prediccion": int(out["esperado_kwh"].isna().sum()),
        "sigma_cusum": artefacto.get("sigma_cusum"),
    }
    return out, info


def construir_linea_base(df: pd.DataFrame, cfg: dict, modelo_nombre: str):
    """Entrena con el periodo de config.yaml y predice. Devuelve (linea_base, info)."""
    return aplicar(df, cfg, entrenar(df, cfg, modelo_nombre))


def main():
    """Carga la versión vigente (o crea v1 la primera vez) y predice con ella."""
    from oe3 import registry

    cfg = cargar_config()
    procesados = ruta_datos(cfg, "procesados")
    df = pd.read_parquet(procesados / "dataset_horario.parquet")
    version, avisos = registry.obtener_vigente(cfg, df)
    lb, info = aplicar(df, cfg, version)
    lb.to_parquet(procesados / "linea_base.parquet")
    for a in avisos:
        print(f"AVISO: {a}")
    print(f"Línea base: versión {version['id']}, {info['modelo']} (p = {info['p']}), "
          f"entrenada del {info['entrenamiento_inicio']} al {info['entrenamiento_fin']}; "
          f"{info['horas_reporte']} horas de reporte, {info['horas_sin_prediccion']} sin "
          "predicción.")
    return lb, info


if __name__ == "__main__":
    main()
