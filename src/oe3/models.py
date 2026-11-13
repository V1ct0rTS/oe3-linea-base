"""Modelos candidatos de línea base (T26–T28), sobre energia_kwh por hora.

Solo usan entradas exógenas: hora local, tipo de día, ventana de los aires y clima. Nada de
rezagos del consumo ni variables eléctricas del medidor.

Todos devuelven un objeto con ``nombre``, ``p`` (número de parámetros; None en M2) y
``predecir(df)``. Si una fila de ``df`` tiene una combinación hora × tipo_dia que no estaba en el
entrenamiento, su predicción queda vacía (NaN): no se rellena.

- M0: perfil típico por (hora, tipo_dia).
- M1: OLS con hora × tipo_dia y clima dentro de la ventana de los aires.
- M2: HistGradientBoostingRegressor con las mismas entradas que M1.
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import SingularMatrixWarning

CLAVES = ["hora", "tipo_dia"]
OBJETIVO = "energia_kwh"
FORMULA_M1 = ("energia_kwh ~ C(hora):C(tipo_dia) + ventana_aires:temp_c"
              " + ventana_aires:punto_rocio_c")


def _combinaciones(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(df[CLAVES])


class ModeloM0:
    """Perfil típico: promedio de energia_kwh por (hora local, tipo_dia)."""

    nombre = "M0"

    def __init__(self, perfil: pd.Series):
        self.perfil = perfil

    @property
    def p(self) -> int:
        return len(self.perfil)  # un promedio por combinación

    def predecir(self, df: pd.DataFrame) -> pd.Series:
        valores = self.perfil.reindex(_combinaciones(df)).to_numpy(float)
        return pd.Series(valores, index=df.index, name="predicho")


class ModeloM1:
    """OLS: energia_kwh ~ C(hora):C(tipo_dia) + ventana_aires:temp_c + ventana_aires:punto_rocio_c."""

    nombre = "M1"

    def __init__(self, resultado, vistas: pd.MultiIndex):
        self.resultado = resultado
        self.vistas = vistas

    @property
    def p(self) -> int:
        # rango de la matriz de diseño (parámetros identificables), incluida la constante
        return round(self.resultado.df_model + self.resultado.k_constant)

    def predecir(self, df: pd.DataFrame) -> pd.Series:
        datos = _preparar_m1(df)
        pred = pd.Series(np.nan, index=df.index, name="predicho")
        usable = _combinaciones(datos).isin(self.vistas) & datos[
            ["ventana_aires", "temp_c", "punto_rocio_c"]].notna().all(axis=1).to_numpy()
        if usable.any():
            pred[usable] = np.asarray(self.resultado.predict(datos[usable]), dtype=float)
        return pred


def _preparar_m1(df: pd.DataFrame) -> pd.DataFrame:
    """ventana_aires como 0/1 numérico: así ventana_aires:temp_c es una sola pendiente que actúa
    solo dentro de la ventana (si fuera categórica, la fórmula estimaría también una pendiente
    fuera de la ventana). Fuera de la ventana el clima no interviene, así que se pone en 0 y un
    dato de clima faltante allí no deja la hora sin predicción."""
    datos = df.copy()
    ventana = datos["ventana_aires"].astype(float)
    datos["ventana_aires"] = ventana
    for col in ("temp_c", "punto_rocio_c"):
        datos[col] = datos[col].where(ventana > 0, 0.0)
    return datos


def ajustar_m0(train: pd.DataFrame) -> ModeloM0:
    """Perfil típico por hora × tipo de día."""
    return ModeloM0(train.groupby(CLAVES)[OBJETIVO].mean())


def ajustar_m1(train: pd.DataFrame) -> ModeloM1:
    """Regresión lineal hora × tipo de día + clima dentro de la ventana de los aires."""
    datos = _preparar_m1(train)
    datos = datos.dropna(subset=[OBJETIVO, "ventana_aires", "temp_c", "punto_rocio_c"])
    # La fórmula crea una columna por cada combinación hora × tipo_dia posible; las que no tienen
    # filas quedan vacías y la matriz pierde rango. Eso es esperado (esas combinaciones se
    # predicen como NaN y p usa el rango), así que solo se avisa si falta más rango que eso:
    # entonces algún coeficiente de clima no es identificable.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        resultado = smf.ols(FORMULA_M1, data=datos).fit()
    vistas = _combinaciones(datos).unique()
    celdas = datos["hora"].nunique() * datos["tipo_dia"].nunique()
    deficit = len(resultado.params) - (resultado.df_model + resultado.k_constant)
    if round(deficit) > celdas - len(vistas):
        warnings.warn("M1: los coeficientes de clima no son identificables con este "
                      "entrenamiento (matriz de diseño sin rango completo).", stacklevel=2)
    return ModeloM1(resultado, vistas)


# ------------------------------------------------------------------------------------------ M2

# Rejilla pequeña de hiperparámetros (decisión de método, no depende de los datos).
REJILLA_M2 = [
    {"max_depth": d, "learning_rate": lr, "max_iter": it}
    for d in (2, 4) for lr in (0.05, 0.1) for it in (100, 300)
]
ENTRADAS_M2 = ["hora", "tipo_dia", "ventana_aires", "temp_c", "punto_rocio_c"]


def _matriz_m2(df: pd.DataFrame) -> np.ndarray:
    """Entradas exógenas de M2: hora y tipo_dia (categóricas, codificadas como enteros),
    ventana_aires (0/1) y clima. Sin rezagos del consumo ni variables eléctricas."""
    return np.column_stack([
        df["hora"].to_numpy(float),
        (df["tipo_dia"] == "finde").to_numpy(float),
        df["ventana_aires"].astype(float).to_numpy(),
        df["temp_c"].to_numpy(float),
        df["punto_rocio_c"].to_numpy(float),
    ])


def _hgb(params: dict, semilla: int):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        categorical_features=[True, True, False, False, False], early_stopping=False,
        random_state=semilla, **params)


class ModeloM2:
    """HistGradientBoostingRegressor con las entradas exógenas de M1.

    No tiene un número de parámetros comparable con M0 y M1: ``p`` es None, las métricas
    dentro de la muestra se calculan sin la corrección por p y la selección usa
    seleccion.orden_complejidad.
    """

    nombre = "M2"
    p = None

    def __init__(self, estimador, params: dict, dia_validacion, vistas: pd.MultiIndex,
                 rmse_validacion: dict):
        self.estimador = estimador
        self.params = params
        self.dia_validacion = dia_validacion
        self.vistas = vistas
        self.rmse_validacion = rmse_validacion

    def predecir(self, df: pd.DataFrame) -> pd.Series:
        pred = pd.Series(np.nan, index=df.index, name="predicho")
        usable = (_combinaciones(df).isin(self.vistas)
                  & df[["temp_c", "punto_rocio_c"]].notna().all(axis=1).to_numpy())
        if usable.any():
            pred[usable] = self.estimador.predict(_matriz_m2(df[usable]))
        return pred


def ajustar_m2(train: pd.DataFrame, cfg: dict | None = None) -> ModeloM2:
    """Gradient boosting con las mismas entradas que M1.

    Los hiperparámetros se eligen solo con ``train``: cada combinación de REJILLA_M2 se entrena
    sin el último día operativo de ``train`` y se evalúa (RMSE) en ese día; la mejor se reentrena
    con todo ``train``. El día de prueba de un pliegue nunca interviene. Semilla:
    proyecto.semilla.
    """
    if cfg is None:
        from oe3.config import cargar_config
        cfg = cargar_config()
    semilla = cfg["proyecto"]["semilla"]
    datos = train.dropna(subset=[OBJETIVO, "temp_c", "punto_rocio_c"])
    dias = sorted(datos["dia_operativo"].unique())
    rmse = {}
    if len(dias) >= 2:
        validacion = (datos["dia_operativo"] == dias[-1]).to_numpy()
        x_ent, y_ent = _matriz_m2(datos[~validacion]), datos.loc[~validacion, OBJETIVO]
        x_val, y_val = _matriz_m2(datos[validacion]), datos.loc[validacion, OBJETIVO].to_numpy()
        for i, params in enumerate(REJILLA_M2):
            pred = _hgb(params, semilla).fit(x_ent, y_ent).predict(x_val)
            rmse[i] = float(np.sqrt(np.mean((y_val - pred) ** 2)))
        mejor = REJILLA_M2[min(rmse, key=rmse.get)]
    else:
        mejor = REJILLA_M2[0]
    estimador = _hgb(mejor, semilla).fit(_matriz_m2(datos), datos[OBJETIVO])
    return ModeloM2(estimador, mejor, dias[-1] if len(dias) >= 2 else None,
                    _combinaciones(datos).unique(),
                    {str(REJILLA_M2[i]): v for i, v in rmse.items()})


def p_metricas(modelo) -> int:
    """p para la corrección n − p de las métricas dentro de la muestra (0 si el modelo no
    tiene un número de parámetros comparable, como M2)."""
    return modelo.p if modelo.p is not None else 0
