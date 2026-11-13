"""Modelos candidatos de línea base (T26–T28), sobre energia_kwh por hora.

Solo usan entradas exógenas: hora local, tipo de día, ventana de los aires y clima. Nada de
rezagos del consumo ni variables eléctricas del medidor.

Todos devuelven un objeto con ``nombre``, ``p`` (número de parámetros) y ``predecir(df)``. Si una
fila de ``df`` tiene una combinación hora × tipo_dia que no estaba en el entrenamiento, su
predicción queda vacía (NaN): no se rellena.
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


def ajustar_m2(train, cfg):
    """Gradient boosting con las mismas entradas que M1."""
    raise NotImplementedError("Pendiente: T28")
