"""Modelos de línea base (T26–T28), sobre energia_kwh por hora.

Solo usan entradas exógenas: hora local, tipo de día, día de la semana, ventana de los aires y,
opcionalmente, clima. Nada de rezagos del consumo ni variables eléctricas del medidor.

Todos devuelven un objeto con ``nombre``, ``p`` (número de parámetros; None en M2) y
``predecir(df)``. Si una fila de ``df`` tiene una combinación hora × tipo_dia que no estaba en el
entrenamiento, su predicción queda vacía (NaN): no se rellena.

Candidatos de la selección (orden de complejidad M0 < M1 < M2):

- M0: perfil típico por (hora, tipo_dia).
- M1: mínimos cuadrados con un nivel por hora × tipo_dia más un efecto constante por
  dia_semana, con suma cero dentro de cada tipo de día. Un día de la semana sin datos en el
  entrenamiento recibe efecto 0 (el promedio de su tipo).
- M2: HistGradientBoostingRegressor con hora, dia_semana y ventana_aires; con
  modelos.usar_clima = true agrega temp_c y punto_rocio_c.

Fuera de la selección:

- MC: OLS con hora × tipo_dia y clima dentro de la ventana de los aires (el M1 anterior a la
  sesión 13). Solo se usa para reproducir la evaluación del clima que respalda
  modelos.usar_clima = false.
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import SingularMatrixWarning

CLAVES = ["hora", "tipo_dia"]
OBJETIVO = "energia_kwh"
CLIMA = ["temp_c", "punto_rocio_c"]
FORMULA_MC = ("energia_kwh ~ C(hora):C(tipo_dia) + ventana_aires:temp_c"
              " + ventana_aires:punto_rocio_c")


def usar_clima(cfg: dict | None) -> bool:
    """modelos.usar_clima de config.yaml. Si la clave no está (configuraciones anteriores a la
    decisión de la sesión 12), True: el comportamiento previo, con clima."""
    return bool(((cfg or {}).get("modelos") or {}).get("usar_clima", True))


def _combinaciones(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_frame(df[CLAVES])


# ------------------------------------------------------------------------------------------ M0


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


def ajustar_m0(train: pd.DataFrame) -> ModeloM0:
    """Perfil típico por hora × tipo de día."""
    return ModeloM0(train.groupby(CLAVES)[OBJETIVO].mean())


# ------------------------------------------------------------------------------------------ M1


class ModeloM1:
    """Nivel por hora × tipo_dia más efecto constante por dia_semana (suma cero dentro de cada
    tipo de día), estimado por mínimos cuadrados.

    predicción = nivel[hora, tipo_dia] + efecto[dia_semana]; un día de la semana sin efecto
    estimado (no visto en el entrenamiento) suma 0, es decir, recibe el promedio de su tipo.
    """

    nombre = "M1"

    def __init__(self, nivel: pd.Series, efecto: pd.Series, p: int):
        self.nivel = nivel  # índice (hora, tipo_dia)
        self.efecto = efecto  # índice dia_semana
        self._p = p

    @property
    def p(self) -> int:
        return self._p

    def predecir(self, df: pd.DataFrame) -> pd.Series:
        nivel = self.nivel.reindex(_combinaciones(df)).to_numpy(float)
        efecto = df["dia_semana"].map(self.efecto).fillna(0.0).to_numpy(float)
        return pd.Series(nivel + efecto, index=df.index, name="predicho")


def ajustar_m1(train: pd.DataFrame) -> ModeloM1:
    """Mínimos cuadrados: energia_kwh = nivel[hora, tipo_dia] + efecto[dia_semana] + error.

    La restricción de suma cero se impone con codificación por efectos dentro de cada tipo de
    día: con k días de la semana presentes en un tipo hay k − 1 columnas (el último día tiene
    efecto = −suma de los demás). Así el nivel de cada hora × tipo es el promedio de sus días y
    un día no visto recibe efecto 0. p = combinaciones hora × tipo vistas + (días presentes −
    tipos presentes); con las 48 combinaciones, 48 + (días − tipos). Con un solo día por tipo no
    hay columnas de efecto y M1 coincide con M0.
    """
    datos = train.dropna(subset=[OBJETIVO])
    y = datos[OBJETIVO].to_numpy(float)
    combos = _combinaciones(datos)
    vistas = combos.unique().sort_values()
    x_nivel = np.zeros((len(datos), len(vistas)))
    x_nivel[np.arange(len(datos)), vistas.get_indexer(combos)] = 1.0

    dia = datos["dia_semana"].to_numpy(int)
    tipo = datos["tipo_dia"].to_numpy()
    columnas, grupos = [], []
    for t in sorted(set(tipo)):
        dias = sorted(set(dia[tipo == t]))
        referencia = (tipo == t) & (dia == dias[-1])
        for d in dias[:-1]:
            columnas.append(((tipo == t) & (dia == d)).astype(float) - referencia)
        grupos.append(dias)
    x = np.column_stack([x_nivel, *columnas]) if columnas else x_nivel
    beta, _, rango, _ = np.linalg.lstsq(x, y, rcond=None)
    if rango < x.shape[1]:
        warnings.warn("M1: la matriz de diseño no tiene rango completo; algún efecto de día de "
                      "la semana no es identificable con este entrenamiento.", stacklevel=2)

    efecto, k = {}, len(vistas)
    for dias in grupos:
        libres = beta[k:k + len(dias) - 1]
        k += len(dias) - 1
        efecto.update(zip(dias[:-1], libres))
        efecto[dias[-1]] = -float(libres.sum())
    return ModeloM1(pd.Series(beta[:len(vistas)], index=vistas),
                    pd.Series(efecto, dtype=float).sort_index(), int(x.shape[1]))


# ------------------------------------------------------------------------------------------ MC


class ModeloMC:
    """OLS: energia_kwh ~ C(hora):C(tipo_dia) + ventana_aires:temp_c + ventana_aires:punto_rocio_c.

    Fuera de la selección: solo reproduce la evaluación del clima (antes se llamaba M1).
    """

    nombre = "MC"

    def __init__(self, resultado, vistas: pd.MultiIndex):
        self.resultado = resultado
        self.vistas = vistas

    @property
    def p(self) -> int:
        # rango de la matriz de diseño (parámetros identificables), incluida la constante
        return round(self.resultado.df_model + self.resultado.k_constant)

    def predecir(self, df: pd.DataFrame) -> pd.Series:
        datos = _preparar_mc(df)
        pred = pd.Series(np.nan, index=df.index, name="predicho")
        usable = _combinaciones(datos).isin(self.vistas) & datos[
            ["ventana_aires", "temp_c", "punto_rocio_c"]].notna().all(axis=1).to_numpy()
        if usable.any():
            pred[usable] = np.asarray(self.resultado.predict(datos[usable]), dtype=float)
        return pred


def _preparar_mc(df: pd.DataFrame) -> pd.DataFrame:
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


def ajustar_mc(train: pd.DataFrame) -> ModeloMC:
    """Regresión lineal hora × tipo de día + clima dentro de la ventana de los aires."""
    datos = _preparar_mc(train)
    datos = datos.dropna(subset=[OBJETIVO, "ventana_aires", "temp_c", "punto_rocio_c"])
    # La fórmula crea una columna por cada combinación hora × tipo_dia posible; las que no tienen
    # filas quedan vacías y la matriz pierde rango. Eso es esperado (esas combinaciones se
    # predicen como NaN y p usa el rango), así que solo se avisa si falta más rango que eso:
    # entonces algún coeficiente de clima no es identificable.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SingularMatrixWarning)
        resultado = smf.ols(FORMULA_MC, data=datos).fit()
    vistas = _combinaciones(datos).unique()
    celdas = datos["hora"].nunique() * datos["tipo_dia"].nunique()
    deficit = len(resultado.params) - (resultado.df_model + resultado.k_constant)
    if round(deficit) > celdas - len(vistas):
        warnings.warn("MC: los coeficientes de clima no son identificables con este "
                      "entrenamiento (matriz de diseño sin rango completo).", stacklevel=2)
    return ModeloMC(resultado, vistas)


# ------------------------------------------------------------------------------------------ M2

# Rejilla pequeña de hiperparámetros (decisión de método, no depende de los datos).
REJILLA_M2 = [
    {"max_depth": d, "learning_rate": lr, "max_iter": it}
    for d in (2, 4) for lr in (0.05, 0.1) for it in (100, 300)
]
ENTRADAS_M2_CALENDARIO = ["hora", "dia_semana", "ventana_aires"]
ENTRADAS_M2 = ENTRADAS_M2_CALENDARIO + CLIMA


def entradas_m2(con_clima: bool = True) -> list[str]:
    """Columnas que lee M2: calendario y horario, más el clima si con_clima."""
    return ENTRADAS_M2 if con_clima else ENTRADAS_M2_CALENDARIO


def _matriz_m2(df: pd.DataFrame, con_clima: bool = True) -> np.ndarray:
    """Entradas exógenas de M2: hora y dia_semana (categóricas, enteros 0–23 y 0–6),
    ventana_aires (0/1) y, si con_clima, el clima. Sin rezagos del consumo ni variables
    eléctricas. Sin clima, las columnas de clima no se leen (pueden no existir)."""
    columnas = [
        df["hora"].to_numpy(float),
        df["dia_semana"].to_numpy(float),
        df["ventana_aires"].astype(float).to_numpy(),
    ]
    if con_clima:
        columnas += [df[c].to_numpy(float) for c in CLIMA]
    return np.column_stack(columnas)


def _hgb(params: dict, semilla: int, con_clima: bool = True):
    from sklearn.ensemble import HistGradientBoostingRegressor

    categoricas = [True, True, False] + ([False] * len(CLIMA) if con_clima else [])
    return HistGradientBoostingRegressor(
        categorical_features=categoricas, early_stopping=False, random_state=semilla, **params)


class ModeloM2:
    """HistGradientBoostingRegressor con hora, dia_semana y ventana_aires, más el clima si
    ``con_clima`` es True.

    No tiene un número de parámetros comparable con M0 y M1: ``p`` es None, las métricas
    dentro de la muestra se calculan sin la corrección por p y la selección usa
    seleccion.orden_complejidad.
    """

    nombre = "M2"
    p = None

    def __init__(self, estimador, params: dict, dia_validacion, vistas: pd.MultiIndex,
                 rmse_validacion: dict, con_clima: bool = True):
        self.con_clima = con_clima
        self.estimador = estimador
        self.params = params
        self.dia_validacion = dia_validacion
        self.vistas = vistas
        self.rmse_validacion = rmse_validacion

    def predecir(self, df: pd.DataFrame) -> pd.Series:
        con_clima = getattr(self, "con_clima", True)  # versiones guardadas antes de la opción
        pred = pd.Series(np.nan, index=df.index, name="predicho")
        usable = _combinaciones(df).isin(self.vistas)
        if con_clima:
            usable &= df[CLIMA].notna().all(axis=1).to_numpy()
        if usable.any():
            pred[usable] = self.estimador.predict(_matriz_m2(df[usable], con_clima))
        return pred


def ajustar_m2(train: pd.DataFrame, cfg: dict | None = None) -> ModeloM2:
    """Gradient boosting con hora, dia_semana y ventana_aires (más el clima si
    modelos.usar_clima es true).

    Los hiperparámetros se eligen solo con ``train``: cada combinación de REJILLA_M2 se entrena
    sin el último día operativo de ``train`` y se evalúa (RMSE) en ese día; la mejor se reentrena
    con todo ``train``. El día de prueba de un pliegue nunca interviene. Semilla:
    proyecto.semilla.
    """
    if cfg is None:
        from oe3.config import cargar_config
        cfg = cargar_config()
    semilla = cfg["proyecto"]["semilla"]
    con_clima = usar_clima(cfg)
    datos = train.dropna(subset=[OBJETIVO, *(CLIMA if con_clima else [])])
    dias = sorted(datos["dia_operativo"].unique())
    rmse = {}
    if len(dias) >= 2:
        validacion = (datos["dia_operativo"] == dias[-1]).to_numpy()
        x_ent = _matriz_m2(datos[~validacion], con_clima)
        y_ent = datos.loc[~validacion, OBJETIVO]
        x_val = _matriz_m2(datos[validacion], con_clima)
        y_val = datos.loc[validacion, OBJETIVO].to_numpy()
        for i, params in enumerate(REJILLA_M2):
            pred = _hgb(params, semilla, con_clima).fit(x_ent, y_ent).predict(x_val)
            rmse[i] = float(np.sqrt(np.mean((y_val - pred) ** 2)))
        mejor = REJILLA_M2[min(rmse, key=rmse.get)]
    else:
        mejor = REJILLA_M2[0]
    estimador = _hgb(mejor, semilla, con_clima).fit(_matriz_m2(datos, con_clima),
                                                    datos[OBJETIVO])
    return ModeloM2(estimador, mejor, dias[-1] if len(dias) >= 2 else None,
                    _combinaciones(datos).unique(),
                    {str(REJILLA_M2[i]): v for i, v in rmse.items()}, con_clima)


def p_metricas(modelo) -> int:
    """p para la corrección n − p de las métricas dentro de la muestra (0 si el modelo no
    tiene un número de parámetros comparable, como M2)."""
    return modelo.p if modelo.p is not None else 0
