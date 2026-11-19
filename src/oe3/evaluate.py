"""Validación por origen móvil y matriz comparativa de modelos (T25).

Pliegues por día operativo, dentro del periodo de selección: de datos.inicio al menor entre
datos.fin y linea_base.entrenamiento_fin, ambos inclusive (``periodo_seleccion``). Los días del
periodo de reporte de la línea base no intervienen en la validación, en la regla del clima, en
la selección del modelo ni en la sigma del CUSUM. En cada pliegue se entrena con todos los días anteriores al de prueba
(ventana creciente, al menos validacion.ventana_inicial_dias días) y se prueba con los
validacion.horizonte_dias días siguientes; el origen avanza horizonte_dias, de modo que las pruebas
no se solapan. Solo las filas con usar_entrenamiento = True entran al entrenamiento y a las
métricas.

Cada matriz se guarda con sus metadatos (columnas ``meta_*``): fin del periodo de selección,
modelos habilitados, usar_clima, ventana inicial, horizonte, huella del dataset y commit. Quien
la usa la lee con ``leer_matriz``, que se detiene con ``MatrizIncompatible`` si no coincide con
la configuración y el dataset actuales o si no tiene metadatos.

Ejecutar ``uv run python -m oe3.evaluate [--ventana-inicial N]``.
"""

import argparse
import hashlib
import inspect
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from oe3.config import RAIZ, cargar_config, ruta_datos
from oe3.diagnostics import estadisticos_residuos, serie_residuos
from oe3.metrics import metricas
from oe3.models import ajustar_m0, ajustar_m1, ajustar_m2, ajustar_mc, p_metricas, usar_clima

MODELOS = {"M0": ajustar_m0, "M1": ajustar_m1, "M2": ajustar_m2, "MC": ajustar_mc}
# Modelos que solo existen con clima. Quedan siempre fuera de la selección: MC solo reproduce la
# evaluación del clima (evaluar(..., modelos={"M0": ..., "MC": ...})).
SOLO_CON_CLIMA = ("MC",)


def modelos_candidatos(cfg: dict) -> dict:
    """Modelos que se validan y compiten en la selección: M0, M1 y M2 (MC nunca). Con
    modelos.usar_clima = false, M2 no lee el clima; M0 y M1 nunca lo usan."""
    return {k: v for k, v in MODELOS.items() if k not in SOLO_CON_CLIMA}
METRICAS = ["cv_rmse", "nmbe", "r2", "mae"]
DIAGNOSTICOS = ["rho1", "durbin_watson", "ljung_box_p", "n_efectivo"]


def curva_aprendizaje(detalle: pd.DataFrame) -> pd.DataFrame:
    """Curva de aprendizaje (T32): CV(RMSE) fuera de muestra según los días de entrenamiento.

    Con la validación por origen móvil, cada pliegue entrena con un día más que el anterior; la
    tabla promedia los pliegues con el mismo número de días (uno por número si el horizonte es
    de un día). Columnas: modelo, dias_entrenamiento, cv_rmse, nmbe, pliegues.
    """
    if detalle is None or detalle.empty:
        return pd.DataFrame(columns=["modelo", "dias_entrenamiento", "cv_rmse", "nmbe", "pliegues"])
    return (detalle.groupby(["modelo", "dias_entrenamiento"], as_index=False)
            .agg(cv_rmse=("cv_rmse", "mean"), nmbe=("nmbe", "mean"), pliegues=("pliegue", "size")))


def entrenar_modelo(ajustar, train: pd.DataFrame, cfg: dict):
    """Llama a la función de ajuste pasándole cfg solo si la acepta (M2 la usa para la
    semilla)."""
    if len(inspect.signature(ajustar).parameters) >= 2:
        return ajustar(train, cfg)
    return ajustar(train)


@dataclass
class Pliegue:
    numero: int
    dias_entrenamiento: list
    dias_prueba: list
    entrenamiento: pd.DataFrame  # solo filas con usar_entrenamiento = True
    prueba: pd.DataFrame  # todas las filas de los días de prueba


def periodo_analisis(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Filas cuyo día operativo está entre datos.inicio y datos.fin (si están definidos)."""
    datos = cfg.get("datos", {})
    dia = pd.to_datetime(df["dia_operativo"])
    mascara = pd.Series(True, index=df.index)
    if datos.get("inicio") is not None:
        mascara &= dia >= pd.Timestamp(datos["inicio"])
    if datos.get("fin") is not None:
        mascara &= dia <= pd.Timestamp(datos["fin"])
    return df[mascara.to_numpy()]


def fin_seleccion(cfg: dict):
    """Último día operativo que puede intervenir en la selección del modelo y en sigma.

    Es el menor entre datos.fin y linea_base.entrenamiento_fin. Así el periodo de reporte de la
    línea base nunca participa en la validación, en la regla del clima, en la selección ni en la
    sigma del CUSUM: si lo hiciera, la línea base se evaluaría con días que ya vio. No es una
    clave aparte de config.yaml para que no pueda desalinearse del entrenamiento.
    """
    fines = [cfg.get("datos", {}).get("fin"), cfg.get("linea_base", {}).get("entrenamiento_fin")]
    fines = [pd.Timestamp(f) for f in fines if f is not None]
    return min(fines) if fines else None


def periodo_seleccion(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Filas del periodo de análisis cuyo día operativo no pasa de ``fin_seleccion``."""
    sub = periodo_analisis(df, cfg)
    fin = fin_seleccion(cfg)
    if fin is None:
        return sub
    return sub[(pd.to_datetime(sub["dia_operativo"]) <= fin).to_numpy()]


def pliegues_origen_movil(df: pd.DataFrame, cfg: dict, ventana_inicial_dias=None) -> list:
    """Genera los pares entrenamiento/prueba por días operativos.

    ``ventana_inicial_dias`` sobrescribe validacion.ventana_inicial_dias solo en esta llamada.
    Si no hay días suficientes para ningún pliegue, avisa (warning) y devuelve una lista vacía.
    """
    val = cfg["validacion"]
    ventana = val["ventana_inicial_dias"] if ventana_inicial_dias is None else ventana_inicial_dias
    horizonte = val["horizonte_dias"]
    df = periodo_seleccion(df, cfg)
    dias = sorted(df["dia_operativo"].unique())

    pliegues = []
    origen = ventana
    while origen + horizonte <= len(dias):
        entrenar, probar = dias[:origen], dias[origen:origen + horizonte]
        en_entrenamiento = df["dia_operativo"].isin(entrenar) & df["usar_entrenamiento"]
        pliegues.append(Pliegue(
            numero=len(pliegues) + 1,
            dias_entrenamiento=list(entrenar),
            dias_prueba=list(probar),
            entrenamiento=df[en_entrenamiento],
            prueba=df[df["dia_operativo"].isin(probar)],
        ))
        origen += horizonte

    if not pliegues:
        warnings.warn(
            f"Sin pliegues: hay {len(dias)} días operativos en el periodo de análisis y se "
            f"necesitan al menos {ventana} de entrenamiento + {horizonte} de prueba.",
            stacklevel=2,
        )
    return pliegues


def evaluar(df: pd.DataFrame, cfg: dict, ventana_inicial_dias=None, modelos=None):
    """Ejecuta los modelos en todos los pliegues.

    Devuelve (matriz, detalle, predicciones, avisos):
    - matriz: una fila por modelo con métricas de prueba (media y desviación entre pliegues,
      p = 0) y dentro de la muestra (ajuste con todas las filas usables del periodo, con p);
    - detalle: métricas de prueba por modelo y pliegue;
    - predicciones: modelo, pliegue, ts_utc, observado, predicho, usar_entrenamiento.
    """
    modelos = modelos or modelos_candidatos(cfg)
    avisos = []
    with warnings.catch_warnings(record=True) as capturados:
        warnings.simplefilter("always")
        pliegues = pliegues_origen_movil(df, cfg, ventana_inicial_dias)
    avisos += [str(w.message) for w in capturados]

    detalle, predicciones = [], []
    for nombre, ajustar in modelos.items():
        for pl in pliegues:
            modelo = entrenar_modelo(ajustar, pl.entrenamiento, cfg)
            pred = modelo.predecir(pl.prueba)
            usar = pl.prueba["usar_entrenamiento"].to_numpy(bool)
            obs = pl.prueba["energia_kwh"]
            m = metricas(obs[usar], pred[usar], p=0)
            detalle.append({
                "modelo": nombre, "pliegue": pl.numero,
                "dia_prueba": ", ".join(str(d) for d in pl.dias_prueba),
                "dias_entrenamiento": len(pl.dias_entrenamiento),
                "horas_entrenamiento": len(pl.entrenamiento), "p": modelo.p,
                "horas_prueba": int(usar.sum()),
                "horas_sin_prediccion": int((usar & pred.isna().to_numpy()).sum()),
                **{k: m[k] for k in METRICAS},
            })
            predicciones.append(pd.DataFrame({
                "modelo": nombre, "pliegue": pl.numero, "ts_utc": pl.prueba.index,
                "observado": obs.to_numpy(), "predicho": pred.to_numpy(),
                "usar_entrenamiento": usar,
            }))

    detalle = pd.DataFrame(detalle, columns=[
        "modelo", "pliegue", "dia_prueba", "dias_entrenamiento", "horas_entrenamiento", "p",
        "horas_prueba", "horas_sin_prediccion", *METRICAS])
    predicciones = (pd.concat(predicciones, ignore_index=True) if predicciones else
                    pd.DataFrame(columns=["modelo", "pliegue", "ts_utc", "observado", "predicho",
                                          "usar_entrenamiento"]))

    completo = periodo_seleccion(df, cfg)
    completo = completo[completo["usar_entrenamiento"].to_numpy(bool)]
    filas = []
    for nombre, ajustar in modelos.items():
        fila = {"modelo": nombre}
        d = detalle[detalle["modelo"] == nombre]
        fila["n_pliegues"] = len(d)
        fila["horas_prueba"] = int(d["horas_prueba"].sum())
        fila["horas_sin_prediccion"] = int(d["horas_sin_prediccion"].sum())
        for k in METRICAS:
            fila[f"{k}_prueba_media"] = d[k].mean() if len(d) else np.nan
            fila[f"{k}_prueba_de"] = d[k].std(ddof=1) if len(d) > 1 else np.nan
        # diagnóstico de los residuos fuera de muestra (todas las horas de prueba usables)
        diag = estadisticos_residuos(serie_residuos(predicciones[predicciones["modelo"] == nombre]))
        fila.update({k: diag[k] for k in DIAGNOSTICOS})
        if len(completo):
            modelo = entrenar_modelo(ajustar, completo, cfg)
            m = metricas(completo["energia_kwh"], modelo.predecir(completo), p=p_metricas(modelo))
            fila["p"] = modelo.p if modelo.p is not None else np.nan
            fila["correccion_p"] = "sí" if modelo.p is not None else "no (M2 sin p comparable)"
            fila["horas_muestra"] = m["n"]
            fila.update({f"{k}_muestra": m[k] for k in METRICAS})
        filas.append(fila)
    return pd.DataFrame(filas), detalle, predicciones, avisos


def _texto_fin_seleccion(cfg: dict) -> str:
    try:
        fin = fin_seleccion(cfg)
    except (ValueError, TypeError):  # fechas que no se interpretan: se muestran tal cual
        return str(cfg.get("datos", {}).get("fin"))
    return "el último día disponible" if fin is None else str(fin.date())


def informe_matriz(matriz, detalle, cfg, ventana_usada, avisos=()) -> str:
    """Matriz comparativa en Markdown."""
    ventana_cfg = cfg["validacion"]["ventana_inicial_dias"]

    def f(x, dec=2):
        return "—" if pd.isna(x) else f"{x:.{dec}f}"

    lineas = ["# Matriz comparativa de modelos", ""]
    if ventana_usada != ventana_cfg:
        lineas += [
            (f"> **Corrida de prueba del flujo, no es un resultado.** Ventana inicial sobrescrita: "
            f"{ventana_usada} días (config.yaml: {ventana_cfg})."),
            "",
        ]
    lineas += [
        ("Generado por `uv run python -m oe3.evaluate`. Validación por origen móvil: ventana "
        f"inicial {ventana_usada} días, horizonte {cfg['validacion']['horizonte_dias']} día(s), "
        f"periodo de selección {cfg['datos']['inicio']} a {_texto_fin_seleccion(cfg)} (el "
        "periodo de reporte de la línea base no interviene). Solo filas con "
        "usar_entrenamiento = True. CV(RMSE) y NMBE en %, MAE en kWh; NMBE positivo = el modelo "
        "subestima."),
        "",
        "## Prueba (fuera de la muestra, p = 0): media ± desviación entre pliegues",
        "",
        "| modelo | pliegues | horas | sin predicción | CV(RMSE) | NMBE | R² | MAE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in matriz.iterrows():
        celdas = [f"{f(r[f'{k}_prueba_media'])} ± {f(r[f'{k}_prueba_de'])}" for k in METRICAS]
        lineas.append(f"| {r['modelo']} | {r['n_pliegues']} | {r['horas_prueba']} | "
                      f"{r['horas_sin_prediccion']} | " + " | ".join(celdas) + " |")
    lineas += [
        "",
        "## Diagnóstico de los residuos de prueba (horas usables de todos los pliegues)",
        "",
        ("rho1 = autocorrelación de orden 1; DW = Durbin-Watson; Ljung-Box con 24 rezagos; "
        "n efectivo = n(1 − rho1)/(1 + rho1) (ASHRAE Guideline 14). Detalle en "
        "`reports/residuos.md`."),
        "",
        "| modelo | rho1 | DW | p Ljung-Box | n efectivo |",
        "|---|---:|---:|---:|---:|",
        *[f"| {r['modelo']} | {f(r['rho1'])} | {f(r['durbin_watson'])} | "
          f"{f(r['ljung_box_p'], 3)} | {f(r['n_efectivo'], 0)} |" for _, r in matriz.iterrows()],
        "",
        ("## Dentro de la muestra (ajuste con todas las horas usables del periodo de selección, "
         "con p)"),
        "",
        ("M2 no tiene un número de parámetros comparable: sus métricas dentro de la muestra van "
        "sin la corrección por p (columna «corrección p»)."),
        "",
        "| modelo | p | corrección p | horas | CV(RMSE) | NMBE | R² | MAE |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in matriz.iterrows():
        if pd.notna(r.get("horas_muestra")):
            p = "—" if pd.isna(r.get("p")) else int(r["p"])
            lineas.append(f"| {r['modelo']} | {p} | {r['correccion_p']} | "
                          f"{int(r['horas_muestra'])} | "
                          + " | ".join(f(r[f"{k}_muestra"]) for k in METRICAS) + " |")
    if len(detalle):
        lineas += [
            "",
            "## Detalle por pliegue",
            "",
            ("| modelo | pliegue | día de prueba | días entr. | horas entr. | p | horas prueba | "
            "sin pred. | CV(RMSE) | NMBE | R² | MAE |"),
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *[
                f"| {r.modelo} | {r.pliegue} | {r.dia_prueba} | {r.dias_entrenamiento} | "
                f"{r.horas_entrenamiento} | {'—' if pd.isna(r.p) else int(r.p)} | "
                f"{r.horas_prueba} | {r.horas_sin_prediccion}"
                f" | {f(r.cv_rmse)} | {f(r.nmbe)} | {f(r.r2)} | {f(r.mae)} |"
                for r in detalle.itertuples()
            ],
        ]
    if avisos:
        lineas += ["", "## Avisos", "", *[f"- {a}" for a in avisos]]
    return "\n".join(lineas) + "\n"


def seleccionar_modelo(matriz: pd.DataFrame, cfg: dict) -> tuple[str, str]:
    """Regla de selección (T33). Devuelve (modelo, explicación).

    Entre los modelos con pliegues válidos (n_pliegues > 0 y CV(RMSE) de prueba finito), se elige
    el más simple según seleccion.orden_complejidad cuyo CV(RMSE) medio de prueba no supere al
    mejor en más de seleccion.tolerancia_cvrmse_pp puntos porcentuales. Se usa ese orden y no p
    porque M2 no tiene un número de parámetros comparable. Sin pliegues válidos se usa el primero
    del orden.
    """
    sel = cfg["seleccion"]
    tol = sel["tolerancia_cvrmse_pp"]
    orden = list(sel["orden_complejidad"])
    validos = matriz[(matriz["n_pliegues"] > 0) & np.isfinite(matriz["cv_rmse_prueba_media"])]
    if validos.empty:
        return orden[0], (
            f"No hay pliegues válidos para comparar los modelos; se usa {orden[0]}, el más simple "
            "según seleccion.orden_complejidad, hasta que haya días suficientes para la "
            "validación.")
    validos = validos[~validos["modelo"].isin(SOLO_CON_CLIMA)]
    if usar_clima(cfg):
        validos, nota_clima = _regla_clima(validos, sel, tol)
    else:
        nota_clima = ("La línea base excluye el clima (modelos.usar_clima = false): candidatos "
                      f"{', '.join(validos['modelo'])}, solo con calendario y horario. ")
        if "clima_significativo" in validos and validos["clima_significativo"].any():
            detalle = (f" ({validos['clima_detalle'].iloc[0]})" if "clima_detalle" in validos
                       else "")
            nota_clima += (f"AVISO: en este periodo el clima sí es significativo con OLS y HAC"
                           f"{detalle}: revisar la decisión. ")
        if validos.empty:
            return orden[0], nota_clima + f"Sin candidatos con pliegues válidos; se usa {orden[0]}."
    mejor = validos["cv_rmse_prueba_media"].min()
    dentro = validos[validos["cv_rmse_prueba_media"] <= mejor + tol]
    rango = dentro["modelo"].map(lambda m: orden.index(m) if m in orden else len(orden))
    elegido = dentro.assign(_rango=rango.to_numpy()).sort_values(
        ["_rango", "cv_rmse_prueba_media"]).iloc[0]
    return elegido["modelo"], (
        f"{nota_clima}Mejor CV(RMSE) de prueba: {mejor:.2f} %. Dentro de la tolerancia de {tol} "
        f"puntos: {', '.join(dentro['modelo'])}. Se elige {elegido['modelo']}, el más simple según "
        f"el orden {' < '.join(orden)} (CV(RMSE) {elegido['cv_rmse_prueba_media']:.2f} %).")


def _regla_clima(validos: pd.DataFrame, sel: dict, tol: float):
    """Regla de inclusión de las variables climáticas (seleccion.regla_clima).

    Un modelo con clima (regla_clima.modelos_con_clima) solo es candidato si (1) el clima es
    significativo con OLS y con HAC (columna clima_significativo de la matriz, que calcula
    evaluate.main con exploratorio.efecto_clima) y (2) su CV(RMSE) fuera de muestra no supera al
    del mejor modelo sin clima en más de la tolerancia. Si la matriz no trae la columna, la regla
    no se aplica. Devuelve (candidatos, nota para la explicación).
    """
    regla = sel.get("regla_clima") or {}
    if not regla.get("exigir_significancia") or "clima_significativo" not in validos:
        return validos, ""
    con_clima = validos["modelo"].isin(regla["modelos_con_clima"])
    sin_clima = validos[~con_clima]
    if sin_clima.empty:
        return validos, ""
    if not bool(validos["clima_significativo"].iloc[0]):
        excluidos = validos.loc[con_clima, "modelo"].tolist()
        return sin_clima, (f"Clima no significativo (OLS y HAC): se excluyen "
                           f"{', '.join(excluidos)}. " if excluidos else "")
    tope = sin_clima["cv_rmse_prueba_media"].min() + tol
    peores = validos[con_clima & (validos["cv_rmse_prueba_media"] > tope)]
    if len(peores):
        return validos.drop(peores.index), (
            f"Se excluyen {', '.join(peores['modelo'])}: con clima empeoran más de {tol} puntos "
            "frente al mejor modelo sin clima. ")
    return validos, ""


def anotar_clima(matriz: pd.DataFrame, df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Columnas clima_significativo (alguna variable climática significativa con OLS y con
    HAC en los residuos de M0) y clima_detalle, para la regla de inclusión del clima."""
    from oe3.exploratorio import efecto_clima

    try:
        ef = efecto_clima(periodo_seleccion(df, cfg), cfg)
    except (ValueError, KeyError, np.linalg.LinAlgError):
        return matriz.assign(clima_significativo=False, clima_detalle="sin estimación")
    alfa = cfg["exploratorio"]["alfa"]
    if not np.isfinite(ef["p_decision"]).any():
        return matriz.assign(clima_significativo=False,
                             clima_detalle=f"sin estimación ({int(ef['n'].iloc[0])} horas con "
                                           "clima)")
    detalle = "; ".join(f"{r.variable}: p OLS {r.p_ols:.3f}, p HAC {r.p_hac:.3f}"
                        for r in ef.itertuples())
    return matriz.assign(clima_significativo=bool((ef["p_decision"] < alfa).any()),
                         clima_detalle=detalle)


def _texto_regla_clima(cfg: dict) -> list[str]:
    if not usar_clima(cfg):
        return ["", (
            "**Clima excluido de la línea base** (`modelos.usar_clima = false`): el pre-análisis "
            "no mostró un aporte significativo del clima (ver la decisión en "
            "`docs/protocolo.md`). Los candidatos son "
            f"{', '.join(modelos_candidatos(cfg))}, solo con calendario y horario; MC (OLS con "
            "clima) no participa. La significancia del clima se sigue calculando como evidencia "
            "(`reports/variables.md`).")]
    regla = cfg["seleccion"].get("regla_clima")
    if not regla:
        return []
    return ["", (
        "**Regla de inclusión del clima** (`seleccion.regla_clima`): un modelo con variables "
        f"climáticas ({', '.join(regla['modelos_con_clima'])}) solo es candidato si temp_c o "
        "punto_rocio_c son significativas con OLS y con errores robustos a la autocorrelación "
        f"(HAC), con α = {cfg['exploratorio']['alfa']}, y si ese modelo no empeora fuera de "
        f"muestra más de {cfg['seleccion']['tolerancia_cvrmse_pp']} puntos frente al mejor "
        "modelo sin clima.")]


def informe_seleccion(modelo: str, explicacion: str, cfg: dict) -> str:
    """Regla y modelo elegido en Markdown."""
    return "\n".join([
        "# Selección del modelo",
        "",
        "Generado por `uv run python -m oe3.evaluate` a partir de `reports/matriz_modelos.csv`.",
        "",
        "## Regla",
        "",
        ("Entre los modelos con pliegues válidos de la validación por origen móvil, se elige el "
        f"más simple según `seleccion.orden_complejidad` "
        f"({' < '.join(cfg['seleccion']['orden_complejidad'])}) cuyo CV(RMSE) medio de prueba no "
        f"supere al mejor en más de {cfg['seleccion']['tolerancia_cvrmse_pp']} puntos "
        "porcentuales (`seleccion.tolerancia_cvrmse_pp`). Se usa ese orden y no p porque M2 no "
        "tiene un número de parámetros comparable. Sin pliegues válidos se usa el primero del "
        "orden."),
        *_texto_regla_clima(cfg),
        "",
        "## Modelo elegido",
        "",
        f"**{modelo}**. {explicacion}",
        "",
    ])


# ---------------------------------------------------------------------- metadatos de la matriz

RUTA_MATRIZ = RAIZ / "reports" / "matriz_modelos.csv"
# Metadatos que deben coincidir con la configuración y el dataset actuales; el commit solo se
# registra (trazabilidad), porque cambiar el código sin cambiar la matriz es habitual.
META_VERIFICADOS = ["meta_fin_seleccion", "meta_modelos", "meta_usar_clima",
                    "meta_ventana_inicial_dias", "meta_horizonte_dias", "meta_huella_dataset"]
META = META_VERIFICADOS + ["meta_commit"]


class MatrizIncompatible(RuntimeError):
    """La matriz no corresponde a la configuración y el dataset actuales (o no tiene
    metadatos): usarla daría una selección que no es la de este análisis."""


def huella_dataset(df: pd.DataFrame) -> str:
    """sha256 del contenido del dataset (no del archivo: el Parquet puede cambiar de bytes entre
    versiones de pyarrow sin que cambien los datos)."""
    texto = df.to_csv(float_format="%.10g", date_format="%Y-%m-%dT%H:%M:%S%z")
    return hashlib.sha256(texto.encode("utf-8")).hexdigest()


def commit_actual() -> str:
    """Commit de Git del código (con "+cambios" si hay cambios sin confirmar), o "desconocido"."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=RAIZ, check=True,
                             capture_output=True, text=True).stdout.strip()
        sucio = subprocess.run(["git", "status", "--porcelain", "--", "src", "config.yaml"],
                               cwd=RAIZ, check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"
    return sha + ("+cambios" if sucio.strip() else "")


def metadatos_matriz(df: pd.DataFrame, cfg: dict, ventana_inicial_dias=None,
                     modelos=None) -> dict:
    """Metadatos de una matriz evaluada con ``df`` y ``cfg`` (todos como texto). ``modelos`` son
    los evaluados si no son los habilitados (solo en pruebas)."""
    fin = fin_seleccion(cfg)
    val = cfg["validacion"]
    return {
        "meta_fin_seleccion": "" if fin is None else str(fin.date()),
        "meta_modelos": ",".join(modelos_candidatos(cfg) if modelos is None else modelos),
        "meta_usar_clima": str(usar_clima(cfg)).lower(),
        "meta_ventana_inicial_dias": str(val["ventana_inicial_dias"] if ventana_inicial_dias is None
                                         else ventana_inicial_dias),
        "meta_horizonte_dias": str(val["horizonte_dias"]),
        "meta_huella_dataset": huella_dataset(df),
        "meta_commit": commit_actual(),
    }


def anotar_metadatos(matriz: pd.DataFrame, df: pd.DataFrame, cfg: dict,
                     ventana_inicial_dias=None, modelos=None) -> pd.DataFrame:
    return matriz.assign(**metadatos_matriz(df, cfg, ventana_inicial_dias, modelos))


def _texto(valor) -> str:
    if pd.isna(valor):
        return ""
    return str(valor).strip().lower()


def verificar_matriz(matriz: pd.DataFrame, df: pd.DataFrame, cfg: dict, origen="la matriz"):
    """Se detiene (MatrizIncompatible) si ``matriz`` no tiene metadatos o si no coinciden con
    ``df`` y ``cfg``. El mensaje dice qué difiere y cómo regenerarla."""
    regenerar = ("Regenérela con `uv run python -m oe3.evaluate` (o el flujo completo, "
                 "`uv run python -m oe3`).")
    faltan = [c for c in META_VERIFICADOS if c not in matriz]
    if faltan or matriz.empty:
        raise MatrizIncompatible(
            f"{origen} no tiene metadatos ({', '.join(faltan) or 'matriz vacía'}): se generó "
            f"antes de que las matrices los guardaran y no se puede saber con qué configuración "
            f"y qué dataset se evaluó. {regenerar}")
    esperado = metadatos_matriz(df, cfg)
    distintos = []
    for c in META_VERIFICADOS:
        guardados = {_texto(v) for v in matriz[c]}
        if guardados != {_texto(esperado[c])}:
            nombre = c.removeprefix("meta_").replace("_", " ")
            distintos.append(f"{nombre}: matriz {', '.join(sorted(guardados))} ≠ actual "
                             f"{_texto(esperado[c])}")
    if distintos:
        raise MatrizIncompatible(
            f"{origen} no corresponde a la configuración y el dataset actuales ("
            + "; ".join(distintos) + f"). {regenerar}")


def leer_matriz(cfg: dict, df: pd.DataFrame | None = None, ruta=None) -> pd.DataFrame:
    """Lee la matriz (por defecto reports/matriz_modelos.csv) y la verifica contra ``cfg`` y
    ``df`` (por defecto, el dataset horario procesado)."""
    ruta = Path(ruta) if ruta else RUTA_MATRIZ
    if df is None:
        df = pd.read_parquet(ruta_datos(cfg, "procesados") / "dataset_horario.parquet")
    matriz = pd.read_csv(ruta)
    verificar_matriz(matriz, df, cfg, origen=f"La matriz {ruta.name}")
    return matriz


def _texto_metadatos(matriz: pd.DataFrame) -> list[str]:
    if matriz.empty or "meta_fin_seleccion" not in matriz:
        return []
    m = matriz.iloc[0]
    return ["", "## Metadatos", "",
            (f"Fin del periodo de selección {m['meta_fin_seleccion']}; modelos habilitados "
             f"{m['meta_modelos']}; usar_clima {m['meta_usar_clima']}; ventana inicial "
             f"{m['meta_ventana_inicial_dias']} días; horizonte {m['meta_horizonte_dias']} "
             f"día(s); huella del dataset `{m['meta_huella_dataset'][:12]}…`; commit "
             f"{m['meta_commit']}. Quien usa esta matriz verifica que coincidan con la "
             "configuración y el dataset actuales.")]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validación por origen móvil de los modelos "
                                     "candidatos.")
    parser.add_argument("--ventana-inicial", type=int, default=None,
                        help="sobrescribe validacion.ventana_inicial_dias solo en esta corrida")
    args = parser.parse_args(argv)

    cfg = cargar_config()
    ventana = args.ventana_inicial or cfg["validacion"]["ventana_inicial_dias"]
    df = pd.read_parquet(ruta_datos(cfg, "procesados") / "dataset_horario.parquet")
    matriz, detalle, predicciones, avisos = evaluar(df, cfg, ventana)

    reportes = RAIZ / "reports"
    reportes.mkdir(exist_ok=True)
    matriz = anotar_metadatos(anotar_clima(matriz, df, cfg), df, cfg, ventana)
    matriz.to_csv(RUTA_MATRIZ, index=False)
    (reportes / "matriz_modelos.md").write_text(
        informe_matriz(matriz, detalle, cfg, ventana, avisos).rstrip("\n") + "\n"
        + "\n".join(_texto_metadatos(matriz)) + "\n", encoding="utf-8")
    predicciones.to_parquet(ruta_datos(cfg, "procesados") / "predicciones.parquet", index=False)
    detalle.to_csv(reportes / "pliegues_detalle.csv", index=False, float_format="%.4f")
    modelo, explicacion = seleccionar_modelo(matriz, cfg)
    (reportes / "seleccion_modelo.md").write_text(
        informe_seleccion(modelo, explicacion, cfg), encoding="utf-8")

    print(f"Pliegues: {int(matriz['n_pliegues'].max()) if len(matriz) else 0} "
          f"(ventana inicial {ventana} días)")
    for a in avisos:
        print(f"AVISO: {a}")
    print(f"Matriz: {reportes / 'matriz_modelos.md'}")
    print(f"Modelo seleccionado: {modelo}. {explicacion}")
    return modelo


if __name__ == "__main__":
    main()
