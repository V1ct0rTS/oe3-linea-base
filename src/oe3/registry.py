"""Registro de versiones de la línea base (T38).

- reports/versiones_lb.csv (se versiona en Git): una fila por versión con modelo, fórmula, p,
  periodo de entrenamiento, sha256 del dataset usado, métricas, sigma del CUSUM y su origen,
  estado ("vigente", "reemplazada" o "rechazada"), motivo y la matriz con la que se eligió el
  modelo (matriz_seleccion).
- data/processed/versiones_lb/<id>.pkl (no se versiona): el artefacto entrenado (modelo,
  periodo, sigma horaria, rango de aplicabilidad y sigma del CUSUM con sus desviaciones).

La primera ejecución del flujo crea v1 como vigente con el periodo de linea_base en config.yaml
y el modelo seleccionado (T33) con reports/matriz_modelos.csv, verificada contra la
configuración y el dataset (evaluate.leer_matriz). Las siguientes cargan la vigente y predicen
con ella: el flujo no reentrena la línea base.

Una versión nueva solo entra con ``proponer_actualizacion``: primero repite la validación por
origen móvil de M0, M1 y M2 con los días hasta ``hasta`` y elige el modelo con esa matriz
(guardada como reports/matriz_modelos_hasta_<hasta>.csv; la del ensayo no se toca); después la
candidata se entrena con el periodo extendido hasta ``hasta`` y se compara con la vigente en los días añadidos, ambas fuera
de muestra (la vigente no vio esos días; la candidata se evalúa con origen móvil dentro de
ellos, entrenando cada día solo con los anteriores). Se acepta solo si (1) su CV(RMSE) no es
peor que el de la vigente y (2) los días añadidos no tienen episodios abiertos del CUSUM
(desviaciones sin explicar en eventos.csv). La decisión queda registrada con su motivo.

Órdenes:

    uv run python -m oe3.registry proponer --hasta AAAA-MM-DD --motivo "texto" [--simular]
    uv run python -m oe3.registry reiniciar --motivo "texto"
    uv run python -m oe3.registry listar
"""

import argparse
import copy
import pickle
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from oe3 import baseline, triggers
from oe3.config import RAIZ, cargar_config, ruta_datos
from oe3.evaluate import (
    MODELOS,
    RUTA_MATRIZ,
    anotar_clima,
    anotar_metadatos,
    entrenar_modelo,
    evaluar,
    huella_dataset,
    leer_matriz,
    modelos_candidatos,
    seleccionar_modelo,
)
from oe3.metrics import metricas
from oe3.models import FORMULA_MC, REJILLA_M2, p_metricas, usar_clima

COLUMNAS = ["id", "fecha_creacion", "modelo", "formula", "p", "entrenamiento_inicio",
            "entrenamiento_fin", "sha256_dataset", "horas_entrenamiento", "cv_rmse_muestra",
            "nmbe_muestra", "r2_muestra", "cv_rmse_fuera", "nmbe_fuera", "fuera_origen",
            "sigma_kwh", "sigma_origen", "estado", "motivo", "matriz_seleccion"]
FORMULAS = {"M0": "promedio de energia_kwh por (hora local, tipo_dia)",
            "M1": ("mínimos cuadrados: nivel por (hora local, tipo_dia) + efecto por dia_semana "
                   "con suma cero dentro de cada tipo_dia (día no visto: efecto 0)"),
            "MC": FORMULA_MC,
            "M2": "HistGradientBoosting(hora, dia_semana, ventana_aires, temp_c, punto_rocio_c); "
                  f"rejilla de {len(REJILLA_M2)} combinaciones, validación con el último día"}
FORMULA_M2_SIN_CLIMA = ("HistGradientBoosting(hora, dia_semana, ventana_aires), sin clima; "
                        f"rejilla de {len(REJILLA_M2)} combinaciones, validación con el último "
                        "día")


def _usa_clima(art: dict) -> bool:
    """True si el modelo de la versión usa variables climáticas."""
    nombre = art["modelo_nombre"]
    return nombre == "MC" or (nombre == "M2" and getattr(art["modelo"], "con_clima", True))


def formula(art: dict) -> str:
    if art["modelo_nombre"] == "M2" and not _usa_clima(art):
        return FORMULA_M2_SIN_CLIMA
    return FORMULAS.get(art["modelo_nombre"], "")


# ------------------------------------------------------------------------------------ rutas


def rutas(cfg: dict, csv=None, carpeta=None) -> tuple[Path, Path]:
    """(csv del registro, carpeta de modelos serializados)."""
    return (Path(csv) if csv else RAIZ / "reports" / "versiones_lb.csv",
            Path(carpeta) if carpeta else ruta_datos(cfg, "procesados") / "versiones_lb")


def leer_registro(csv: Path) -> pd.DataFrame:
    if not Path(csv).exists():
        return pd.DataFrame(columns=COLUMNAS)
    return pd.read_csv(csv, dtype={"id": str})


NUMERICAS = ["p", "horas_entrenamiento", "cv_rmse_muestra", "nmbe_muestra", "r2_muestra",
             "cv_rmse_fuera", "nmbe_fuera", "sigma_kwh"]


def _guardar_registro(registro: pd.DataFrame, csv: Path) -> None:
    Path(csv).parent.mkdir(parents=True, exist_ok=True)
    registro = registro.reindex(columns=COLUMNAS)  # registros anteriores sin columnas nuevas
    for col in NUMERICAS:  # al unir con un registro vacío las columnas quedan como texto
        registro[col] = pd.to_numeric(registro[col], errors="coerce")
    registro.to_csv(csv, index=False, float_format="%.4f")


def sha256_dataset(df: pd.DataFrame) -> str:
    """Hash del contenido del dataset (igual que la huella de los metadatos de la matriz)."""
    return huella_dataset(df)


def _nuevo_id(registro: pd.DataFrame) -> str:
    numeros = registro["id"].astype(str).str.lstrip("v").astype(int) if len(registro) else []
    return f"v{(max(numeros) if len(numeros) else 0) + 1}"


# ------------------------------------------------------------------------------- versiones


def _crear_artefacto(df, cfg, modelo_nombre, ini, fin, predicciones=None) -> dict:
    """Entrena y completa el artefacto con la sigma del CUSUM y las métricas en la muestra."""
    art = baseline.entrenar(df, cfg, modelo_nombre, ini, fin)
    lb, _ = baseline.aplicar(df, cfg, art)
    art["sigma_cusum"] = triggers.estimar_sigma(lb, cfg, predicciones, modelo_nombre)
    ent = lb[(lb["periodo"] == "entrenamiento") & lb["usar_entrenamiento"].astype(bool)]
    art["metricas_muestra"] = metricas(ent["energia_kwh"], ent["esperado_kwh"],
                                       p_metricas(art["modelo"]))
    return art


def _fila(art: dict, df: pd.DataFrame, estado: str, motivo: str, fuera: dict,
          matriz_seleccion: str = "") -> dict:
    m = art["metricas_muestra"]
    return {
        "id": art["id"], "fecha_creacion": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "modelo": art["modelo_nombre"], "formula": formula(art),
        "p": art["modelo"].p, "entrenamiento_inicio": art["entrenamiento_inicio"],
        "entrenamiento_fin": art["entrenamiento_fin"], "sha256_dataset": sha256_dataset(df),
        "horas_entrenamiento": art["horas_entrenamiento"], "cv_rmse_muestra": m["cv_rmse"],
        "nmbe_muestra": m["nmbe"], "r2_muestra": m["r2"],
        "cv_rmse_fuera": fuera.get("cv_rmse", np.nan), "nmbe_fuera": fuera.get("nmbe", np.nan),
        "fuera_origen": fuera.get("origen", ""), "sigma_kwh": art["sigma_cusum"]["sigma"],
        "sigma_origen": art["sigma_cusum"]["origen"], "estado": estado, "motivo": motivo,
        "matriz_seleccion": matriz_seleccion,
    }


def _guardar_artefacto(art: dict, carpeta: Path) -> None:
    carpeta.mkdir(parents=True, exist_ok=True)
    with open(carpeta / f"{art['id']}.pkl", "wb") as f:
        pickle.dump(art, f)


def cargar_version(id_: str, cfg: dict, carpeta=None) -> dict:
    _, carpeta = rutas(cfg, carpeta=carpeta)
    with open(carpeta / f"{id_}.pkl", "rb") as f:
        return pickle.load(f)


def crear_v1(cfg, df, matriz=None, predicciones=None, csv=None, carpeta=None,
             escribir=True, matriz_origen: str = "") -> dict:
    """Crea v1 (vigente) con el periodo de linea_base y el modelo seleccionado. Con
    ``escribir=False`` solo la entrena en memoria."""
    csv, carpeta = rutas(cfg, csv, carpeta)
    modelo = seleccionar_modelo(matriz, cfg)[0] if matriz is not None else "M0"
    lb_cfg = cfg["linea_base"]
    art = _crear_artefacto(df, cfg, modelo, lb_cfg["entrenamiento_inicio"],
                           lb_cfg["entrenamiento_fin"], predicciones)
    art["id"] = "v1"
    fuera = {"origen": "sin pliegues de validación"}
    if matriz is not None:
        fila = matriz[matriz["modelo"] == modelo]
        if len(fila) and fila["n_pliegues"].iloc[0] > 0:
            fuera = {"cv_rmse": fila["cv_rmse_prueba_media"].iloc[0],
                     "nmbe": fila["nmbe_prueba_media"].iloc[0],
                     "origen": f"validación por origen móvil ({int(fila['n_pliegues'].iloc[0])} "
                               "pliegues)"}
    if not escribir:
        return art
    _guardar_artefacto(art, carpeta)
    registro = pd.concat([leer_registro(csv), pd.DataFrame(
        [_fila(art, df, "vigente", "primera versión (periodo de config.yaml)", fuera,
               matriz_origen)])],
        ignore_index=True)
    _guardar_registro(registro, csv)
    return art


def obtener_vigente(cfg, df, matriz=None, predicciones=None, csv=None, carpeta=None,
                    escribir=True):
    """Versión vigente; la crea como v1 si el registro está vacío. Devuelve (artefacto, avisos).
    Con ``escribir=False`` no guarda nada (la v1 o el modelo reconstruido quedan en memoria).

    Si el registro existe pero falta el modelo serializado (por ejemplo, en un clon nuevo del
    repositorio), se reconstruye con el modelo y el periodo registrados, y se avisa si el
    dataset no es el mismo que se usó.
    """
    csv_p, carpeta_p = rutas(cfg, csv, carpeta)
    registro = leer_registro(csv_p)
    vigente = registro[registro["estado"] == "vigente"]
    if vigente.empty:
        matriz_origen = "" if matriz is None else "matriz en memoria"
        if matriz is None and RUTA_MATRIZ.exists() and csv is None:
            matriz = leer_matriz(cfg, df)  # se detiene si no corresponde a cfg y df
            matriz_origen = "reports/matriz_modelos.csv"
        if predicciones is None and csv is None:
            ruta = ruta_datos(cfg, "procesados") / "predicciones.parquet"
            predicciones = pd.read_parquet(ruta) if ruta.exists() else None
        art = crear_v1(cfg, df, matriz, predicciones, csv, carpeta, escribir, matriz_origen)
        return art, ["Se creó la versión v1." if escribir else "No hay versión vigente: se usa "
                     "una v1 en memoria, sin guardarla."]
    fila = vigente.iloc[-1]
    avisos = []
    archivo = carpeta_p / f"{fila['id']}.pkl"
    if archivo.exists():
        with open(archivo, "rb") as f:
            art = pickle.load(f)
    else:
        art = _crear_artefacto(df, cfg, fila["modelo"], fila["entrenamiento_inicio"],
                               fila["entrenamiento_fin"])
        art["id"] = fila["id"]
        art["sigma_cusum"].update(sigma=float(fila["sigma_kwh"]), origen=fila["sigma_origen"])
        if escribir:
            _guardar_artefacto(art, carpeta_p)
        avisos.append(f"Faltaba el modelo serializado de {fila['id']}: se reconstruyó con el "
                      "modelo y el periodo registrados.")
    if not usar_clima(cfg) and _usa_clima(art):
        avisos.append(f"La versión vigente {fila['id']} ({art['modelo_nombre']}) usa clima y "
                      "modelos.usar_clima = false: reinicie el registro (uv run python -m "
                      "oe3.registry reiniciar) para crear una versión sin clima.")
    if sha256_dataset(df) != fila["sha256_dataset"]:
        avisos.append(f"El dataset cambió desde que se creó {fila['id']} (hay días nuevos o se "
                      "regeneró): la versión se aplica igual, sin reentrenar.")
    return art, avisos


# ------------------------------------------------------------------------- actualización


def _predicciones_origen_movil(df, cfg, modelo_nombre, ini, dias) -> pd.Series:
    """Predicción de cada día de ``dias`` con un modelo entrenado solo con los días anteriores
    (desde ``ini``)."""
    pred = pd.Series(np.nan, index=df.index)
    dia = pd.to_datetime(df["dia_operativo"])
    for d in dias:
        ent = df[(dia >= pd.Timestamp(ini)) & (dia < pd.Timestamp(d))
                 & df["usar_entrenamiento"].astype(bool)]
        hoy = (dia == pd.Timestamp(d)).to_numpy()
        pred[hoy] = entrenar_modelo(MODELOS[modelo_nombre], ent, cfg).predecir(df[hoy]).to_numpy()
    return pred


def cfg_hasta(cfg: dict, hasta) -> dict:
    """Copia de ``cfg`` con el periodo de selección terminando en ``hasta`` (datos.fin y
    linea_base.entrenamiento_fin); no modifica config.yaml ni ``cfg``."""
    c = copy.deepcopy(cfg)
    c.setdefault("datos", {})["fin"] = hasta
    c.setdefault("linea_base", {})["entrenamiento_fin"] = hasta
    return c


def seleccion_hasta(df: pd.DataFrame, cfg: dict, hasta, modelos=None) -> dict:
    """Repite la validación por origen móvil de los modelos habilitados con los días hasta
    ``hasta`` (misma ventana inicial, mismo horizonte y misma rejilla de M2) y elige con
    seleccionar_modelo. MC nunca entra. ``modelos`` (nombres) restringe la lista, solo para
    pruebas. Devuelve matriz (con metadatos), predicciones, modelo, explicacion y cfg."""
    c = cfg_hasta(cfg, hasta)
    nombres = list(modelos) if modelos is not None else list(modelos_candidatos(c))
    matriz, _, predicciones, _ = evaluar(df, c, modelos={n: MODELOS[n] for n in nombres})
    if "exploratorio" in c:
        matriz = anotar_clima(matriz, df, c)
    matriz = anotar_metadatos(matriz, df, c, modelos=nombres)
    modelo, explicacion = seleccionar_modelo(matriz, c)
    return {"matriz": matriz, "predicciones": predicciones, "modelo": modelo,
            "explicacion": explicacion, "cfg": c}


def _etiqueta(ruta: Path) -> str:
    try:
        return ruta.resolve().relative_to(RAIZ.resolve()).as_posix()
    except ValueError:
        return str(ruta)


def proponer_actualizacion(cfg: dict, hasta, motivo: str, *, df=None, eventos=None, csv=None,
                           carpeta=None, simular=False, modelos=None) -> dict:
    """Evalúa una candidata con el periodo extendido hasta ``hasta`` y registra la decisión.

    1. Repite la validación por origen móvil de los modelos habilitados (M0, M1 y M2; MC nunca)
       con los días hasta ``hasta`` y elige con seleccionar_modelo (``seleccion_hasta``). La
       matriz se guarda, con sus metadatos, como matriz_modelos_hasta_<hasta>.csv junto al
       registro (reports/ por defecto); reports/matriz_modelos.csv, la del ensayo, no se lee
       ni se modifica.
    2. Entrena la candidata con ese modelo y la compara con la vigente por origen móvil en los
       días añadidos, como antes.

    La versión candidata registra qué matriz se usó (columna matriz_seleccion). Con
    ``simular=True`` no escribe nada (ni registro, ni modelos, ni matriz). Devuelve un dict con
    id, decision, razon, cv_vigente, cv_candidata, episodios_abiertos, simulada, modelo,
    explicacion, matriz y matriz_seleccion.
    """
    from oe3.clean import leer_eventos

    csv_p, carpeta_p = rutas(cfg, csv, carpeta)
    if df is None:
        df = pd.read_parquet(ruta_datos(cfg, "procesados") / "dataset_horario.parquet")
    eventos = leer_eventos() if eventos is None else eventos

    vig, _ = obtener_vigente(cfg, df, None, None, csv, carpeta, escribir=not simular)
    hasta = pd.Timestamp(hasta).date()
    dias = sorted(d for d in df["dia_operativo"].unique() if vig["entrenamiento_fin"] < d <= hasta)
    if not dias:
        raise ValueError(f"No hay días después del {vig['entrenamiento_fin']} y hasta el {hasta}.")

    # selección repetida con los días hasta `hasta` (ningún día posterior interviene)
    sel_h = seleccion_hasta(df, cfg, hasta, modelos)
    modelo = sel_h["modelo"]
    ruta_matriz = csv_p.parent / f"matriz_modelos_hasta_{hasta}.csv"

    # vigente: predicciones fuera de muestra y episodios en los días añadidos
    lb_vig, _ = baseline.aplicar(df, cfg, vig)
    episodios = triggers.evaluar_todo(lb_vig, eventos, cfg, vig["sigma_cusum"])["episodios"]
    abiertos = episodios[(episodios["estado"] == "abierto") & (episodios["fin"] >= dias[0])
                         & (episodios["inicio"] <= dias[-1])]

    # candidata: origen móvil en los días añadidos, con el modelo seleccionado
    pred_cand = _predicciones_origen_movil(df, cfg, modelo, vig["entrenamiento_inicio"], dias)
    sel = (df["dia_operativo"].isin(dias) & df["usar_entrenamiento"].astype(bool)
           & lb_vig["esperado_kwh"].notna() & pred_cand.notna()).to_numpy()
    y = df.loc[sel, "energia_kwh"]
    m_vig = metricas(y, lb_vig.loc[sel, "esperado_kwh"])
    m_cand = metricas(y, pred_cand[sel])

    if len(abiertos):
        decision, razon = "rechazada", (
            "episodios abiertos en los días añadidos (desviaciones sin explicar): "
            + ", ".join(f"{e.episodio} {e.lado} del {e.inicio} al {e.fin}"
                        for e in abiertos.itertuples()))
    elif not np.isfinite(m_cand["cv_rmse"]) or m_cand["cv_rmse"] > m_vig["cv_rmse"]:
        decision, razon = "rechazada", (
            f"CV(RMSE) fuera de muestra de la candidata {m_cand['cv_rmse']:.2f} % es peor que el "
            f"de la vigente {m_vig['cv_rmse']:.2f} %")
    else:
        decision, razon = "aceptada", (
            f"CV(RMSE) fuera de muestra {m_cand['cv_rmse']:.2f} % (vigente "
            f"{m_vig['cv_rmse']:.2f} %) y sin episodios abiertos")

    registro = leer_registro(csv_p)
    nuevo_id = _nuevo_id(registro)
    resultado = {"id": nuevo_id, "decision": decision, "razon": razon,
                 "cv_vigente": m_vig["cv_rmse"], "cv_candidata": m_cand["cv_rmse"],
                 "episodios_abiertos": len(abiertos), "simulada": simular, "modelo": modelo,
                 "explicacion": sel_h["explicacion"], "matriz": sel_h["matriz"],
                 "matriz_seleccion": _etiqueta(ruta_matriz)}
    if simular:
        return resultado
    ruta_matriz.parent.mkdir(parents=True, exist_ok=True)
    sel_h["matriz"].to_csv(ruta_matriz, index=False)
    art = _crear_artefacto(df, cfg, modelo, vig["entrenamiento_inicio"], hasta,
                           sel_h["predicciones"])
    art["id"] = nuevo_id
    _guardar_artefacto(art, carpeta_p)
    fuera = {"cv_rmse": m_cand["cv_rmse"], "nmbe": m_cand["nmbe"],
             "origen": f"origen móvil en {len(dias)} días añadidos ({dias[0]} a {dias[-1]}, "
                       f"{m_cand['n']} horas); vigente {m_vig['cv_rmse']:.2f} %"}
    estado = "vigente" if decision == "aceptada" else "rechazada"
    if decision == "aceptada":
        registro.loc[registro["id"] == vig["id"], "estado"] = "reemplazada"
    registro = pd.concat([registro, pd.DataFrame(
        [_fila(art, df, estado, f"{motivo} | {decision}: {razon}", fuera,
               _etiqueta(ruta_matriz))])], ignore_index=True)
    _guardar_registro(registro, csv_p)
    return resultado


# ------------------------------------------------------------------------------- reinicio


def reiniciar(cfg: dict, motivo: str, *, entrada=input, csv=None, carpeta=None,
              archivo_reportes=None, archivo_datos=None):
    """Archiva el registro y los modelos para que la siguiente ejecución cree una v1 nueva.

    Pide confirmación (hay que escribir "si"). Mueve reports/versiones_lb.csv a
    reports/archivo/versiones_lb_<fecha>.csv, con una fila final que anota el reinicio y su
    motivo, y data/processed/versiones_lb/ a data/processed/archivo/versiones_lb_<fecha>/.
    Devuelve las rutas archivadas, o None si no se confirmó.
    """
    csv_p, carpeta_p = rutas(cfg, csv, carpeta)
    archivo_reportes = Path(archivo_reportes) if archivo_reportes else RAIZ / "reports" / "archivo"
    archivo_datos = (Path(archivo_datos) if archivo_datos
                     else ruta_datos(cfg, "procesados") / "archivo")
    respuesta = entrada(f"Se archivarán {csv_p.name} y los modelos de {carpeta_p.name}/; la "
                        "siguiente ejecución creará una v1 nueva. Escriba si para confirmar: ")
    if str(respuesta).strip().lower() != "si":
        return None
    ahora = datetime.now()
    sello = ahora.strftime("%Y%m%dT%H%M%S")
    archivados = {}
    if csv_p.exists():
        registro = leer_registro(csv_p)
        nota = {c: np.nan for c in COLUMNAS}
        nota.update(id="reinicio", fecha_creacion=ahora.strftime("%Y-%m-%dT%H:%M:%S"),
                    estado="archivada", motivo=f"reinicio del registro: {motivo}")
        registro = pd.concat([registro, pd.DataFrame([nota])], ignore_index=True)
        destino = archivo_reportes / f"versiones_lb_{sello}.csv"
        _guardar_registro(registro, destino)
        csv_p.unlink()
        archivados["registro"] = destino
    if carpeta_p.exists():
        archivo_datos.mkdir(parents=True, exist_ok=True)
        destino = archivo_datos / f"versiones_lb_{sello}"
        shutil.move(str(carpeta_p), str(destino))
        archivados["modelos"] = destino
    return archivados


def main(argv=None):
    parser = argparse.ArgumentParser(description="Registro de versiones de la línea base.")
    sub = parser.add_subparsers(dest="orden", required=True)
    p = sub.add_parser("proponer", help="evaluar una candidata con el periodo extendido")
    p.add_argument("--hasta", required=True, help="último día operativo (AAAA-MM-DD)")
    p.add_argument("--motivo", required=True)
    p.add_argument("--simular", action="store_true",
                   help="evaluar y mostrar la decisión sin escribir nada")
    r = sub.add_parser("reiniciar", help="archivar el registro para empezar con una v1 nueva")
    r.add_argument("--motivo", required=True)
    sub.add_parser("listar", help="mostrar el registro")
    args = parser.parse_args(argv)
    cfg = cargar_config()
    if args.orden == "proponer":
        r = proponer_actualizacion(cfg, args.hasta, args.motivo, simular=args.simular)
        pre = "[SIMULACIÓN, no se escribió nada] " if args.simular else ""
        print(f"{pre}Selección con los días hasta {args.hasta}: {r['modelo']}. "
              f"{r['explicacion']}")
        print(f"{pre}Matriz: {r['matriz_seleccion']}")
        print(f"{pre}Candidata {r['id']}: {r['decision']}. {r['razon']}")
        return r
    if args.orden == "reiniciar":
        r = reiniciar(cfg, args.motivo)
        print("Reinicio cancelado." if r is None else
              "Archivado: " + ", ".join(str(v) for v in r.values())
              + ". La siguiente ejecución del flujo creará una v1 nueva.")
        return r
    print(leer_registro(rutas(cfg)[0]).to_string(index=False))


if __name__ == "__main__":
    main()
