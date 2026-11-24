"""Paquete de entrega del modelo de línea base para el servidor (entrega/modelo-<id>/).

No reentrena nada: toma la versión del registro (reports/versiones_lb.csv y su artefacto
data/processed/versiones_lb/<id>.pkl) y los resultados del flujo con los datos del ensayo.

- ``modelo_json``: el modelo y las reglas como datos (JSON), para implementarlo en otro lenguaje.
- ``casos_ensayo``: por hora y por día, lo que produce el flujo con los datos del ensayo.
- ``casos_sinteticos``: tres casos cortos (hora con hueco, cambio de día operativo, festivo),
  calculados con las mismas funciones del flujo a partir de lecturas sintéticas.

Ejecutar ``uv run python -m oe3.entrega`` (escribe modelo_v1.json y casos_prueba_v1.csv; la
especificación en Markdown se escribe a mano a partir del código).
"""

import json

import holidays
import numpy as np
import pandas as pd

from oe3 import baseline, clean, enpi, features, registry, triggers
from oe3.config import RAIZ, cargar_config, ruta_datos
from oe3.extract import METER_ID
from oe3.features import TIPOS_DIA

CARPETA = RAIZ / "entrega" / "modelo-v1"
ORIGEN = {  # de dónde sale la entrega (ver git log; la v1 se creó a las 14:18:42 del 20 nov)
    "etiqueta": "analisis-v1.2",
    "commit": "d5195b5",
    "commit_entrenamiento": "cc73c7e",
    "commit_registro": "9fe6d06",
    # código con el que se regeneró este JSON (festivos.anio_hasta); se actualiza en cada
    # regeneración, en el commit que guarda el JSON nuevo
    "commit_regeneracion": "PENDIENTE",
}
COLUMNAS_CASOS = [
    "caso", "nivel", "ts_utc_inicio", "ts_local_inicio", "dia_operativo", "tipo_dia",
    "hora_local", "periodo", "medido_kwh", "cobertura", "reconstruida", "evento", "utilizable",
    "esperado_kwh", "desviacion_kwh", "desviacion_acumulada_kwh", "horas", "horas_utilizables",
    "completo", "energia_medida_kwh", "energia_esperada_kwh", "indice",
    "desviacion_utilizable_kwh", "estado_cusum", "s_superior_kwh", "s_inferior_kwh",
    "alarma_superior", "alarma_inferior", "lecturas",
]


# ------------------------------------------------------------------------------ modelo JSON


def festivos_del_analisis(dias, anio_hasta: int | None = None) -> list[dict]:
    """Festivos de Colombia que usa features.es_festivo: la biblioteca holidays (versión de
    uv.lock) del primer año de ``dias`` a ``anio_hasta`` (festivos.anio_hasta); sin
    ``anio_hasta``, los años presentes en ``dias``."""
    anios = features.anios_festivos([pd.Timestamp(d).date() for d in dias], anio_hasta)
    return [{"fecha": f.isoformat(), "nombre": n}
            for f, n in sorted(holidays.Colombia(years=anios).items())]


def modelo_json(cfg: dict, art: dict, fila: pd.Series, dias_datos, origen=None) -> dict:
    """Modelo y reglas de la versión ``art`` (artefacto) con su fila del registro."""
    origen = origen or ORIGEN
    if art["modelo_nombre"] != "M0":
        raise ValueError("La entrega solo describe M0 (tabla de 48 promedios).")
    perfil = art["modelo"].perfil
    tabla = {t: [float(perfil.loc[(h, t)]) for h in range(24)] for t in TIPOS_DIA}
    sc = art["sigma_cusum"]
    par = triggers.parametros_cusum(sc, cfg)
    d, q, s = cfg["disparadores"], cfg["calidad"], cfg["sitio"]
    anio_hasta = features.anio_hasta_festivos(cfg)
    festivos = festivos_del_analisis(dias_datos, anio_hasta)
    anios = sorted({pd.Timestamp(f["fecha"]).year for f in festivos})
    return {
        "formato": "oe3-modelo-linea-base", "version_formato": 1,
        "version": art["id"], "estado": fila["estado"], "tipo": art["modelo_nombre"],
        "formula": fila["formula"], "p": int(fila["p"]),
        "entrenamiento": {
            "inicio_dia_operativo": str(art["entrenamiento_inicio"]),
            "fin_dia_operativo": str(art["entrenamiento_fin"]),
            "horas_utilizables": int(art["horas_entrenamiento"]),
            "sha256_dataset": fila["sha256_dataset"],
        },
        "origen": {**origen, "registro": "reports/versiones_lb.csv",
                   "fecha_creacion": fila["fecha_creacion"],
                   "matriz_seleccion": fila["matriz_seleccion"]},
        "medidor": {
            "meter_id": METER_ID[s["medidor"]], "nombre": s["medidor"],
            "frontera": "tablero completo del sitio: suma de los conductores A y C (la fase B "
                        "está deshabilitada)",
            "conductores": s["conductores"],
            "contador_wh": [f"phase_{c}_total_active_energy_wh" for c in s["conductores"]],
            "potencia_w": [f"phase_{c}_active_power_w" for c in s["conductores"]],
            "corriente_a": [f"phase_{c}_current_a" for c in s["conductores"]],
            "intervalo_muestreo": "extra_values.sampling_interval_ms",
            "nota": "Los factores de corriente (A 1,02 y C 1,022) ya vienen aplicados por el "
                    "firmware: no se vuelven a aplicar.",
        },
        "tiempo": {
            "zona_horaria": s["zona_horaria"],
            "inicio_dia_operativo": s["inicio_dia_operativo"],
            "convencion_hora": "inicio",
            "detalle": "Cada valor horario corresponde al intervalo [h, h+1) y se identifica "
                       "por su hora de inicio; hora_local = hora de inicio en la zona horaria "
                       "(0 a 23).",
        },
        "tipo_dia": {
            "valores": list(TIPOS_DIA),
            "regla": "no_laborable si el día operativo es sábado, domingo o festivo de "
                     "Colombia; laborable en otro caso.",
            "fecha_que_define": "dia_operativo",
            "detalle_madrugada": "Las horas de 00:00 a 05:59 hora local pertenecen al día "
                                 "operativo anterior (fecha local de ts_local − 6 h) y toman su "
                                 "tipo: las 02:00 del sábado son del viernes (laborable).",
            "festivos": festivos,
            "festivos_cubren_hasta": f"{anios[-1]}-12-31",
            "fuente_festivos": f"biblioteca holidays {holidays.__version__} (fijada en "
                               f"uv.lock), Colombia, de {anios[0]} a {anios[-1]} "
                               "(festivos.anio_hasta de config.yaml)",
            "uso": "El servicio usa esta lista y ninguna otra fuente. La lista se amplía cada "
                   "año antes del 1 de enero.",
        },
        "energia_esperada_kwh": {
            "indice": "hora_local de inicio, 0 a 23",
            **tabla,
        },
        "calidad": {
            "cobertura_min_hora": q["cobertura_min_hora"],
            "distancia_max_frontera_min": q["distancia_max_frontera_min"],
            "potencia_max_kw": q["potencia_max_kw"],
            "margen_salto_wh": q["margen_salto_wh"],
            "factor_cobertura_intervalo": q["factor_cobertura_intervalo"],
            "corriente_max_sensor_a": q["corriente_max_sensor_a"],
            "frac_max_sobre_rango": q["frac_max_sobre_rango"],
            "acciones_de_evento_que_marcan": list(clean.ACCIONES_QUE_MARCAN),
        },
        "banda_horaria": {
            "sigma_horaria_kwh": art["sigma_horaria"],
            "umbral_sigma": cfg["linea_base"]["umbral_sigma"],
            "uso": "informativo (fuera_banda); no es un disparador",
        },
        "cusum": {
            "sigma_diaria_kwh": sc["sigma"], "sigma_registro_kwh": float(fila["sigma_kwh"]),
            "sigma_origen": sc["origen"], "n_desviaciones": sc["n_dias"],
            "desviaciones_usadas_kwh": sc["desviaciones"],
            "k_sigma": d["cusum_k_sigma"], "h_sigma": d["cusum_h_sigma"],
            "k_kwh": par["k"], "h_kwh": par["h"], "horas_min_dia": d["horas_min_dia"],
        },
        "metricas_fuera_de_muestra": {
            "cv_rmse_pct": float(fila["cv_rmse_fuera"]), "nmbe_pct": float(fila["nmbe_fuera"]),
            "origen": fila["fuera_origen"],
        },
        "metricas_dentro_de_muestra": {
            "cv_rmse_pct": float(fila["cv_rmse_muestra"]),
            "nmbe_pct": float(fila["nmbe_muestra"]), "r2": float(fila["r2_muestra"]),
        },
        "disparadores": {
            "ventana_dias": d["ventana_dias"], "cv_rmse_max_pct": d["cv_rmse_max_pct"],
            "nmbe_max_pct": d["nmbe_max_pct"],
            "revision_programada_dias": d["revision_programada_dias"],
            "fuera_rango": "desactivado (modelos.usar_clima = false)",
            "acciones": triggers.ACCIONES,
            "eventos_explicativos": list(triggers.EVENTOS_EXPLICATIVOS),
            "eventos_con_alerta": list(triggers.EVENTOS_CON_ALERTA),
        },
        "periodos": {
            "entrenamiento": [str(art["entrenamiento_inicio"]), str(art["entrenamiento_fin"])],
            "reporte_desde": str(pd.Timestamp(art["entrenamiento_fin"]).date()
                                 + pd.Timedelta(days=1)),
            "fin_datos_ensayo": str(cfg["datos"]["fin"]),
        },
        "valores_redondeados": {
            "sigma_diaria_kwh": round(sc["sigma"], 2), "k_kwh": round(par["k"], 2),
            "h_kwh": round(par["h"], 2), "cv_rmse_pct": round(float(fila["cv_rmse_fuera"]), 2),
            "nmbe_pct": round(float(fila["nmbe_fuera"]), 2),
        },
    }


# --------------------------------------------------------------------------- casos de prueba


def filas_horarias(lb: pd.DataFrame, caso: str) -> pd.DataFrame:
    """Filas por hora: medido, utilizable, esperado, desviación y desviación acumulada."""
    return pd.DataFrame({
        "caso": caso, "nivel": "hora",
        "ts_utc_inicio": [t.strftime("%Y-%m-%dT%H:%M:%SZ") for t in lb.index],
        "ts_local_inicio": [t.isoformat() for t in lb["ts_local"]],
        "dia_operativo": lb["dia_operativo"].astype(str).to_numpy(),
        "tipo_dia": lb["tipo_dia"].to_numpy(), "hora_local": lb["hora"].to_numpy(),
        "periodo": lb["periodo"].to_numpy(), "medido_kwh": lb["energia_kwh"].to_numpy(),
        "cobertura": lb["cobertura"].to_numpy(),
        "reconstruida": lb["reconstruida"].astype(bool).to_numpy(),
        "evento": lb["evento"].astype(bool).to_numpy(),
        "utilizable": lb["usar_entrenamiento"].astype(bool).to_numpy(),
        "esperado_kwh": lb["esperado_kwh"].to_numpy(),
        "desviacion_kwh": lb["desviacion_kwh"].to_numpy(),
        "desviacion_acumulada_kwh": lb["cusum_kwh"].to_numpy(),
    }).reindex(columns=COLUMNAS_CASOS)


def filas_diarias(tabla_enpi: pd.DataFrame, cusum: pd.DataFrame, caso: str) -> pd.DataFrame:
    """Filas por día operativo: EnPI y CUSUM tabular (vacío fuera del periodo de reporte)."""
    t = tabla_enpi.copy()
    cs = cusum.reindex(t.index)
    return pd.DataFrame({
        "caso": caso, "nivel": "dia", "dia_operativo": [str(d) for d in t.index],
        "periodo": t["periodo"].to_numpy(), "horas": t["horas"].to_numpy(),
        "horas_utilizables": (t["horas"] - t["horas_no_utilizables"]).to_numpy(),
        "completo": t["completo"].astype(bool).to_numpy(),
        "energia_medida_kwh": t["energia_medida_kwh"].to_numpy(),
        "energia_esperada_kwh": t["energia_esperada_kwh"].to_numpy(),
        "indice": t["indice"].to_numpy(), "desviacion_kwh": t["desviacion_kwh"].to_numpy(),
        "desviacion_utilizable_kwh": t["desviacion_utilizable_kwh"].to_numpy(),
        "desviacion_acumulada_kwh": t["desviacion_acumulada_kwh"].to_numpy(),
        "estado_cusum": cs["estado"].to_numpy(),
        "s_superior_kwh": cs["s_superior"].to_numpy(),
        "s_inferior_kwh": cs["s_inferior"].to_numpy(),
        "alarma_superior": cs["alarma_superior"].to_numpy(),
        "alarma_inferior": cs["alarma_inferior"].to_numpy(),
    }).reindex(columns=COLUMNAS_CASOS)


def casos_ensayo(lb: pd.DataFrame, cusum: pd.DataFrame, desde) -> pd.DataFrame:
    """Casos del ensayo desde el día operativo ``desde``: horas y días tal como los produce el
    flujo (baseline.aplicar, enpi.calcular_enpi y triggers.cusum_con_reinicios)."""
    tabla = enpi.calcular_enpi(lb)
    dias = pd.to_datetime(lb["dia_operativo"]) >= pd.Timestamp(desde)
    tabla = tabla[pd.to_datetime(tabla.index) >= pd.Timestamp(desde)]
    return pd.concat([filas_horarias(lb[dias.to_numpy()], "ensayo"),
                      filas_diarias(tabla, cusum, "ensayo")], ignore_index=True)


# Casos sintéticos: lecturas cada 60 s con potencia constante (A 3600 W y C 2400 W, 6 kWh por
# hora); los contadores suben 60 y 40 Wh por minuto desde 100 000 y 80 000 Wh. ``hueco`` es un
# intervalo [desde, hasta) UTC sin lecturas, en el que el contador sigue avanzando.
SINTETICOS = {
    "sintetico_hueco": {
        "inicio": "2026-12-01T14:00:00Z", "fin": "2026-12-01T17:00:00Z",
        "hueco": ("2026-12-01T15:30:00Z", "2026-12-01T16:20:00Z"),
        "nota": "martes laborable; sin lecturas de 15:30 a 16:19 UTC",
    },
    "sintetico_cambio_dia": {
        "inicio": "2026-12-05T09:00:00Z", "fin": "2026-12-05T13:00:00Z", "hueco": None,
        "nota": "sábado 5 dic de 04:00 a 08:00 hora local: 04:00 y 05:00 son del viernes 4 dic",
    },
    "sintetico_festivo": {
        "inicio": "2026-12-09T09:00:00Z", "fin": "2026-12-09T12:00:00Z", "hueco": None,
        "nota": "miércoles 9 dic de 04:00 a 07:00 hora local: 04:00 y 05:00 son del martes 8 "
                "dic, festivo",
    },
}
PA_W, PC_W, IA_A, IC_A = 3600.0, 2400.0, 30.0, 20.0
CONTADOR_A0, CONTADOR_C0, PASO_S = 100_000.0, 80_000.0, 60


def lecturas_sinteticas(definicion: dict) -> pd.DataFrame:
    """Lecturas en el formato canónico de extract.py para un caso de SINTETICOS."""
    t = pd.date_range(definicion["inicio"], definicion["fin"], freq=f"{PASO_S}s")
    if definicion["hueco"]:
        desde, hasta = (pd.Timestamp(x) for x in definicion["hueco"])
        t = t[(t < desde) | (t >= hasta)]
    minutos = np.asarray((t - t[0]) / pd.Timedelta(minutes=1), dtype=float)
    return pd.DataFrame({
        "meter_id": 1,
        "phase_a_total_active_energy_wh": CONTADOR_A0 + PA_W / 60 * minutos,
        "phase_c_total_active_energy_wh": CONTADOR_C0 + PC_W / 60 * minutos,
        "phase_a_active_power_w": PA_W, "phase_c_active_power_w": PC_W,
        "phase_a_current_a": IA_A, "phase_c_current_a": IC_A,
        "sampling_interval_ms": PASO_S * 1000.0,
    }, index=pd.DatetimeIndex(t, name="measured_at"))


def descripcion_lecturas(definicion: dict) -> str:
    texto = (f"cada {PASO_S} s de {definicion['inicio']} a {definicion['fin']} (ambos "
             "incluidos)")
    if definicion["hueco"]:
        texto += f", sin lecturas en [{definicion['hueco'][0]}, {definicion['hueco'][1]})"
    return (texto + f"; contador_a = {CONTADOR_A0:.0f} + {PA_W / 60:.0f} Wh/min y contador_c = "
            f"{CONTADOR_C0:.0f} + {PC_W / 60:.0f} Wh/min desde el inicio (el contador avanza "
            f"también en el hueco); potencia A {PA_W:.0f} W y C {PC_W:.0f} W; corriente A "
            f"{IA_A:.0f} A y C {IC_A:.0f} A; sampling_interval_ms {PASO_S * 1000:.0f}; sin "
            f"eventos. {definicion['nota']}")


def casos_sinteticos(cfg: dict, art: dict) -> pd.DataFrame:
    """Casos sintéticos con las funciones del flujo (depuración, calendario y línea base). Todas
    las horas se tratan como periodo de reporte, sin eventos."""
    vacio = pd.DataFrame(columns=["inicio_utc", "fin_utc", "tipo", "descripcion", "accion"])
    partes = []
    for caso, definicion in SINTETICOS.items():
        horario = clean.regularizar(lecturas_sinteticas(definicion), cfg)
        horario = clean.marcar_calidad(horario, vacio, cfg)
        horario = features.agregar_calendario(horario, cfg)
        horario["periodo"] = "reporte"
        lb = baseline.energia_esperada(art["modelo"], horario, cfg["linea_base"]["umbral_sigma"],
                                       art["sigma_horaria"])
        filas = filas_horarias(lb, caso)
        filas["lecturas"] = filas["lecturas"].astype(object)
        filas.loc[filas.index[0], "lecturas"] = descripcion_lecturas(definicion)
        partes.append(filas)
    return pd.concat(partes, ignore_index=True)


BOOLEANAS = ["reconstruida", "evento", "utilizable", "completo", "alarma_superior",
             "alarma_inferior"]
ENTERAS = ["hora_local", "horas", "horas_utilizables"]


def escribir_casos(casos: pd.DataFrame, ruta) -> None:
    """CSV legible desde cualquier lenguaje: booleanos como true/false, enteros sin decimales,
    reales con 6 decimales y vacío donde no aplica."""
    out = casos.copy()
    for col in BOOLEANAS:
        out[col] = out[col].map(lambda v: "" if pd.isna(v) else ("true" if v else "false"))
    for col in ENTERAS:
        out[col] = pd.to_numeric(out[col]).astype("Int64")
    out.to_csv(ruta, index=False, float_format="%.6f")


def leer_casos(ruta) -> pd.DataFrame:
    """Lee casos_prueba con los tipos de escribir_casos (booleanos con NA donde no aplica)."""
    c = pd.read_csv(ruta, dtype={"dia_operativo": str, "estado_cusum": str, "lecturas": str,
                                 **{col: str for col in BOOLEANAS}}, keep_default_na=False,
                    na_values={col: [""] for col in COLUMNAS_CASOS})
    for col in BOOLEANAS:
        c[col] = c[col].map({"true": True, "false": False}).astype("boolean")
    return c


# -------------------------------------------------------------------------------- ejecución


def main(carpeta=CARPETA):
    from oe3.clean import leer_eventos

    cfg = cargar_config()
    df = pd.read_parquet(ruta_datos(cfg, "procesados") / "dataset_horario.parquet")
    csv, _ = registry.rutas(cfg)
    reg = registry.leer_registro(csv)
    fila = reg[reg["estado"] == "vigente"].iloc[-1]
    art = registry.cargar_version(fila["id"], cfg)
    modelo = modelo_json(cfg, art, fila, df["dia_operativo"].unique())

    lb, _ = baseline.aplicar(df, cfg, art)
    cusum, _ = triggers.cusum_con_reinicios(lb, leer_eventos(), cfg, art["sigma_cusum"])
    desde = modelo["periodos"]["reporte_desde"]
    casos = pd.concat([casos_ensayo(lb, cusum, desde), casos_sinteticos(cfg, art)],
                      ignore_index=True)

    carpeta.mkdir(parents=True, exist_ok=True)
    (carpeta / f"modelo_{fila['id']}.json").write_text(
        json.dumps(modelo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    escribir_casos(casos, carpeta / f"casos_prueba_{fila['id']}.csv")
    r = modelo["valores_redondeados"]
    print(f"Entrega {fila['id']} en {carpeta}: sigma {r['sigma_diaria_kwh']} kWh, k "
          f"{r['k_kwh']}, h {r['h_kwh']}, CV(RMSE) {r['cv_rmse_pct']} %, NMBE {r['nmbe_pct']} %; "
          f"{len(casos)} filas de casos")
    return modelo, casos


if __name__ == "__main__":
    main()
