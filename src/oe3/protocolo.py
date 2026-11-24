"""Protocolo del análisis (T43): genera docs/protocolo.md.

El texto fijo está aquí y los valores se leen de config.yaml cada vez, para que el protocolo no
quede desactualizado. La tabla de parámetros incluye TODAS las claves de config.yaml: las que no
tienen una justificación registrada en JUSTIFICACIONES aparecen como "por justificar".

Estados: "justificado" (con fuente escrita: un documento del repositorio o una referencia de
REFERENCIAS), "tentativo" (evidencia parcial o valor provisional), "convención del protocolo"
(decisión de diseño declarada como tal, sin respaldo bibliográfico) y "por justificar".

Ejecutar ``uv run python -m oe3.protocolo``.
"""

from datetime import date

from oe3.config import RAIZ, cargar_config
from oe3.features import etiqueta_tipo_dia
from oe3.models import usar_clima

JUSTIFICADO, TENTATIVO, POR_JUSTIFICAR = "justificado", "tentativo", "por justificar"
CONVENCION = "convención del protocolo"
ESTADOS = (JUSTIFICADO, TENTATIVO, CONVENCION, POR_JUSTIFICAR)

# Fuentes citadas en las justificaciones (sección de referencias del protocolo).
REFERENCIAS = [
    ("ASHRAE (2014). Guideline 14-2014: Measurement of Energy, Demand, and Water Savings. "
     "ASHRAE. Criterios para modelos calibrados con datos horarios: NMBE dentro de ±10 % y "
     "CV(RMSE) ≤ 30 %. El anteproyecto cita la edición de 2023: verificar si los criterios "
     "cambiaron antes de citarla."),
    ("Montgomery, D. C. (2020). Introduction to Statistical Quality Control (8.ª ed.). Wiley. "
     "CUSUM tabular con k = 0,5σ y h = 4σ o 5σ para detectar un cambio de 1σ (con h = 5σ, "
     "ARL₀ ≈ 465 y ≈ 10 observaciones para un cambio de 1σ, con observaciones independientes); "
     "límites de control de 3σ de Shewhart."),
    ("Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (2.ª ed.). "
     "Lawrence Erlbaum. Potencia estadística convencional de 0,80."),
    ("UPME (2023). Anexo de la Circular 088 de 2023: metodología para la línea base de consumo "
     "y el ahorro estimado. Ajuste y actualización de la línea base (numeral 7.8); "
     "significancia de las variables relevantes."),
    ("ISO 50006:2014. Sistemas de gestión de la energía — Medición del desempeño energético "
     "utilizando líneas base de energía (LBE) e indicadores de desempeño energético (IDE). "
     "Versión consultada: NCh-ISO 50006:2015 (adopción chilena). El anteproyecto cita la "
     "edición de 2023."),
    ("ISO 50001:2018. Sistemas de gestión de la energía — Requisitos con orientación para su "
     "uso."),
]

# Decisión de la sesión 12: la línea base excluye el clima (modelos.usar_clima = false). Texto
# fijo con su evidencia y fuente; la evidencia se sigue recalculando en reports/variables.md.
DECISION_CLIMA = {
    "evidencia": [
        ("**Periodo 7–17 nov de 2026** (11 días operativos, exportación del 19 nov, 6 pliegues de "
         "validación; `reports/variables.md` y `reports/matriz_modelos.md`): en los residuos de "
         "M0, temp_c da +0,20 kWh/°C con IC95 de OLS de −0,20 a +0,59 (p OLS = 0,328; p HAC = "
         "0,417; n = 103 horas de la ventana); la hora explica el 63 % de la varianza de la "
         "temperatura (R² = 0,63), así que su efecto se confunde con el perfil horario."),
        ("punto_rocio_c, en el mismo periodo: +0,32 kWh/°C, p OLS = 0,062 y p HAC = 0,036. Es "
         "significativa con HAC pero no con OLS, así que **no cumple la regla, que exige "
         "ambas**."),
        ("MC (OLS con hora × tipo de día y clima dentro de la ventana; se llamaba M1 antes de "
         "la sesión 13) no supera a M0 fuera de muestra: CV(RMSE) medio de prueba 22,14 % "
         "frente a 21,22 % de M0 (NMBE 2,89 % frente a 1,21 %), con los mismos 6 pliegues "
         "(evaluación con clima sobre el mismo dataset; MC no está en la matriz del flujo y se "
         "reproduce con `evaluate.evaluar(..., modelos={\"M0\": ..., \"MC\": ...})`)."),
        ("**El punto de rocío quedó cerca del umbral** (p OLS = 0,062 frente a α = 0,05): la "
         "decisión debe revisarse si se amplía el periodo de datos; el flujo avisa en "
         "`reports/variables.md` y en la selección del modelo si el clima resulta "
         "significativo."),
        ("Antecedente, pre-análisis del 13 nov de 2026 (8 días operativos): temp_c +0,26 kWh/°C, "
         "IC95 de OLS de −0,02 a +0,55, p OLS = 0,067, p HAC = 0,002 (n = 61); punto_rocio_c "
         "p OLS = 0,482; R² de la hora sobre la temperatura = 0,62."),
    ],
    "criterio": ("ISO 50006 y el Anexo de la Circular 088 de 2023 piden incluir en la línea base "
                 "solo las variables relevantes con significancia estadística: las variables "
                 "que no son significativas se excluyen. Con α = {alfa}, ninguna variable "
                 "climática es significativa con OLS y con HAC a la vez, y el modelo con clima "
                 "no mejora la predicción fuera de muestra."),
    "limitacion": ("La línea base vale para las condiciones climáticas de noviembre y diciembre "
                   "de 2026, las del periodo de datos. Un cambio climático sostenido (por "
                   "ejemplo, de temporada) no se modela: aparecería como un sesgo en el CUSUM y "
                   "se investigaría como cualquier episodio; si se confirma, es un motivo de "
                   "actualización con clima (modelos.usar_clima = true)."),
}


def _seccion_decision_clima(cfg: dict) -> list[str]:
    """Decisión documentada sobre el clima (solo con modelos.usar_clima = false)."""
    if usar_clima(cfg):
        return []
    return [
        "",
        "### Decisión: la línea base excluye el clima (`modelos.usar_clima = false`)",
        "",
        ("temp_c y punto_rocio_c no entran a la línea base: los candidatos M0, M1 y M2 usan "
         "solo calendario y horario (hora, tipo_dia, dia_semana, ventana_aires); MC, el modelo "
         "con clima, queda fuera de la selección. El código del clima se conserva: el análisis exploratorio sigue "
         "calculando su identificabilidad y su significancia como evidencia de esta decisión "
         "(`reports/variables.md`), y la decisión se revierte con `modelos.usar_clima: true`."),
        "",
        "**Evidencia:**",
        "",
        *[f"- {e}" for e in DECISION_CLIMA["evidencia"]],
        "",
        "**Criterio aplicado:** " + DECISION_CLIMA["criterio"].format(
            alfa=cfg["exploratorio"]["alfa"]),
        "",
        ("**Consecuencias:** sin control del rango de aplicabilidad del clima "
         "(`fuera_de_rango`) ni disparador «fuera de rango del clima»; el flujo no necesita una "
         "descarga de clima nueva (si falta, solo la evidencia exploratoria queda incompleta)."),
        "",
        "**Limitación:** " + DECISION_CLIMA["limitacion"],
    ]


# clave → (estado, justificación con su fuente). Solo justificaciones escritas en el
# repositorio (docs/, reports/, README.md, CLAUDE.md, data/raw/MANIFEST.csv); si no la hay, la
# clave no va aquí y queda "por justificar".
HORARIO_SEDE = "Horario declarado por la sede; aproximado, encendido y apagado manuales sin horas fijas."

JUSTIFICACIONES = {
    "proyecto.nombre": (JUSTIFICADO, "Identificador del repositorio (README.md)."),
    "proyecto.semilla": (JUSTIFICADO, ("Reproducibilidad: semilla fija en todo lo aleatorio "
                         "(README.md, Convenciones). El valor es convencional.")),
    "sitio.medidor": (JUSTIFICADO, "Medidor del tablero completo (CLAUDE.md, Datos)."),
    "sitio.zona_horaria": (JUSTIFICADO, ("Hora local del sitio; datos en UTC con una sola "
                           "conversión (CLAUDE.md, Convenciones).")),
    "sitio.inicio_dia_operativo": (JUSTIFICADO, ("La madrugada pertenece al día en que empezó la "
                                   "noche (CLAUDE.md; docs/procedimiento_depuracion.md, regla 12).")),
    "sitio.conductores": (JUSTIFICADO, ("El tablero tiene dos conductores, A y C; la fase B está "
                          "deshabilitada (CLAUDE.md, Datos).")),
    "sitio.latitud": (JUSTIFICADO, ("Coordenadas del sitio; el punto de malla de Open-Meteo queda "
                      "a ~3,5 km (data/raw/MANIFEST.csv).")),
    "sitio.longitud": (JUSTIFICADO, "Ídem."),
    "datos.crudos": (JUSTIFICADO, "Estructura del repositorio (README.md)."),
    "datos.procesados": (JUSTIFICADO, "Estructura del repositorio (README.md)."),
    "datos.externos": (JUSTIFICADO, "Estructura del repositorio (README.md)."),
    "datos.inicio": (JUSTIFICADO, ("Primer día operativo completo: el 6 nov tiene 12 horas "
                     "(reports/calidad_dataset.md).")),
    "datos.fin": (JUSTIFICADO, ("Último día operativo completo de la exportación del 20 nov "
                  "(T42), que llega al 20 nov 11:33 hora local; el análisis final se adelantó al "
                  "20 nov (docs/ensayo_21nov.md). Las horas posteriores quedan fuera del reporte.")),
    "datos.resolucion": (JUSTIFICADO, "Rejilla horaria (docs/procedimiento_depuracion.md, regla 7)."),
    # sesión 15: la sede confirmó el horario declarado (aproximado, encendido y apagado manuales)
    "horario.laborable.noche": (JUSTIFICADO, HORARIO_SEDE),
    "horario.laborable.mediodia": (JUSTIFICADO, HORARIO_SEDE),
    "horario.no_laborable.noche": (JUSTIFICADO, HORARIO_SEDE),
    "horario.no_laborable.mediodia": (JUSTIFICADO, HORARIO_SEDE),
    "calidad.cobertura_min_hora": (JUSTIFICADO, ("Sensibilidad y justificación en "
                                   "reports/umbrales_calidad.md.")),
    "calidad.corriente_max_sensor_a": (JUSTIFICADO, ("Rango del PZEM-004T (CLAUDE.md; "
                                       "docs/diccionario_datos.md).")),
    "calidad.frac_max_sobre_rango": (JUSTIFICADO, ("Excluir las horas saturadas dejaría la línea "
                                     "base sin el mediodía laborable (docs/diccionario_datos.md, "
                                     "limitación).")),
    "calidad.potencia_max_kw": (TENTATIVO, ("Tope por encima de la máxima observada (22,2 kW, "
                                "config.yaml); no hay un dato de capacidad del tablero que lo "
                                "respalde.")),
    "calidad.margen_salto_wh": (TENTATIVO, ("Resolución del contador (1 Wh por conductor) y desfase "
                                "de marcas (config.yaml); sin análisis de sensibilidad.")),
    "calidad.hampel_k": (JUSTIFICADO, ("Valor habitual del filtro de Hampel; con la variante usada, "
                         "0,4 % de falsas alarmas simuladas (docs/procedimiento_depuracion.md, "
                         "regla 13, y docstring de clean.marcar_atipicos).")),
    "calidad.hampel_n_min": (JUSTIFICADO, ("Con 4 horas por grupo se detecta un pico de 5 σ el 84 % "
                             "de las veces en simulación (docstring de clean.marcar_atipicos).")),
    "calidad.excluir_atipicos": (JUSTIFICADO, ("Puede haber picos reales; los atípicos encontrados "
                                 "caen en transiciones del horario (reports/calidad_dataset.md).")),
    "validacion.esquema": (JUSTIFICADO, ("Series temporales: cada pliegue entrena solo con días "
                           "anteriores al de prueba (reports/matriz_modelos.md).")),
    "modelos.usar_clima": (JUSTIFICADO, ("Decisión del pre-análisis: el clima no es "
                           "significativo con OLS y HAC y MC no supera a M0 fuera de muestra; "
                           "se excluye según ISO 50006 y el Anexo de la Circular 088 de 2023 "
                           "(sección 3 de este protocolo; reports/variables.md).")),
    "seleccion.orden_complejidad": (JUSTIFICADO, ("M2 no tiene un número de parámetros comparable; "
                                    "el orden reemplaza a p (reports/seleccion_modelo.md).")),
    "seleccion.regla_clima.exigir_significancia": (JUSTIFICADO, ("Criterio de significancia de "
                                                   "ISO 50006 y del Anexo de la Circular 088 de "
                                                   "2023 (reports/variables.md, "
                                                   "reports/seleccion_modelo.md).")),
    "seleccion.regla_clima.modelos_con_clima": (JUSTIFICADO, ("M2 es el único candidato que "
                                                "puede usar clima (con modelos.usar_clima = "
                                                "true); M0 y M1 nunca lo usan y MC está siempre "
                                                "fuera de la selección (sección 4).")),
    "linea_base.entrenamiento_inicio": (JUSTIFICADO, ("Igual a datos.inicio, primer día completo "
                                        "(reports/calidad_dataset.md).")),
    "linea_base.entrenamiento_fin": (JUSTIFICADO, "Fijado al congelar el protocolo; 6 pliegues."),
    "linea_base.umbral_sigma": (JUSTIFICADO, ("Límites de control de 3σ de Shewhart (Montgomery, "
                                "2020). Los residuos horarios están autocorrelacionados, así que la "
                                "banda es una señal de revisión y no una prueba estadística.")),
    "disparadores.cusum_k_sigma": (JUSTIFICADO, ("CUSUM tabular con k = 0,5σ, recomendado para "
                                   "detectar un cambio de 1σ (Montgomery, 2020). Se aplica a la "
                                   "desviación diaria para reducir la autocorrelación; la prueba de "
                                   "detección (reports/deteccion.csv) verifica su desempeño con "
                                   "los residuos reales.")),
    "disparadores.cusum_h_sigma": (JUSTIFICADO, ("h = 5σ con k = 0,5σ: ARL₀ ≈ 465 observaciones "
                                   "sin cambio y ≈ 10 para un cambio de 1σ, con observaciones "
                                   "independientes (Montgomery, 2020).")),
    "disparadores.cv_rmse_max_pct": (JUSTIFICADO, ("Criterio de ASHRAE Guideline 14 para modelos "
                                     "calibrados con datos horarios: CV(RMSE) ≤ 30 % (ASHRAE, "
                                     "2014).")),
    "disparadores.nmbe_max_pct": (JUSTIFICADO, ("Criterio de ASHRAE Guideline 14 para datos "
                                  "horarios: NMBE dentro de ±10 % (ASHRAE, 2014).")),
    "potencia.potencia_estadistica": (JUSTIFICADO, ("Potencia convencional de 0,80 (Cohen, "
                                      "1988).")),
    "potencia.fecha_corte": (JUSTIFICADO, ("Último día operativo del análisis final del OE3 "
                             "(20 nov 2026; docs/ensayo_21nov.md): los días disponibles son los "
                             "reales, no una proyección.")),
    # Convenciones del protocolo: decisiones de diseño, declaradas como tales.
    "calidad.distancia_max_frontera_min": (CONVENCION, ("Decisión de diseño: si no hay lectura a "
                                           "menos de 5 min de una frontera horaria, la energía de "
                                           "la hora se marca como reconstruida (T10).")),
    "calidad.factor_cobertura_intervalo": (CONVENCION, ("Decisión de diseño: cada lectura cubre "
                                           "hasta 1,5 veces su intervalo de muestreo al calcular "
                                           "la cobertura de la hora (T11).")),
    "suficiencia.obs_min_por_franja": (CONVENCION, ("Decisión de diseño: mínimo de observaciones "
                                       "por franja para pasar de hora × tipo de día a hora de la "
                                       "semana; igual a calidad.hampel_n_min.")),
    "validacion.ventana_inicial_dias": (CONVENCION, ("Decisión de diseño: con el entrenamiento "
                                        "del ensayo (11 días) deja 6 pliegues, por encima de "
                                        "disparadores.pliegues_min_sigma, y el primer "
                                        "entrenamiento ya contiene los dos tipos de día "
                                        "(sábado y domingo, y tres laborables).")),
    "validacion.horizonte_dias": (CONVENCION, ("Decisión de diseño: el sistema evalúa el "
                                  "desempeño día a día (día operativo).")),
    "seleccion.tolerancia_cvrmse_pp": (CONVENCION, ("Decisión de diseño (parsimonia): un modelo "
                                       "más complejo solo se prefiere si mejora el CV(RMSE) de "
                                       "prueba en más de 2 puntos.")),
    "disparadores.ventana_dias": (CONVENCION, ("Decisión de diseño: un ciclo semanal completo "
                                  "para la verificación móvil del ajuste.")),
    "disparadores.frac_fuera_rango_max": (CONVENCION, ("Decisión de diseño: fracción de horas "
                                          "del reporte fuera del rango de aplicabilidad que "
                                          "dispara la revisión.")),
    "disparadores.revision_programada_dias": (CONVENCION, ("Decisión de diseño: dos ciclos "
                                              "semanales completos de datos utilizables.")),
    "disparadores.pliegues_min_sigma": (CONVENCION, ("Decisión de diseño: pliegues mínimos para "
                                        "estimar σ fuera de muestra; con menos, σ sale del "
                                        "entrenamiento y el informe avisa que está subestimada.")),
    "deteccion.magnitudes_pct": (CONVENCION, ("Decisión de diseño: escalones simulados de 5, 10 y "
                                 "20 % de la energía diaria media del entrenamiento (T39).")),
    "deteccion.dia_escalon": (CONVENCION, "Decisión de diseño de la simulación (T39)."),
    "deteccion.dias_simulados": (CONVENCION, ("Decisión de diseño: dos semanas simuladas, igual "
                                 "que la revisión programada (T39).")),
    "deteccion.repeticiones": (CONVENCION, ("Decisión de diseño: repeticiones del remuestreo "
                               "(T39), con semilla fija.")),
    "exploratorio.percentil_carga_base": (CONVENCION, ("Decisión de diseño: la carga base es el "
                                          "percentil 5 de la potencia media horaria del día, "
                                          "menos sensible que el mínimo a una hora anómala.")),
    "exploratorio.r2_max_identificable": (CONVENCION, ("Decisión de diseño: si la hora explica "
                                          "más del 80 % de la temperatura, sus efectos no se "
                                          "separan con los datos disponibles.")),
    "disparadores.horas_min_dia": (JUSTIFICADO, "Justificación en reports/umbrales_calidad.md."),
    "exploratorio.alfa": (JUSTIFICADO, ("Criterio de significancia de ISO 50006 y del Anexo de la "
                          "Circular 088 de 2023 (reports/variables.md).")),
    "clima.fuente": (JUSTIFICADO, ("Descargas de Open-Meteo registradas en data/raw/MANIFEST.csv "
                     "(T07).")),
    "clima.zona_horaria_descarga": (JUSTIFICADO, ("Mismo formato que la descarga manual; los datos "
                                    "se guardan en UTC (docs/procedimiento_depuracion.md, regla 14).")),
    "clima.inicio": (JUSTIFICADO, ("Primer día con datos del medidor, 6 nov "
                     "(reports/calidad_dataset.md).")),
    "festivos.anio_hasta": (CONVENCION, ("Último año de la lista de festivos de Colombia "
                            "(holidays, versión de uv.lock) que usan el tipo de día y la entrega "
                            "al servidor; se amplía cada año antes del 1 de enero "
                            "(entrega/modelo-v1/especificacion_v1.md).")),
    "clima.variables": (JUSTIFICADO, ("Las cuatro variables de la descarga manual; solo temp_c y "
                        "punto_rocio_c son candidatas (reports/variables.md).")),
}


def aplanar(cfg: dict, prefijo: str = "") -> dict:
    """{"a.b.c": valor} con todas las hojas de config.yaml (las listas son valores)."""
    plano = {}
    for k, v in cfg.items():
        clave = f"{prefijo}{k}"
        if isinstance(v, dict):
            plano.update(aplanar(v, clave + "."))
        else:
            plano[clave] = v
    return plano


def tabla_parametros(cfg: dict) -> list[dict]:
    filas = []
    for clave, valor in aplanar(cfg).items():
        estado, justif = JUSTIFICACIONES.get(clave, (POR_JUSTIFICAR, "—"))
        filas.append({"clave": clave, "valor": valor, "estado": estado, "justificacion": justif})
    return filas


def _v(valor) -> str:
    if isinstance(valor, list):
        return "[" + ", ".join(str(x) for x in valor) + "]"
    return str(valor)


def generar(cfg: dict) -> str:
    """Texto del protocolo en Markdown."""
    s, d, c, h = cfg["sitio"], cfg["datos"], cfg["calidad"], cfg["horario"]
    v, sel, lb, dp = cfg["validacion"], cfg["seleccion"], cfg["linea_base"], cfg["disparadores"]
    ex, su = cfg["exploratorio"], cfg["suficiencia"]
    con_clima = usar_clima(cfg)
    filas = tabla_parametros(cfg)
    por_justificar = [f["clave"] for f in filas if f["estado"] == POR_JUSTIFICAR]
    fin_sel = min(x for x in (d.get("fin"), lb.get("entrenamiento_fin")) if x is not None)
    franjas = "; ".join(f"{etiqueta_tipo_dia(t, corta=True).lower()}: "
                        f"{', '.join(f'{a}–{b}' for a, b in fr.values())}"
                        for t, fr in h.items())

    lineas = [
        "# Protocolo del análisis (T43)",
        "",
        ("Generado por `uv run python -m oe3.protocolo` a partir de `config.yaml` "
        f"({date.today():%Y-%m-%d}). No editar a mano: los valores se actualizan solos."),
        "",
        "## 1. Objetivo y frontera",
        "",
        ("Construir y mantener una línea base dinámica del consumo eléctrico y calcular indicadores "
        "de desempeño energético (EnPI), con un procedimiento reproducible e integrado a Armstrong "
        "Platform, según ISO 50006, ASHRAE Guideline 14 y el Anexo de la Circular 088 de 2023."),
        "",
        (f"**Frontera:** el tablero completo del sitio medido por {s['medidor']}, con "
        f"{len(s['conductores'])} conductores ({', '.join(c_.upper() for c_ in s['conductores'])}); "
        "la fase B está deshabilitada. El uso significativo son los aires acondicionados de "
        "24 000 BTU/h a 220 V (cinco de habitaciones con horario y uno de gimnasio esporádico)."),
        "",
        "## 2. Datos y depuración",
        "",
        (f"Datos guardados en UTC; conversión a {s['zona_horaria']} en un solo lugar. Día "
        f"operativo desde las {s['inicio_dia_operativo']}. Periodo de análisis: {d['inicio']} a "
        f"{d['fin']}; resolución {d['resolucion']}. Los crudos no se modifican y se registran con "
        "su sha256 en `data/raw/MANIFEST.csv`. Las reglas de depuración, su orden, su justificación "
        "y sus parámetros están en `docs/procedimiento_depuracion.md`; las columnas, en "
        "`docs/diccionario_datos.md`."),
        "",
        f"Una hora es utilizable si no tiene evento, no está reconstruida, su cobertura es "
        f"≥ {c['cobertura_min_hora']} y su fracción de lecturas saturadas es "
        f"≤ {c['frac_max_sobre_rango']}"
        + (", y no es atípica." if c.get("excluir_atipicos") else
           "; los atípicos son informativos.")
        + f" Un día es válido con ≥ {dp['horas_min_dia']} horas utilizables.",
        "",
        "## 3. Variables candidatas y regla de inclusión",
        "",
        ("Calendario: hora local, tipo de día (laborable o no laborable = sábado, domingo y "
        "festivos de "
        "Colombia, evaluado sobre el día operativo), día de la semana del día operativo (un "
        f"festivo cuenta como domingo) y ventana de los aires ({franjas}). Clima: "
        "temp_c y punto_rocio_c (Open-Meteo, valor de la hora = promedio de h y h+1). La evidencia "
        "y la decisión de cada variable están en `reports/variables.md`."),
        "",
        "**Regla de inclusión del clima:** "
        + ("un modelo con clima (" + ", ".join(sel["regla_clima"]["modelos_con_clima"]) + ") solo "
           "es candidato si temp_c o punto_rocio_c son significativas en la regresión de los "
           "residuos de M0 sobre el clima descontado del calendario, con OLS y con errores "
           f"robustos a la autocorrelación (HAC), α = {ex['alfa']}, y si no empeora fuera de "
           f"muestra más de {sel['tolerancia_cvrmse_pp']} puntos de CV(RMSE) frente al mejor "
           "modelo sin clima." if sel.get("regla_clima", {}).get("exigir_significancia") else
           "no se exige significancia.")
        + ("" if con_clima else " No se aplica: la línea base excluye el clima (ver la "
           "decisión)."),
        *_seccion_decision_clima(cfg),
        "",
        "## 4. Modelos candidatos y entradas permitidas",
        "",
        ("Solo entradas exógenas (calendario, horario establecido"
         + (" y clima" if con_clima else "; el clima está excluido") + "): **nada de rezagos "
         "del consumo ni variables eléctricas del mismo medidor**."),
        "",
        "- **M0:** promedio de la energía horaria por hora × tipo de día.",
        ("- **M1:** mínimos cuadrados con un nivel por hora × tipo de día más un efecto "
         "constante por día de la semana, con suma cero dentro de cada tipo de día; un día de "
         "la semana sin datos en el entrenamiento recibe efecto 0 (el promedio de su tipo). "
         "p = 48 + (días de la semana presentes − tipos de día presentes)."),
        ("- **M2:** gradient boosting (HistGradientBoostingRegressor) con hora, día de la "
         "semana (categóricas) y ventana de los aires"
         + (", más temp_c y punto_rocio_c" if con_clima else ", sin clima")
         + "; hiperparámetros elegidos en una rejilla pequeña validando con el último día del "
        f"entrenamiento de cada pliegue, nunca con el día de prueba; semilla "
        f"{cfg['proyecto']['semilla']}."),
        "",
        ("Una combinación hora × tipo de día no vista en el entrenamiento queda sin predicción "
        "(no se rellena) y se cuenta."),
        "",
        ("**Fuera de la selección:** MC, OLS con hora × tipo de día y temp_c y punto_rocio_c "
         "solo dentro de la ventana de los aires (el M1 anterior a la sesión 13). Solo se usa "
         "para reproducir la evaluación del clima."),
        "",
        "## 5. Validación y suficiencia",
        "",
        (f"Validación por origen móvil ({v['esquema']}) por día operativo: entrenamiento con todos "
        f"los días anteriores (al menos {v['ventana_inicial_dias']}), prueba con los "
        f"{v['horizonte_dias']} días siguientes; solo horas utilizables. **La validación, la "
        "suficiencia, la regla del clima, la selección del modelo y la σ del CUSUM usan solo los "
        f"días hasta {fin_sel}** (el menor entre `datos.fin` y "
        "`linea_base.entrenamiento_fin`): los días del periodo de reporte no intervienen. "
        "Suficiencia "
        "(`reports/suficiencia.md`): días utilizables por tipo, completitud, pliegues posibles, "
        "cobertura del rango de temperatura y franjas con al menos "
        f"{su['obs_min_por_franja']} observaciones (para pasar de hora × tipo de día a hora de la "
        "semana). Sin pliegues, solo M0 es defendible."),
        "",
        "## 6. Métricas y convenciones",
        "",
        ("- CV(RMSE) y NMBE según ASHRAE Guideline 14, en %, con **n − p** en el denominador (p = 0 "
        "fuera de muestra; en M2, sin corrección por p dentro de la muestra, indicado en la "
        "matriz)."),
        "- **NMBE positivo = el modelo subestima** (observado mayor que esperado).",
        ("- Residuos: rho1, Durbin-Watson, Ljung-Box (24 rezagos) y n efectivo = "
        "n(1 − ρ₁)/(1 + ρ₁). Con huecos, las sumas de pares se escalan por (n − k)/(pares "
        "válidos), **corrección de ρ₁ y DW por huecos**; sin huecos son las fórmulas habituales."),
        "",
        "## 7. Regla de selección",
        "",
        ("Entre los modelos con pliegues válidos (y que cumplen la regla del clima), el más simple "
        f"según {' < '.join(sel['orden_complejidad'])} cuyo CV(RMSE) medio de prueba no supere al "
        f"mejor en más de {sel['tolerancia_cvrmse_pp']} puntos. Sin pliegues válidos, "
        f"{sel['orden_complejidad'][0]}."),
        "",
        "## 8. Línea base, CUSUM, episodios y EnPI",
        "",
        (f"- **Periodos:** la primera versión entrena con los días {lb['entrenamiento_inicio']} a "
        f"{lb['entrenamiento_fin']}; el reporte empieza el día operativo siguiente; los días "
        "anteriores son \"previo\"."),
        (f"- **Banda:** |desviación horaria| > {lb['umbral_sigma']} × desviación estándar de los "
        "residuos de entrenamiento."),
        (f"- **CUSUM diario:** tabular de dos lados sobre la desviación diaria de las horas "
        f"utilizables, solo días con ≥ {dp['horas_min_dia']} horas; k = {dp['cusum_k_sigma']} σ, "
        f"h = {dp['cusum_h_sigma']} σ, con σ de las desviaciones diarias fuera de muestra de los "
        f"pliegues si hay ≥ {dp['pliegues_min_sigma']} pliegues (si no, del entrenamiento, "
        "subestimada, y el informe lo avisa)."),
        ("- **Episodios:** días consecutivos en alarma del mismo lado; una alerta por episodio; "
        "abierto hasta que un evento factor_estatico, cambio_operativo o explicacion de "
        "`eventos.csv` cubra sus fechas. El CUSUM vuelve a 0 desde ese evento o al aceptar una "
        "versión nueva."),
        ("- **EnPI diario:** energía medida y esperada en las horas con predicción, índice "
        "observado/esperado y desviación acumulada con la misma regla que el CUSUM; un día es "
        "completo si tiene 24 horas utilizables con predicción."),
        "",
        "## 9. Disparadores y acciones (Anexo de la Circular 088 de 2023)",
        "",
        "| disparador | criterio | acción |",
        "|---|---|---|",
        "| sesgo sostenido | episodio del CUSUM | investigar causa |",
        (f"| pérdida de ajuste | CV(RMSE) > {dp['cv_rmse_max_pct']} % o |NMBE| > "
        f"{dp['nmbe_max_pct']} % en los últimos {dp['ventana_dias']} días | revisar datos |"),
        (f"| fuera de rango del clima | > {dp['frac_fuera_rango_max']:.0%} de horas del reporte "
        "fuera del 90–110 % del rango de entrenamiento | actualización |" if con_clima else
         "| fuera de rango del clima | desactivado: la línea base no usa clima | — |"),
        "| factor estático | evento factor_estatico (cambio permanente) | actualización |",
        "| cambio operativo | evento cambio_operativo (cambio temporal) | ajuste |",
        (f"| revisión programada | cada {dp['revision_programada_dias']} días de datos utilizables "
        "| actualización (evaluar una candidata) |"),
        "",
        ("**Ajuste:** cambio temporal u operativo dentro de la frontera. **Actualización:** nueva "
        "línea base por un cambio permanente de infraestructura, uso u ocupación, o de la forma "
        "de medición. **Ninguna alerta reentrena el modelo por sí sola.**"),
        "",
        "## 10. Registro de versiones y regla de reemplazo",
        "",
        ("`reports/versiones_lb.csv` registra cada versión (modelo, periodo, sha256 del dataset, "
        "métricas, σ y su origen, estado, motivo y la matriz con la que se eligió el modelo). "
        "El flujo predice con la versión vigente sin reentrenar. Cada matriz de modelos guarda "
        "sus metadatos (fin del periodo de selección, modelos habilitados, usar_clima, ventana "
        "inicial, horizonte, huella del dataset y commit); si no coinciden con la configuración "
        "y el dataset actuales, o faltan, el flujo se detiene con un error. Una candidata "
        "(`uv run python -m oe3.registry proponer --hasta AAAA-MM-DD --motivo \"...\"`) repite "
        "la validación por origen móvil de M0, M1 y M2 con los días hasta esa fecha (misma "
        "ventana inicial y misma rejilla de M2), elige el modelo con esa matriz (guardada como "
        "`reports/matriz_modelos_hasta_<fecha>.csv`, sin tocar `reports/matriz_modelos.csv`), "
        "se entrena con el periodo extendido y se acepta solo si (1) su "
        "CV(RMSE) fuera de muestra en los días añadidos (origen móvil) no es peor que el de la "
        "vigente y (2) esos días no tienen episodios abiertos. `--simular` evalúa sin escribir; "
        "`reiniciar` archiva el registro."),
        "",
        "## 11. Limitaciones conocidas",
        "",
        (f"- **Saturación del PZEM-004T** por encima de {c['corriente_max_sensor_a']} A al mediodía "
        "laborable: subestima la corriente ~1–3 % (hasta ~11 % en el pico) frente al canal C del "
        "SHELLY-001; esas horas se usan (marca informativa)."),
        "- **Clima de modelo**, no medido: punto de malla de Open-Meteo a ~3,5 km del sitio.",
        ("- **Horario de los aires aproximado:** las franjas de `horario.*` son las declaradas "
        "por la sede; el encendido y el apagado son manuales y sin horas fijas, aunque la "
        "duración de las franjas es parecida entre días. M0 y M1 no usan la franja nominal: su "
        "perfil por hora y tipo de día toma de los datos el horario típico; con el clima "
        "excluido (`modelos.usar_clima: false`), solo M2 usa `ventana_aires`. Un corrimiento ocasional deja residuos en las horas de transición, "
        "donde caen los atípicos (reports/calidad_dataset.md), y aumenta la dispersión. Un "
        "corrimiento sostenido es un cambio de operación: aparece como desviación en el CUSUM y "
        "se trata con los disparadores."),
        ("- **Ventana de noviembre y diciembre sin cambio de temporada:** la línea base no cubre "
        "otras condiciones climáticas; el rango de aplicabilidad lo marca."
         if con_clima else
         "- **Línea base sin clima, válida para noviembre y diciembre de 2026:** un cambio "
         "climático sostenido aparecería como sesgo en el CUSUM (ver la decisión de la "
         "sección 3)."),
        ("- **Sigma estimada con pocos días:** mientras haya menos de "
        f"{dp['pliegues_min_sigma']} pliegues, σ sale del entrenamiento y está subestimada; la "
        "prueba de detección es optimista."),
        ("- El ciclo semanal tiene pocas repeticiones (1 o 2 por día de la semana): el perfil "
        "horario se estima por laborable o no laborable, y el día de la semana entra solo como un "
        "efecto constante por día en M1 (suma cero dentro de cada tipo) y como entrada de M2; "
        "con tan pocos días esos efectos son poco estables."),
        "",
        "## 12. Resultado frente a prueba del flujo",
        "",
        ("**Es un resultado** una ejecución de `uv run python -m oe3` con `config.yaml` tal cual, "
        "con los crudos registrados en `data/raw/MANIFEST.csv`, con este protocolo congelado en "
        "una etiqueta de Git y con al menos "
        f"{dp['pliegues_min_sigma']} pliegues de validación."),
        "",
        ("**Es una prueba del flujo** cualquier ejecución con parámetros sobrescritos (por ejemplo, "
        "`--ventana-inicial`), sin pliegues suficientes o con un protocolo no congelado. Los "
        "reportes de una prueba del flujo lo dicen en su encabezado y sus cifras no se citan como "
        "resultado."),
        "",
        "## 13. Parámetros de config.yaml",
        "",
        ("Estado: **justificado** (hay una justificación escrita, citada), **tentativo** (evidencia "
        "parcial o valor provisional), **convención del protocolo** (decisión de diseño declarada "
        "como tal, sin respaldo bibliográfico) o **por justificar** (sin justificación escrita)."),
        "",
        "| parámetro | valor | estado | justificación |",
        "|---|---|---|---|",
        *[f"| `{f['clave']}` | {_v(f['valor'])} | {f['estado']} | {f['justificacion']} |"
          for f in filas],
        "",
        f"**Por justificar ({len(por_justificar)}):** "
        + (", ".join(f"`{k}`" for k in por_justificar) if por_justificar else "ninguno") + ".",
        "",
        "## 14. Referencias",
        "",
        *[f"- {r}" for r in REFERENCIAS],
    ]
    return "\n".join(lineas) + "\n"


def main():
    cfg = cargar_config()
    md = generar(cfg)
    salida = RAIZ / "docs" / "protocolo.md"
    salida.write_text(md, encoding="utf-8")
    filas = tabla_parametros(cfg)
    cuenta = {e: sum(f["estado"] == e for f in filas) for e in ESTADOS}
    print(f"Protocolo: {salida} ({len(filas)} parámetros: "
          + ", ".join(f"{n} {e}" for e, n in cuenta.items()) + ")")
    return md


if __name__ == "__main__":
    main()
