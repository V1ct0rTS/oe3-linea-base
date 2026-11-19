"""Informe del pre-análisis en un solo HTML con las figuras incrustadas.

Ejecutar ``uv run python -m oe3.informe`` (o todo el flujo con ``uv run python -m oe3``).
"""

import base64
import html
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from oe3.config import RAIZ, cargar_config, ruta_datos

CSS = """
:root { --tinta:#0b0b0b; --tinta2:#52514e; --borde:#e6e5e0; --fondo:#fcfcfb; --aviso:#fff4e0; }
* { box-sizing: border-box; }
body { margin:0; background:var(--fondo); color:var(--tinta);
       font: 15px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1100px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 1.7rem; margin: 0 0 4px; }
h2 { font-size: 1.3rem; margin: 40px 0 8px; padding-top: 8px; border-top: 1px solid var(--borde); }
h3 { font-size: 1.05rem; margin: 22px 0 6px; }
p, li { color: var(--tinta); }
.sub { color: var(--tinta2); margin: 0 0 16px; }
.aviso { background: var(--aviso); border-left: 4px solid #eda100; padding: 10px 14px;
         margin: 14px 0; }
nav ol { columns: 2; color: var(--tinta2); }
table { border-collapse: collapse; margin: 10px 0; font-size: 13px; display: block;
        overflow-x: auto; max-width: 100%; }
th, td { border-bottom: 1px solid var(--borde); padding: 4px 10px; text-align: right;
         white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
th { color: var(--tinta2); font-weight: 600; }
code { background: #f1efe6; padding: 1px 4px; border-radius: 3px; font-size: 0.9em; }
figure { margin: 16px 0; }
figure img { max-width: 100%; height: auto; border: 1px solid var(--borde); }
figcaption { color: var(--tinta2); font-size: 13px; }
blockquote { margin: 10px 0; padding: 8px 14px; background: var(--aviso);
             border-left: 4px solid #eda100; }
"""


# ----------------------------------------------------------------- Markdown mínimo → HTML


def _inline(texto: str) -> str:
    texto = html.escape(texto, quote=False)
    texto = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", texto)
    return re.sub(r"`(.+?)`", r"<code>\1</code>", texto)


def md_a_html(md: str, nivel_base: int = 2, omitir_titulo: bool = True) -> str:
    """Convierte el Markdown que generan los reportes del proyecto (títulos, párrafos, listas,
    tablas y citas) a HTML. Los títulos bajan ``nivel_base`` niveles."""
    lineas = md.splitlines()
    if omitir_titulo and lineas and lineas[0].startswith("# "):
        lineas = lineas[1:]
    out, i = [], 0
    while i < len(lineas):
        linea = lineas[i]
        if not linea.strip():
            i += 1
        elif m := re.match(r"^(#+)\s+(.*)", linea):
            n = min(len(m.group(1)) + nivel_base - 1, 6)
            out.append(f"<h{n}>{_inline(m.group(2))}</h{n}>")
            i += 1
        elif linea.startswith("|"):
            filas = []
            while i < len(lineas) and lineas[i].startswith("|"):
                celdas = [c.strip() for c in lineas[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in celdas):
                    filas.append(celdas)
                i += 1
            cab, *cuerpo = filas
            out.append("<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in cab)
                       + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in f) + "</tr>"
                                 for f in cuerpo)
                       + "</tbody></table>")
        elif linea.startswith("- "):
            items = []
            while i < len(lineas) and lineas[i].startswith("- "):
                items.append(f"<li>{_inline(lineas[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
        elif linea.startswith(">"):
            bloque = []
            while i < len(lineas) and lineas[i].startswith(">"):
                bloque.append(lineas[i].lstrip("> "))
                i += 1
            out.append(f"<blockquote>{_inline(' '.join(bloque))}</blockquote>")
        else:
            parrafo = []
            while i < len(lineas) and lineas[i].strip() and not re.match(r"^(#|\||- |>)",
                                                                          lineas[i]):
                parrafo.append(lineas[i])
                i += 1
            out.append(f"<p>{_inline(' '.join(parrafo))}</p>")
    return "\n".join(out)


# ------------------------------------------------------------------------------- informe


def _figura(ruta, pie: str) -> str:
    datos = base64.b64encode(Path(ruta).read_bytes()).decode("ascii")
    return (f'<figure><img src="data:image/png;base64,{datos}" alt="{html.escape(pie)}">'
            f"<figcaption>{html.escape(pie)}</figcaption></figure>")


def _tabla_enpi(enpi: pd.DataFrame) -> str:
    t = pd.DataFrame({
        "día operativo": [str(d) for d in enpi.index],
        "periodo": enpi["periodo"],
        "horas": enpi["horas"],
        "sin predicción": enpi["horas_sin_prediccion"],
        "no utilizables": enpi["horas_no_utilizables"],
        "completo": enpi["completo"].map({True: "sí", False: "no"}),
        "medida (kWh)": enpi["energia_medida_kwh"].map("{:.1f}".format),
        "esperada (kWh)": enpi["energia_esperada_kwh"].map("{:.1f}".format),
        "índice": enpi["indice"].map(lambda v: "—" if pd.isna(v) else f"{v:.3f}"),
        "desviación (kWh)": enpi["desviacion_kwh"].map("{:+.1f}".format),
        "desv. utilizable (kWh)": enpi["desviacion_utilizable_kwh"].map("{:+.1f}".format),
        "acumulada (kWh)": enpi["desviacion_acumulada_kwh"].map(
            lambda v: "—" if pd.isna(v) else f"{v:+.1f}"),
    })
    return t.to_html(index=False, border=0, escape=True)


def _num(v):
    return "—" if pd.isna(v) else f"{v:.3g}" if isinstance(v, float) else str(v)


def _seccion_disparadores(alertas: pd.DataFrame, estado: pd.DataFrame, sigma_info=None,
                          episodios=None, cusum=None) -> str:
    num = _num

    t_estado = pd.DataFrame({
        "disparador": estado["disparador"], "valor": estado["valor"].map(num),
        "umbral": estado["umbral"].map(num),
        "en alerta": estado["en_alerta"].map({True: "sí", False: "no"}),
        "acción sugerida": estado["accion"], "detalle": estado["detalle"],
    }).to_html(index=False, border=0)
    if alertas.empty:
        t_alertas = "<p><strong>Sin alertas en el periodo de reporte.</strong></p>"
    else:
        t_alertas = pd.DataFrame({
            "fecha": alertas["fecha"].astype(str), "disparador": alertas["disparador"],
            "valor": alertas["valor"].map(num), "umbral": alertas["umbral"].map(num),
            "acción sugerida": alertas["accion"], "detalle": alertas["detalle"],
        }).to_html(index=False, border=0)
    return (
        "<h2 id='disparadores'>Disparadores de revisión</h2>"
        "<p>Se evalúan sobre el periodo de reporte. Acciones sugeridas según el Anexo de la "
        "Circular 088 de 2023: <em>revisar datos</em>, <em>investigar causa</em>, <em>ajuste</em> "
        "(cambio temporal u operativo dentro de la frontera) o <em>actualización</em> (nueva "
        "línea base por un cambio permanente). <strong>Ninguna alerta reentrena el modelo por sí "
        "sola</strong>: queda registrada para que una persona decida. Umbrales tentativos "
        "(<code>disparadores</code> en config.yaml).</p>"
        "<p>El sesgo sostenido usa un CUSUM tabular sobre la desviación diaria de las horas "
        "utilizables (escala diaria para reducir la autocorrelación de los residuos horarios). "
        "Los días con menos de <code>disparadores.horas_min_dia</code> horas utilizables no "
        "entran y quedan como incompletos"
        + (f" ({int((cusum['estado'] == 'incompleto').sum())} en el reporte)"
           if cusum is not None and len(cusum) else "")
        + ". Los días consecutivos en alarma del mismo lado forman un episodio, que genera una "
        "sola alerta y queda abierto hasta que un evento <code>factor_estatico</code>, "
        "<code>cambio_operativo</code> o <code>explicacion</code> de eventos.csv cubra sus "
        "fechas.</p>"
        + _parrafo_sigma(sigma_info)
        + "<h3>Estado de cada disparador</h3>" + t_estado
        + "<h3>Alertas</h3>" + t_alertas
        + _tabla_episodios(episodios))


def _parrafo_sigma(sigma_info) -> str:
    if not sigma_info:
        return ""
    texto = (f"<p><strong>Origen de sigma:</strong> {html.escape(sigma_info['origen'])}; "
             f"sigma = {sigma_info['sigma']:.2f} kWh/día, a partir de {sigma_info['n_dias']} "
             f"desviaciones diarias ({sigma_info['n_pliegues']} pliegues de validación "
             "disponibles).</p>")
    if sigma_info.get("aviso"):
        texto += f"<div class='aviso'>{html.escape(sigma_info['aviso'])}</div>"
    return texto


def _tabla_episodios(episodios) -> str:
    if episodios is None:
        return ""
    if episodios.empty:
        return "<h3>Episodios</h3><p>Sin episodios del CUSUM en el periodo de reporte.</p>"
    t = pd.DataFrame({
        "episodio": episodios["episodio"], "lado": episodios["lado"],
        "inicio": episodios["inicio"].astype(str), "fin": episodios["fin"].astype(str),
        "días en alarma": episodios["dias_alarma"],
        "S máx (kWh)": episodios["s_max_kwh"].map("{:.1f}".format),
        "estado": episodios["estado"], "explicado por": episodios["explicado_por"],
    }).to_html(index=False, border=0)
    return "<h3>Episodios</h3>" + t


def _seccion_versiones(versiones) -> str:
    if versiones is None or versiones.empty:
        return ""
    vig = versiones[versiones["estado"] == "vigente"]
    resumen = ""
    if len(vig):
        v = vig.iloc[-1]
        resumen = (
            f"<p><strong>Versión vigente: {v['id']}</strong> ({v['modelo']}, p = {v['p']}), "
            f"entrenada con los días operativos {v['entrenamiento_inicio']} a "
            f"{v['entrenamiento_fin']} ({v['horas_entrenamiento']} horas utilizables), creada el "
            f"{v['fecha_creacion']}. Sigma del CUSUM: {_num(v['sigma_kwh'])} kWh/día "
            f"({html.escape(str(v['sigma_origen']))}). Dataset: <code>"
            f"{str(v['sha256_dataset'])[:12]}…</code></p>")
    t = pd.DataFrame({
        "id": versiones["id"], "creada": versiones["fecha_creacion"],
        "modelo": versiones["modelo"], "p": versiones["p"],
        "entrenamiento": versiones["entrenamiento_inicio"].astype(str) + " a "
        + versiones["entrenamiento_fin"].astype(str),
        "CV(RMSE) muestra": versiones["cv_rmse_muestra"].map(_num),
        "CV(RMSE) fuera": versiones["cv_rmse_fuera"].map(_num),
        "sigma (kWh/día)": versiones["sigma_kwh"].map(_num),
        "estado": versiones["estado"], "motivo": versiones["motivo"],
    }).to_html(index=False, border=0)
    return (
        "<h2 id='versiones'>Versiones de la línea base</h2>"
        "<p>El flujo no reentrena la línea base: predice con la versión vigente. Una versión "
        "nueva entra solo con <code>uv run python -m oe3.registry proponer --hasta AAAA-MM-DD "
        "--motivo \"…\"</code>, si su CV(RMSE) fuera de muestra en los días añadidos no es peor "
        "que el de la vigente y esos días no tienen episodios abiertos. Registro completo en "
        "<code>reports/versiones_lb.csv</code>.</p>" + resumen + "<h3>Historial</h3>" + t)


def _seccion_deteccion(tabla: pd.DataFrame, info: dict, figura, cfg: dict) -> str:
    det = cfg["deteccion"]
    t = pd.DataFrame({
        "escalón (% energía diaria)": tabla["magnitud_pct"].map("{:g} %".format),
        "escalón (kWh/día)": tabla["escalon_kwh_dia"].map("{:.1f}".format),
        "probabilidad de detección": tabla["probabilidad_deteccion"].map("{:.0%}".format),
        "retardo mediano (días)": tabla["retardo_mediano_dias"].map(
            lambda v: "—" if pd.isna(v) else f"{v:.1f}"),
        "falsas alarmas (sin escalón)": tabla["tasa_falsas_alarmas"].map("{:.0%}".format),
    }).to_html(index=False, border=0)
    return (
        "<h2 id='deteccion'>Prueba de detección</h2>"
        "<p>Remuestreo con reemplazo (bootstrap) de las desviaciones diarias con las que se "
        f"estimó sigma ({html.escape(info.get('origen', 'entrenamiento'))}): "
        f"{int(tabla['repeticiones'].iloc[0])} series de "
        f"{det['dias_simulados']} días con un escalón desde el día {det['dia_escalon']} y otras "
        "tantas sin escalón; CUSUM "
        f"tabular con k = {info['k']:.2f} y h = {info['h']:.2f} kWh/día (sigma diaria = "
        f"{info['sigma']:.2f} kWh). Energía diaria media del entrenamiento: "
        f"{info['energia_media_kwh']:.1f} kWh.</p>"
        "<div class='aviso'><strong>Resultado provisional.</strong> El remuestreo sale de solo "
        f"{info['dias_entrenamiento']} desviaciones diarias ({info['valores_distintos']} valores "
        "distintos): las series simuladas tienen poca variedad y sigma está mal estimada"
        + (", además de subestimada por venir del entrenamiento (dentro de muestra)"
           if info.get("aviso") else "")
        + ". Con más días la probabilidad, el retardo y las falsas alarmas pueden cambiar "
        "bastante.</div>"
        + t + (_figura(figura, "Probabilidad de detección y retardo mediano según la magnitud "
                       "del escalón.") if figura else ""))


def _seccion_residuos(residuos_md, figuras: dict) -> str:
    if residuos_md is None:
        return ""
    figs = "".join(
        _figura(ruta, f"Diagnóstico de residuos: {nombre.replace('g_residuos_', '')}.")
        for nombre, ruta in sorted(figuras.items()) if nombre.startswith("g_residuos_"))
    return ("<h2 id='residuos'>Diagnóstico de residuos</h2>"
            "<p>Residuos fuera de muestra de cada modelo (pliegues de validación) y dentro de la "
            "muestra para la versión vigente. Una autocorrelación alta (rho1 cerca de 1, DW lejos "
            "de 2, p de Ljung-Box pequeño) reduce el número efectivo de observaciones independientes "
            "y hace que la incertidumbre de la línea base sea mayor de lo que sugiere n.</p>"
            + md_a_html(residuos_md, nivel_base=2) + figs)


def _seccion_curva(curva, figura) -> str:
    if curva is None:
        return ""
    if curva.empty:
        tabla = "<p>Sin pliegues de validación con la configuración actual.</p>"
    else:
        t = curva.pivot(index="dias_entrenamiento", columns="modelo", values="cv_rmse")
        t.index.name = "días de entrenamiento"
        tabla = t.map(lambda v: "—" if pd.isna(v) else f"{v:.1f} %").to_html(border=0)
    return ("<h2 id='aprendizaje'>Curva de aprendizaje</h2>"
            "<p>CV(RMSE) fuera de muestra del día de prueba según los días de entrenamiento de "
            "cada pliegue (validación por origen móvil). Si la curva sigue bajando, más días de "
            "entrenamiento todavía mejoran la línea base; si se aplana, el modelo ya no gana con "
            "más datos.</p>" + tabla
            + (_figura(figura, "Curva de aprendizaje por modelo.") if figura else ""))


def _seccion_exploratorio(r) -> str:
    """Análisis exploratorio (T18–T22): figuras, descriptores, estructura temporal, clima y tabla
    de variables."""
    if r is None:
        return ""
    fig = r["figuras"]

    def tabla(df, formatos):
        t = df.copy()
        for col, f in formatos.items():
            if col in t:
                t[col] = t[col].map(lambda v, f=f: "—" if pd.isna(v) else f.format(v))
        return t.to_html(index=False, border=0)

    fmt = {"energia_kwh": "{:.1f}", "carga_base_kw": "{:.2f}", "pico_kw": "{:.2f}",
           "factor_carga": "{:.3f}", "pico_base": "{:.2f}"}
    por_dia = r["por_dia"].assign(
        dia_operativo=r["por_dia"]["dia_operativo"].astype(str),
        pico_subestimado=r["por_dia"]["pico_subestimado"].map({True: "sí", False: "no"}))
    est = r["estructura"]
    ef = r["efecto_clima"]
    t_ef = tabla(ef[["variable", "coef_kwh_por_c", "ic95_inf", "ic95_sup", "p_ols", "p_hac",
                     "p_decision", "n"]],
                 {"coef_kwh_por_c": "{:+.3f}", "ic95_inf": "{:+.3f}", "ic95_sup": "{:+.3f}",
                  "p_ols": "{:.3f}", "p_hac": "{:.3f}", "p_decision": "{:.3f}"})
    return (
        "<h2 id='exploratorio'>Análisis exploratorio</h2>"
        f"<div class='aviso'><strong>Decisiones provisionales.</strong> Hay {r['dias']} días "
        f"operativos de datos ({len(r['por_dia'])} completos): los descriptores, la estructura "
        "temporal y la selección de variables se revisarán con más días.</div>"
        "<h3>Perfil de carga</h3>"
        + _figura(fig["x1_curvas_diarias"], "Curvas diarias superpuestas por tipo de día.")
        + _figura(fig["x2_mapa_calor"], "Energía horaria por día operativo y hora local.")
        + _figura(fig["x3_cajas_hora"], "Distribución de la energía horaria por hora y tipo de "
                  "día.")
        + "<h3>Descriptores</h3><p>Días operativos completos; energía de todas las horas del día. "
        "Carga base = percentil <code>exploratorio.percentil_carga_base</code> de la potencia "
        "media horaria; pico = máximo de la potencia máxima, <strong>subestimado</strong> en los "
        "días con el sensor saturado; factor de carga = energía / (24 × pico).</p>"
        "<p>Promedio por tipo de día:</p>" + tabla(r["por_tipo"], fmt)
        + ("<p>Por día de la semana (días operativos completos; un festivo cuenta como "
           "domingo). Diferencia = energía diaria media del día − promedio de su tipo de día; "
           "es la evidencia descriptiva del efecto por día de la semana de M1:</p>"
           + tabla(r["por_dia_semana"], {"energia_kwh": "{:.1f}", "promedio_tipo_kwh": "{:.1f}",
                                         "diferencia_kwh": "{:+.1f}"})
           if r.get("por_dia_semana") is not None else "")
        + "<p>Por día operativo:</p>" + tabla(por_dia, fmt)
        + "<h3>Estructura temporal</h3>"
        f"<p>ACF a 24 h = {est['acf'][24]:.2f}; la componente diaria de la STL explica el "
        f"{est['fuerza_diaria']:.0%} de la variación sin tendencia. Hay {est['semanas']:.1f} "
        "semanas de datos: <strong>el ciclo semanal solo tiene 1 o 2 repeticiones</strong> y "
        "no se puede estimar como perfil propio; por eso el perfil horario se modela por "
        "laborable o finde, y el día de la semana entra solo como un efecto constante por día "
        "(M1) o como entrada de M2.</p>"
        + _figura(fig["x4_acf_pacf"], "ACF y PACF de la energía horaria.")
        + _figura(fig["x5_stl"], "Descomposición STL con periodo de 24 h.")
        + "<h3>Relación con el clima</h3>"
        + (f"<p>Identificabilidad: la hora del día explica el "
           f"<strong>{r['r2_hora_temp']:.0%}</strong>"
           " de la temperatura (R² de temp_c sobre indicadoras de hora); cuanto más alto, menos "
           "se puede separar el efecto de la temperatura del perfil horario. VIF entre temp_c y "
           f"punto_rocio_c en las horas de ventana: {r['vif']:.2f}.</p>"
           if np.isfinite(r["r2_hora_temp"]) and np.isfinite(r["vif"]) else
           "<p><strong>Sin datos de clima:</strong> no se calculan la identificabilidad ni el "
           "efecto del clima. La línea base no usa clima (<code>modelos.usar_clima</code>); "
           "esta evidencia se completa cuando haya una descarga registrada.</p>")
        + "<p>Efecto del clima descontando el calendario: regresión de los residuos de M0 (horas "
        "utilizables de la ventana) sobre temp_c y punto_rocio_c. IC al 95 % de OLS; p de OLS y "
        f"robusto a la autocorrelación (HAC); decide el mayor (α = {r['alfa']}, ISO 50006 y Anexo de la "
        "Circular 088 de 2023).</p>" + t_ef
        + _figura(fig["x6_clima"], "Energía horaria frente a la temperatura y el punto de "
                  "rocío, dentro y fuera de la ventana de los aires.")
        + "<h3>Selección de variables</h3>" + md_a_html(r["variables_md"], nivel_base=3))


def _numerar(secciones: list[str]) -> tuple[str, str]:
    """Numera los títulos h2 en orden y arma el índice. Devuelve (cuerpo, indice)."""
    cuerpo = "".join(s for s in secciones if s)
    entradas = []

    def numerar(m):
        entradas.append((m.group(1), m.group(3)))
        return f"<h2 id='{m.group(1)}'>{len(entradas)}. {m.group(3)}</h2>"

    cuerpo = re.sub(r"<h2 id='([^']+)'>(\d+\. )?([^<]+)</h2>", numerar, cuerpo)
    indice = "".join(f"<li><a href='#{a}'>{t}</a></li>" for a, t in entradas)
    return cuerpo, indice


def generar_informe(salida, *, cfg, calidad_md, matriz, matriz_md, seleccion_md, lb, info,
                    enpi, figuras, disparadores=None, deteccion=None, versiones=None,
                    residuos_md=None, curva=None, exploratorio=None, suficiencia_md=None,
                    potencia_md=None) -> Path:
    """Escribe el informe HTML en ``salida`` y devuelve su ruta.

    ``disparadores`` = el dict de triggers.evaluar_todo (o la tupla (alertas, estado)),
    ``deteccion`` = (tabla, info) de deteccion.prueba_deteccion y ``versiones`` = el registro
    de registry.leer_registro; si faltan, sus secciones se omiten.
    """
    salida = Path(salida)
    rep = lb[lb["periodo"] == "reporte"]
    ent = lb[lb["periodo"] == "entrenamiento"]
    dias = lb["dia_operativo"].nunique()
    pliegues = int(matriz["n_pliegues"].max()) if len(matriz) else 0
    cusum_final = rep["cusum_kwh"].iloc[-1] if len(rep) else float("nan")
    saturadas = lb["fuera_rango_sensor"].astype(bool)
    frac_saturada = (lb.loc[saturadas, "frac_sobre_rango"].mean()
                     if "frac_sobre_rango" in lb and saturadas.any() else 0.0)
    lb_cfg = {**cfg["linea_base"],
              **{k: info[k] for k in ("entrenamiento_inicio", "entrenamiento_fin") if k in info}}
    rango = ("; ".join(f"{v}: {lo:.1f} a {hi:.1f} °C" for v, (lo, hi) in info["rango"].items())
             or "no aplica: la línea base no usa clima (modelos.usar_clima = false)")

    secciones = []
    secciones.append(
        "<h2 id='datos'>Datos y calidad</h2>"
        + md_a_html(calidad_md, nivel_base=2)
        + _figura(figuras["e_perfil_potencia"],
                  "Perfil horario medio de potencia por tipo de día; en gris, la ventana de los "
                  "aires según config.yaml. Las horas de mediodía laborable incluyen lecturas "
                  "saturadas del sensor (por encima de 100 A), ligeramente subestimadas."))
    secciones.append(_seccion_exploratorio(exploratorio))
    secciones.append("<h2 id='modelos'>Modelos y matriz comparativa</h2>"
                     + md_a_html(matriz_md, nivel_base=2))
    secciones.append("<h2 id='seleccion'>Modelo seleccionado</h2>"
                     + md_a_html(seleccion_md, nivel_base=2))
    secciones.append(_seccion_residuos(residuos_md, figuras))
    secciones.append(_seccion_curva(curva, figuras.get("h_curva_aprendizaje")))
    secciones.append(
        "<h2 id='linea-base'>Línea base y CUSUM</h2>"
        f"<ul><li>Modelo: <strong>{info['modelo']}</strong> (p = {info['p']}).</li>"
        f"<li>Entrenamiento: días operativos {lb_cfg['entrenamiento_inicio']} a "
        f"{lb_cfg['entrenamiento_fin']}; {info['horas_entrenamiento']} horas utilizables de "
        f"{len(ent)}.</li>"
        f"<li>Reporte: {info['horas_reporte']} horas, desde el día operativo siguiente al fin "
        "del entrenamiento.</li>"
        f"<li>Desviación estándar de los residuos de entrenamiento: {info['sigma_kwh']:.2f} kWh; "
        f"banda de ±{lb_cfg['umbral_sigma']}σ = ±{lb_cfg['umbral_sigma'] * info['sigma_kwh']:.2f}"
        f" kWh. Horas del reporte fuera de la banda: {int(rep['fuera_banda'].sum())}.</li>"
        f"<li>CUSUM al final del reporte: {cusum_final:+.1f} kWh (positivo = se consumió más de "
        "lo esperado). Solo acumula horas utilizables: las no utilizables (eventos, "
        "reconstruidas o cobertura baja) y las sin predicción aportan 0. Las horas con el sensor "
        "saturado sí se acumulan.</li>"
        f"<li>Rango de aplicabilidad (90 % del mínimo a 110 % del máximo del entrenamiento): "
        f"{html.escape(rango)}.</li>"
        f"<li>Horas sin predicción (combinación hora × tipo de día no vista): "
        f"{info['horas_sin_prediccion']}.</li></ul>"
        + _figura(figuras["a_energia_observada_esperada"],
                  "Energía horaria observada y esperada; fondo gris oscuro = entrenamiento, "
                  "gris claro = reporte.")
        + _figura(figuras["b_cusum"], "Desviación acumulada en el periodo de reporte (solo horas "
                  "utilizables; en las demás la curva se mantiene plana).")
        + _figura(figuras["c_residuos_entrenamiento"],
                  "Residuos de las horas utilizables del entrenamiento."))
    secciones.append(
        "<h2 id='enpi'>EnPI diario</h2>"
        "<p>Índice = energía medida / energía esperada en las horas con predicción. Un día es "
        "completo si tiene 24 horas, todas con predicción y utilizables. La desviación "
        "acumulada suma solo las horas utilizables del periodo de reporte, como el CUSUM, y "
        "termina en el mismo valor.</p>"
        + _tabla_enpi(enpi)
        + _figura(figuras["d_enpi_diario"], "EnPI diario por día operativo."))
    if isinstance(disparadores, dict):
        secciones.append(_seccion_disparadores(
            disparadores["alertas"], disparadores["estado"], disparadores.get("sigma"),
            disparadores.get("episodios"), disparadores.get("cusum")))
    elif disparadores is not None:
        secciones.append(_seccion_disparadores(*disparadores))
    if deteccion is not None:
        secciones.append(_seccion_deteccion(deteccion[0], deteccion[1],
                                            figuras.get("f_deteccion"), cfg))
    if suficiencia_md:
        secciones.append("<h2 id='suficiencia'>Suficiencia de datos</h2>"
                         + md_a_html(suficiencia_md, nivel_base=2))
    if potencia_md:
        secciones.append("<h2 id='potencia'>Análisis de potencia (temperatura)</h2>"
                         "<div class='aviso'><strong>Estimación, no certeza.</strong></div>"
                         + md_a_html(potencia_md, nivel_base=2))
    secciones.append(_seccion_versiones(versiones))
    secciones.append(
        "<h2 id='limitaciones'>Limitaciones</h2>"
        "<div class='aviso'><strong>Resultados provisionales.</strong> Todavía no hay datos "
        "suficientes para validar ni seleccionar la línea base; las cifras sirven para revisar "
        "el procedimiento, no para sacar conclusiones.</div>"
        f"<ul><li>Días operativos con datos: {dias} (del {lb['dia_operativo'].min()} al "
        f"{lb['dia_operativo'].max()}; los extremos están incompletos).</li>"
        f"<li>Pliegues de validación con la configuración actual: {pliegues} (ventana inicial "
        f"{cfg['validacion']['ventana_inicial_dias']} días).</li>"
        + (f"<li>Horas fuera del rango de aplicabilidad del clima: "
           f"{int(lb['fuera_de_rango'].sum())} (en el reporte: "
           f"{int(rep['fuera_de_rango'].sum())}).</li>" if info["rango"] else
           "<li>Rango de aplicabilidad del clima: no aplica, la línea base no usa clima "
           "(modelos.usar_clima = false). Un cambio climático sostenido aparecería como sesgo "
           "en el CUSUM.</li>")
        + f"<li><strong>Saturación del sensor.</strong> {int(lb['fuera_rango_sensor'].sum())} horas "
        "tienen lecturas por encima de los 100 A del PZEM-004T (mediodía laborable); en ellas, "
        f"en promedio, el {100 * frac_saturada:.0f} % de las lecturas está saturado. En esas "
        "lecturas el PZEM subestima la corriente entre ~1 % y ~3 %, y hasta ~11 % en el pico "
        "máximo, según la comparación con el canal C del Shelly. Estas horas se usan para "
        "entrenar (la marca es informativa) para que la línea base cubra la franja del mediodía; "
        "su energía medida y la esperada quedan ligeramente subestimadas.</li>"
        f"<li>Horas sin predicción: {info['horas_sin_prediccion']}; horas no utilizables "
        f"(eventos, reconstruidas o cobertura baja): "
        f"{int((~lb['usar_entrenamiento'].astype(bool)).sum())}.</li>"
        "<li>El periodo de entrenamiento de la primera versión de la línea base es tentativo "
        "(<code>linea_base.entrenamiento_fin</code>).</li>"
        + (f"<li>{html.escape(disparadores['sigma']['aviso'])}</li>"
           if isinstance(disparadores, dict) and disparadores["sigma"].get("aviso") else "")
        + "</ul>")

    cuerpo, indice = _numerar(secciones)
    documento = (
        "<!doctype html><html lang='es'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Pre-análisis OE3</title><style>{CSS}</style></head><body><main>"
        "<h1>Pre-análisis OE3: línea base y EnPI</h1>"
        f"<p class='sub'>ARMSTRONG-001 · generado el {datetime.now():%Y-%m-%d %H:%M} con "
        "<code>uv run python -m oe3</code></p>"
        "<div class='aviso'><strong>Resultados provisionales:</strong> pocos días de datos y "
        "sin pliegues de validación suficientes. Ver la sección de limitaciones.</div>"
        f"<nav><ol>{indice}</ol></nav>" + cuerpo + "</main></body></html>")
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(documento, encoding="utf-8")
    return salida


def main(lb=None, info=None):
    """Lee los productos del flujo y escribe reports/informe_preanalisis.html."""
    import matplotlib.pyplot as plt

    from oe3 import (
        baseline,
        deteccion,
        diagnostics,
        enpi,
        evaluate,
        exploratorio,
        figuras,
        registry,
        triggers,
    )
    from oe3.clean import leer_eventos

    cfg = cargar_config()
    reportes = RAIZ / "reports"
    if lb is None or info is None:
        df = pd.read_parquet(ruta_datos(cfg, "procesados") / "dataset_horario.parquet")
        lb, info = baseline.aplicar(df, cfg, registry.obtener_vigente(cfg, df)[0])
    tabla_enpi = enpi.calcular_enpi(lb)
    rutas = figuras.guardar_figuras(lb, tabla_enpi, cfg, info["modelo"], reportes / "figuras")
    disp = triggers.evaluar_todo(lb, leer_eventos(), cfg, info["sigma_cusum"])
    # misma semilla y misma sigma: igual que reports/deteccion.csv
    det = deteccion.prueba_deteccion(lb, cfg, info["sigma_cusum"])
    fig = deteccion.figura_deteccion(*det)
    rutas["f_deteccion"] = reportes / "figuras" / "f_deteccion.png"
    fig.savefig(rutas["f_deteccion"], dpi=130)
    plt.close(fig)
    ruta_detalle = reportes / "pliegues_detalle.csv"
    curva = evaluate.curva_aprendizaje(
        pd.read_csv(ruta_detalle) if ruta_detalle.exists() else None)
    fig = figuras.curva_aprendizaje(curva)
    rutas["h_curva_aprendizaje"] = reportes / "figuras" / "h_curva_aprendizaje.png"
    fig.savefig(rutas["h_curva_aprendizaje"], dpi=130)
    plt.close(fig)
    _, rutas_res, residuos_md = diagnostics.main(lb, info.get("version"))
    explora = exploratorio.main()

    def leer(nombre):
        ruta = reportes / nombre
        return ruta.read_text(encoding="utf-8") if ruta.exists() else None
    rutas.update(rutas_res)
    salida = generar_informe(
        reportes / "informe_preanalisis.html", cfg=cfg,
        calidad_md=(reportes / "calidad_dataset.md").read_text(encoding="utf-8"),
        matriz=pd.read_csv(reportes / "matriz_modelos.csv"),
        matriz_md=(reportes / "matriz_modelos.md").read_text(encoding="utf-8"),
        seleccion_md=(reportes / "seleccion_modelo.md").read_text(encoding="utf-8"),
        lb=lb, info=info, enpi=tabla_enpi, figuras=rutas, disparadores=disp, deteccion=det,
        versiones=registry.leer_registro(registry.rutas(cfg)[0]), residuos_md=residuos_md,
        curva=curva, exploratorio=explora, suficiencia_md=leer("suficiencia.md"),
        potencia_md=leer("potencia.md"))
    print(f"Informe: {salida}")
    return salida


if __name__ == "__main__":
    main()
