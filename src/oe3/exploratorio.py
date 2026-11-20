"""Análisis exploratorio y selección de variables (T18–T22), entregable 3.2.

- T18 perfil de carga: curvas diarias superpuestas por tipo de día, mapa de calor día × hora y
  cajas por hora y tipo de día (horas utilizables).
- T19 descriptores por día operativo y por tipo de día: energía, carga base (percentil
  exploratorio.percentil_carga_base de p_media_kw), pico (máximo de p_max_kw; subestimado en las
  horas con el sensor saturado), factor de carga = energía / (24 × pico) y relación pico/base.
- T20 estructura temporal: ACF y PACF hasta 72 rezagos y STL con periodo de 24 h.
- T21 clima: dispersión dentro y fuera de la ventana de los aires, identificabilidad (R² de
  temp_c sobre la hora), VIF entre temp_c y punto_rocio_c, y regresión de los residuos de M0 sobre
  el clima en las horas de ventana.
- T22 tabla de variables con hipótesis, evidencia y decisión.

Con una semana de datos las decisiones son provisionales.

Ejecutar ``uv run python -m oe3.exploratorio``.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from oe3.config import RAIZ, cargar_config, ruta_datos
from oe3.features import LABORABLE, NO_LABORABLE, TIPOS_DIA, etiqueta_tipo_dia

REZAGOS_TEMPORALES = 72


def utilizables(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["usar_entrenamiento"].astype(bool)]


def _orden_operativo(hora) -> np.ndarray:
    """Posición de la hora local dentro del día operativo (06:00 → 0, ..., 05:00 → 23)."""
    return (np.asarray(hora) - 6) % 24


ETIQUETAS_HORA_OPERATIVA = [f"{(h + 6) % 24:02d}" for h in range(24)]


# -------------------------------------------------------------------------------- T19


def descriptores(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Descriptores por día operativo completo (24 horas en el dataset) y su promedio por tipo de
    día. Devuelve (por_dia, por_tipo).

    Se usa la energía de todas las horas del día (un corte de energía es consumo real nulo);
    horas_utilizables queda como referencia. pico_subestimado marca los días con alguna hora con
    el sensor saturado.
    """
    q = cfg["exploratorio"]["percentil_carga_base"]
    filas = []
    for dia, d in df.groupby("dia_operativo", sort=True):
        if len(d) != 24:
            continue
        energia = float(d["energia_kwh"].sum())
        base = float(np.nanpercentile(d["p_media_kw"], q))
        pico = float(d["p_max_kw"].max())
        filas.append({
            "dia_operativo": dia, "tipo_dia": d["tipo_dia"].iloc[0],
            "dia_semana": int(d["dia_semana"].iloc[0]) if "dia_semana" in d else np.nan,
            "horas_utilizables": int(d["usar_entrenamiento"].astype(bool).sum()),
            "energia_kwh": energia, "carga_base_kw": base, "pico_kw": pico,
            "factor_carga": energia / (24 * pico) if pico > 0 else np.nan,
            "pico_base": pico / base if base > 0 else np.nan,
            "pico_subestimado": bool(d["fuera_rango_sensor"].astype(bool).any()),
        })
    por_dia = pd.DataFrame(filas)
    cols = ["energia_kwh", "carga_base_kw", "pico_kw", "factor_carga", "pico_base"]
    if por_dia.empty:
        return por_dia, pd.DataFrame(columns=["tipo_dia", "dias", *cols])
    por_tipo = por_dia.groupby("tipo_dia")[cols].mean()
    por_tipo.insert(0, "dias", por_dia.groupby("tipo_dia").size())
    return por_dia, por_tipo.reset_index()


COLUMNAS_DIA_SEMANA = ["dia_semana", "dia", "tipo_dia", "dias", "energia_kwh",
                       "promedio_tipo_kwh", "diferencia_kwh"]


def descriptores_dia_semana(por_dia: pd.DataFrame) -> pd.DataFrame:
    """Energía diaria por día de la semana (0 = lunes … 6 = domingo o festivo), con los días
    operativos completos de ``por_dia`` (salida de ``descriptores``).

    Columnas: dia_semana, dia (nombre), tipo_dia, dias (días completos), energia_kwh (energía
    diaria media), promedio_tipo_kwh (energía diaria media de todos los días completos de su
    tipo) y diferencia_kwh = energia_kwh − promedio_tipo_kwh. Los siete días aparecen siempre;
    uno sin días completos queda con dias = 0 y energía vacía. Es la evidencia descriptiva del
    efecto por día de la semana de M1.
    """
    from oe3.features import NOMBRES_DIA_SEMANA

    filas = pd.DataFrame({"dia_semana": range(7)})
    filas["dia"] = [NOMBRES_DIA_SEMANA[d] for d in range(7)]
    filas["tipo_dia"] = np.where(filas["dia_semana"] >= 5, NO_LABORABLE, LABORABLE)
    if por_dia.empty or "dia_semana" not in por_dia or por_dia["dia_semana"].isna().all():
        filas["dias"] = 0
        filas[["energia_kwh", "promedio_tipo_kwh", "diferencia_kwh"]] = np.nan
        return filas[COLUMNAS_DIA_SEMANA]
    g = por_dia.groupby("dia_semana")["energia_kwh"]
    filas["dias"] = filas["dia_semana"].map(g.size()).fillna(0).astype(int)
    filas["energia_kwh"] = filas["dia_semana"].map(g.mean())
    filas["promedio_tipo_kwh"] = filas["tipo_dia"].map(
        por_dia.groupby("tipo_dia")["energia_kwh"].mean())
    filas["diferencia_kwh"] = filas["energia_kwh"] - filas["promedio_tipo_kwh"]
    return filas[COLUMNAS_DIA_SEMANA]


# -------------------------------------------------------------------------------- T20


def estructura_temporal(df: pd.DataFrame) -> dict:
    """ACF y PACF (72 rezagos) y STL (periodo 24 h) de la energía horaria de todas las horas
    (la serie no tiene huecos: el contador se interpola)."""
    from statsmodels.tsa.seasonal import STL
    from statsmodels.tsa.stattools import acf, pacf

    serie = df["energia_kwh"].astype(float)
    rezagos = min(REZAGOS_TEMPORALES, len(serie) // 2 - 1)
    stl = STL(serie.to_numpy(), period=24, robust=True).fit()
    dias = df["dia_operativo"].nunique()
    return {
        "acf": acf(serie, nlags=rezagos, fft=False), "pacf": pacf(serie, nlags=rezagos),
        "n": len(serie), "stl": stl, "indice": serie.index,
        "semanas": dias / 7,
        "fuerza_diaria": float(max(0.0, 1 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid))),
    }


# -------------------------------------------------------------------------------- T21


def r2_hora_temperatura(df: pd.DataFrame) -> float:
    """R² de temp_c ~ C(hora): cuánto de la temperatura explica solo la hora del día."""
    d = df.dropna(subset=["temp_c"])
    if len(d) < 2:  # sin datos de clima
        return float("nan")
    if d["temp_c"].var() == 0:
        return 1.0
    return float(smf.ols("temp_c ~ C(hora)", data=d).fit().rsquared)


def vif_clima(df: pd.DataFrame) -> float:
    """VIF entre temp_c y punto_rocio_c (con dos variables, 1 / (1 − r²))."""
    d = df.dropna(subset=["temp_c", "punto_rocio_c"])
    if len(d) < 3:  # sin datos de clima
        return float("nan")
    r = np.corrcoef(d["temp_c"], d["punto_rocio_c"])[0, 1]
    return float(1 / (1 - r ** 2))


N_MIN_EFECTO = 4  # constante + dos pendientes + al menos un grado de libertad
COLUMNAS_EFECTO = ["coef_kwh_por_c", "ic95_inf", "ic95_sup", "p_ols", "ic95_inf_hac",
                   "ic95_sup_hac", "p_hac", "p_decision", "desv_residuo", "desv_x", "rho1"]


def _efecto_vacio(n: int, dias: int) -> pd.DataFrame:
    """Tabla de efecto_clima sin estimación (faltan horas con clima)."""
    return pd.DataFrame({"variable": ["temp_c", "punto_rocio_c"],
                         **{c: np.nan for c in COLUMNAS_EFECTO},
                         "rezagos_hac": 0, "n": n, "dias": dias})


def efecto_clima(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Efecto del clima descontando el calendario: regresión de los residuos de M0 (horas
    utilizables de la ventana de los aires) sobre temp_c y punto_rocio_c, también descontados
    del calendario (menos su promedio por hora × tipo de día).

    M0 (promedio por hora × tipo de día) se ajusta con todas las horas utilizables. Hay que
    descontar el calendario a los dos lados (Frisch-Waugh-Lovell): si se usara la temperatura
    completa, que tiene un ciclo diario, el coeficiente se atenuaría en la fracción de su
    varianza que explica la hora. Los coeficientes se leen en kWh por °C de desviación respecto
    de lo típico para esa hora y tipo de día.

    Se reportan intervalos al (1 − exploratorio.alfa) y p de OLS, y el p robusto a la
    autocorrelación (HAC, Newey-West con 4·(n/100)^(2/9) rezagos). Para decidir se usa el mayor
    de los dos (p_decision): con pocas horas y horas de ventana que no son consecutivas entre
    días, el error HAC es inestable y puede salir menor que el de OLS.

    Sin horas suficientes con clima (por ejemplo, si no hay archivo de clima y la línea base no
    lo usa) devuelve la tabla con valores vacíos (NaN) y ``n`` = horas disponibles: la
    evidencia queda pendiente, no se interrumpe el flujo.
    """
    from oe3.models import CLAVES, ajustar_m0

    u = utilizables(df).dropna(subset=["temp_c", "punto_rocio_c"])
    if len(u) < N_MIN_EFECTO:
        return _efecto_vacio(0, 0)
    residuo = u["energia_kwh"] - ajustar_m0(u).predecir(u)
    clima = u[["temp_c", "punto_rocio_c"]] - u.groupby(CLAVES)[
        ["temp_c", "punto_rocio_c"]].transform("mean")
    v = clima.assign(residuo=residuo)[u["ventana_aires"].astype(bool)].dropna(
        subset=["residuo"])
    if len(v) < N_MIN_EFECTO:
        return _efecto_vacio(len(v), int(u.loc[v.index, "dia_operativo"].nunique()))
    x = sm.add_constant(v[["temp_c", "punto_rocio_c"]])
    ols = sm.OLS(v["residuo"], x).fit()
    rezagos = max(1, int(4 * (len(v) / 100) ** (2 / 9)))
    hac = sm.OLS(v["residuo"], x).fit(cov_type="HAC", cov_kwds={"maxlags": rezagos})
    alfa = cfg["exploratorio"]["alfa"]
    ic = ols.conf_int(alpha=alfa)
    ic_hac = hac.conf_int(alpha=alfa)
    return pd.DataFrame({
        "variable": ["temp_c", "punto_rocio_c"],
        "coef_kwh_por_c": [ols.params[c] for c in ("temp_c", "punto_rocio_c")],
        "ic95_inf": [ic.loc[c, 0] for c in ("temp_c", "punto_rocio_c")],
        "ic95_sup": [ic.loc[c, 1] for c in ("temp_c", "punto_rocio_c")],
        "p_ols": [ols.pvalues[c] for c in ("temp_c", "punto_rocio_c")],
        "ic95_inf_hac": [ic_hac.loc[c, 0] for c in ("temp_c", "punto_rocio_c")],
        "ic95_sup_hac": [ic_hac.loc[c, 1] for c in ("temp_c", "punto_rocio_c")],
        "p_hac": [hac.pvalues[c] for c in ("temp_c", "punto_rocio_c")],
        "p_decision": [max(ols.pvalues[c], hac.pvalues[c]) for c in ("temp_c", "punto_rocio_c")],
        "rezagos_hac": rezagos,
        "n": int(ols.nobs),
        # para el análisis de potencia (T41)
        "desv_residuo": float(np.sqrt(ols.mse_resid)),
        "desv_x": [float(v[c].std(ddof=1)) for c in ("temp_c", "punto_rocio_c")],
        "rho1": _rho1_residuos(ols.resid),
        "dias": int(u.loc[v.index, "dia_operativo"].nunique()),
    })


def _rho1_residuos(resid: pd.Series) -> float:
    """rho1 de los residuos en su serie horaria regular (los huecos no emparejan horas)."""
    from oe3.diagnostics import estadisticos_residuos

    r = resid.sort_index()
    serie = r.reindex(pd.date_range(r.index.min(), r.index.max(), freq="h"))
    return float(estadisticos_residuos(serie)["rho1"])


# -------------------------------------------------------------------------------- T22


def _f(x, dec=2) -> str:
    return f"{x:.{dec}f}" if np.isfinite(x) else "— (sin datos de clima)"


def tabla_variables(df: pd.DataFrame, por_tipo: pd.DataFrame, r2_hora: float, vif: float,
                    efecto: pd.DataFrame, corr_hr: float | None, cfg: dict) -> pd.DataFrame:
    """Tabla de variables con hipótesis física, evidencia y decisión (umbrales
    exploratorio.alfa y exploratorio.r2_max_identificable)."""
    alfa = cfg["exploratorio"]["alfa"]
    umbral_r2 = cfg["exploratorio"]["r2_max_identificable"]
    from oe3.models import ajustar_m0, usar_clima

    u = utilizables(df)
    r2_m0 = 1 - np.sum((u["energia_kwh"] - ajustar_m0(u).predecir(u)) ** 2) / np.sum(
        (u["energia_kwh"] - u["energia_kwh"].mean()) ** 2)
    e = por_tipo.set_index("tipo_dia")["energia_kwh"] if len(por_tipo) else pd.Series(dtype=float)
    n_tipo = por_tipo.set_index("tipo_dia")["dias"] if len(por_tipo) else pd.Series(dtype=float)
    dias_festivos = int(df.loc[df["festivo"].astype(bool), "dia_operativo"].nunique())
    dentro = u.loc[u["ventana_aires"].astype(bool), "energia_kwh"].mean()
    fuera = u.loc[~u["ventana_aires"].astype(bool), "energia_kwh"].mean()
    por_ventana = u.groupby(["hora", "tipo_dia"])["ventana_aires"].nunique().max()

    def decision_clima(var):
        fila = efecto.set_index("variable").loc[var]
        if not np.isfinite(fila["p_decision"]):
            evid = (f"sin estimación: {int(fila['n'])} horas utilizables con clima en la "
                    "ventana")
            return evid, "sin evidencia: faltan datos de clima"
        evid = (f"coef. {fila['coef_kwh_por_c']:+.2f} kWh/°C en los residuos de M0 (IC95 OLS "
                f"{fila['ic95_inf']:+.2f} a {fila['ic95_sup']:+.2f}; p OLS {fila['p_ols']:.3f}, "
                f"p HAC {fila['p_hac']:.3f}; n = {int(fila['n'])})")
        if fila["p_decision"] < alfa:
            if not usar_clima(cfg):
                return evid, ("significativa en este periodo, pero la línea base excluye el "
                              "clima (modelos.usar_clima = false): revisar la decisión")
            return evid, "incluida"
        if var == "temp_c" and r2_hora >= umbral_r2:
            return evid + f"; la hora explica el {r2_hora:.0%} de temp_c", \
                "no identificable con los datos actuales"
        return evid, "no identificable con los datos actuales"

    ev_t, dec_t = decision_clima("temp_c")
    ev_r, dec_r = decision_clima("punto_rocio_c")
    filas = [
        ("hora", "Rutina diaria: horario de los aires, ocupación e iluminación.",
         (f"M0 (hora × tipo de día) explica el {r2_m0:.0%} de la varianza horaria (R² en la "
         "muestra)."), "incluida"),
        ("tipo_dia", "Laborable frente a sábado, domingo y festivo: cambia el horario de uso.",
         (f"energía diaria media: laborable {e.get('laborable', np.nan):.0f} kWh "
          f"({int(n_tipo.get(LABORABLE, 0))} días completos), no laborable (sábado, domingo y "
          f"festivo) {e.get(NO_LABORABLE, np.nan):.0f} kWh "
          f"({int(n_tipo.get(NO_LABORABLE, 0))} días completos); diferencia de "
          f"{e.get(LABORABLE, np.nan) - e.get(NO_LABORABLE, np.nan):+.0f} kWh/día."),
         "incluida"),
        ("festivo", "Un festivo se comporta como un domingo.",
         f"{dias_festivos} días festivos en los datos; entra a través de tipo_dia.",
         ("no identificable con los datos actuales" if dias_festivos == 0
          else "incluida (a través de tipo_dia)")),
        ("ventana_aires", "Los aires funcionan en el horario establecido.",
         (f"energía horaria media dentro de la ventana {dentro:.1f} kWh frente a {fuera:.1f} kWh "
          "fuera; es función de hora × tipo de día"
          + (" (una sola ventana por combinación)" if por_ventana == 1 else "")
          + ", así que como efecto propio no se separa del perfil."),
         ("incluida como entrada de M2 y como interacción con el clima (MC)"
          if usar_clima(cfg) else "incluida como entrada de M2")),
        ("temp_c", "Más calor exterior, más carga térmica de los aires.",
         ev_t + f"; R² de temp_c sobre la hora = {_f(r2_hora)}; VIF con punto_rocio_c = "
                f"{_f(vif)}.", dec_t),
        ("punto_rocio_c", "Más humedad, más carga latente de los aires.", ev_r + ".", dec_r),
        ("humedad relativa", "Carga latente.",
         f"correlación de {corr_hr:.2f} con la temperatura" if corr_hr is not None else
         "correlación de −0,93 con la temperatura", ("descartada (redundante con temp_c; la "
         "humedad entra como punto_rocio_c)")),
        ("temperatura aparente", "Sensación térmica.",
         "se calcula a partir de temperatura, humedad y viento.", "descartada (derivada)"),
        ("variables eléctricas del medidor", "Corriente, potencia, factor de potencia.",
         "las mide el mismo medidor cuya energía se predice.",
         "descartada (no exógenas: harían circular la línea base)"),
        ("número de jóvenes", "Ocupación.", "constante durante el periodo.",
         "descartada como variable (factor estático; un cambio dispara una revisión)"),
    ]
    return pd.DataFrame(filas, columns=["variable", "hipótesis física", "evidencia", "decisión"])


def variables_md(tabla: pd.DataFrame, dias: int, completos: int, alfa: float,
                 fin_seleccion=None) -> str:
    def celda(t):
        return str(t).replace("|", "/")

    lineas = [
        "# Selección de variables",
        "",
        "Generado por `uv run python -m oe3.exploratorio`.",
        "",
        (f"> **Decisiones provisionales**: hay {dias} días operativos de datos ({completos} "
        "completos)"
        + (f" en el periodo de selección, hasta el {fin_seleccion}; el periodo de reporte de la "
           "línea base no interviene" if fin_seleccion is not None else "")
        + f". Significancia α = {alfa} (ISO 50006; Anexo de la Circular 088 de 2023): "
        "una variable es significativa si lo es con errores de OLS y también con errores robustos a la "
        "autocorrelación (HAC)."),
        "",
        "| variable | hipótesis física | evidencia | decisión |",
        "|---|---|---|---|",
        *[f"| {celda(r['variable'])} | {celda(r['hipótesis física'])} | {celda(r['evidencia'])} "
          f"| {celda(r['decisión'])} |" for _, r in tabla.iterrows()],
    ]
    return "\n".join(lineas) + "\n"


# -------------------------------------------------------------------------------- figuras


def _figuras(df, est, carpeta):
    import matplotlib.pyplot as plt

    from oe3.figuras import AZUL, ESTILO, GRIS_VENTANA, NARANJA, TINTA, TINTA_2, TINTA_3

    u = utilizables(df)
    rutas = {}
    carpeta.mkdir(parents=True, exist_ok=True)

    def guardar(fig, nombre):
        rutas[nombre] = carpeta / f"{nombre}.png"
        fig.savefig(rutas[nombre], dpi=120)
        plt.close(fig)

    def titulo(fig, texto):
        fig.suptitle(texto, x=0.01, ha="left", fontsize=12, fontweight="bold", color=TINTA)

    with plt.rc_context(ESTILO):
        # 1. curvas diarias superpuestas por tipo de día
        fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, tipo in zip(ejes, TIPOS_DIA):
            d = u[u["tipo_dia"] == tipo]
            for _, dd in d.groupby("dia_operativo"):
                s = pd.Series(dd["energia_kwh"].to_numpy(), index=_orden_operativo(dd["hora"]))
                s = s.reindex(range(24))
                ax.plot(range(24), s, color=TINTA_3, lw=0.8, alpha=0.7)
            media = d.groupby(_orden_operativo(d["hora"]))["energia_kwh"].mean().reindex(range(24))
            ax.plot(range(24), media, color=AZUL, lw=2.5, label="Promedio")
            ax.set_xticks(range(0, 24, 3), ETIQUETAS_HORA_OPERATIVA[::3])
            ax.set_xlabel("Hora local (día operativo de 06:00 a 06:00)")
            ax.set_title(f"{etiqueta_tipo_dia(tipo)}: {d['dia_operativo'].nunique()} días",
                         loc="left", fontsize=11)
        ejes[0].set_ylabel("Energía por hora (kWh)")
        ejes[1].legend(handles=[plt.Line2D([], [], color=TINTA_3, lw=0.8, label="Cada día"),
                                plt.Line2D([], [], color=AZUL, lw=2.5, label="Promedio")],
                       loc="upper right")
        titulo(fig, "Curvas diarias de energía horaria por tipo de día (horas utilizables)")
        fig.tight_layout()
        guardar(fig, "x1_curvas_diarias")

        # 2. mapa de calor día operativo × hora
        tabla = u.assign(pos=_orden_operativo(u["hora"])).pivot_table(
            index="dia_operativo", columns="pos", values="energia_kwh").reindex(columns=range(24))
        tabla = tabla.reindex(sorted(df["dia_operativo"].unique()))
        fig, ax = plt.subplots(figsize=(11, 0.45 * len(tabla) + 1.8))
        cmap = plt.get_cmap("Blues").with_extremes(bad="#ecebe5")
        im = ax.imshow(np.ma.masked_invalid(tabla.to_numpy()), aspect="auto", cmap=cmap)
        ax.set_xticks(range(24), ETIQUETAS_HORA_OPERATIVA)
        tipos = df.groupby("dia_operativo")["tipo_dia"].first()
        ax.set_yticks(range(len(tabla)), [f"{pd.Timestamp(d):%a %d %b} "
                                          f"({etiqueta_tipo_dia(tipos[d], corta=True)})"
                                          for d in tabla.index])
        ax.set_xlabel("Hora local (día operativo de 06:00 a 06:00)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, label="Energía por hora (kWh)")
        titulo(fig, "Mapa de calor de la energía horaria (gris = hora no utilizable)")
        fig.tight_layout()
        guardar(fig, "x2_mapa_calor")

        # 3. cajas por hora local y tipo de día
        fig, ejes = plt.subplots(2, 1, figsize=(11, 7), sharex=True, sharey=True)
        for ax, tipo in zip(ejes, TIPOS_DIA):
            d = u[u["tipo_dia"] == tipo]
            datos = [d.loc[d["hora"] == h, "energia_kwh"].to_numpy() for h in range(24)]
            ax.boxplot(datos, positions=range(24), widths=0.6, patch_artist=True,
                       boxprops={"facecolor": "#cfe0f5", "edgecolor": AZUL},
                       medianprops={"color": AZUL, "lw": 2}, flierprops={"ms": 3})
            ax.set_ylabel("Energía por hora (kWh)")
            ax.set_title(etiqueta_tipo_dia(tipo), loc="left", fontsize=11)
        ejes[1].set_xticks(range(24), [f"{h:02d}" for h in range(24)])
        ejes[1].set_xlabel("Hora local del día")
        titulo(fig, "Energía horaria por hora local y tipo de día")
        fig.tight_layout()
        guardar(fig, "x3_cajas_hora")

        # 4. ACF y PACF
        fig, ejes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
        banda = 1.96 / np.sqrt(est["n"])
        for ax, clave, nombre in [(ejes[0], "acf", "ACF"), (ejes[1], "pacf", "PACF")]:
            k = np.arange(1, len(est[clave]))
            ax.axhspan(-banda, banda, color=GRIS_VENTANA, zorder=0)
            ax.vlines(k, 0, est[clave][1:], color=AZUL, lw=2)
            ax.axhline(0, color=TINTA_3, lw=1)
            for r in (24, 48, 72):
                ax.axvline(r, color=NARANJA, lw=1, ls="--")
            ax.set_ylabel(nombre)
        ejes[1].set_xlabel("Rezago (horas); líneas a 24, 48 y 72 h")
        titulo(fig, f"Autocorrelación de la energía horaria hasta {len(est['acf']) - 1} rezagos "
                    "(banda: ±1,96/√n)")
        fig.tight_layout()
        guardar(fig, "x4_acf_pacf")

        # 5. STL
        stl = est["stl"]
        t = df["ts_local"].dt.tz_localize(None)
        fig, ejes = plt.subplots(4, 1, figsize=(11, 8), sharex=True)
        for ax, serie, nombre in zip(ejes, [stl.observed, stl.trend, stl.seasonal, stl.resid],
                                     ["Observada", "Tendencia", "Estacional (24 h)", "Residuo"]):
            ax.plot(t, serie, color=AZUL, lw=1.2)
            ax.set_ylabel(f"{nombre}\n(kWh)")
        ejes[-1].set_xlabel("Hora local (America/Bogota)")
        titulo(fig, "Descomposición STL de la energía horaria, periodo 24 h")
        fig.text(0.01, 0.945, f"{est['semanas']:.1f} semanas de datos: el ciclo semanal no se "
                 "puede estimar.", ha="left", fontsize=10, color=TINTA_2)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        guardar(fig, "x5_stl")

        # 6. dispersión frente al clima
        fig, ejes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
        for ax, var, nombre in [(ejes[0], "temp_c", "Temperatura exterior (°C)"),
                                (ejes[1], "punto_rocio_c", "Punto de rocío (°C)")]:
            for dentro, color, etiqueta, marca in [(False, AZUL, "Fuera de la ventana", "o"),
                                                   (True, NARANJA, "Dentro de la ventana", "^")]:
                d = u[u["ventana_aires"].astype(bool) == dentro]
                ax.plot(d[var], d["energia_kwh"], marca, ms=4, color=color, alpha=0.75,
                        label=etiqueta)
            ax.set_xlabel(nombre)
        ejes[0].set_ylabel("Energía por hora (kWh)")
        ejes[0].legend(loc="upper left")
        titulo(fig, "Energía horaria frente al clima, dentro y fuera de la ventana de los aires")
        fig.tight_layout()
        guardar(fig, "x6_clima")
    return rutas


# ------------------------------------------------------------------------------- ejecución


def ejecutar(df: pd.DataFrame, cfg: dict, carpeta_figuras, corr_hr=None) -> dict:
    """Todo el análisis exploratorio. Devuelve un dict con las tablas, los indicadores, el
    Markdown de variables y las rutas de las figuras."""
    from oe3.evaluate import fin_seleccion, periodo_seleccion

    por_dia, por_tipo = descriptores(df, cfg)
    por_dia_semana = descriptores_dia_semana(por_dia)
    est = estructura_temporal(df)
    # La selección de variables forma parte de la selección del modelo: solo ve los días hasta
    # fin_seleccion (nunca el periodo de reporte de la línea base). Los descriptores y las
    # figuras sí cubren todo el dataset.
    sel = periodo_seleccion(df, cfg)
    por_dia_sel, por_tipo_sel = descriptores(sel, cfg)
    u = utilizables(sel)
    r2 = r2_hora_temperatura(u)
    vif = vif_clima(u[u["ventana_aires"].astype(bool)])
    efecto = efecto_clima(sel, cfg)
    tabla = tabla_variables(sel, por_tipo_sel, r2, vif, efecto, corr_hr, cfg)
    dias = sel["dia_operativo"].nunique()
    fin = fin_seleccion(cfg)
    return {"por_dia": por_dia, "por_tipo": por_tipo, "por_dia_semana": por_dia_semana,
            "estructura": est, "r2_hora_temp": r2,
            "vif": vif, "efecto_clima": efecto, "variables": tabla,
            "variables_md": variables_md(tabla, dias, len(por_dia_sel),
                                         cfg["exploratorio"]["alfa"],
                                         None if fin is None else fin.date()),
            "dias": dias, "alfa": cfg["exploratorio"]["alfa"],
            "figuras": _figuras(df, est, carpeta_figuras)}


def main():
    from oe3.features import cargar_clima
    from oe3.models import usar_clima

    cfg = cargar_config()
    df = pd.read_parquet(ruta_datos(cfg, "procesados") / "dataset_horario.parquet")
    clima = cargar_clima(cfg, df.index, omitir_faltantes=not usar_clima(cfg))
    corr_hr = (float(clima["hr_pct"].corr(clima["temp_c"]))
               if clima is not None and "hr_pct" in clima else None)
    r = ejecutar(df, cfg, RAIZ / "reports" / "figuras", corr_hr)
    reportes = RAIZ / "reports"
    pd.concat([r["por_dia"].assign(nivel="día operativo"),
               r["por_tipo"].assign(
                   nivel="promedio por tipo de día")], ignore_index=True)[
        ["nivel", "dia_operativo", "tipo_dia", "dias", "horas_utilizables", "energia_kwh",
         "carga_base_kw", "pico_kw", "factor_carga", "pico_base", "pico_subestimado"]
    ].to_csv(reportes / "descriptores.csv", index=False, float_format="%.4f")
    (reportes / "variables.md").write_text(r["variables_md"], encoding="utf-8")
    print(f"Exploratorio: R² de temp_c sobre la hora = {_f(r['r2_hora_temp'], 3)}; "
          f"VIF = {_f(r['vif'])}; "
          f"{len(r['figuras'])} figuras; reports/descriptores.csv y reports/variables.md")
    return r


if __name__ == "__main__":
    main()
