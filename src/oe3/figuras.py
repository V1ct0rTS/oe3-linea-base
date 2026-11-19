"""Gráficas del pre-análisis (PNG con matplotlib) en reports/figuras/.

Colores: observado = azul, esperado = naranja (par validado para daltonismo); periodos y ventanas
sombreados en grises neutros; texto siempre en tinta neutra. Una sola escala por eje: cuando hay
dos magnitudes distintas (energía e índice) van en paneles separados.

Ejecutar ``uv run python -m oe3.figuras``.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from oe3.config import RAIZ, cargar_config, ruta_datos
from oe3.evaluate import seleccionar_modelo

AZUL, NARANJA, AGUAMARINA = "#2a78d6", "#eb6834", "#1baf7a"
# Color fijo por modelo (primeras tres posiciones de la paleta categórica, validadas por pares).
COLOR_MODELO = {"M0": AZUL, "M1": NARANJA, "M2": AGUAMARINA, "MC": "#7f7f7f"}
TINTA, TINTA_2, TINTA_3 = "#0b0b0b", "#52514e", "#8a8984"
SUPERFICIE, REJILLA = "#fcfcfb", "#e6e5e0"
GRIS_ENTRENAMIENTO, GRIS_REPORTE, GRIS_VENTANA = "#e3e2dc", "#f1efe6", "#ecebe5"
EJE_HORA_LOCAL = "Hora local (America/Bogota)"

ESTILO = {
    "figure.facecolor": SUPERFICIE, "axes.facecolor": SUPERFICIE, "savefig.facecolor": SUPERFICIE,
    "axes.edgecolor": REJILLA, "axes.labelcolor": TINTA_2, "axes.titlecolor": TINTA,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": REJILLA, "grid.linewidth": 0.8,
    "xtick.color": TINTA_2, "ytick.color": TINTA_2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.frameon": False, "legend.fontsize": 9, "lines.linewidth": 1.5,
    "font.family": "sans-serif",
}


def _local(serie: pd.Series) -> pd.Series:
    """Hora local sin zona (matplotlib la dibuja tal cual)."""
    return serie.dt.tz_localize(None)


def _eje_fechas(ax, t=None):
    """Marcas por día; si el tramo dura menos de 3 días, cada 6 horas con fecha y hora."""
    if t is not None and len(t) and (t.max() - t.min()) < pd.Timedelta(days=3):
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    else:
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.set_xlabel(EJE_HORA_LOCAL)


def _leyenda_arriba(ax, handles, ncol):
    """Leyenda en una fila sobre el área de datos, para no tapar las series."""
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=ncol,
              borderaxespad=0.3)


def _sombrear_periodos(ax, lb):
    """Sombrea entrenamiento y reporte; devuelve los parches para la leyenda."""
    parches = []
    for periodo, color, nombre in [("entrenamiento", GRIS_ENTRENAMIENTO, "Periodo de entrenamiento"),
                                   ("reporte", GRIS_REPORTE, "Periodo de reporte")]:
        t = _local(lb.loc[lb["periodo"] == periodo, "ts_local"])
        if len(t):
            ax.axvspan(t.min(), t.max() + pd.Timedelta(hours=1), color=color, zorder=0, lw=0)
            parches.append(Patch(facecolor=color, edgecolor=TINTA_3, lw=0.6, label=nombre))
    return parches


def energia_observada_esperada(lb: pd.DataFrame, modelo: str):
    fig, ax = plt.subplots(figsize=(11, 4.6))
    t = _local(lb["ts_local"])
    parches = _sombrear_periodos(ax, lb)
    ax.plot(t, lb["energia_kwh"], color=AZUL, label="Observada", drawstyle="steps-post")
    ax.plot(t, lb["esperado_kwh"], color=NARANJA, label=f"Esperada ({modelo})",
            drawstyle="steps-post")
    ax.set_ylabel("Energía por hora (kWh)")
    _eje_fechas(ax, t)
    _leyenda_arriba(ax, [*ax.get_lines(), *parches], ncol=4)
    fig.suptitle(f"Energía horaria observada y esperada por la línea base ({modelo})",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TINTA)
    fig.tight_layout()
    return fig


def cusum(lb: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    rep = lb[lb["periodo"] == "reporte"]
    if rep.empty:
        ax.text(0.5, 0.5, "Sin horas en el periodo de reporte", ha="center", va="center",
                color=TINTA_2, transform=ax.transAxes)
    else:
        ax.axhline(0, color=TINTA_3, lw=1)
        ax.plot(_local(rep["ts_local"]), rep["cusum_kwh"], color=AZUL, drawstyle="steps-post")
        ultimo = rep["cusum_kwh"].iloc[-1]
        ax.annotate(f"{ultimo:+.1f} kWh", (_local(rep["ts_local"]).iloc[-1], ultimo),
                    xytext=(6, 0), textcoords="offset points", va="center", color=TINTA)
        _eje_fechas(ax, _local(rep["ts_local"]))
    ax.set_ylabel("Desviación acumulada (kWh)")
    ax.set_title("Desviación acumulada (CUSUM) en el periodo de reporte: observado − esperado, "
                 "solo horas utilizables", loc="left")
    fig.tight_layout()
    return fig


def residuos_entrenamiento(lb: pd.DataFrame):
    ent = lb[(lb["periodo"] == "entrenamiento") & lb["usar_entrenamiento"]
             & lb["desviacion_kwh"].notna()]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7))
    a1.axhline(0, color=TINTA_3, lw=1)
    a1.plot(_local(ent["ts_local"]), ent["desviacion_kwh"], "o", color=AZUL, ms=3.5)
    a1.set_ylabel("Residuo (kWh)")
    a1.set_title("Residuos de entrenamiento en el tiempo (observado − esperado)", loc="left")
    _eje_fechas(a1)
    horas = list(range(24))
    datos = [ent.loc[ent["hora"] == h, "desviacion_kwh"].to_numpy() for h in horas]
    a2.axhline(0, color=TINTA_3, lw=1)
    a2.boxplot(datos, positions=horas, widths=0.6, patch_artist=True,
               boxprops={"facecolor": "#cfe0f5", "edgecolor": AZUL},
               medianprops={"color": AZUL, "lw": 2}, whiskerprops={"color": TINTA_2},
               capprops={"color": TINTA_2},
               flierprops={"marker": "o", "ms": 3, "markeredgecolor": TINTA_3})
    a2.set_xticks(horas)
    a2.set_xlabel("Hora local del día (America/Bogota)")
    a2.set_ylabel("Residuo (kWh)")
    a2.set_title("Residuos de entrenamiento por hora del día", loc="left")
    fig.tight_layout()
    return fig


def enpi_diario(enpi: pd.DataFrame):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 2]})
    x = np.arange(len(enpi))
    etiquetas = [pd.Timestamp(d).strftime("%d %b") for d in enpi.index]
    incompleto = ~enpi["completo"].to_numpy(bool)
    for desplaz, col, color, nombre in [(-0.2, "energia_medida_kwh", AZUL, "Medida"),
                                        (0.2, "energia_esperada_kwh", NARANJA, "Esperada")]:
        barras = a1.bar(x + desplaz, enpi[col], width=0.38, color=color, label=nombre,
                        edgecolor=SUPERFICIE, linewidth=1)
        for b, inc in zip(barras, incompleto):
            if inc:
                b.set_hatch("///")
                b.set_alpha(0.55)
    a1.set_ylabel("Energía del día (kWh)")
    _leyenda_arriba(a1, [
        Patch(facecolor=AZUL, label="Medida"), Patch(facecolor=NARANJA, label="Esperada"),
        Patch(facecolor="#d8d7d1", hatch="///", edgecolor=TINTA_3, label="Día incompleto"),
        Patch(facecolor=GRIS_REPORTE, edgecolor=TINTA_3, lw=0.6, label="Periodo de reporte"),
    ], ncol=4)
    fig.suptitle("EnPI diario: energía medida y esperada por día operativo", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=TINTA)
    a2.axhline(1, color=TINTA_3, lw=1)
    a2.plot(x, enpi["indice"], "-o", color=AZUL, ms=6)
    for xi, (v, p) in enumerate(zip(enpi["indice"], enpi["periodo"])):
        if np.isfinite(v):
            a2.annotate(f"{v:.2f}", (xi, v), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=8, color=TINTA_2)
        if p == "reporte":
            a2.axvspan(xi - 0.5, xi + 0.5, color=GRIS_REPORTE, zorder=0, lw=0)
            a1.axvspan(xi - 0.5, xi + 0.5, color=GRIS_REPORTE, zorder=0, lw=0)
    a2.set_ylabel("Índice observado / esperado")
    a2.set_title("Índice observado / esperado por día (1 = igual a la línea base)", loc="left")
    a2.set_xticks(x, etiquetas)
    a2.set_xlabel("Día operativo (06:00 a 06:00, hora local)")
    fig.tight_layout()
    return fig


def _minutos(hhmm):
    h, m = hhmm.split(":")
    return int(h) + int(m) / 60


def perfil_potencia(lb: pd.DataFrame, horario: dict):
    perfil = lb.groupby(["tipo_dia", "hora"])["p_media_kw"].mean()
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, tipo, nombre in zip(ejes, ["laborable", "finde"],
                                ["Laborable (lunes a viernes)", "Finde (sábado, domingo, festivo)"]):
        for ini, fin in horario[tipo].values():
            a, b = _minutos(ini), _minutos(fin)
            tramos = [(a, b)] if a < b else [(a, 24), (0, b)]
            for x0, x1 in tramos:
                ax.axvspan(x0, x1, color=GRIS_VENTANA, zorder=0, lw=0)
        if tipo in perfil.index.get_level_values(0):
            serie = perfil.loc[tipo].reindex(range(24))
            ax.step(np.arange(25), np.append(serie.to_numpy(), serie.to_numpy()[-1]),
                    where="post", color=AZUL)
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 3))
        ax.set_xlabel("Hora local del día (America/Bogota)")
        ax.set_title(nombre, loc="left", fontsize=11)
    ejes[0].set_ylabel("Potencia media (kW)")
    ejes[1].legend(handles=[Patch(color=GRIS_VENTANA, label="Ventana de los aires")],
                   loc="upper right")
    fig.suptitle("Perfil horario medio de potencia por tipo de día", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", color=TINTA)
    fig.tight_layout()
    return fig


def curva_aprendizaje(curva: pd.DataFrame):
    """CV(RMSE) fuera de muestra según los días de entrenamiento, una línea por modelo."""
    marcadores = {"M0": "o", "M1": "s", "M2": "^", "MC": "D"}  # forma además del color
    with plt.rc_context(ESTILO):
        fig, ax = plt.subplots(figsize=(11, 4.2))
        if curva.empty:
            ax.text(0.5, 0.5, "Sin pliegues de validación: no hay curva de aprendizaje todavía",
                    ha="center", va="center", color=TINTA_2, transform=ax.transAxes)
        else:
            finales = []
            for modelo, d in curva.groupby("modelo"):
                d = d.sort_values("dias_entrenamiento")
                ax.plot(d["dias_entrenamiento"], d["cv_rmse"], "-",
                        marker=marcadores.get(modelo, "o"), ms=7,
                        color=COLOR_MODELO.get(modelo, TINTA_2), label=modelo)
                finales.append([d["cv_rmse"].iloc[-1], modelo, d["dias_entrenamiento"].iloc[-1]])
            # etiquetas directas al final de cada línea, separadas si quedan muy juntas
            separacion = 0.06 * max(curva["cv_rmse"].max(), 1)
            finales.sort()
            for i in range(1, len(finales)):
                finales[i][0] = max(finales[i][0], finales[i - 1][0] + separacion)
            for y, modelo, x in finales:
                ax.annotate(modelo, (x, y), xytext=(10, 0), textcoords="offset points",
                            va="center", color=TINTA, fontsize=9, annotation_clip=False)
            ax.set_xticks(sorted(curva["dias_entrenamiento"].unique()))
            ax.set_ylim(bottom=0)
            _leyenda_arriba(ax, ax.get_lines(), ncol=len(ax.get_lines()))
        ax.set_xlabel("Días de entrenamiento del pliegue")
        ax.set_ylabel("CV(RMSE) fuera de muestra (%)")
        fig.suptitle("Curva de aprendizaje: CV(RMSE) del día de prueba según los días de "
                     "entrenamiento", x=0.01, ha="left", fontsize=12, fontweight="bold",
                     color=TINTA)
        fig.tight_layout()
    return fig


def guardar_figuras(lb, enpi, cfg, modelo, carpeta) -> dict:
    """Genera las cinco figuras en ``carpeta`` y devuelve {nombre: ruta}."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    rutas = {}
    with plt.rc_context(ESTILO):
        for nombre, crear in [
            ("a_energia_observada_esperada", lambda: energia_observada_esperada(lb, modelo)),
            ("b_cusum", lambda: cusum(lb)),
            ("c_residuos_entrenamiento", lambda: residuos_entrenamiento(lb)),
            ("d_enpi_diario", lambda: enpi_diario(enpi)),
            ("e_perfil_potencia", lambda: perfil_potencia(lb, cfg["horario"])),
        ]:
            fig = crear()
            rutas[nombre] = carpeta / f"{nombre}.png"
            fig.savefig(rutas[nombre], dpi=130)
            plt.close(fig)
    return rutas


def main():
    cfg = cargar_config()
    lb = pd.read_parquet(ruta_datos(cfg, "procesados") / "linea_base.parquet")
    enpi = pd.read_csv(RAIZ / "reports" / "enpi_diario.csv", index_col="dia_operativo")
    from oe3.evaluate import leer_matriz

    modelo, _ = seleccionar_modelo(leer_matriz(cfg), cfg)
    rutas = guardar_figuras(lb, enpi, cfg, modelo, RAIZ / "reports" / "figuras")
    print(f"Figuras: {len(rutas)} en {RAIZ / 'reports' / 'figuras'}")
    return rutas


if __name__ == "__main__":
    main()
