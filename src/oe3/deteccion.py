"""Prueba de detección del CUSUM tabular por remuestreo (T39).

Las desviaciones diarias del entrenamiento (horas utilizables) se remuestrean con reemplazo
(bootstrap) para formar series de deteccion.dias_simulados días. Para cada magnitud de
deteccion.magnitudes_pct se suma, desde el día deteccion.dia_escalon (contado desde 1), un
escalón igual a esa magnitud en % de la energía diaria media del entrenamiento, y se generan
otras tantas series sin escalón. Se aplica el CUSUM tabular con los mismos k y h que los
disparadores (T37) y se mide:

- probabilidad de detección: fracción de series con escalón con una alarma superior en el día
  del escalón o después, dentro del periodo simulado;
- retardo mediano: días desde el escalón hasta esa primera alarma (0 = el mismo día);
- tasa de falsas alarmas: fracción de series sin escalón con alguna alarma (de cualquier lado).

Con pocos días de entrenamiento el remuestreo tiene poca variedad: el resultado es provisional.

Ejecutar ``uv run python -m oe3.deteccion``.
"""

import numpy as np
import pandas as pd

from oe3.config import RAIZ, cargar_config, ruta_datos
from oe3.triggers import desviaciones_diarias, parametros_cusum


def alarmas_cusum(x: np.ndarray, k: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """CUSUM tabular de dos lados sobre una matriz (series × días), con la misma regla que
    triggers.cusum_tabular (reinicio del lado que alarma). Devuelve (alarma_superior,
    alarma_inferior), matrices booleanas del mismo tamaño que x."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    s_sup = np.zeros(x.shape[0])
    s_inf = np.zeros(x.shape[0])
    al_sup = np.zeros(x.shape, bool)
    al_inf = np.zeros(x.shape, bool)
    for t in range(x.shape[1]):
        s_sup = np.maximum(0.0, s_sup + x[:, t] - k)
        s_inf = np.maximum(0.0, s_inf - x[:, t] - k)
        al_sup[:, t] = s_sup > h
        al_inf[:, t] = s_inf > h
        s_sup[al_sup[:, t]] = 0.0
        s_inf[al_inf[:, t]] = 0.0
    return al_sup, al_inf


def simular(desviaciones: np.ndarray, energia_media: float, k: float, h: float, cfg: dict,
            rng: np.random.Generator) -> pd.DataFrame:
    """Tabla por magnitud: escalon_kwh, probabilidad_deteccion, retardo_mediano_dias,
    tasa_falsas_alarmas, repeticiones."""
    p = cfg["deteccion"]
    dias, rep, inicio = p["dias_simulados"], p["repeticiones"], p["dia_escalon"] - 1
    desviaciones = np.asarray(desviaciones, dtype=float)
    filas = []
    for magnitud in p["magnitudes_pct"]:
        escalon = magnitud / 100 * energia_media
        con = rng.choice(desviaciones, size=(rep, dias), replace=True)
        con[:, inicio:] += escalon
        sin = rng.choice(desviaciones, size=(rep, dias), replace=True)

        al_sup, _ = alarmas_cusum(con, k, h)
        tras = al_sup[:, inicio:]
        detectada = tras.any(axis=1)
        retardo = np.where(detectada, tras.argmax(axis=1), -1)
        fa_sup, fa_inf = alarmas_cusum(sin, k, h)
        filas.append({
            "magnitud_pct": magnitud,
            "escalon_kwh_dia": escalon,
            "probabilidad_deteccion": float(detectada.mean()),
            "retardo_mediano_dias": float(np.median(retardo[detectada])) if detectada.any()
            else np.nan,
            "tasa_falsas_alarmas": float((fa_sup | fa_inf).any(axis=1).mean()),
            "repeticiones": rep,
        })
    return pd.DataFrame(filas)


def prueba_deteccion(lb: pd.DataFrame, cfg: dict):
    """Ejecuta la prueba con los datos de entrenamiento de la línea base.

    Devuelve (tabla, info) con info = sigma, k, h, días de entrenamiento y energía media."""
    diarias = desviaciones_diarias(lb)
    ent = diarias[diarias["periodo"] == "entrenamiento"]
    par = parametros_cusum(diarias, cfg)
    energia_media = float(ent["energia_kwh"].mean())
    rng = np.random.default_rng(cfg["proyecto"]["semilla"])
    tabla = simular(ent["desviacion_kwh"].to_numpy(), energia_media, par["k"], par["h"], cfg, rng)
    info = {**par, "dias_entrenamiento": len(ent), "energia_media_kwh": energia_media,
            "valores_distintos": int(ent["desviacion_kwh"].round(6).nunique())}
    return tabla, info


def figura_deteccion(tabla: pd.DataFrame, info: dict):
    """Probabilidad de detección y retardo mediano según la magnitud del escalón."""
    import matplotlib.pyplot as plt

    from oe3.figuras import AZUL, ESTILO, TINTA, TINTA_2

    with plt.rc_context(ESTILO):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
        x = tabla["magnitud_pct"].to_numpy()
        a1.plot(x, tabla["probabilidad_deteccion"] * 100, "-o", color=AZUL, ms=7)
        a1.set_ylim(0, 112)
        a1.set_ylabel("Probabilidad de detección (%)")
        a1.set_title("Probabilidad de detección en el periodo simulado", loc="left", fontsize=11)
        a2.plot(x, tabla["retardo_mediano_dias"], "-o", color=AZUL, ms=7)
        retardo_max = np.nanmax(tabla["retardo_mediano_dias"].to_numpy(float), initial=1.0)
        a2.set_ylim(0, retardo_max * 1.25 + 0.5)
        a2.set_ylabel("Retardo mediano (días desde el escalón)")
        a2.set_title("Retardo mediano hasta la alarma", loc="left", fontsize=11)
        for ax, col, fmt in [(a1, "probabilidad_deteccion", "{:.0%}"),
                             (a2, "retardo_mediano_dias", "{:.1f} d")]:
            ax.set_xticks(x, [f"{m:g} %" for m in x])
            ax.set_xlabel("Escalón (% de la energía diaria media del entrenamiento)")
            for xi, v in zip(x, tabla[col]):
                if np.isfinite(v):
                    y = v * 100 if col == "probabilidad_deteccion" else v
                    ax.annotate(fmt.format(v), (xi, y), xytext=(0, 8), textcoords="offset points",
                                ha="center", fontsize=9, color=TINTA_2)
        fig.suptitle(f"Detección de un escalón con el CUSUM tabular\n"
                     f"Bootstrap de {info['dias_entrenamiento']} días de entrenamiento, "
                     f"{int(tabla['repeticiones'].iloc[0])} series por magnitud",
                     x=0.01, ha="left", fontsize=12, fontweight="bold", color=TINTA)
        fig.tight_layout()
    return fig


def main():
    import matplotlib.pyplot as plt

    cfg = cargar_config()
    lb = pd.read_parquet(ruta_datos(cfg, "procesados") / "linea_base.parquet")
    tabla, info = prueba_deteccion(lb, cfg)
    salida = RAIZ / "reports" / "deteccion.csv"
    tabla.to_csv(salida, index=False, float_format="%.4f")
    fig = figura_deteccion(tabla, info)
    carpeta = RAIZ / "reports" / "figuras"
    carpeta.mkdir(parents=True, exist_ok=True)
    fig.savefig(carpeta / "f_deteccion.png", dpi=130)
    plt.close(fig)
    print(f"Detección: {salida} (sigma diaria {info['sigma']:.2f} kWh, "
          f"{info['dias_entrenamiento']} días de entrenamiento)")
    return tabla, info


if __name__ == "__main__":
    main()
