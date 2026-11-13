"""Prueba de detección del CUSUM tabular por remuestreo (T39).

Las desviaciones diarias con las que se estimó sigma en la versión vigente (fuera de muestra
de los pliegues de validación o, si no hay pliegues suficientes, las del entrenamiento) se
remuestrean con reemplazo (bootstrap) para formar series de deteccion.dias_simulados días. Para
cada magnitud de
deteccion.magnitudes_pct se suma, desde el día deteccion.dia_escalon (contado desde 1), un
escalón igual a esa magnitud en % de la energía diaria media del entrenamiento, y se generan
otras tantas series sin escalón. Se aplica el CUSUM tabular con los mismos k y h que los
disparadores (T37) y se mide:

- probabilidad de detección: fracción de series con escalón cuya primera alarma superior cae
  en el día del escalón o después, dentro del periodo simulado;
- retardo mediano: días desde el escalón hasta esa primera alarma (0 = el mismo día);
- tasa de falsas alarmas: fracción de series sin escalón con alguna alarma (de cualquier lado).

Con pocos días de entrenamiento el remuestreo tiene poca variedad: el resultado es provisional.

Ejecutar ``uv run python -m oe3.deteccion``.
"""

import numpy as np
import pandas as pd

from oe3.config import RAIZ, cargar_config
from oe3.triggers import desviaciones_diarias, estimar_sigma, parametros_cusum


def alarmas_cusum(x: np.ndarray, k: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """CUSUM tabular de dos lados sobre una matriz (series × días), con la misma regla que
    triggers.cusum_tabular (alarma activa mientras S > h, sin reinicio). Devuelve
    (alarma_superior, alarma_inferior), matrices booleanas del mismo tamaño que x."""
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
        # detección = la primera alarma superior ocurre en el día del escalón o después
        # (una alarma anterior es falsa y la serie cuenta como no detectada)
        primera = np.where(al_sup.any(axis=1), al_sup.argmax(axis=1), -1)
        detectada = primera >= inicio
        retardo = primera - inicio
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


def prueba_deteccion(lb: pd.DataFrame, cfg: dict, sigma_info=None):
    """Ejecuta la prueba con la sigma y las desviaciones diarias de la versión vigente
    (``sigma_info``, ver triggers.estimar_sigma); si faltan, se estiman con el entrenamiento.

    Devuelve (tabla, info) con info = sigma, k, h, origen de sigma, días remuestreados y
    energía diaria media del entrenamiento."""
    sigma_info = sigma_info or estimar_sigma(lb, cfg)
    par = parametros_cusum(sigma_info, cfg)
    diarias = desviaciones_diarias(lb, cfg["disparadores"]["horas_min_dia"])
    ent = diarias[(diarias["periodo"] == "entrenamiento") & diarias["completo"]]
    energia_media = float(ent["energia_kwh"].mean())
    desv = np.asarray(sigma_info["desviaciones"], dtype=float)
    rng = np.random.default_rng(cfg["proyecto"]["semilla"])
    tabla = simular(desv, energia_media, par["k"], par["h"], cfg, rng)
    info = {**par, "origen": sigma_info["origen"], "aviso": sigma_info.get("aviso", ""),
            "dias_entrenamiento": len(desv), "energia_media_kwh": energia_media,
            "valores_distintos": int(np.unique(desv.round(6)).size)}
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
                     f"Bootstrap de {info['dias_entrenamiento']} desviaciones diarias "
                     f"({info.get('origen', 'entrenamiento')}), "
                     f"{int(tabla['repeticiones'].iloc[0])} series por magnitud",
                     x=0.01, ha="left", fontsize=12, fontweight="bold", color=TINTA)
        fig.tight_layout()
    return fig


def main(lb=None, sigma_info=None):
    import matplotlib.pyplot as plt

    cfg = cargar_config()
    if lb is None or sigma_info is None:
        from oe3 import baseline
        lb, binfo = baseline.main()
        sigma_info = binfo["sigma_cusum"]
    tabla, info = prueba_deteccion(lb, cfg, sigma_info)
    salida = RAIZ / "reports" / "deteccion.csv"
    tabla.to_csv(salida, index=False, float_format="%.4f")
    fig = figura_deteccion(tabla, info)
    carpeta = RAIZ / "reports" / "figuras"
    carpeta.mkdir(parents=True, exist_ok=True)
    fig.savefig(carpeta / "f_deteccion.png", dpi=130)
    plt.close(fig)
    print(f"Detección: {salida} (sigma diaria {info['sigma']:.2f} kWh de {info['origen']}, "
          f"{info['dias_entrenamiento']} desviaciones diarias)")
    return tabla, info


if __name__ == "__main__":
    main()
