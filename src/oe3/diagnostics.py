"""Diagnóstico de residuos (T30).

Para las predicciones fuera de muestra de cada modelo (pliegues de validación) y para el
entrenamiento de la versión vigente (dentro de la muestra):

- figuras: residuo frente al tiempo, al valor ajustado, por hora, por tipo de día y frente a la
  temperatura, y la ACF hasta 48 rezagos;
- estadísticos: rho1 (autocorrelación de orden 1), Durbin-Watson, Ljung-Box con 24 rezagos y
  n efectivo = n(1 − rho1)/(1 + rho1), según ASHRAE Guideline 14.

Los residuos se ordenan en una serie horaria regular: las horas sin residuo (no utilizables, sin
predicción o fuera de los días de prueba) quedan vacías, de modo que la ACF, rho1 y DW solo
emparejan horas realmente consecutivas. Como con huecos hay menos pares que observaciones, cada
suma de pares se escala por (n − k)/(pares válidos con rezago k); sin huecos el factor es 1 y
las fórmulas son las habituales. Sin esa corrección, rho1 y DW salen sesgados hacia abajo.

Ejecutar ``uv run python -m oe3.diagnostics``.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2

from oe3.config import RAIZ, cargar_config, ruta_datos
from oe3.features import TIPOS_DIA, etiqueta_tipo_dia

REZAGOS_ACF = 48
REZAGOS_LJUNG_BOX = 24


def serie_residuos(pred: pd.DataFrame) -> pd.Series:
    """Residuos (observado − predicho) de las horas utilizables con predicción, en una serie
    horaria regular indexada por ts_utc (huecos = NaN)."""
    if pred is None or len(pred) == 0:
        return pd.Series(dtype=float)
    p = pred[pred["usar_entrenamiento"].astype(bool) & pred["predicho"].notna()]
    if p.empty:
        return pd.Series(dtype=float)
    res = pd.Series((p["observado"] - p["predicho"]).to_numpy(float),
                    index=pd.DatetimeIndex(pd.to_datetime(p["ts_utc"], utc=True))).sort_index()
    res = res[~res.index.duplicated()]
    return res.reindex(pd.date_range(res.index.min(), res.index.max(), freq="h"))


def acf_con_huecos(x: np.ndarray, rezagos: int) -> np.ndarray:
    """ACF de una serie con huecos (NaN): rₖ = Σ(eₜ − ē)(eₜ₋ₖ − ē) / Σ(eₜ − ē)² × (n − k)/mₖ,
    con la suma sobre los mₖ pares en que ambos valores existen. Sin huecos, mₖ = n − k y es la
    ACF habitual."""
    d = x - np.nanmean(x)
    n = int(np.isfinite(x).sum())
    den = np.nansum(d ** 2)
    r = np.full(rezagos + 1, np.nan)
    r[0] = 1.0
    for k in range(1, rezagos + 1):
        prod = d[k:] * d[:-k]
        pares = int(np.isfinite(prod).sum())
        if pares:
            r[k] = np.nansum(prod) / den * (n - k) / pares
    return r


def estadisticos_residuos(serie: pd.Series) -> dict:
    """n, media, desv, rho1, durbin_watson, ljung_box_p, n_efectivo y acf (rezagos 0..48).

    - rho1 = r₁ (acf_con_huecos): Σ(eₜ − ē)(eₜ₋₁ − ē) / Σ(eₜ − ē)², con pares consecutivos;
    - DW = Σ(eₜ − eₜ₋₁)² / Σeₜ² × (n − 1)/m₁, con los m₁ pares consecutivos;
    - Ljung-Box: Q = n(n + 2) Σₖ rₖ² / (n − k), k = 1..24, p = P(χ²₂₄ > Q);
    - n efectivo = n(1 − rho1)/(1 + rho1).
    """
    x = np.asarray(serie, dtype=float)
    n = int(np.isfinite(x).sum())
    vacio = {"n": n, "media": np.nan, "desv": np.nan, "rho1": np.nan, "durbin_watson": np.nan,
             "ljung_box_p": np.nan, "n_efectivo": np.nan, "acf": np.array([])}
    validos = x[np.isfinite(x)]
    if n < 3 or np.allclose(validos, validos[0]):
        # sin variación (p. ej., ajuste perfecto) la autocorrelación no está definida
        return {**vacio, "media": float(validos.mean()) if n else np.nan,
                "desv": float(validos.std(ddof=1)) if n > 1 else np.nan}
    rezagos = min(REZAGOS_ACF, len(x) - 1)
    r = acf_con_huecos(x, rezagos)
    rho1 = float(r[1])
    dif = np.diff(x)
    pares = int(np.isfinite(dif).sum())
    dw = (float(np.nansum(dif ** 2) / np.sum(validos ** 2) * (n - 1) / pares) if pares
          else np.nan)
    if rezagos >= REZAGOS_LJUNG_BOX and n > REZAGOS_LJUNG_BOX + 1:
        k = np.arange(1, REZAGOS_LJUNG_BOX + 1)
        q = n * (n + 2) * np.nansum(r[k] ** 2 / (n - k))
        lb_p = float(chi2.sf(q, REZAGOS_LJUNG_BOX))
    else:
        lb_p = np.nan
    return {"n": n, "media": float(validos.mean()), "desv": float(validos.std(ddof=1)),
            "rho1": rho1, "durbin_watson": dw, "ljung_box_p": lb_p,
            "n_efectivo": n * (1 - rho1) / (1 + rho1), "acf": r}


def diagnosticar_residuos(residuos: pd.Series, df: pd.DataFrame, titulo: str):
    """Estadísticos y figura de diagnóstico.

    ``residuos``: serie horaria regular (serie_residuos). ``df``: filas del dataset con, al menos,
    ts_local, hora, tipo_dia y temp_c, indexadas por hora UTC; ``df["ajustado"]`` es el valor
    predicho. Devuelve (estadisticos, figura).
    """
    import matplotlib.pyplot as plt

    from oe3.figuras import AZUL, ESTILO, TINTA, TINTA_2, TINTA_3

    est = estadisticos_residuos(residuos)
    r = residuos.dropna()
    d = df.reindex(r.index)
    with plt.rc_context(ESTILO):
        fig, ejes = plt.subplots(3, 2, figsize=(11, 10))
        a = ejes.ravel()
        if len(r):
            import matplotlib.dates as mdates

            t = d["ts_local"].dt.tz_localize(None)
            a[0].plot(t, r, "o", ms=2.5, color=AZUL)
            a[0].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
            a[0].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
            a[0].set_xlabel("Hora local (America/Bogota)")
            a[1].plot(d["ajustado"], r, "o", ms=2.5, color=AZUL)
            horas = list(range(24))
            a[2].boxplot([r[d["hora"] == h].to_numpy() for h in horas], positions=horas,
                         widths=0.6, medianprops={"color": AZUL}, flierprops={"ms": 2})
            a[2].set_xticks(range(0, 24, 3), [str(h) for h in range(0, 24, 3)])
            tipos = TIPOS_DIA
            a[3].boxplot([r[d["tipo_dia"] == tp].to_numpy() for tp in tipos], widths=0.5,
                         medianprops={"color": AZUL})
            a[3].set_xticks([1, 2], [etiqueta_tipo_dia(tp, corta=True) for tp in tipos])
            a[4].plot(d["temp_c"], r, "o", ms=2.5, color=AZUL)
        for ax in a[:5]:
            ax.axhline(0, color=TINTA_3, lw=1)
            ax.set_ylabel("Residuo (kWh)")
        a[1].set_xlabel("Valor ajustado (kWh)")
        a[2].set_xlabel("Hora local del día")
        a[3].set_xlabel("Tipo de día")
        a[4].set_xlabel("Temperatura exterior (°C)")
        for ax, tt in zip(a, ["Residuo en el tiempo", "Residuo frente al valor ajustado",
                              "Residuo por hora del día", "Residuo por tipo de día",
                              "Residuo frente a la temperatura",
                              f"ACF hasta {REZAGOS_ACF} rezagos (horas)"]):
            ax.set_title(tt, loc="left", fontsize=10.5)
        if len(est["acf"]) > 1:
            k = np.arange(1, len(est["acf"]))
            a[5].vlines(k, 0, est["acf"][1:], color=AZUL, lw=2)
            banda = 1.96 / np.sqrt(est["n"])
            a[5].axhspan(-banda, banda, color="#ecebe5", zorder=0)
            a[5].axhline(0, color=TINTA_3, lw=1)
        a[5].set_xlabel("Rezago (horas)")
        a[5].set_ylabel("Autocorrelación")
        fig.suptitle(titulo, x=0.01, ha="left", fontsize=12, fontweight="bold", color=TINTA)
        fig.text(0.01, 0.950, f"n = {est['n']}, rho1 = {est['rho1']:.2f}, "
                 f"DW = {est['durbin_watson']:.2f}, n efectivo = {est['n_efectivo']:.0f}",
                 ha="left", fontsize=10.5, color=TINTA_2)
        fig.text(0.01, 0.005, "Banda gris de la ACF: ±1,96/√n.", color=TINTA_2, fontsize=8)
        fig.tight_layout(rect=(0, 0.015, 1, 0.945))
    return est, fig


def tabla_residuos_md(filas: list[dict], aviso: str = "") -> str:
    def f(v, dec=2):
        return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else \
            f"{v:.{dec}f}"

    lineas = [
        "# Diagnóstico de residuos",
        "",
        ("Generado por `uv run python -m oe3.diagnostics`. Residuos = observado − predicho en las "
        "horas utilizables. rho1 = autocorrelación de orden 1; DW = Durbin-Watson (≈ 2 sin "
        "autocorrelación); Ljung-Box con 24 rezagos (p pequeño = hay autocorrelación); "
        "n efectivo = n(1 − rho1)/(1 + rho1) (ASHRAE Guideline 14)."),
        "",
    ]
    if aviso:
        lineas += [f"> {aviso}", ""]
    lineas += [
        ("| modelo | residuos | n | media (kWh) | desv. (kWh) | rho1 | DW | p Ljung-Box | "
        "n efectivo |"),
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        *[f"| {r['modelo']} | {r['origen']} | {r['n']} | {f(r['media'])} | {f(r['desv'])} | "
          f"{f(r['rho1'])} | {f(r['durbin_watson'])} | {f(r['ljung_box_p'], 3)} | "
          f"{f(r['n_efectivo'], 0)} |" for r in filas],
    ]
    return "\n".join(lineas) + "\n"


def ejecutar(cfg, df, predicciones, lb, version_id, carpeta_figuras, aviso=""):
    """Diagnóstico de todos los modelos y de la versión vigente. Devuelve (filas, rutas,
    markdown)."""
    import matplotlib.pyplot as plt

    filas, rutas = [], {}
    casos = []
    for modelo in sorted(predicciones["modelo"].unique()) if len(predicciones) else []:
        p = predicciones[predicciones["modelo"] == modelo]
        res = serie_residuos(p)
        ajustado = pd.Series(p["predicho"].to_numpy(),
                             index=pd.DatetimeIndex(pd.to_datetime(p["ts_utc"], utc=True)))
        casos.append((modelo, "fuera de muestra (pliegues)", res,
                      ajustado[~ajustado.index.duplicated()], f"g_residuos_{modelo}"))
    if lb is not None:
        ent = lb[(lb["periodo"] == "entrenamiento") & lb["usar_entrenamiento"].astype(bool)]
        pred = pd.DataFrame({"ts_utc": ent.index, "observado": ent["energia_kwh"],
                             "predicho": ent["esperado_kwh"], "usar_entrenamiento": True})
        casos.append((f"{version_id} (vigente)", "dentro de la muestra (entrenamiento)",
                      serie_residuos(pred), ent["esperado_kwh"], "g_residuos_vigente"))
    carpeta_figuras.mkdir(parents=True, exist_ok=True)
    for modelo, origen, res, ajustado, archivo in casos:
        datos = df.copy()
        datos["ajustado"] = ajustado.reindex(df.index)
        est, fig = diagnosticar_residuos(res, datos, f"Residuos de {modelo}, {origen}")
        rutas[archivo] = carpeta_figuras / f"{archivo}.png"
        fig.savefig(rutas[archivo], dpi=120)
        plt.close(fig)
        filas.append({"modelo": modelo, "origen": origen,
                      **{k: v for k, v in est.items() if k != "acf"}})
    return filas, rutas, tabla_residuos_md(filas, aviso)


def main(lb=None, version_id=None):
    cfg = cargar_config()
    procesados = ruta_datos(cfg, "procesados")
    df = pd.read_parquet(procesados / "dataset_horario.parquet")
    ruta_pred = procesados / "predicciones.parquet"
    pred = pd.read_parquet(ruta_pred) if ruta_pred.exists() else pd.DataFrame()
    if lb is None:
        lb = pd.read_parquet(procesados / "linea_base.parquet")
    if version_id is None:
        from oe3.registry import leer_registro, rutas
        reg = leer_registro(rutas(cfg)[0])
        vig = reg[reg["estado"] == "vigente"]
        version_id = vig["id"].iloc[-1] if len(vig) else None
    matriz = RAIZ / "reports" / "matriz_modelos.md"
    aviso = ""
    if matriz.exists() and "no es un resultado" in matriz.read_text(encoding="utf-8"):
        aviso = ("**Corrida de prueba del flujo, no es un resultado**: los residuos fuera de "
                 "muestra vienen de una evaluación con la ventana inicial sobrescrita.")
    filas, rutas, md = ejecutar(cfg, df, pred, lb, version_id or "versión", RAIZ / "reports"
                                / "figuras", aviso)
    (RAIZ / "reports" / "residuos.md").write_text(md, encoding="utf-8")
    print(f"Residuos: {len(filas)} diagnósticos -> {RAIZ / 'reports' / 'residuos.md'}")
    return filas, rutas, md


if __name__ == "__main__":
    main()
