"""Depuración de las series (T10, T11, T13).

Flujo: lecturas canónicas de ARMSTRONG-001 (ver extract.py) → contador total validado (T10)
→ rejilla horaria UTC con energía, potencia, cobertura y marcas de calidad (T11).
Ejecutar ``uv run python -m oe3.clean`` construye el dataset completo desde los crudos.
"""

import numpy as np
import pandas as pd

from oe3.config import RAIZ, cargar_config, ruta_datos

ACCIONES_QUE_MARCAN = ("marcar", "excluir")
CARGAR = object()  # centinela: leer el clima de data/external


def _segundos(indice: pd.DatetimeIndex) -> np.ndarray:
    """Segundos desde 1970 (float), independiente de la resolución interna del índice."""
    return np.asarray((indice - pd.Timestamp(0, tz="UTC")) / pd.Timedelta(seconds=1), dtype=float)


def _potencia_w(df: pd.DataFrame, conductores) -> pd.Series:
    return sum(df[f"phase_{c}_active_power_w"] for c in conductores)


# --------------------------------------------------------------------------------------- T10


def energia_por_intervalo(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Valida el contador total lectura a lectura y construye un contador corregido continuo.

    contador_wh = suma de phase_<c>_total_active_energy_wh de los conductores de config.yaml.
    Cada incremento entre dos lecturas consecutivas se clasifica en ``salto``:

    - "negativo": el contador bajó (reinicio o desborde del PZEM);
    - "imposible": subió más que potencia_max_kw × Δt + margen_salto_wh;
    - "ok" en otro caso ("inicio" para la primera lectura).

    Los incrementos inválidos no se usan: se sustituyen por la potencia media de las dos lecturas
    por Δt (acotada a [0, potencia máxima × Δt]). Así un reinicio no produce energía negativa ni
    un salto espurio energía excesiva, y el contador corregido sigue siendo continuo.
    """
    q = cfg["calidad"]
    conductores = cfg["sitio"]["conductores"]
    t = _segundos(df.index)
    contador = sum(df[f"phase_{c}_total_active_energy_wh"] for c in conductores).to_numpy(float)
    potencia = _potencia_w(df, conductores).to_numpy(float)

    dt = np.diff(t, prepend=np.nan)
    incremento = np.diff(contador, prepend=np.nan)
    tope = q["potencia_max_kw"] * 1000 * dt / 3600

    salto = np.full(len(t), "ok", dtype=object)
    salto[0] = "inicio"
    salto[1:][incremento[1:] < 0] = "negativo"
    salto[1:][incremento[1:] > tope[1:] + q["margen_salto_wh"]] = "imposible"

    p_media = (potencia + np.roll(potencia, 1)) / 2
    estimado = np.clip(np.nan_to_num(p_media) * dt / 3600, 0, tope)
    usado = np.where(salto == "ok", incremento, estimado)
    usado[0] = 0.0

    return pd.DataFrame(
        {
            "contador_wh": contador,
            "incremento_wh": incremento,
            "salto": salto,
            "contador_corregido_wh": contador[0] + np.cumsum(usado),
        },
        index=df.index,
    )


def energia_horaria(lecturas: pd.DataFrame, energia: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Energía por hora UTC interpolando el contador corregido en cada frontera de hora.

    Solo se incluyen horas completas entre la primera y la última lectura. Una hora es
    "reconstruida" si alguna de sus dos fronteras no tiene una lectura a menos de
    distancia_max_frontera_min, o si contiene un salto inválido del contador.
    """
    t = _segundos(lecturas.index)
    inicio = lecturas.index[0].ceil("h")
    fin = lecturas.index[-1].floor("h")
    fronteras = pd.date_range(inicio, fin, freq="h")
    if len(fronteras) < 2:
        raise ValueError("Se necesitan lecturas que cubran al menos una hora completa.")
    b = _segundos(fronteras)

    contador_b = np.interp(b, t, energia["contador_corregido_wh"].to_numpy(float))

    # distancia de cada frontera a la lectura más cercana
    k = np.searchsorted(t, b)
    antes = np.abs(b - t[np.clip(k - 1, 0, len(t) - 1)])
    despues = np.abs(t[np.clip(k, 0, len(t) - 1)] - b)
    lejos = np.minimum(antes, despues) > cfg["calidad"]["distancia_max_frontera_min"] * 60

    horas = fronteras[:-1]
    # un salto inválido entre t[i-1] y t[i] afecta a todas las horas que toca ese intervalo
    invalidos = np.flatnonzero(energia["salto"].isin(["negativo", "imposible"]).to_numpy())
    con_salto = np.zeros(len(horas), dtype=int)
    for i in invalidos:
        desde = np.searchsorted(b, t[i - 1], side="right") - 1
        hasta = np.searchsorted(b, t[i], side="left") - 1
        con_salto[max(desde, 0): min(hasta, len(horas) - 1) + 1] += 1

    return pd.DataFrame(
        {
            "energia_kwh": np.diff(contador_b) / 1000,
            "n_saltos_invalidos": con_salto,
            "reconstruida": lejos[:-1] | lejos[1:] | (con_salto > 0),
        },
        index=pd.DatetimeIndex(horas, name="hora_utc"),
    )


# --------------------------------------------------------------------------------------- T11


def cobertura_horaria(lecturas: pd.DataFrame, horas: pd.DatetimeIndex, factor: float) -> np.ndarray:
    """Fracción de cada hora cubierta por lecturas.

    Cada lectura cubre desde su marca hasta la siguiente lectura, sin pasar de
    factor × su intervalo de muestreo (sampling_interval_ms; si falta, la mediana de Δt).
    """
    t = _segundos(lecturas.index)
    paso = lecturas["sampling_interval_ms"].to_numpy(float) / 1000
    mediana = np.median(np.diff(t)) if len(t) > 1 else 0.0
    paso = np.where(np.isfinite(paso) & (paso > 0), paso, mediana)
    siguiente = np.append(t[1:], np.inf)
    fin = np.minimum(siguiente, t + factor * paso)
    acumulado = np.concatenate([[0.0], np.cumsum(fin - t)])

    def cubierto_hasta(x):
        k = np.searchsorted(t, x, side="left")  # lecturas que empiezan antes de x
        exceso = np.where(k > 0, np.maximum(fin[np.maximum(k - 1, 0)] - x, 0), 0)
        return acumulado[k] - exceso

    b = _segundos(horas)
    return (cubierto_hasta(b + 3600) - cubierto_hasta(b)) / 3600


def regularizar(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rejilla horaria UTC: energía, potencia, número de lecturas, cobertura y rango del sensor."""
    conductores = cfg["sitio"]["conductores"]
    q = cfg["calidad"]
    energia = energia_por_intervalo(df, cfg)
    horario = energia_horaria(df, energia, cfg)

    hora = df.index.floor("h")
    potencia_kw = _potencia_w(df, conductores) / 1000
    corriente_max = df[[f"phase_{c}_current_a" for c in conductores]].max(axis=1)
    sobre_rango = (corriente_max > q["corriente_max_sensor_a"]).astype(float)
    agregado = pd.DataFrame(
        {"p": potencia_kw.to_numpy(), "i": corriente_max.to_numpy(),
         "sobre": sobre_rango.to_numpy()}, index=hora
    ).groupby(level=0).agg(
        p_media_kw=("p", "mean"),
        p_max_kw=("p", "max"),
        n_lecturas=("p", "size"),
        i_max=("i", "max"),
        frac_sobre_rango=("sobre", "mean"),
    ).reindex(horario.index)

    horario["p_media_kw"] = agregado["p_media_kw"]
    horario["p_max_kw"] = agregado["p_max_kw"]
    horario["n_lecturas"] = agregado["n_lecturas"].fillna(0).astype(int)
    horario["cobertura"] = cobertura_horaria(df, horario.index, q["factor_cobertura_intervalo"])
    horario["fuera_rango_sensor"] = (agregado["i_max"] > q["corriente_max_sensor_a"]).to_numpy()
    # fracción de lecturas de la hora con alguna corriente sobre el rango (vacía sin lecturas)
    horario["frac_sobre_rango"] = agregado["frac_sobre_rango"].to_numpy()
    return horario


def leer_eventos(ruta=None) -> pd.DataFrame:
    ev = pd.read_csv(ruta or RAIZ / "eventos.csv")
    ev["inicio_utc"] = pd.to_datetime(ev["inicio_utc"], utc=True)
    ev["fin_utc"] = pd.to_datetime(ev["fin_utc"], utc=True)
    return ev


def marcar_calidad(horario: pd.DataFrame, eventos: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Columnas evento, marca y usar_entrenamiento.

    Una hora es "evento" si se cruza con un evento cuya acción es "marcar" o "excluir" (un evento
    sin fin se toma como instantáneo). Si una hora cumple varias condiciones, marca guarda la de
    mayor prioridad: evento > reconstruida > fuera_rango_sensor > ok; las columnas booleanas
    conservan todas.

    usar_entrenamiento: sin evento, no reconstruida, cobertura >= calidad.cobertura_min_hora y
    frac_sobre_rango <= calidad.frac_max_sobre_rango. La saturación del sensor
    (fuera_rango_sensor) es una marca informativa: solo excluye la hora si la fracción de
    lecturas saturadas supera ese umbral (con 1.0 no excluye ninguna).
    """
    out = horario.copy()
    ini_h = out.index
    fin_h = ini_h + pd.Timedelta(hours=1)
    evento = np.zeros(len(out), dtype=bool)
    for _, e in eventos[eventos["accion"].isin(ACCIONES_QUE_MARCAN)].iterrows():
        ini_e = e["inicio_utc"]
        fin_e = e["fin_utc"] if pd.notna(e["fin_utc"]) else ini_e + pd.Timedelta(1, "ns")
        evento |= np.asarray((ini_h < fin_e) & (fin_h > ini_e))
    out["evento"] = evento

    out["marca"] = np.select(
        [out["evento"], out["reconstruida"], out["fuera_rango_sensor"]],
        ["evento", "reconstruida", "fuera_rango_sensor"],
        default="ok",
    )
    q = cfg["calidad"]
    saturada = (out["frac_sobre_rango"] > q["frac_max_sobre_rango"]).to_numpy()
    out["usar_entrenamiento"] = (
        ~out["evento"].to_numpy() & ~out["reconstruida"].to_numpy()
        & (out["cobertura"] >= q["cobertura_min_hora"]).to_numpy() & ~saturada
    )
    return out


def marcar_atipicos(df, cfg):
    """Marca atípicos y lecturas fuera del rango del sensor, sin borrarlos."""
    raise NotImplementedError("Pendiente: T13")


# ------------------------------------------------------------------------------ dataset y reporte


def construir_dataset(cfg: dict, crudos: pd.DataFrame | None = None, eventos=None, clima=CARGAR):
    """De los crudos al dataset horario depurado, sin pasos manuales.

    Devuelve (dataset, avisos). Los argumentos opcionales permiten probar con datos sintéticos;
    ``clima=None`` significa "sin clima".
    """
    from oe3 import extract, features

    avisos = []
    if crudos is None:
        crudos = extract.leer_crudos(cfg)
    lecturas = extract.filtrar_medidor(crudos, cfg["sitio"]["medidor"])
    horario = regularizar(lecturas, cfg)
    horario = marcar_calidad(horario, leer_eventos() if eventos is None else eventos, cfg)
    horario = features.agregar_calendario(horario, cfg)
    if clima is CARGAR:
        clima = features.cargar_clima(cfg, horario.index)
        if clima is not None:
            avisos.append(f"Clima tomado de {clima.attrs['archivo']}.")
            if "aviso" in clima.attrs:
                avisos.append(clima.attrs["aviso"])
    if clima is None:
        avisos.append("No hay clima registrado en data/raw/MANIFEST.csv (T07): temp_c y "
                      "punto_rocio_c quedan vacías.")
    ds = features.unir_clima(horario, clima)
    sin_clima = int(ds["temp_c"].isna().sum())
    if clima is not None and sin_clima:
        primera = ds.index[ds["temp_c"].isna()][0]
        avisos.append(f"{sin_clima} horas sin clima porque la descarga no cubre h y h+1 "
                      f"(la primera: {primera:%Y-%m-%d %H:%M} UTC).")
    return ds, avisos


def informe_calidad(ds: pd.DataFrame, cfg: dict, avisos=()) -> str:
    """Reporte en Markdown de la calidad del dataset horario."""
    marcas = ds["marca"].value_counts().reindex(
        ["ok", "reconstruida", "fuera_rango_sensor", "evento"], fill_value=0)
    por_dia = ds.groupby("dia_operativo").agg(
        tipo_dia=("tipo_dia", "first"),
        horas=("energia_kwh", "size"),
        cobertura_media=("cobertura", "mean"),
        horas_usables=("usar_entrenamiento", "sum"),
        energia_kwh=("energia_kwh", "sum"),
    )
    q = cfg["calidad"]
    cobertura_baja = int((~ds["evento"] & ~ds["reconstruida"]
                          & (ds["cobertura"] < q["cobertura_min_hora"])).sum())
    lineas = [
        "# Calidad del dataset horario",
        "",
        ("Generado por `uv run python -m oe3.clean` a partir del crudo vigente de "
        "`data/raw/MANIFEST.csv`. No editar a mano."),
        "",
        (f"- Rango (UTC): {ds.index[0]:%Y-%m-%d %H:%M} a "
        f"{ds.index[-1] + pd.Timedelta(hours=1):%Y-%m-%d %H:%M}"),
        f"- Horas totales: {len(ds)}",
        (f"- Horas usables para entrenar: {int(ds['usar_entrenamiento'].sum())} "
        f"(sin evento, no reconstruidas, cobertura ≥ {q['cobertura_min_hora']} y fracción de "
        f"lecturas saturadas ≤ {q['frac_max_sobre_rango']})"),
        (f"- Horas sin evento ni reconstrucción pero con cobertura < "
        f"{q['cobertura_min_hora']}: {cobertura_baja}"),
        (f"- Horas con lecturas sobre el rango del sensor (fuera_rango_sensor, informativa): "
        f"{int(ds['fuera_rango_sensor'].sum())}; fracción media de lecturas saturadas en ellas: "
        f"{ds.loc[ds['fuera_rango_sensor'], 'frac_sobre_rango'].mean():.3f}"),
        f"- Energía total: {ds['energia_kwh'].sum():.1f} kWh",
        "",
        "## Horas por marca",
        "",
        ("Si una hora cumple varias condiciones, la marca es la de mayor prioridad "
        "(evento > reconstruida > fuera_rango_sensor > ok). fuera_rango_sensor es informativa: "
        "la hora se usa para entrenar salvo que la fracción de lecturas saturadas supere "
        f"calidad.frac_max_sobre_rango ({q['frac_max_sobre_rango']})."),
        "",
        "| marca | horas |",
        "|---|---:|",
        *[f"| {m} | {n} |" for m, n in marcas.items()],
        "",
        ("Condiciones (no excluyentes): "
        f"reconstruida {int(ds['reconstruida'].sum())}, "
        f"fuera_rango_sensor {int(ds['fuera_rango_sensor'].sum())}, "
        f"evento {int(ds['evento'].sum())}, "
        f"horas con saltos inválidos del contador {int((ds['n_saltos_invalidos'] > 0).sum())}."),
        "",
        "## Cobertura media por día operativo",
        "",
        "Los días de los extremos están incompletos (menos de 24 horas).",
        "",
        "| día operativo | tipo | horas | cobertura media | horas usables | energía (kWh) |",
        "|---|---|---:|---:|---:|---:|",
        *[
            f"| {d} | {r.tipo_dia} | {r.horas} | {r.cobertura_media:.3f} | "
            f"{int(r.horas_usables)} | {r.energia_kwh:.1f} |"
            for d, r in por_dia.iterrows()
        ],
    ]
    if avisos:
        lineas += ["", "## Avisos", "", *[f"- {a}" for a in avisos]]
    return "\n".join(lineas) + "\n"


def main():
    cfg = cargar_config()
    ds, avisos = construir_dataset(cfg)
    salida = ruta_datos(cfg, "procesados") / "dataset_horario.parquet"
    salida.parent.mkdir(parents=True, exist_ok=True)
    ds.to_parquet(salida)
    reporte = RAIZ / "reports" / "calidad_dataset.md"
    reporte.parent.mkdir(parents=True, exist_ok=True)
    reporte.write_text(informe_calidad(ds, cfg, avisos), encoding="utf-8")
    print(f"Dataset: {salida} ({len(ds)} horas)")
    print(f"Reporte: {reporte}")
    for a in avisos:
        print(f"AVISO: {a}")


if __name__ == "__main__":
    main()
