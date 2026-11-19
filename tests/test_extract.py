"""Lectura de exportaciones de Grafana (T08) con archivos sintéticos."""

import pandas as pd
import pytest

from oe3 import extract

COLUMNAS = ["measured_at", "meter_id", "phase_a_current_a", "phase_a_total_active_energy_wh",
            "quality_status", "extra_values"]
FILAS = [
    [1794003252916, 1, 25.1, 36770, "valid",
     '{"uptime_s":8240,"device_id":"ARMSTRONG-001","sampling_interval_ms":10000}'],
    [1794003242916, 1, 25.0, 36760, "valid",
     '{"uptime_s":8230,"device_id":"ARMSTRONG-001","sampling_interval_ms":10000}'],
    [1794003245000, 2, 30.5, 99999, "valid", '{"uptime_s":15,"phase_status":{"a":"ok"}}'],
]


def _escribir(ruta, sep, encoding):
    lineas = [sep.join(f'"{c}"' for c in COLUMNAS)]
    for f in FILAS:
        campos = [str(v) for v in f[:-1]] + ['"' + f[-1].replace('"', '""') + '"']
        lineas.append(sep.join(campos))
    ruta.write_bytes(("\n".join(lineas) + "\n").encode(encoding))
    return ruta


@pytest.mark.parametrize("sep,encoding", [("\t", "utf-16"), (",", "utf-8")])
def test_lee_ambos_formatos_de_grafana(tmp_path, sep, encoding):
    df = extract.leer_exportacion_grafana(_escribir(tmp_path / "x.csv", sep, encoding))
    assert df.index.name == "measured_at"
    assert str(df.index.tz) == "UTC"
    assert df.index.is_monotonic_increasing
    assert df.index[0] == pd.Timestamp("2026-11-06 22:14:02.916", tz="UTC")
    assert "extra_values" not in df.columns
    assert df["uptime_s"].tolist() == [8230, 15, 8240]
    assert df["sampling_interval_ms"].isna().tolist() == [False, True, False]
    assert df["phase_a_total_active_energy_wh"].tolist() == [36760, 99999, 36770]


def test_filtrar_medidor(tmp_path):
    df = extract.leer_exportacion_grafana(_escribir(tmp_path / "x.csv", ",", "utf-8"))
    sub = extract.filtrar_medidor(df, "ARMSTRONG-001")
    assert (sub["meter_id"] == 1).all() and len(sub) == 2


def _cfg_con_crudos(tmp_path, hash_):
    _escribir(tmp_path / "exp.csv", ",", "utf-8")
    (tmp_path / "MANIFEST.csv").write_text(
        "archivo,sha256,origen,fecha_extraccion,filas,notas\n"
        f"exp.csv,{hash_},grafana-export,2026-11-13,3,\n", encoding="utf-8")
    return {"datos": {"crudos": str(tmp_path)}}


def test_leer_crudos_verifica_el_hash(tmp_path):
    cfg = _cfg_con_crudos(tmp_path, "0" * 64)
    with pytest.raises(ValueError, match="hash"):
        extract.leer_crudos(cfg)
    cfg = _cfg_con_crudos(tmp_path, extract.sha256(tmp_path / "exp.csv"))
    assert len(extract.leer_crudos(cfg)) == 3


# --------------------------------------------- exportación del 19 nov: marcas como texto local

COLUMNAS_TEXTO = ["measured_at", "received_at", "meter_id", "phase_a_total_active_energy_wh",
                  "source_message_id", "extra_values"]
FILAS_TEXTO = [
    ["2026-11-19 12:08:52", "2026-11-19 12:08:53", 1, 1599700, "m-2",
     '{"uptime_s":30,"sampling_interval_ms":2000}'],
    ["2026-11-19 12:08:50", "2026-11-19 12:09:09", 1, 1599690, "m-1",
     '{"uptime_s":28,"sampling_interval_ms":2000}'],
]


def _escribir_texto(ruta, filas=FILAS_TEXTO):
    lineas = [",".join(COLUMNAS_TEXTO)]
    for f in filas:
        lineas.append(",".join([*(str(v) for v in f[:-1]), '"' + f[-1].replace('"', '""') + '"']))
    ruta.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    return ruta


def test_marcas_como_texto_local_se_pasan_a_utc(tmp_path):
    df = extract.leer_exportacion_grafana(_escribir_texto(tmp_path / "x.csv"), "America/Bogota")
    assert str(df.index.tz) == "UTC" and df.index.is_monotonic_increasing
    assert df.index[0] == pd.Timestamp("2026-11-19 17:08:50", tz="UTC")  # Bogotá = UTC − 5
    assert df["received_at"].iloc[0] == pd.Timestamp("2026-11-19 17:09:09", tz="UTC")
    assert df["sampling_interval_ms"].tolist() == [2000, 2000]
    assert df["source_message_id"].tolist() == ["m-1", "m-2"]


def test_marcas_como_texto_sin_zona_exigen_la_zona(tmp_path):
    with pytest.raises(ValueError, match="sin zona"):
        extract.leer_exportacion_grafana(_escribir_texto(tmp_path / "x.csv"))


def test_marcas_como_texto_con_zona_se_respetan():
    serie = pd.Series(["2026-11-19T17:08:50Z", "2026-11-19T12:08:52.500-05:00"])
    utc = extract.marcas_utc(serie, "Asia/Tokyo")  # la zona no se usa: el texto ya la trae
    assert utc.tolist() == [pd.Timestamp("2026-11-19 17:08:50", tz="UTC"),
                            pd.Timestamp("2026-11-19 17:08:52.5", tz="UTC")]


def test_marcas_en_milisegundos_no_dependen_de_la_zona():
    utc = extract.marcas_utc(pd.Series([1794003242916]), "America/Bogota")
    assert utc.iloc[0] == pd.Timestamp("2026-11-06 22:14:02.916", tz="UTC")


def test_sin_extra_values_las_columnas_del_equipo_quedan_vacias(tmp_path):
    ruta = tmp_path / "x.csv"
    ruta.write_text("measured_at,meter_id\n1794003252916,1\n", encoding="utf-8")
    df = extract.leer_exportacion_grafana(ruta)
    assert df["uptime_s"].isna().all() and df["sampling_interval_ms"].isna().all()


def test_leer_crudos_usa_la_zona_del_sitio(tmp_path):
    _escribir_texto(tmp_path / "exp.csv")
    (tmp_path / "MANIFEST.csv").write_text(
        "archivo,sha256,origen,fecha_extraccion,filas,notas\n"
        f"exp.csv,{extract.sha256(tmp_path / 'exp.csv')},grafana-export,2026-11-19,2,\n",
        encoding="utf-8")
    cfg = {"datos": {"crudos": str(tmp_path)}, "sitio": {"zona_horaria": "America/Bogota"}}
    assert extract.leer_crudos(cfg).index[-1] == pd.Timestamp("2026-11-19 17:08:52", tz="UTC")
