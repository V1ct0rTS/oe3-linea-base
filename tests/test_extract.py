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
