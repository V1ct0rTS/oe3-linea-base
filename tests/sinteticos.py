"""Datos sintéticos pequeños en el formato canónico de extract.py (sin archivos reales)."""

import copy

import numpy as np
import pandas as pd

CFG = {
    "sitio": {
        "medidor": "ARMSTRONG-001",
        "zona_horaria": "America/Bogota",
        "inicio_dia_operativo": "06:00",
        "conductores": ["a", "c"],
    },
    "horario": {
        "laborable": {"noche": ["20:00", "03:00"], "mediodia": ["12:00", "14:00"]},
        "no_laborable": {"noche": ["20:00", "05:00"], "mediodia": ["12:00", "14:00"]},
    },
    "calidad": {
        "cobertura_min_hora": 0.9,
        "corriente_max_sensor_a": 100,
        "frac_max_sobre_rango": 1.0,
        "potencia_max_kw": 30,
        "margen_salto_wh": 20,
        "distancia_max_frontera_min": 5,
        "factor_cobertura_intervalo": 1.5,
        "hampel_k": 3,
        "hampel_n_min": 4,
        "excluir_atipicos": False,
    },
}

PA_W, PC_W = 1800.0, 1200.0  # potencia constante por conductor: 3 kWh por hora


def cfg():
    return copy.deepcopy(CFG)


def lecturas(inicio="2026-11-10 00:00", horas=3, paso_s=10, pa=PA_W, pc=PC_W):
    """Lecturas de ARMSTRONG-001 cada paso_s con potencia constante, contador exacto."""
    idx = pd.date_range(pd.Timestamp(inicio, tz="UTC"), periods=int(horas * 3600 / paso_s) + 1,
                        freq=f"{paso_s}s", name="measured_at")
    t = np.arange(len(idx)) * paso_s
    n = len(idx)
    return pd.DataFrame(
        {
            "meter_id": 1,
            "phase_a_current_a": pa / 120,
            "phase_a_active_power_w": pa,
            "phase_a_total_active_energy_wh": 1000 + pa * t / 3600,
            "phase_c_current_a": pc / 120,
            "phase_c_active_power_w": pc,
            "phase_c_total_active_energy_wh": 500 + pc * t / 3600,
            "uptime_s": np.arange(n) * paso_s,
            "sampling_interval_ms": paso_s * 1000,
        },
        index=idx,
    )


def sin_eventos():
    return pd.DataFrame(
        {
            "inicio_utc": pd.Series([], dtype="datetime64[ns, UTC]"),
            "fin_utc": pd.Series([], dtype="datetime64[ns, UTC]"),
            "tipo": pd.Series([], dtype=object),
            "descripcion": pd.Series([], dtype=object),
            "accion": pd.Series([], dtype=object),
        }
    )
