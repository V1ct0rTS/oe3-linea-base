"""Extracción de datos crudos (T05, T08).

Formato de la exportación de Grafana: UTF-16, separada por tabulaciones;
measured_at en ms UTC; datos del equipo en JSON en extra_values;
meter_id 1 = ARMSTRONG-001, meter_id 2 = SHELLY-001.
"""


def leer_exportacion_grafana(ruta):
    """Lee una exportación de Grafana y devuelve un DataFrame con índice en UTC."""
    raise NotImplementedError("Pendiente: T08")


def extraer_base(cfg):
    """Consulta la base (solo lectura) y guarda un Parquet congelado con su hash."""
    raise NotImplementedError("Pendiente: T05, T08")
