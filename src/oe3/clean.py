"""Depuración de las series (T10, T11, T13).
"""


def energia_por_intervalo(df):
    """Energía por intervalo desde el totalizador: diferencias, desborde, reinicio."""
    raise NotImplementedError("Pendiente: T10")


def regularizar(df, cfg):
    """Rejilla regular, zona horaria, huecos, duplicados, cobertura."""
    raise NotImplementedError("Pendiente: T11")


def marcar_atipicos(df, cfg):
    """Marca atípicos y lecturas fuera del rango del sensor, sin borrarlos."""
    raise NotImplementedError("Pendiente: T13")
