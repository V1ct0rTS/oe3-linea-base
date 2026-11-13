"""Modelos candidatos de línea base (T26–T28).
"""


def ajustar_m0(train):
    """Perfil típico por hora × tipo de día."""
    raise NotImplementedError("Pendiente: T26")


def ajustar_m1(train):
    """Regresión lineal hora × tipo de día + clima."""
    raise NotImplementedError("Pendiente: T27")


def ajustar_m2(train, cfg):
    """Gradient boosting con las mismas entradas que M1."""
    raise NotImplementedError("Pendiente: T28")
