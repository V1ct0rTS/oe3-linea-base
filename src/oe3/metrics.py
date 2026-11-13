"""Métricas de ajuste según ASHRAE Guideline 14 (T29).
"""


def cv_rmse(y, yhat, p=0):
    """CV(RMSE) con n − p en el denominador."""
    raise NotImplementedError("Pendiente: T29")


def nmbe(y, yhat, p=0):
    """NMBE; positivo = el modelo subestima."""
    raise NotImplementedError("Pendiente: T29")
