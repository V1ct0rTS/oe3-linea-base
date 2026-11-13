"""Métricas de ajuste según ASHRAE Guideline 14 (T29).

CV(RMSE) y NMBE se expresan en porcentaje y usan n − p en el denominador (p = número de parámetros
del modelo; p = 0 para predicciones fuera de la muestra). Las parejas con algún valor vacío (NaN)
no se consideran: el código que llama debe contarlas aparte (horas sin predicción).
"""

import numpy as np


def _validos(y, yhat):
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    if y.shape != yhat.shape:
        raise ValueError("y e yhat deben tener la misma longitud.")
    ok = np.isfinite(y) & np.isfinite(yhat)
    return y[ok], yhat[ok]


def _grados_libertad(n, p):
    if n - p <= 0:
        return np.nan
    return n - p


def cv_rmse(y, yhat, p=0):
    """CV(RMSE) en %: sqrt(Σ(y − ŷ)² / (n − p)) / ȳ × 100."""
    y, yhat = _validos(y, yhat)
    gl = _grados_libertad(len(y), p)
    if not len(y) or np.isnan(gl):
        return np.nan
    return float(np.sqrt(np.sum((y - yhat) ** 2) / gl) / np.mean(y) * 100)


def nmbe(y, yhat, p=0):
    """NMBE en %: Σ(y − ŷ) / ((n − p) · ȳ) × 100. Positivo = el modelo subestima."""
    y, yhat = _validos(y, yhat)
    gl = _grados_libertad(len(y), p)
    if not len(y) or np.isnan(gl):
        return np.nan
    return float(np.sum(y - yhat) / (gl * np.mean(y)) * 100)


def r2(y, yhat):
    """Coeficiente de determinación: 1 − Σ(y − ŷ)² / Σ(y − ȳ)²."""
    y, yhat = _validos(y, yhat)
    sst = np.sum((y - np.mean(y)) ** 2) if len(y) else 0.0
    if sst == 0:
        return np.nan
    return float(1 - np.sum((y - yhat) ** 2) / sst)


def mae(y, yhat):
    """Error absoluto medio, en las unidades de y."""
    y, yhat = _validos(y, yhat)
    return float(np.mean(np.abs(y - yhat))) if len(y) else np.nan


def metricas(y, yhat, p=0) -> dict:
    """Las cuatro métricas y el número de parejas válidas."""
    yv, _ = _validos(y, yhat)
    return {"cv_rmse": cv_rmse(y, yhat, p), "nmbe": nmbe(y, yhat, p), "r2": r2(y, yhat),
            "mae": mae(y, yhat), "n": len(yv)}
