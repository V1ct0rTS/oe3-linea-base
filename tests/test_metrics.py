"""Métricas ASHRAE Guideline 14 (T29) con valores calculados a mano."""

import numpy as np
import pytest

from oe3 import metrics

# y = [10, 12, 14, 16], ŷ = [11, 11, 13, 15] → residuos y − ŷ = [−1, 1, 1, 1]
# ȳ = 13; Σe² = 4; Σe = 2; Σ|e| = 4; Σ(y − ȳ)² = 9 + 1 + 1 + 9 = 20
Y = [10, 12, 14, 16]
YHAT = [11, 11, 13, 15]


def test_cv_rmse_a_mano():
    # p = 0: sqrt(4 / 4) / 13 × 100 = 7,6923 %
    assert metrics.cv_rmse(Y, YHAT) == pytest.approx(100 / 13)
    # p = 2: sqrt(4 / 2) / 13 × 100 = 10,8786 %
    assert metrics.cv_rmse(Y, YHAT, p=2) == pytest.approx(np.sqrt(2) / 13 * 100)


def test_nmbe_a_mano_y_signo():
    # p = 0: 2 / (4 × 13) × 100 = 3,8462 %; positivo porque ŷ < y en promedio (subestima)
    assert metrics.nmbe(Y, YHAT) == pytest.approx(200 / 52)
    # p = 1: 2 / (3 × 13) × 100 = 5,1282 %
    assert metrics.nmbe(Y, YHAT, p=1) == pytest.approx(200 / 39)
    assert metrics.nmbe([10, 10], [12, 12]) < 0  # sobreestima → negativo


def test_r2_y_mae_a_mano():
    assert metrics.r2(Y, YHAT) == pytest.approx(1 - 4 / 20)  # 0,8
    assert metrics.mae(Y, YHAT) == pytest.approx(1.0)


def test_parejas_con_nan_se_ignoran():
    assert metrics.mae(Y + [20], YHAT + [np.nan]) == pytest.approx(1.0)
    assert metrics.metricas(Y + [20], YHAT + [np.nan])["n"] == 4


def test_sin_grados_de_libertad_da_nan():
    assert np.isnan(metrics.cv_rmse(Y, YHAT, p=4))
    assert np.isnan(metrics.nmbe(Y, YHAT, p=5))
