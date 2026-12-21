"""Optimizers on problems with known answers."""
import numpy as np
import pytest

from portfolio_risk.optimizers import cvar_min, equal_weight, mean_variance, min_variance, risk_parity
from portfolio_risk.risk import parametric_var_es, risk_shares


def _feasible(w, cap=0.15):
    assert np.all(w >= -1e-9) and np.all(w <= cap + 1e-9)
    assert abs(w.sum() - 1) < 1e-8


def test_min_variance_with_uncorrelated_assets_is_inverse_variance():
    # Diagonal covariance: the minimum-variance weights are proportional to 1/variance. Cap not binding.
    var = np.array([0.04, 0.01, 0.0225, 0.09])
    cov = np.diag(var)
    w = min_variance(cov, cap=1.0)
    expected = (1 / var) / np.sum(1 / var)
    _feasible(w, cap=1.0)
    assert np.allclose(w, expected, atol=1e-4)


def test_min_variance_respects_cap():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(30, 30))
    cov = A @ A.T / 30 + 0.01 * np.eye(30)
    w = min_variance(cov, cap=0.15)
    _feasible(w)


def test_risk_parity_equalises_risk_shares_on_diagonal_covariance():
    var = np.array([0.04, 0.01, 0.0225, 0.09])
    w = risk_parity(np.diag(var), cap=1.0)
    _feasible(w, cap=1.0)
    shares = risk_shares(w, np.diag(var))
    assert np.allclose(shares, 0.25, atol=1e-3)


def test_mean_variance_with_zero_mean_gives_min_variance():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(10, 10))
    cov = A @ A.T / 10 + 0.05 * np.eye(10)
    w_mv = mean_variance(np.zeros(10), cov, gamma=5.0, cap=1.0)
    w_min = min_variance(cov, cap=1.0)
    assert np.allclose(w_mv, w_min, atol=1e-3)


def test_cvar_matches_brute_force_grid_for_two_assets():
    # Two assets. The minimum-ES portfolio is found by brute force on a fine grid of the weight in asset 0 and must match
    # the linear programme's objective value (the weight itself may be flat near the optimum).
    from portfolio_risk.metrics import historical_es
    rng = np.random.default_rng(2)
    R = np.column_stack([rng.normal(0.01, 0.02, 200), rng.normal(0.01, 0.10, 200)])
    w = cvar_min(R, alpha=0.95, cap=1.0)
    _feasible(w, cap=1.0)
    grid = np.linspace(0, 1, 2001)
    es_grid = np.array([historical_es(R @ np.array([g, 1 - g]), 0.95) for g in grid])
    es_lp = historical_es(R @ w, 0.95)
    # The LP is at least as good as the grid (up to solver tolerance), and no better than the grid by more than
    # the grid's own resolution allows. The grid step is 0.0005 in weight.
    assert es_lp <= es_grid.min() + 1e-6
    assert es_lp >= es_grid.min() - 1e-4


def test_cvar_objective_is_not_worse_than_equal_weight():
    from portfolio_risk.metrics import historical_es
    rng = np.random.default_rng(3)
    R = rng.standard_t(4, size=(120, 6)) * 0.03 + 0.005
    w = cvar_min(R, alpha=0.95, cap=1.0)
    assert historical_es(R @ w, 0.95) <= historical_es(R @ equal_weight(6), 0.95) + 1e-9


def test_parametric_var_es_normal_values():
    cov = np.array([[0.04]])
    var, es = parametric_var_es(np.array([1.0]), cov, 0.95)
    assert abs(var - 0.2 * 1.6448536) < 1e-6
    assert abs(es - 0.2 * 2.0627128) < 1e-5
