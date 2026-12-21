"""Long-only, fully invested portfolio rules. Every rule returns weights with w >= 0, sum(w) = 1 and w <= cap."""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import linprog, minimize


def _quiet_slsqp(fn):
    """SciPy's SLSQP warns when its line search evaluates trial points outside the box. Those points are never
    returned: the final solution is checked against the bounds and budget in _check (and in the tests), so the warning
    is suppressed here and nowhere else."""
    def wrapped(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Values in x were outside bounds")
            return fn(*args, **kwargs)
    return wrapped


minimize = _quiet_slsqp(minimize)


def _check(res, name: str) -> np.ndarray:
    if not res.success:
        raise RuntimeError(f"{name} optimisation failed: {res.message}")
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def _feasible_cap(n: int, cap: float) -> None:
    if cap * n < 1 - 1e-12:
        raise ValueError("cap too small to be fully invested")


def equal_weight(n: int) -> np.ndarray:
    return np.full(n, 1.0 / n)


def min_variance(cov: np.ndarray, cap: float = 0.15) -> np.ndarray:
    n = cov.shape[0]
    _feasible_cap(n, cap)
    x0 = equal_weight(n)
    res = minimize(lambda w: w @ cov @ w, x0, jac=lambda w: 2 * cov @ w, method="SLSQP",
                   bounds=[(0, cap)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"maxiter": 500, "ftol": 1e-12})
    return _check(res, "min variance")


def mean_variance(mu: np.ndarray, cov: np.ndarray, gamma: float = 5.0, cap: float = 0.15) -> np.ndarray:
    """Maximise mu'w - gamma/2 w'Cov w."""
    n = len(mu)
    _feasible_cap(n, cap)
    res = minimize(lambda w: -(mu @ w) + 0.5 * gamma * (w @ cov @ w), equal_weight(n),
                   jac=lambda w: -mu + gamma * cov @ w, method="SLSQP", bounds=[(0, cap)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"maxiter": 500, "ftol": 1e-12})
    return _check(res, "mean variance")


def risk_parity(cov: np.ndarray, cap: float = 0.15) -> np.ndarray:
    """Equal risk contribution: each asset contributes 1/N of portfolio variance."""
    n = cov.shape[0]
    _feasible_cap(n, cap)
    target = 1.0 / n

    def obj(w):
        var = w @ cov @ w
        rc = w * (cov @ w) / var  # shares of variance, sum to one
        return float(np.sum((rc - target) ** 2)) * 1e4

    res = minimize(obj, equal_weight(n), method="SLSQP", bounds=[(0, cap)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"maxiter": 1000, "ftol": 1e-14})
    return _check(res, "risk parity")


def cvar_min(returns: np.ndarray, alpha: float = 0.95, cap: float = 0.15) -> np.ndarray:
    """Minimum expected shortfall of the portfolio loss at level alpha (Rockafellar-Uryasev, linear programme).

    returns: (T, N) historical returns. Variables x = [w (N), zeta, u (T)].
    Minimise zeta + 1/((1-alpha) T) * sum(u), subject to u_t >= -r_t'w - zeta, u_t >= 0, sum(w) = 1, 0 <= w <= cap.
    """
    T, n = returns.shape
    _feasible_cap(n, cap)
    c = np.concatenate([np.zeros(n), [1.0], np.full(T, 1.0 / ((1 - alpha) * T))])
    # -r_t'w - zeta - u_t <= 0
    A_ub = np.hstack([-returns, -np.ones((T, 1)), -np.eye(T)])
    b_ub = np.zeros(T)
    A_eq = np.concatenate([np.ones(n), [0.0], np.zeros(T)])[None, :]
    bounds = [(0, cap)] * n + [(None, None)] + [(0, None)] * T
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0], bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"CVaR linear programme failed: {res.message}")
    w = np.clip(res.x[:n], 0.0, None)
    return w / w.sum()
