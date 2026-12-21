"""Covariance estimation and ex-ante risk measures."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.covariance import LedoitWolf


def ledoit_wolf(returns: np.ndarray) -> np.ndarray:
    """Ledoit-Wolf shrunk covariance of a (T, N) return matrix. Always symmetric positive semi-definite."""
    cov = LedoitWolf().fit(returns).covariance_
    return (cov + cov.T) / 2


def risk_shares(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Euler contributions to portfolio variance, as shares that sum to one: w_i (Cov w)_i / w' Cov w."""
    rc = w * (cov @ w)
    total = rc.sum()
    if total <= 0:
        raise ValueError("portfolio variance must be positive")
    return rc / total


def parametric_var_es(w: np.ndarray, cov: np.ndarray, alpha: float) -> tuple[float, float]:
    """Normal VaR and ES at confidence alpha, as positive losses, with zero mean (a conservative convention)."""
    sigma = float(np.sqrt(max(w @ cov @ w, 0.0)))
    z = norm.ppf(alpha)
    var = sigma * z
    es = sigma * norm.pdf(z) / (1 - alpha)
    return var, es
