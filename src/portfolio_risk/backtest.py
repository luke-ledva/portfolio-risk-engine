"""Walk-forward backtest with drifting weights, proportional costs and a no-trade band.

Timing. The decision for month t uses returns for months t-W .. t-1 only. The target is then applied to the return of
month t. Weights drift with returns between rebalances. Costs are paid on traded value at the start of the month and
reduce that month's net return; they are not fed back into drift (a small simplification, stated in DESIGN.md).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .optimizers import cvar_min, equal_weight, mean_variance, min_variance, risk_parity
from .risk import ledoit_wolf


@dataclass(frozen=True)
class BacktestConfig:
    window: int = 120
    cost: float = 0.0010      # 10 bp per unit of traded value
    band: float = 0.05        # no-trade band on the largest weight drift
    cap: float = 0.15
    gamma: float = 5.0
    cvar_alpha: float = 0.95


STRATEGIES = ("EW", "MV-S", "MV-H", "RP", "CVaR")


def _targets(R: np.ndarray, t: int, strategy: str, cfg: BacktestConfig) -> tuple[np.ndarray, np.ndarray]:
    """Target weights and the covariance used for them, from returns strictly before month t."""
    hist = R[t - cfg.window:t]
    n = R.shape[1]
    if strategy == "EW":
        return equal_weight(n), ledoit_wolf(hist)
    cov = ledoit_wolf(hist)
    if strategy == "MV-S":
        return min_variance(cov, cfg.cap), cov
    if strategy == "MV-H":
        return mean_variance(hist.mean(axis=0), cov, cfg.gamma, cfg.cap), cov
    if strategy == "RP":
        return risk_parity(cov, cfg.cap), cov
    if strategy == "CVaR":
        return cvar_min(hist, cfg.cvar_alpha, cfg.cap), cov
    raise ValueError(strategy)


def compute_targets(panel_ind: pd.DataFrame, cfg: BacktestConfig, strategies=STRATEGIES) -> dict:
    """Target weights for every out-of-sample month. Computed once per strategy, shared across rebalancing modes."""
    R = panel_ind.to_numpy(float)
    T = len(R)
    out = {}
    for s in strategies:
        W = np.empty((T - cfg.window, R.shape[1]))
        covs = np.empty((T - cfg.window, R.shape[1], R.shape[1]))
        for k, t in enumerate(range(cfg.window, T)):
            W[k], covs[k] = _targets(R, t, s, cfg)
        out[s] = {"weights": W, "cov": covs}
    return out


def simulate(R: np.ndarray, targets: np.ndarray, cfg: BacktestConfig, mode: str) -> pd.DataFrame:
    """Simulate one strategy from precomputed targets. mode: 'monthly' (trade every month) or 'band'."""
    if mode not in ("monthly", "band"):
        raise ValueError(mode)
    n_oos, n = targets.shape
    R_oos = R[cfg.window:]
    w_cur = targets[0].copy()  # initial position: first target, bought at no cost (the start of the sample)
    rows = []
    for k in range(n_oos):
        target = targets[k]
        if mode == "monthly":
            trade = True
        else:
            trade = k == 0 or np.max(np.abs(w_cur - target)) > cfg.band
        if trade:
            turnover = float(np.sum(np.abs(target - w_cur)))
            w_new = target.copy()
        else:
            turnover = 0.0
            w_new = w_cur.copy()
        cost = cfg.cost * turnover
        r = R_oos[k]
        gross = float(w_new @ r)
        net = gross - cost
        w_cur = w_new * (1 + r) / (1 + gross)  # buy-and-hold drift to the next month
        rows.append({"k": k, "gross": gross, "cost": cost, "net": net, "turnover": turnover, "traded": trade,
                     "max_drift": float(np.max(np.abs(w_new - target)))})
    return pd.DataFrame(rows)
