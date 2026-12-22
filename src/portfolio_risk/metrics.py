"""Performance, tail-risk and inference helpers for monthly return series."""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats as sps

MONTHS = 12
MIN_BLOCKS = 10


def ann_mean(r: np.ndarray) -> float:
    return float(np.mean(r) * MONTHS)


def ann_vol(r: np.ndarray) -> float:
    return float(np.std(r, ddof=1) * np.sqrt(MONTHS))


def sharpe(r: np.ndarray, rf: np.ndarray) -> float:
    ex = np.asarray(r) - np.asarray(rf)
    sd = np.std(ex, ddof=1)
    return float(np.mean(ex) / sd * np.sqrt(MONTHS)) if sd > 0 else np.nan


def max_drawdown(r: np.ndarray) -> float:
    wealth = np.cumprod(1 + np.asarray(r))
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    return float((wealth / peak - 1).min())


def historical_es(r: np.ndarray, alpha: float) -> float:
    """Expected shortfall at level alpha, as a positive loss, in the Rockafellar-Uryasev form.

    ES = min over zeta of { zeta + E[(L - zeta)+] / (1 - alpha) }, with L = -r, evaluated exactly on the empirical
    distribution (the minimum is attained at an order statistic). This is the same risk measure the CVaR optimiser
    minimises, so reported ES and optimised ES are comparable.
    """
    L = np.sort(-np.asarray(r, dtype=float))         # losses, ascending
    T = len(L)
    # f(zeta_k) at each order statistic zeta_k = L[k]; excess sum over j > k is the sum of (L_j - L_k)
    tail_sum = np.cumsum(L[::-1])[::-1]               # tail_sum[k] = sum_{j >= k} L_j
    counts = T - np.arange(T)
    excess = tail_sum - counts * L
    f = L + excess / (T * (1 - alpha))
    return float(f.min())


def kupiec_pvalue(exceedances: int, n: int, alpha: float) -> float:
    """Kupiec unconditional-coverage test: two-sided p-value for an exceedance rate different from 1 - alpha."""
    p = 1 - alpha
    x = exceedances
    if n == 0:
        return np.nan
    phat = x / n
    def ll(q):
        if q <= 0 or q >= 1:
            return 0.0 if x in (0, n) and (q == phat) else -np.inf
        return (n - x) * np.log(1 - q) + x * np.log(q)
    lr = -2 * (ll(p) - ll(phat)) if 0 < phat < 1 else -2 * ll(p)
    return float(1 - sps.chi2.cdf(lr, df=1))


def bootstrap_draws(stat: Callable[[np.ndarray], float], n: int, mean_block: int = MONTHS, B: int = 2000,
                    seed: int = 0) -> tuple[float, np.ndarray]:
    """Politis-Romano stationary bootstrap draws of a statistic on paired observations.

    stat receives an index array of length n (a resample of the sample). Returns the point estimate and the B draws.
    """
    rng = np.random.default_rng(seed)
    point = float(stat(np.arange(n)))
    p_new = 1.0 / mean_block
    draws = np.empty(B)
    for b in range(B):
        idx = np.empty(n, dtype=int)
        cur = rng.integers(n)
        idx[0] = cur
        restart = rng.random(n) < p_new
        starts = rng.integers(n, size=n)
        for t in range(1, n):
            cur = starts[t] if restart[t] else (cur + 1) % n
            idx[t] = cur
        draws[b] = stat(idx)
    return point, draws[np.isfinite(draws)]


def bootstrap_inference(stat: Callable[[np.ndarray], float], n: int, mean_block: int = MONTHS, B: int = 2000,
                        seed: int = 0) -> dict:
    """Point estimate, 95% percentile interval, and centred p-values (two-sided, and one-sided for stat > 0 and < 0).

    Intervals and p-values are withheld when the sample has fewer than MIN_BLOCKS blocks.
    """
    n_blocks = max(1, int(round(n / mean_block)))
    point, draws = bootstrap_draws(stat, n, mean_block, B, seed)
    if n_blocks < MIN_BLOCKS or len(draws) < 50:
        return {"point": point, "ci_lo": np.nan, "ci_hi": np.nan, "p_two": np.nan, "p_gt0": np.nan,
                "p_lt0": np.nan, "blocks": n_blocks}
    lo, hi = np.percentile(draws, [2.5, 97.5])
    # Null-shifted bootstrap (Davison & Hinkley 1997, sec. 4.4): the bootstrap distribution is shifted so that its
    # centre is the null value 0, i.e. centred = draws - point. The one-sided p-value is the share of null-shifted
    # draws at least as extreme as the observed statistic in the direction of the alternative.
    centred = draws - point
    B_eff = len(draws)
    p_two = float(np.mean(np.abs(centred) >= abs(point)))
    p_gt0 = float(np.mean(centred >= point))   # alternative: statistic > 0
    p_lt0 = float(np.mean(centred <= point))   # alternative: statistic < 0
    floor = 1.0 / B_eff
    return {"point": point, "ci_lo": float(lo), "ci_hi": float(hi), "p_two": max(p_two, floor),
            "p_gt0": max(p_gt0, floor), "p_lt0": max(p_lt0, floor), "blocks": n_blocks}


def stationary_bootstrap(stat: Callable[[np.ndarray], float], n: int, mean_block: int = MONTHS, B: int = 2000,
                         seed: int = 0) -> tuple[float, float, float, float]:
    """Backward-compatible wrapper: point, interval low, interval high, two-sided p."""
    r = bootstrap_inference(stat, n, mean_block, B, seed)
    return r["point"], r["ci_lo"], r["ci_hi"], r["p_two"]


def ols_newey_west(y: np.ndarray, X: np.ndarray, lags: int = 12) -> dict:
    """OLS with an intercept (first column of X is the intercept) and Newey-West (Bartlett) standard errors."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    S = (X * e[:, None]).T @ (X * e[:, None])
    for j in range(1, lags + 1):
        w = 1 - j / (lags + 1)
        G = (X[j:] * e[j:, None]).T @ (X[:-j] * e[:-j, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    t = beta / se
    df = n - k
    p = 2 * (1 - sps.t.cdf(np.abs(t), df))
    r2 = 1 - (e @ e) / (((y - y.mean()) ** 2).sum())
    return {"beta": beta, "se": se, "t": t, "p": p, "r2": float(r2), "n": int(n)}
