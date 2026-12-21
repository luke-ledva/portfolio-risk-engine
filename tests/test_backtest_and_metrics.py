"""Backtest timing, costs, band rule, and the inference helpers."""
import numpy as np
import pandas as pd
import pytest

from portfolio_risk.backtest import BacktestConfig, compute_targets, simulate
from portfolio_risk.metrics import kupiec_pvalue, max_drawdown, ols_newey_west, stationary_bootstrap


def _panel(T=90, N=5, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.period_range("2000-01", periods=T, freq="M").to_timestamp("M")
    return pd.DataFrame(rng.normal(0.005, 0.04, (T, N)), index=idx, columns=[f"I{i}" for i in range(N)])


CFG = BacktestConfig(window=30, cost=0.001, band=0.05, cap=0.5)


@pytest.mark.parametrize("strategy", ["EW", "MV-S", "RP", "MV-H"])
def test_decision_for_month_t_does_not_use_returns_from_t_onward(strategy):
    panel = _panel()
    base = compute_targets(panel, CFG, strategies=(strategy,))[strategy]["weights"]
    # Change every return from month 60 onward. Targets for out-of-sample months up to month 60 must be unchanged.
    perturbed = panel.copy()
    perturbed.iloc[60:] = perturbed.iloc[60:] * 0 + 0.123
    other = compute_targets(perturbed, CFG, strategies=(strategy,))[strategy]["weights"]
    k_cut = 60 - CFG.window  # the decision for month 60 uses months 30..59 only
    assert np.allclose(base[: k_cut + 1], other[: k_cut + 1], atol=1e-10)


def test_costs_are_turnover_times_rate_and_zero_cost_gives_gross():
    panel = _panel()
    targets = compute_targets(panel, CFG, strategies=("MV-S",))["MV-S"]["weights"]
    R = panel.to_numpy(float)
    res = simulate(R, targets, BacktestConfig(window=30, cost=0.001, cap=0.5), "monthly")
    assert np.allclose(res.cost, 0.001 * res.turnover)
    assert np.allclose(res.net, res.gross - res.cost)
    free = simulate(R, targets, BacktestConfig(window=30, cost=0.0, cap=0.5), "monthly")
    assert np.allclose(free.net, free.gross)


def test_band_rule_with_huge_band_trades_only_once():
    panel = _panel()
    targets = compute_targets(panel, CFG, strategies=("RP",))["RP"]["weights"]
    res = simulate(panel.to_numpy(float), targets, BacktestConfig(window=30, cost=0.001, band=10.0, cap=0.5), "band")
    assert res.traded.sum() == 1
    assert np.all(res.turnover.iloc[1:] == 0)


def test_monthly_mode_trades_every_month_and_band_never_exceeds_monthly_cost_on_average():
    panel = _panel()
    targets = compute_targets(panel, CFG, strategies=("MV-S",))["MV-S"]["weights"]
    R = panel.to_numpy(float)
    m = simulate(R, targets, CFG, "monthly")
    b = simulate(R, targets, CFG, "band")
    assert m.traded.all()
    assert b.turnover.sum() <= m.turnover.sum() + 1e-12


def test_weights_drift_with_returns_so_buy_and_hold_months_have_no_turnover():
    # Equal-weight target with a band: after the first trade, weights drift; with a band of 0.99 nothing else trades.
    panel = _panel()
    targets = compute_targets(panel, CFG, strategies=("EW",))["EW"]["weights"]
    res = simulate(panel.to_numpy(float), targets, BacktestConfig(window=30, cost=0.001, band=0.99, cap=0.5), "band")
    assert res.loc[1:, "turnover"].eq(0).all()


def test_max_drawdown_known_value():
    r = np.array([0.1, -0.5, 0.2])
    # wealth 1.1, 0.55, 0.66; peak 1.1; drawdown at trough = 0.55/1.1 - 1 = -0.5
    assert np.isclose(max_drawdown(r), -0.5)


def test_kupiec_accepts_correct_rate_and_rejects_wrong_rate():
    assert kupiec_pvalue(exceedances=5, n=100, alpha=0.95) > 0.5
    assert kupiec_pvalue(exceedances=25, n=100, alpha=0.95) < 0.001


def test_stationary_bootstrap_flags_a_real_mean_and_not_noise():
    rng = np.random.default_rng(0)
    n = 480
    noise = rng.normal(0, 0.04, n)
    real = noise + 0.02
    _, _, _, p_noise = stationary_bootstrap(lambda idx: float(np.mean(noise[idx])), n, B=400, seed=1)
    _, lo, hi, p_real = stationary_bootstrap(lambda idx: float(np.mean(real[idx])), n, B=400, seed=1)
    assert p_noise > 0.05
    assert p_real < 0.01 and lo > 0


def test_stationary_bootstrap_withholds_interval_with_few_blocks():
    x = np.random.default_rng(0).normal(size=24)  # two 12-month blocks
    pt, lo, hi, p = stationary_bootstrap(lambda idx: float(np.mean(x[idx])), 24, B=100)
    assert np.isnan(lo) and np.isnan(p)


def test_newey_west_matches_ols_se_for_white_noise_roughly_and_recovers_beta():
    rng = np.random.default_rng(4)
    n = 2000
    x = rng.normal(size=n)
    y = 0.5 + 2.0 * x + rng.normal(size=n)
    X = np.column_stack([np.ones(n), x])
    out = ols_newey_west(y, X, lags=12)
    assert abs(out["beta"][1] - 2.0) < 0.1
    ols_se = np.sqrt(np.sum((y - X @ out["beta"]) ** 2) / (n - 2) * np.linalg.inv(X.T @ X)[1, 1])
    assert 0.8 < out["se"][1] / ols_se < 1.25
