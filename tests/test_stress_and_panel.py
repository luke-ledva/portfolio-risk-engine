"""Regression tests for the stress timing rule, and checks on the real panel (skipped if the raw files are absent)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from portfolio_risk.stress import episode_target_index, static_replay

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def test_episode_uses_target_of_its_first_month_not_the_month_before():
    # Regression for an off-by-one: the weights in force for an episode starting in month j are target index j.
    dates = pd.date_range("1990-01-31", periods=24, freq="ME")
    assert episode_target_index(dates, "1990-03-31") == 2
    assert episode_target_index(dates, "1989-12-31") is None


def test_static_replay_one_month_equals_weights_dot_returns():
    dates = pd.date_range("1990-01-31", periods=6, freq="ME")
    ind = pd.DataFrame(np.arange(18, dtype=float).reshape(6, 3) / 100, index=dates, columns=list("abc"))
    w = np.array([0.5, 0.25, 0.25])
    out = static_replay(w, ind, "1990-03-31", "1990-03-31")
    assert np.isclose(out["cumulative"], ind.loc["1990-03-31"].to_numpy() @ w)


@pytest.mark.skipif(not (RAW / "30_Industry_Portfolios_CSV.zip").exists(), reason="raw factor data not present")
def test_real_panel_is_complete_and_consistent():
    from portfolio_risk.data import load_panel
    p = load_panel(ROOT / "data")
    assert p.isna().sum().sum() == 0
    assert p.index.is_monotonic_increasing and p.index.is_unique
    assert np.allclose(p["Mkt"], p["Mkt-RF"] + p["RF"])
    assert p.index.min() >= pd.Timestamp("1926-07-31")
    # Bill yields were slightly negative in some months (for example 1938-40 and 2020), so bound them, not sign them.
    assert (p["RF"] > -0.01).all() and (p["RF"] < 0.05).all()
    assert p.shape[1] == 36  # 30 industries, Mkt-RF, SMB, HML, RF, Mom, Mkt
