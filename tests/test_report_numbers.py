"""Checks that the headline numbers quoted in reports/RESULTS.md match the generated result files.

The check is deliberately narrow: it reads the CSVs produced by scripts/run_all.py and confirms that the
rounded values appear in RESULTS.md. It does not parse the whole report.
"""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REPORT = (ROOT / "reports" / "RESULTS.md").read_text(encoding="utf-8")

pytestmark = pytest.mark.skipif(not (RESULTS / "performance_net10bp.csv").exists(),
                                reason="results not generated; run scripts/run_all.py")


def test_full_period_sharpe_ratios_match_report():
    perf = pd.read_csv(RESULTS / "performance_net10bp.csv")
    full = perf[perf["period"] == "full"].set_index("strategy")
    for strat in ["EW", "EW-band", "MV-S", "RP", "CVaR", "MV-H"]:
        assert f"{full.loc[strat, 'sharpe']:.3f}" in REPORT, strat


def test_hypothesis_p_values_match_report():
    hyp = pd.read_csv(RESULTS / "hypothesis_tests.csv").set_index("hypothesis")
    # p-values at the 0.0005 floor are reported as "<0.001"; others to two decimals.
    for h in ["H3", "H4", "H6"]:
        p = hyp.loc[h, "p_primary"]
        assert f"{p:.2f}" in REPORT, h
    for h in ["H1", "H2", "H5"]:
        assert hyp.loc[h, "p_primary"] <= 0.0005 + 1e-12
        assert "<0.001" in REPORT


def test_turnover_reduction_claim_matches_report():
    perf = pd.read_csv(RESULTS / "performance_net10bp.csv")
    full = perf[perf["period"] == "full"].set_index("strategy")
    reduction = 1 - full.loc["MV-S-band", "ann_turnover"] / full.loc["MV-S", "ann_turnover"]
    assert f"{reduction:.0%}" in REPORT or f"{reduction*100:.0f}%" in REPORT
