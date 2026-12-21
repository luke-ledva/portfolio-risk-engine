"""Writes reports/TABLES.md from results/*.csv. Every number quoted in reports/RESULTS.md must appear here
(tests/test_report_numbers.py checks this)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "reports" / "TABLES.md"


def md(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    perf = pd.read_csv(RES / "performance_net10bp.csv")
    keep = ["EW", "EW-band", "MV-S", "MV-S-band", "RP", "CVaR", "MV-H", "MKT"]
    parts = ["# Tables (generated from results/)", "", "## 1. Out-of-sample performance, net of 10 bp per unit traded",
             ""]
    for period in ("full", "from_1976", "from_1990"):
        sub = perf[(perf.period == period) & perf.strategy.isin(keep)].copy()
        sub["strategy"] = pd.Categorical(sub.strategy, keep, ordered=True)
        sub = sub.sort_values("strategy")[["strategy", "months", "ann_return", "ann_vol", "sharpe", "max_drawdown",
                                             "es95_monthly", "ann_turnover"]]
        parts += [f"### Period: {period}", "", md(sub), ""]
    parts += ["## 2. Hypothesis tests (primary family, Benjamini-Hochberg)", ""]
    h = pd.read_csv(RES / "hypothesis_tests.csv")
    h = h[["hypothesis", "statistic", "point", "ci_lo", "ci_hi", "p_primary", "q_bh", "test", "rejected_at_q05"]]
    parts += [md(h), ""]
    parts += ["## 3. Robustness: benchmark choice and subperiods (outside the family)", ""]
    rb = pd.read_csv(RES / "robustness_benchmarks.csv")
    parts += [md(rb), ""]
    parts += ["## 4. Cost sensitivity (monthly rebalancing and band)", ""]
    cs = pd.read_csv(RES / "cost_sensitivity.csv")
    parts += [md(cs[cs.strategy.isin(["EW", "MV-S", "RP", "CVaR", "MV-H"])]), ""]
    parts += ["## 5. Factor exposures of net excess returns (Newey-West, 12 lags)", ""]
    fx = pd.read_csv(RES / "factor_exposures_net10bp.csv")
    parts += [md(fx[["strategy", "r2", "alpha_beta", "alpha_t", "Mkt-RF_beta", "SMB_beta", "HML_beta", "Mom_beta"]]), ""]
    parts += ["## 6. Value-at-risk backtest (normal VaR95 from ex-ante covariance)", ""]
    vb = pd.read_csv(RES / "var_backtest.csv")
    parts += [md(vb), ""]
    parts += ["## 7. Ex-ante risk concentration", ""]
    ra = pd.read_csv(RES / "risk_attribution_summary.csv")
    parts += [md(ra), ""]
    parts += ["## 8. Historical stress episodes", ""]
    st = pd.read_csv(RES / "stress_episodes.csv")
    parts += [md(st[["strategy", "episode", "realised_months", "realised_cumulative", "replay_cumulative"]]), ""]
    OUT.write_text("\n".join(parts))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
