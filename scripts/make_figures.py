"""Charts built from the saved outputs in data/derived/ and results/. Run after scripts/run_all.py."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from portfolio_risk.metrics import max_drawdown

RES, DER, FIG = ROOT / "results", ROOT / "data" / "derived", ROOT / "reports" / "figures"
COL = {"EW": "#7f7f7f", "EW-band": "#bdbdbd", "MV-S": "#1f77b4", "RP": "#2ca02c", "CVaR": "#d62728",
       "MV-H": "#9467bd", "MKT": "#000000"}
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(DER / "oos_net_returns.csv", index_col=0, parse_dates=True)

    # 1. Cumulative wealth (log scale), net of 10 bp costs
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name in ("MKT", "EW", "MV-S", "RP", "CVaR", "MV-H"):
        w = np.cumprod(1 + r[name].to_numpy())
        ax.plot(r.index, w, label=name, color=COL[name], lw=1.4 if name in ("MV-S", "RP", "CVaR") else 1.0)
    ax.set_yscale("log")
    ax.set_ylabel("growth of 1 (log scale)")
    ax.set_title("Out-of-sample growth, net of 10 bp per unit traded (1937-2026)")
    ax.legend(ncol=3, frameon=False)
    _save(fig, "01_cumulative_wealth.png")

    # 2. Drawdowns
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for name in ("EW", "MV-S", "RP", "CVaR", "MV-H"):
        wealth = np.cumprod(1 + r[name].to_numpy())
        peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
        ax.plot(r.index, wealth / peak - 1, label=name, color=COL[name], lw=1.0)
    ax.set_ylabel("drawdown from peak")
    ax.set_title("Drawdowns, net of 10 bp")
    ax.legend(ncol=5, frameon=False)
    _save(fig, "02_drawdowns.png")

    # 3. Tail risk: monthly expected shortfall (95% and 97.5%) by strategy, full period
    perf = pd.read_csv(RES / "performance_net10bp.csv")
    full = perf[(perf.period == "full") & perf.strategy.isin(["EW", "EW-band", "MV-S", "RP", "CVaR", "MV-H", "MKT"])]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = np.arange(len(full))
    ax.bar(x - 0.2, full.es95_monthly * 100, 0.4, label="ES 95%", color="#4c72b0")
    ax.bar(x + 0.2, full.es975_monthly * 100, 0.4, label="ES 97.5%", color="#dd8452")
    ax.set_xticks(x, full.strategy)
    ax.set_ylabel("monthly expected shortfall (%)")
    ax.set_title("Historical expected shortfall, out-of-sample, net of 10 bp")
    ax.legend(frameon=False)
    _save(fig, "03_expected_shortfall.png")

    # 4. Historical stress: realised OOS path vs static replay of ex-ante weights, per episode
    st = pd.read_csv(RES / "stress_episodes.csv")
    st = st[st.strategy.isin(["EW", "MV-S", "RP", "CVaR"]) & st.realised_cumulative.notna()]
    eps = list(dict.fromkeys(st.episode))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, col, title in ((axes[0], "realised_cumulative", "Realised out-of-sample path"),
                           (axes[1], "replay_cumulative", "Static replay of weights at episode start")):
        for j, name in enumerate(["EW", "MV-S", "RP", "CVaR"]):
            s = st[st.strategy == name].set_index("episode").reindex(eps)
            ax.barh(np.arange(len(eps)) + (j - 1.5) * 0.2, s[col] * 100, 0.2, label=name, color=COL[name])
        ax.set_yticks(np.arange(len(eps)), eps)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(title)
        ax.set_xlabel("cumulative return in episode (%)")
    axes[0].legend(frameon=False, loc="lower left")
    _save(fig, "04_stress_episodes.png")

    # 5. Cost sensitivity: Sharpe ratio vs proportional cost (monthly rebalancing)
    cs = pd.read_csv(RES / "cost_sensitivity.csv")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for name in ("EW", "MV-S", "RP", "CVaR"):
        g = cs[cs.strategy == name]
        ax.plot(g.cost_bp, g.sharpe, marker="o", label=name, color=COL[name])
    ax.set_xlabel("proportional cost (bp per unit traded)")
    ax.set_ylabel("net Sharpe ratio")
    ax.set_title("Cost sensitivity, monthly rebalancing (1937-2026)")
    ax.legend(frameon=False)
    _save(fig, "05_cost_sensitivity.png")

    # 6. Band rebalancing: turnover vs Sharpe, monthly and band, 10 bp
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    base = cs[cs.cost_bp == 10.0]
    for name in ("EW", "MV-S", "RP", "CVaR", "MV-H"):
        for suffix, mk in (("", "o"), ("-band", "s")):
            g = base[base.strategy == name + suffix]
            ax.scatter(g.ann_turnover, g.sharpe, marker=mk, color=COL[name], s=40)
            if suffix == "":
                ax.annotate(name, (g.ann_turnover.iloc[0], g.sharpe.iloc[0]), xytext=(4, 2), textcoords="offset points")
    ax.scatter([], [], marker="o", color="k", label="monthly")
    ax.scatter([], [], marker="s", color="k", label="no-trade band (5 pp)")
    ax.set_xlabel("annual turnover (sum of |trades|)")
    ax.set_ylabel("net Sharpe ratio (10 bp)")
    ax.set_title("Turnover and net Sharpe: monthly versus band rebalancing")
    ax.legend(frameon=False)
    _save(fig, "06_turnover_vs_sharpe.png")

    # 7. Ex-ante risk attribution: effective number of bets by strategy
    att = pd.read_csv(RES / "risk_attribution_summary.csv")
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.bar(att.strategy, att.effective_number_of_bets, color=[COL[s] for s in att.strategy])
    ax.set_ylabel("effective number of bets (1 / HHI of risk shares)")
    ax.set_title("Diversification of ex-ante risk (30 industries)")
    _save(fig, "07_effective_bets.png")
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
