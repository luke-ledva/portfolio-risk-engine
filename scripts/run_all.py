"""Full analysis: walk-forward out-of-sample backtest, hypothesis tests, factor exposures, risk attribution, stress,
expected-shortfall backtest and robustness checks. Writes CSV/JSON to results/ and figures to reports/figures/.

Usage: python scripts/run_all.py            (about a few minutes; deterministic, seed 0)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import stats as sps

from portfolio_risk.backtest import BacktestConfig, compute_targets, simulate
from portfolio_risk.data import load_panel
from portfolio_risk.factors import factor_regression
from portfolio_risk.metrics import (ann_mean, ann_vol, bootstrap_inference, historical_es, kupiec_pvalue,
                                    max_drawdown, sharpe)
from portfolio_risk.risk import parametric_var_es, risk_shares
from portfolio_risk.stress import EPISODES, episode_target_index, realised_episode, static_replay

RES = ROOT / "results"
FIG = ROOT / "reports" / "figures"
DERIVED = ROOT / "data" / "derived"
BASE_COST = 0.0010
PERIODS = {"full": None, "from_1976": "1976-01-31", "from_1990": "1990-01-31"}
RNG_SEED = 0


def main() -> None:
    for d in (RES, FIG, DERIVED):
        d.mkdir(parents=True, exist_ok=True)
    panel = load_panel(ROOT / "data")
    ind_cols = [c for c in panel.columns if c not in ("Mkt-RF", "SMB", "HML", "RF", "Mom", "Mkt")]
    ind = panel[ind_cols]
    cfg = BacktestConfig(window=120, cost=BASE_COST, band=0.05, cap=0.15, gamma=5.0, cvar_alpha=0.95)
    oos_dates = panel.index[cfg.window:]
    rf = panel["RF"].loc[oos_dates]
    mkt = panel["Mkt"].loc[oos_dates]
    R = ind.to_numpy(float)

    print(f"sample {panel.index[0].date()} to {panel.index[-1].date()}; OOS {oos_dates[0].date()} to {oos_dates[-1].date()}"
          f" ({len(oos_dates)} months)")
    targets = compute_targets(ind, cfg)  # one pass per strategy, shared across modes and cost levels

    # ---- main backtest: each strategy, monthly and band rebalancing, at the base cost --------------------------
    series, turnover, sims = {}, {}, {}
    for s in targets:
        for mode in ("monthly", "band"):
            name = s if mode == "monthly" else f"{s}-band"
            sim = simulate(R, targets[s]["weights"], cfg, mode)
            sim.index = oos_dates
            sims[name] = sim
            series[name] = sim["net"]
            turnover[name] = sim["turnover"]
    series["MKT"] = mkt
    sims["MKT"] = pd.DataFrame({"net": mkt, "gross": mkt, "cost": 0.0, "turnover": 0.0})

    # ---- performance table: periods x strategies ------------------------------------------------------------
    rows = []
    for pname, start in PERIODS.items():
        idx = oos_dates if start is None else oos_dates[oos_dates >= pd.Timestamp(start)]
        for name, r in series.items():
            rr = r.loc[idx].to_numpy(float)
            rf_ = rf.loc[idx].to_numpy(float)
            to = turnover.get(name, pd.Series(0.0, index=oos_dates)).loc[idx].mean() * 12 if name in turnover else 0.0
            rows.append({"period": pname, "strategy": name, "months": len(idx),
                         "ann_return": ann_mean(rr), "ann_vol": ann_vol(rr), "sharpe": sharpe(rr, rf_),
                         "max_drawdown": max_drawdown(rr), "es95_monthly": historical_es(rr, 0.95),
                         "es975_monthly": historical_es(rr, 0.975), "ann_turnover": float(to)})
    perf = pd.DataFrame(rows)
    perf.to_csv(RES / "performance_net10bp.csv", index=False)

    # ---- cost sensitivity: same targets, different proportional costs ----------------------------------------
    cost_rows = []
    for cost in (0.0, 0.0010, 0.0025, 0.0050):
        ccfg = BacktestConfig(window=cfg.window, cost=cost, band=cfg.band, cap=cfg.cap)
        for s in ("EW", "MV-S", "RP", "CVaR", "MV-H"):
            for mode in ("monthly", "band"):
                sim = simulate(R, targets[s]["weights"], ccfg, mode)
                r = sim["net"].to_numpy(float)
                cost_rows.append({"cost_bp": cost * 1e4, "strategy": s if mode == "monthly" else f"{s}-band",
                                  "ann_return": ann_mean(r), "ann_vol": ann_vol(r), "sharpe": sharpe(r, rf.to_numpy(float)),
                                  "ann_turnover": float(sim["turnover"].mean() * 12)})
    pd.DataFrame(cost_rows).to_csv(RES / "cost_sensitivity.csv", index=False)

    # ---- hypothesis tests (definitions fixed in DESIGN.md amendment A1) ---------------------------------------
    n = len(oos_dates)
    ew, mvs, rp, cvar, mvh = (series[k].to_numpy(float) for k in ("EW", "MV-S", "RP", "CVaR", "MV-H"))
    mvs_band = series["MV-S-band"].to_numpy(float)
    rff = rf.to_numpy(float)
    B = 2000

    def pair(stat):
        return bootstrap_inference(lambda idx: stat(idx), n, B=B, seed=RNG_SEED)

    tests = {}
    tests["H1"] = {"desc": "vol(MV-S) - vol(EW)", "res": pair(lambda i: np.std(mvs[i], ddof=1) - np.std(ew[i], ddof=1)),
                   "p_key": "p_two"}
    tests["H2"] = {"desc": "ES95(CVaR) - ES95(EW)", "res": pair(lambda i: historical_es(cvar[i], 0.95) - historical_es(ew[i], 0.95)),
                   "p_key": "p_lt0"}
    tests["H3"] = {"desc": "Sharpe(RP) - Sharpe(EW)", "res": pair(lambda i: sharpe(rp[i], rff[i]) - sharpe(ew[i], rff[i])),
                   "p_key": "p_two"}
    tests["H4"] = {"desc": "Sharpe(MV-H) - Sharpe(EW)", "res": pair(lambda i: sharpe(mvh[i], rff[i]) - sharpe(ew[i], rff[i])),
                   "p_key": "p_lt0"}
    tests["H5"] = {"desc": "Sharpe(MV-S band) - Sharpe(MV-S) + 0.05",
                   "res": pair(lambda i: sharpe(mvs_band[i], rff[i]) - sharpe(mvs[i], rff[i]) + 0.05), "p_key": "p_gt0"}
    # H6 uses the Newey-West t-statistic of alpha from the four-factor regression (no bootstrap).
    ex_mvs = pd.Series(mvs - rff, index=oos_dates)
    fr_mvs = factor_regression(ex_mvs, panel.loc[oos_dates])
    t_alpha = fr_mvs["alpha"]["t"]
    p_alpha_gt0 = float(1 - sps.t.cdf(t_alpha, df=fr_mvs["n"] - 5))
    tests["H6"] = {"desc": "alpha(MV-S, FF4 + Mom)", "res": {"point": fr_mvs["alpha"]["beta"], "ci_lo": np.nan,
                   "ci_hi": np.nan, "p_two": np.nan, "p_gt0": p_alpha_gt0, "p_lt0": np.nan, "blocks": np.nan},
                   "p_key": "p_gt0"}
    prim = {k: float(v["res"][v["p_key"]]) for k, v in tests.items()}
    ps = np.array([prim[k] for k in sorted(prim)])
    order = np.argsort(ps)
    m = len(ps)
    q = np.empty(m)
    ranked = ps[order] * m / np.arange(1, m + 1)
    qmin = np.minimum.accumulate(ranked[::-1])[::-1]
    q[order] = np.minimum(qmin, 1.0)
    hyp_rows = []
    for k, qv in zip(sorted(prim), q):
        v = tests[k]
        r = v["res"]
        hyp_rows.append({"hypothesis": k, "statistic": v["desc"], "point": r["point"], "ci_lo": r["ci_lo"],
                         "ci_hi": r["ci_hi"], "p_primary": prim[k], "q_bh": qv, "test": v["p_key"],
                         "rejected_at_q05": bool(qv < 0.05)})
    hyp = pd.DataFrame(hyp_rows)
    hyp.to_csv(RES / "hypothesis_tests.csv", index=False)

    # H5 secondary: turnover reduction with bootstrap interval (threshold check, not a test)
    to_m, to_b = turnover["MV-S"].to_numpy(float), turnover["MV-S-band"].to_numpy(float)
    turn_red = bootstrap_inference(lambda i: 1 - to_b[i].mean() / to_m[i].mean(), n, B=B, seed=RNG_SEED)

    # ---- robustness (outside the six-test family): benchmark choice and subperiods --------------------------------
    # EW-band is the cost-fair equal-weight benchmark: it uses the same no-trade band as the optimised strategies.
    rob_rows = []
    ewb = series["EW-band"].to_numpy(float)
    for pname, start in PERIODS.items():
        idx_mask = np.ones(n, dtype=bool) if start is None else (oos_dates >= pd.Timestamp(start))
        pos = np.flatnonzero(idx_mask)
        m_ = len(pos)
        for s_name in ("RP", "MV-S", "CVaR"):
            x = series[s_name].to_numpy(float)[pos]
            rr = rff[pos]
            ewb_p = ewb[pos]
            res = bootstrap_inference(lambda i, x=x, ewb_p=ewb_p, rr=rr: sharpe(x[i], rr[i]) - sharpe(ewb_p[i], rr[i]),
                                      m_, B=B, seed=RNG_SEED)
            rob_rows.append({"period": pname, "comparison": f"Sharpe({s_name}) - Sharpe(EW-band)", "months": m_,
                             "point": res["point"], "ci_lo": res["ci_lo"], "ci_hi": res["ci_hi"],
                             "p_two": res["p_two"]})
    pd.DataFrame(rob_rows).to_csv(RES / "robustness_benchmarks.csv", index=False)

    # ---- factor exposures --------------------------------------------------------------------------------------
    fac_rows = []
    for name in ("EW", "MV-S", "RP", "CVaR", "MV-H"):
        ex = pd.Series(series[name].to_numpy(float) - rff, index=oos_dates)
        fr = factor_regression(ex, panel.loc[oos_dates])
        row = {"strategy": name, "r2": fr["r2"], "n": fr["n"]}
        for f in ("alpha", "Mkt-RF", "SMB", "HML", "Mom"):
            row[f"{f}_beta"] = fr[f]["beta"]
            row[f"{f}_t"] = fr[f]["t"]
        fac_rows.append(row)
    pd.DataFrame(fac_rows).to_csv(RES / "factor_exposures_net10bp.csv", index=False)

    # ---- ex-ante risk attribution: average Euler variance shares by industry ------------------------------------
    att_rows, summ_rows = [], []
    for s in ("EW", "MV-S", "RP", "CVaR"):
        shares = np.array([risk_shares(targets[s]["weights"][k], targets[s]["cov"][k]) for k in range(n)])
        mean_share = shares.mean(axis=0)
        mean_w = targets[s]["weights"].mean(axis=0)
        for i, c in enumerate(ind_cols):
            att_rows.append({"strategy": s, "industry": c, "mean_risk_share": float(mean_share[i]),
                             "mean_weight": float(mean_w[i])})
        summ_rows.append({"strategy": s, "mean_hhi_of_risk_shares": float(np.mean(np.sum(shares ** 2, axis=1))),
                          "mean_top3_risk_share": float(np.sort(mean_share)[::-1][:3].sum()),
                          "effective_number_of_bets": float(1 / np.mean(np.sum(shares ** 2, axis=1)))})
    att = pd.DataFrame(att_rows)
    pd.DataFrame(summ_rows).to_csv(RES / "risk_attribution_summary.csv", index=False)
    att.to_csv(RES / "risk_attribution.csv", index=False)

    # ---- stress --------------------------------------------------------------------------------------------------
    st_rows = []
    for name in ("EW", "MV-S", "RP", "CVaR", "MV-H"):
        for ep, (a, b) in EPISODES.items():
            real = realised_episode(series[name], a, b)
            # static replay: weights set the month before the episode, held through it (no costs, no rebalancing)
            k = episode_target_index(oos_dates, a)
            if k is not None:
                rep = static_replay(targets[name]["weights"][k], ind, a, b)
            else:
                rep = {"cumulative": np.nan, "worst_month": np.nan, "months": 0}
            st_rows.append({"strategy": name, "episode": ep, "realised_months": real["months"],
                            "realised_cumulative": real["cumulative"], "realised_worst_month": real["worst_month"],
                            "replay_cumulative": rep["cumulative"], "replay_worst_month": rep["worst_month"]})
    pd.DataFrame(st_rows).to_csv(RES / "stress_episodes.csv", index=False)

    # ---- expected-shortfall and VaR backtest: normal VaR from each month's ex-ante covariance --------------------
    var_rows = []
    for name in ("EW", "MV-S", "RP", "CVaR"):
        var_k = np.array([parametric_var_es(targets[name]["weights"][k], targets[name]["cov"][k], 0.95)[0]
                          for k in range(n)])
        r_m = series[name].to_numpy(float)
        exc = int(np.sum(-r_m > var_k))
        var_rows.append({"strategy": name, "months": n, "exceedances_95": exc, "rate": exc / n,
                         "expected_rate": 0.05, "kupiec_p": kupiec_pvalue(exc, n, 0.95),
                         "mean_model_var95": float(var_k.mean())})
    pd.DataFrame(var_rows).to_csv(RES / "var_backtest.csv", index=False)

    # ---- monthly derived series (kept local, gitignored) and summary -------------------------------------------
    pd.DataFrame(series).to_csv(DERIVED / "oos_net_returns.csv")
    summary = {"sample": [str(panel.index[0].date()), str(panel.index[-1].date())],
               "oos": [str(oos_dates[0].date()), str(oos_dates[-1].date())], "oos_months": int(n),
               "window": cfg.window, "base_cost_bp": BASE_COST * 1e4, "band": cfg.band, "cap": cfg.cap,
               "gamma": cfg.gamma, "cvar_alpha": cfg.cvar_alpha,
               "turnover_reduction_band_MV-S": {"point": turn_red["point"], "ci_lo": turn_red["ci_lo"],
                                                "ci_hi": turn_red["ci_hi"]},
               "H6_alpha_t": t_alpha, "bootstrap_B": B, "seed": RNG_SEED}
    (RES / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(perf[perf.period == "full"].round(4).to_string(index=False))
    print(hyp.round(4).to_string(index=False))
    print("done")


if __name__ == "__main__":
    main()
