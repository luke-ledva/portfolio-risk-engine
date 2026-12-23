# Portfolio Risk & Capital Allocation Engine

A research project on portfolio construction, risk attribution and transaction costs. It tests six portfolio rules on 90 years of U.S. industry returns with pre-specified hypotheses and a chronological out-of-sample test.

**Main point:** two rules reduced risk, as pre-specified. Risk parity's higher Sharpe ratio is significant against monthly-rebalanced equal weight, but no Sharpe difference is significant against a cost-fair benchmark with the same rebalancing band. The project does not show that any strategy is investable or that it earns a persistent excess return.

Full results and caveats: [reports/RESULTS.md](reports/RESULTS.md). Design and hypotheses: [DESIGN.md](DESIGN.md). Defect and audit log: [AUDIT.md](AUDIT.md).

## Risk reduction versus outperformance

These are different claims, and the project tests them separately.

| Claim | Evidence | Verdict |
|---|---|---|
| Minimum-variance portfolio has lower volatility than equal weight | H1: difference −1.04 pp a month, 95% CI [−1.28, −0.81] | **Supported** (risk reduction) |
| Minimum-CVaR portfolio has lower expected shortfall than equal weight | H2: difference −1.95 pp, 95% CI [−2.57, −1.31] | **Supported** (risk reduction) |
| Band rebalancing keeps most of the Sharpe ratio at much lower turnover | H5: Sharpe loss from banding below 0.05; turnover down about 60% | **Supported** |
| Risk parity has a higher Sharpe ratio than equal weight | H3: +0.024, CI [0.007, 0.042], p = 0.012 against monthly-rebalanced EW | **Significant against that benchmark only**; not significant against a cost-fair benchmark with the same band (+0.007, CI [−0.016, 0.031]) |
| Mean-variance with sample means beats equal weight | H4: +0.004, CI [−0.094, 0.099], p = 0.53 | **Not supported** |
| Minimum-variance alpha is nonpositive after four-factor adjustment (null hypothesis) | H6: alpha +0.10% a month, Newey-West t = 1.96, p = 0.025 (q = 0.03) | **Null rejected at 5%**, but the factor set has no low-volatility factor, so this is an unexplained residual, not a tradable premium |

Lower risk is a measured property of the portfolio. An outperformance claim needs a significant excess return after costs against a fair benchmark, and in this project that holds only for one comparison that depends on its benchmark. A lower Sharpe ratio is not a loss of capital protection, and a higher Sharpe ratio over 90 years is not a forecast.

## Data

- 30 value-weighted U.S. industry portfolios, monthly, and the Fama-French three factors plus Momentum, from the Kenneth R. French Data Library.
- Sample: January 1927 to September 2026 (1,197 months). The Momentum file starts in January 1927, which sets the common start (DESIGN.md A2).
- Missing-value codes (−99.99, −999) become NaN; the common panel has no NaN.
- **Third-party data is not included in this repository.** The raw zips are excluded by `.gitignore` and are verified with SHA-256 hashes in `scripts/verify_data.py`. To run the pipeline, download the three files from the French library yourself and place them in `data/raw/`. The data remains under the library's terms; the MIT License covers only the code and the documentation written for this project.

## Research design

Full protocol: [DESIGN.md](DESIGN.md).

- **Walk-forward:** each month, weights are estimated from the previous 120 months and applied to the next month. Out-of-sample: January 1937 to September 2026 (1,077 months).
- **Strategies:** equal weight (EW); minimum variance (MV-S); mean-variance with sample means, risk aversion 5 (MV-H); risk parity (RP); minimum CVaR at 95% (CVaR, Rockafellar-Uryasev linear programme). Long-only, fully invested, 15% single-name cap.
- **Covariance:** Ledoit-Wolf shrinkage.
- **Rebalancing:** monthly, or with a 5-percentage-point no-trade band. Weights drift between rebalances.
- **Costs:** 10 basis points per unit traded, with sensitivity at 0, 25 and 50 bp. This is an assumption, not a measured cost.
- **Statistics:** stationary block bootstrap (mean block 12 months, B = 2,000, seed 0) for the return tests, with the null-shifted convention for one-sided p-values (DESIGN.md A3); Newey-West t-test for the alpha; Benjamini-Hochberg across the six primary tests. Intervals are withheld with fewer than 10 blocks.
- **Benchmarks:** EW (monthly rebalanced), EW with the same band (cost-fair), and a factor-market portfolio with no costs.

## Limitations

**Investability.** The assets are industry indices, not tradable products. Returns are before implementation shortfall, market impact, borrowing, taxes and fees.

**Transaction costs.** The 10 bp per unit traded is an assumption. Strategy rankings hold across 0–50 bp, but absolute Sharpe ratios depend on the assumption. Trades are assumed to execute at month-end prices.

**Factor models.** The alpha test uses market, size, value and momentum factors. The set has no low-volatility or quality factor, so a low-volatility effect appears as alpha. A significant alpha does not show that the premium can be captured.

**Historical backtests.** One sample, one set of industries, one period. The 1937–2026 period and the 120-month window are fixed choices; sensitivity to the window is not tested. The subperiod results are reported without tests. Past performance is not a forecast, and the results are conditional on the sample's realised returns.

**Benchmark dependence.** H3's significance depends on the rebalancing rule of the benchmark.

**Estimation error.** Sample means make mean-variance weights unstable, which explains H4's null result. Ledoit-Wolf shrinkage reduces but does not remove covariance error.

**Monthly data.** Intra-month risk and execution timing are not modelled. Month-end rebalancing is optimistic for high-turnover strategies.

**Risk models.** The VaR backtest uses normal VaR from the ex-ante covariance and understates tail risk. The ES comparisons use the historical returns.

## Reproduce

```bash
cd portfolio-risk-engine
make install      # creates .venv312 from requirements-lock.txt and installs the package
# place the three French library zips in data/raw/ (see Data above)
make verify       # checks SHA-256 hashes of the raw zips
make test         # 28 tests; real-data tests run only when the raw zips are present
make run          # full analysis: results/*.csv, summary.json, data/derived/oos_net_returns.csv (~40 s)
make figures      # reports/figures/*.png
make report       # reports/TABLES.md
```

Rerunning `scripts/run_all.py` gave byte-identical results in two consecutive runs. Without the raw data, the real-data tests are skipped and the synthetic tests still run.

## Repository layout

```
DESIGN.md            research design, hypotheses, amendments A1 to A3
AUDIT.md             defects found and fixed; independent audit log
reports/             RESULTS.md, TABLES.md (generated), figures
results/             CSV and JSON outputs of scripts/run_all.py
src/portfolio_risk/  data loader, risk measures, optimisers, metrics, factor regression, backtest, stress
scripts/             verify_data.py, run_all.py, make_figures.py, write_tables.py
tests/               unit and integration tests
```

## References

- Fama, E. F. & French, K. R. Kenneth R. French Data Library. https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Davison, A. C. & Hinkley, D. V. (1997). *Bootstrap Methods and their Application*. Cambridge University Press.
- Ledoit, O. & Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. *Journal of Portfolio Management*.
- Rockafellar, R. T. & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*.
- Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*.
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*.
- Newey, W. K. & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*.
