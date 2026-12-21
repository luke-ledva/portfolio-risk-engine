# Portfolio Risk & Capital Allocation Engine

A research project on portfolio construction, risk attribution and transaction costs, tested on 90 years of U.S. industry returns. It compares six portfolio rules with pre-specified hypotheses and a chronological out-of-sample test.

**Status:** analysis complete and tested locally; not published. Results are in [reports/RESULTS.md](reports/RESULTS.md).

## Question

Do risk-based portfolios (minimum variance, minimum CVaR, risk parity) reduce risk relative to equal weight in out-of-sample tests, what do they cost to run, and do the gains survive transaction costs and a fair benchmark?

## Data

- 30 value-weighted U.S. industry portfolios, monthly, and the Fama-French three factors plus Momentum, from the Kenneth French Data Library.
- Sample: January 1927 to September 2026 (1,197 months). The Momentum file starts in January 1927, which sets the common start (see DESIGN.md A2).
- Raw zips are stored in `data/raw/` and verified against SHA-256 hashes in `scripts/verify_data.py`.
- Missing-value codes (-99.99, -999) become NaN; the common panel has no NaN.
- Raw data is not committed to a public repository (see `.gitignore`).

## Research design

Full protocol and the pre-specified hypotheses are in [DESIGN.md](DESIGN.md).

- **Walk-forward:** each month, weights are estimated from the previous 120 months and applied to the next month. Out-of-sample: January 1937 to September 2026 (1,077 months).
- **Strategies:** equal weight (EW); minimum variance (MV-S); mean-variance with sample means, risk aversion 5 (MV-H); risk parity (RP); minimum CVaR at 95% (CVaR, Rockafellar-Uryasev linear programme). Long-only, fully invested, 15% single-name cap.
- **Covariance:** Ledoit-Wolf shrinkage.
- **Rebalancing:** monthly, or with a 5-percentage-point no-trade band. Weights drift between rebalances.
- **Costs:** 10 basis points per unit traded (sensitivity at 0, 25 and 50 bp). The cost is an assumption, not a measured execution cost.
- **Statistics:** stationary block bootstrap (mean block 12 months, B = 2,000, seed 0); Newey-West factor regressions; Benjamini-Hochberg across the six primary tests. Intervals are withheld with fewer than 10 blocks.
- **Benchmarks:** EW (monthly), EW with the same band (cost-fair), and a factor-market portfolio with no costs.

## Results (summary)

See [reports/RESULTS.md](reports/RESULTS.md) for every number and caveat.

- Minimum variance and minimum CVaR cut volatility and tail loss versus equal weight (H1, H2 supported). Maximum drawdown was −41% (MV-S) and −44% (CVaR) against −53% (EW).
- The no-trade band cuts minimum-variance turnover by about 60% while the Sharpe ratio falls by less than 0.05 (H5 supported).
- Risk parity's Sharpe advantage over monthly equal weight is significant (H3), but it disappears against the cost-fair band benchmark. Treat H3 as benchmark-dependent.
- Mean-variance with sample means does not beat equal weight (H4 not supported); it is the most cost-sensitive (turnover 1.7 a year).
- Minimum variance has a positive alpha against the four factors (H6 refuted at 5%). The factor set has no low-volatility factor, so this is a residual alpha, not a tradable premium.

## Biases and limitations

- **Not investable.** Industry portfolios are indices, not products. Returns are gross of implementation shortfall, market impact, borrowing, taxes and fees.
- **Costs are assumed.** The proportional 10 bp cost is a model, not a measurement. The ranking of strategies holds at 0–50 bp, but absolute Sharpe ratios depend on the assumption.
- **Monthly data.** Intra-month risk and execution timing are not modelled. Rebalancing at month-end prices is optimistic for high-turnover strategies.
- **Benchmark dependence.** H3's significance depends on the rebalancing rule of the benchmark.
- **Estimation error.** Sample means make mean-variance weights unstable; the 120-month window is a single choice, not tuned, but it is not tested for sensitivity.
- **Single sample.** One U.S. industry set, one period, no independent out-of-sample market. Subperiods are reported without tests.
- **Factor set.** No low-volatility factor, so the minimum-variance alpha is not explained by these factors.
- **Risk models.** VaR backtest uses normal VaR from the ex-ante covariance, which understates tail risk; the ES comparison uses historical returns.

## Reproduce

```bash
cd portfolio-risk-engine
make install      # creates .venv312 from requirements-lock.txt and installs the package
make verify       # checks SHA-256 hashes of the raw zips
make test         # 25 tests
make run          # full analysis: results/*.csv, summary.json, data/derived/oos_net_returns.csv (~40 s)
make figures      # reports/figures/*.png
make report       # reports/TABLES.md
```

Results are deterministic: rerunning `scripts/run_all.py` reproduced all result files byte-for-byte in the audit.

## Repository layout

```
DESIGN.md            research design, hypotheses, amendments A1 and A2
AUDIT.md             defects found and fixed; independent audit log
reports/             RESULTS.md, TABLES.md (generated), figures
results/             CSV and JSON outputs of scripts/run_all.py
src/portfolio_risk/  data loader, risk measures, optimisers, metrics, factor regression, backtest, stress
scripts/             verify_data.py, run_all.py, make_figures.py, write_tables.py
tests/               25 unit and integration tests
```

## References

- Fama, E. F. & French, K. R. Kenneth R. French Data Library: https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
- Ledoit, O. & Wolf, M. (2004). Honey, I shrunk the sample covariance matrix. *Journal of Portfolio Management*.
- Rockafellar, R. T. & Uryasev, S. (2000). Optimization of conditional value-at-risk. *Journal of Risk*.
- Politis, D. N. & Romano, J. P. (1994). The stationary bootstrap. *Journal of the American Statistical Association*.
- Kupiec, P. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*.
- Newey, W. K. & West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*.
