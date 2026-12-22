# Design: Portfolio risk and capital allocation, out-of-sample

Written before any out-of-sample result was computed. Changes after results are recorded in "Amendments" with their reason.

## 1. Question

Do risk-based portfolio rules (minimum variance, risk parity, minimum conditional value at risk) deliver lower risk
out of sample than naive diversification, net of realistic trading costs? If they do, is the gain explained by known
factor exposures, and does a cost-aware rebalancing rule keep most of it?

## 2. Data (real, public, no restricted exchange data)

- **Universe:** Kenneth R. French Data Library, 30 value-weighted industry portfolios, monthly simple returns. Source
  files are the ones recorded in `data/raw/source_MANIFEST_from_quantitative-investment-research.json` (SHA-256 checked
  in `scripts/verify_data.py`). Files are not committed; `data/` is gitignored.
- **Factors:** Mkt-RF, SMB, HML, RF (Fama-French three-factor file) and Mom (momentum file), monthly.
- **Sample:** all months in which all 30 industries are present, starting 1927-01 (see A2). Missing values (-99.99, -999) are
  treated as missing, not zero.
- **Known limits:** these are index-like portfolios, not tradeable instruments. They have no expense ratio, no
  market-impact model, and monthly data only. Returns after costs are therefore a model, not an achievable record.

## 3. Protocol (walk-forward, no look-ahead)

- Estimation window: trailing 120 months, using only data up to the month before the rebalance.
- Rebalance: at the close of each month, to weights estimated on information through the prior month.
- Out-of-sample (OOS) period: the first month after the first full estimation window through the last month of data.
  Primary result: full OOS period. Robustness: 1976-onward and 1990-onward (through 2026-09).
- Weights drift between rebalances (buy-and-hold). Turnover is measured against the drifted weights.
- Parameters are fixed in this document, not tuned on the OOS period. Shrinkage and the window length are not searched.

## 4. Strategies

All long-only, fully invested (weights >= 0, sum to 1), with a single-name cap of 15%.

| Code | Strategy | Inputs |
|---|---|---|
| EW | Equal weight, 1/30 each (naive benchmark) | none |
| MKT | Market portfolio proxy: Mkt-RF + RF (factor benchmark, not a weight vector) | factor file |
| MV-S | Minimum variance, Ledoit-Wolf covariance | trailing covariance |
| MV-H | Mean-variance (gamma = 5), sample means, Ledoit-Wolf covariance | trailing means and covariance |
| RP | Equal risk contribution (risk parity), Ledoit-Wolf covariance | trailing covariance |
| CVaR | Minimum 95% conditional value at risk, Rockafellar-Uryasev LP on trailing historical returns | trailing returns |

Each optimized strategy is run in two rebalancing modes:
- **Monthly:** trade to the target every month.
- **Band:** trade to the target only when the largest weight drift exceeds 5 percentage points; otherwise hold.

## 5. Costs and execution

- Proportional cost of 10 bp per unit of traded value (cost = 0.001 * sum |trade|). Sensitivities: 0, 25 and 50 bp.
- Trades execute at the monthly close with no market impact. This is optimistic for the optimized strategies, which
  trade more in the cross-section; it is disclosed as a limitation.

## 6. Measures

- Annualized arithmetic mean, volatility, Sharpe ratio (excess over RF, using monthly RF), maximum drawdown,
  annualized turnover (average sum of |trade|).
- Historical expected shortfall at 95% and 97.5% of monthly net returns, in each strategy's OOS path.
- Model VaR and ES, from the ex-ante covariance, backtested with a Kupiec exceedance test.
- Ex-ante risk attribution: Euler contributions to portfolio variance by industry, averaged over OOS rebalances.
- Factor regression of net excess returns on Mkt-RF, SMB, HML, Mom (OLS, Newey-West standard errors, 12 lags), giving
  alpha and loadings.
- Historical stress: realized OOS path returns over six episodes available in the OOS period (1987-10, 1990-07 to
  1990-09, 2000-03 to 2002-10, 2007-10 to 2009-03, 2020-02 to 2020-03, 2022-01 to 2022-10), plus a static scenario
  replay of each strategy's weights for the month before the episode, held through the episode (the decision that applies to the episode's first month).

## 7. Statistics

- Inference uses a stationary block bootstrap (block length 12 months, B = 2000, fixed seed) on paired monthly
  differences between strategies. Intervals and p-values are reported only when the effective number of blocks is
  at least 10.
- Newey-West standard errors (12 lags) for the factor alphas.

## 8. Hypotheses (prespecified, one primary test each)

- **H1 (risk reduction):** the OOS volatility of MV-S is lower than EW. Test: bootstrap of the volatility difference.
- **H2 (tail reduction):** the OOS 95% expected shortfall of CVaR is lower than EW. Test: bootstrap of the ES difference.
- **H3 (net Sharpe):** after 10 bp costs, the Sharpe ratio of RP differs from EW. Two-sided test of the Sharpe difference.
- **H4 (estimation error):** after 10 bp costs, the Sharpe ratio of MV-H is lower than EW. One-sided test.
- **H5 (cost-aware rebalancing):** the band rule cuts MV-S turnover by at least 30% and reduces its net Sharpe by less
  than 0.05. Test: the turnover reduction, and the Sharpe difference between band and monthly.
- **H6 (factor explanation):** MV-S alpha after the four-factor regression is not positive. One-sided test (alpha <= 0).

Family: the six primary tests, corrected with Benjamini-Hochberg. Robustness checks are outside the family and are
labelled as such.

## 9. What would not count as success

- A strategy that beats EW only before costs, or only in the full-sample period while failing in subperiods.
- A risk reduction that disappears when turnover is charged.
- A gain that is entirely alpha-free only in the factor regression but is large in the stress windows (reported as-is).

## 10. Amendments

A1 (recorded before the first out-of-sample run). Exact test statistics and p-value conventions, fixed in advance:
- H1: statistic = std(MV-S net) - std(EW net), monthly; two-sided bootstrap p.
- H2: statistic = ES95(CVaR net) - ES95(EW net), Rockafellar-Uryasev ES on the empirical distribution; one-sided p for
  statistic < 0.
- H3: statistic = Sharpe(RP net) - Sharpe(EW net); two-sided p.
- H4: statistic = Sharpe(MV-H net) - Sharpe(EW net); one-sided p for statistic < 0.
- H5: statistic = Sharpe(MV-S band net) - Sharpe(MV-S monthly net) + 0.05; one-sided p for statistic > 0 (the Sharpe
  loss is less than 0.05). The 30% turnover reduction is reported with its bootstrap interval as a threshold check,
  not a test.
- H6: MV-S alpha from the four-factor regression on net excess returns; H0 alpha <= 0, one-sided p from the
  Newey-West t-statistic (12 lags). A small p refutes the hypothesis.
- Bootstrap: stationary, mean block 12 months, B = 2000, seed 0. Family correction: Benjamini-Hochberg over the six
  primary p-values.
- Subperiod and cost sensitivities are reported without a test. The primary run uses 10 bp costs.
- Robustness (outside the family): Sharpe differences against the cost-fair benchmark EW-band (equal weight with the same
  no-trade band), in the full, 1976- and 1990-onward periods. Added after the primary run because H3's benchmark
  (monthly-rebalanced equal weight) pays more trading cost than the optimised strategies it is compared with.

A3 (one-sided bootstrap p-values, before publication). The first run used a reflected tail, p = P*(draws <= 0) for
statistic > 0. That equals the standard null-shifted test only if the bootstrap distribution is symmetric. The standard
convention (Davison and Hinkley 1997, sec. 4.4) is p = P*(draws - point >= point) for statistic > 0, and
p = P*(draws - point <= point) for statistic < 0. The two-sided test was already of this form. All one-sided p-values
are now computed with the standard convention. The change was made because the convention was wrong for asymmetric
bootstrap distributions, not because of the direction of any result; both sets of values are reported in AUDIT.md.

A2 (sample start). The design stated the sample would begin in July 1926, where the industry and Fama-French three-factor
files start. The Momentum file begins in January 1927, and the common sample is the intersection of all files, so the
sample is January 1927 to September 2026 (1,197 months). The out-of-sample period is therefore January 1937 onward. No month was removed for
any other reason.

