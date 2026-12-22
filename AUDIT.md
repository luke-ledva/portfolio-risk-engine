# Audit log: Portfolio Risk & Capital Allocation Engine

Record of defects found while building and checking the project, how each was fixed, and what the tests now guard.
Two kinds of entry are kept separate: defects in the code or the analysis, and corrections to my own tests.

## A. Defects in code or analysis, found and fixed

| # | Where | Defect | Effect if uncorrected | Fix and guard |
|---|---|---|---|---|
| 1 | `metrics.historical_es` | Expected shortfall was the mean of a quantile-defined tail. The optimiser minimises the Rockafellar-Uryasev CVaR. The two definitions differ on a finite sample and the tail mean jumps as weights change. | Reported ES and optimised ES would not measure the same quantity. A brute-force check found the disagreement. | ES is now the Rockafellar-Uryasev form, evaluated exactly at order statistics. Guard: `test_cvar_matches_brute_force_grid_for_two_assets` and `test_cvar_objective_is_not_worse_than_equal_weight`. |
| 2 | `scripts/run_all.py` (stress) | Static replay used the weights of the month before an episode, not of its first month. The decision for month j applies to month j's return. | Replayed episodes were one month stale. The single-month 1987 replay disagreed with the realised path, which exposed the error. | `stress.episode_target_index` returns the index of the episode's first month. Guard: `test_episode_uses_target_of_its_first_month_not_the_month_before`; after the fix, single-month replays match the realised path exactly. |
| 3 | `scripts/run_all.py` (attribution) | The summary row stored the top-3 risk share in a column called `mean_weight`. | Misleading table. | Separate `risk_attribution_summary.csv` with named columns. |
| 4 | `scripts/run_all.py` | Two dead-code lines (`if False else ...`) left in the stress and placeholder paths. | Confusing; one of them was the source of the off-by-one in item 2. | Removed. |
| 5 | `optimizers.py` | SciPy SLSQP emitted "Values in x were outside bounds" warnings during its line search. | Noise that could hide a real problem. | Warning suppressed only inside the optimiser wrapper. Final weights were verified: over all 1,077 months the maximum violation of a bound or the budget was 7e-16 for minimum variance, mean-variance and risk parity (script in the audit notes). The guard is the bounds tests in `test_optimizers.py`. |
| 6 | `data.py` | The data loader must not confuse a title containing commas with the header row. | Wrong column names. | Header is the last non-blank line before the first data row. Guard: `test_factor_block_with_commas_in_title_is_parsed`. |
| 7 | `metrics.bootstrap_inference` | With few blocks, a bootstrap interval is meaningless. | Spurious precision, as found in the earlier project. | Intervals and p-values withheld below 10 blocks. Guard: `test_stationary_bootstrap_withholds_interval_with_few_blocks`. |
| 8 | `metrics.bootstrap_inference` | With B = 2000 the smallest reportable p-value is 0.0005. Several reported p-values sit at that floor. | Reported as "0.0005", which is a floor, not an estimate. | Floor is stated in the results. The exact value is below 0.0005. |

## B. Corrections to my own tests (the code was right, the expectation was wrong)

| # | Test | What was wrong | Correction |
|---|---|---|---|
| 1 | CVaR two-asset test | Assumed the minimum-CVaR portfolio is all in the lower-volatility asset. Two independent assets can do better when mixed. | Replaced with an exhaustive grid search over the weight, compared with the linear programme's objective. |
| 2 | CVaR brute-force assertion | Asserted the LP cannot beat the grid. The grid is finite, so the LP can, by a small margin. | Asserted the LP is at least as good as the grid, and no better by more than the grid's resolution allows. |
| 3 | Risk-free rate sign test | Asserted RF >= 0. Treasury bill yields were slightly negative in some months (for example 1938-40, 2020). | Bounded RF between -1% and 5% a month. |

## C. Deviations from the design, recorded in DESIGN.md

- A2: sample starts January 1927, not July 1926. The factor files begin in 1927 and the common sample is their intersection.
- A1 (recorded before the first run): exact test statistics and p-value conventions.

## D. Interpretation risks (not defects, reported in RESULTS.md)

- Benchmark dependence of H3. Against monthly-rebalanced equal weight, risk parity's Sharpe advantage is significant. Against
  the cost-fair equal-weight benchmark with the same band, the difference is not significant, and in 1990-2026 the
  banded equal weight has the higher Sharpe ratio. The robustness table reports this; the primary result is not overstated.
- H6 was refuted. The positive minimum-variance alpha is not explained by Mkt-RF, SMB, HML and Mom. The factor set has no
  low-volatility factor, so this is an alpha relative to these factors, not a claim of a tradable premium.
- Industry portfolios are not investable instruments. Costs are a proportional model with no market impact, and monthly
  execution at the close is optimistic for strategies that trade more.
- One sample of U.S. industries over 90 years. Subperiods are reported, but there is no independent out-of-sample market.

## E. Independent audit (read-only agent, all cited lines checked)

No critical or major defects. Timing, accounting, optimiser constraints (budget and bounds to 2e-16), statistics (BH,
Newey-West, bootstrap indexing), data parsing (independent re-parse of the raw zips, zero mismatches on sampled rows),
and reproducibility (`run_all.py` rerun byte-identical) all passed. Findings and what was done:

| Severity | Finding | Action |
|---|---|---|
| minor, doc | DESIGN.md line 17 still said 1926-07; A2 wording said all factor files start in 1927 (only Momentum does) | Line 17 now says 1927-01; A2 reworded to say the Momentum file sets the start. |
| minor, doc | DESIGN.md said robustness periods end 2025; code runs through 2026-09 | Design text corrected to "through 2026-09". |
| minor, doc | DESIGN.md described the static replay as weights "at the window start"; code uses the month before the episode | Design text corrected. |
| minor, method | One-sided bootstrap p-values used a reflected centring (p = P*(draws <= 0)). This equals the textbook null-shifted test only if the bootstrap is symmetric. H4: 0.550 by the old code vs 0.526 by the null-shifted form. | Fixed before publication: the null-shifted convention is now used (DESIGN.md A3). H4 p changes from 0.550 to 0.526. No decision changes. Other hypothesis p-values were unchanged. |
| minor, reporting | p-values are floored at 1/B = 0.0005. H1, H2 and H5 are bounds, not estimates. | RESULTS.md reports them as "<0.001". |
| minor, accounting | Initial build is free (backtest.py), applied identically to all strategies, one month only | Disclosed here. |
| nit, code | Column `max_drift` in the band log is misnamed; unused in reported numbers | Not changed (no reported number depends on it). |
| nit, method | VaR backtest compares ex-ante gross VaR with net returns (slightly conservative) | Immaterial at 10 bp; not changed. |
| nit, presentation | H1 is reported as a monthly std difference | Kept per A1; annualised values can be added later. |
| nit, tests | Brief quoted a test count of 45 or 47 | Repository has 28 tests after the report-number test was added; all pass. |
