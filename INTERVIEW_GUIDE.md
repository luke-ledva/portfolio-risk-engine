# Interview guide: Portfolio Risk & Capital Allocation Engine

Use this to explain the project in about 10 minutes, then go deeper on any section.

## 30-second summary

I tested whether risk-based portfolios (minimum variance, minimum CVaR, risk parity) beat equal weight out of sample on 90 years of U.S. industry returns. Minimum variance and minimum CVaR lowered volatility and tail loss, as pre-specified. Their Sharpe advantage was not stable, and it disappeared against a benchmark that trades as little as they do. I report that rather than the most favourable result.

## Design decisions to be ready to defend

- **Why a 120-month window?** One fixed choice, set before results. It is a limit of the study: I did not test sensitivity to it.
- **Why Ledoit-Wolf?** Raw sample covariance on 30 assets is noisy; shrinkage stabilises minimum-variance weights. Explain the trade-off with the estimation error that remains.
- **Why pre-specify hypotheses?** Six primary tests, Benjamini-Hochberg across them. The amendments (A1, A2) are logged in DESIGN.md with dates relative to the results.
- **Why a block bootstrap?** Monthly returns are autocorrelated and volatility clusters. Blocks of 12 months keep that structure. Intervals are withheld with fewer than 10 blocks.
- **Why a no-trade band?** It cuts minimum-variance turnover by about 60% with a small Sharpe loss; H5 checks this.

## Questions to expect

**Is this tradable?** No. These are industry indices. The costs are a 10 bp assumption and there is no market impact, borrowing cost or tax.

**Why does risk parity look good against equal weight but not against a banded equal weight?** Equal weight rebalanced monthly pays more cost, so the Sharpe gap partly reflects turnover. The banded benchmark is the fair comparison.

**What does the minimum-variance alpha mean?** Four factors (market, size, value, momentum) do not explain its return. There is no low-volatility factor in the set, so this is a residual, not a premium I could trade.

**Why is mean-variance worse?** Sample means are very noisy. The optimiser amplifies estimation error and turns over about 1.7 times a year.

**What did you check for look-ahead bias?** Weights for month t use returns up to t−1 only. A test perturbs later returns and confirms earlier targets do not change. The stress replay also uses the weights decided before each episode.

**What did the independent audit find?** No critical or major defects. Minor findings were documentation (a sample-start wording and a robustness period), a bootstrap p-value form that is stated in the write-up, and p-value floors. Full log in AUDIT.md.

**What would you do next?** Add a low-volatility factor; test sensitivity to the estimation window; use a transaction-cost model from real execution data; test daily data for the intra-month timing issue.

## Honest limitations to volunteer

- One sample, one set of industries, no separate out-of-sample market.
- The results are gross of implementation costs beyond the assumed 10 bp.
- H3 depends on the benchmark, and I say so in the write-up.
