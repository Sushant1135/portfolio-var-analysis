# Portfolio Value at Risk Report (synthetic sample data)

## 1. Executive Risk Summary

Data: SYNTHETIC data (simulated, not market data), 1,500 daily observations (02 Jan 2019 to 01 Oct 2024). Portfolio value $1,000,000.

One-day 95% VaR is $6,773 (historical), $6,729 (parametric) and $6,814 (Monte Carlo): on about 19 of 20 days the loss should be smaller than this. At 99% the figures are $10,693, $9,585 and $9,373.

Beyond the 95% threshold the average historical loss (Expected Shortfall) is $9,482. Annualized volatility is 6.65%; the largest peak-to-trough decline in the sample was 12.28%.

Diversification cuts portfolio volatility by 31.8% compared with the weighted standalone asset volatilities.

This report comes from an educational risk model. VaR is a statistical estimate of a loss threshold under stated assumptions; it is not a maximum loss, a forecast of returns or investment advice.

## 2. Portfolio Composition

Constant weights, rebalanced daily, long-only. Portfolio return R_p = w1 R1 + w2 R2 + w3 R3.

**Allocation and asset statistics**

| Asset | Weight | Allocation | Mean return (ann.) | Volatility (ann.) |
|---|---|---|---|---|
| Equity Index ETF | 50.0% | $500,000 | 7.90% | 12.19% |
| Government Bond ETF | 30.0% | $300,000 | 2.06% | 4.84% |
| Gold ETF | 20.0% | $200,000 | -1.92% | 11.04% |

## 3. VaR Methodology Comparison

Historical VaR is the empirical return quantile and assumes nothing about the distribution. Parametric VaR assumes normal returns with the sample mean and volatility. Monte Carlo VaR simulates correlated returns from the sample mean and covariance under the stated distribution. VaR and ES are positive loss amounts for one day.

**One-day VaR and Expected Shortfall**

| Method | VaR 95% | VaR 99% | ES 95% | ES 99% | VaR 95% (% of value) | VaR 99% (% of value) |
|---|---|---|---|---|---|---|
| Historical | $6,773 | $10,693 | $9,482 | $13,930 | 0.68% | 1.07% |
| Parametric | $6,729 | $9,585 | $8,480 | $11,006 | 0.67% | 0.96% |
| Monte Carlo | $6,814 | $9,373 | $8,477 | $10,680 | 0.68% | 0.94% |

## 4. Risk Metrics

Every metric is labelled by basis (historical, parametric, simulated, assumption).

**Risk metrics and interpretation**

| Metric | Basis | Value | Interpretation |
|---|---|---|---|
| Portfolio Value | Assumption | $1,000,000 | All monetary VaR and ES figures are fractions of this amount. |
| Portfolio Daily Return (mean) | Historical | +0.017% | Typical daily gain or loss; small relative to volatility for most portfolios. |
| Portfolio Volatility (daily) | Historical | 0.419% | Typical size of a daily move; the input to parametric VaR. |
| Annualized Volatility | Historical | 6.65% | Comparable with quoted annual volatilities; understates risk if returns are autocorrelated. |
| Historical VaR 95% | Historical | $6,773 (0.68%) | With 95% confidence, a one-day loss should not exceed this amount on about 19 of 20 days. |
| Historical VaR 99% | Historical | $10,693 (1.07%) | With 95% confidence, a one-day loss should not exceed this amount on about 19 of 20 days. |
| Parametric VaR 95% | Parametric | $6,729 (0.67%) | Smooth and fast but understates tail risk when real returns are fat-tailed. |
| Parametric VaR 99% | Parametric | $9,585 (0.96%) | Smooth and fast but understates tail risk when real returns are fat-tailed. |
| Monte Carlo VaR 95% | Simulated | $6,814 (0.68%) | Reflects the assumed distribution only; a normal simulation cannot produce crashes the model excludes. |
| Monte Carlo VaR 99% | Simulated | $9,373 (0.94%) | Reflects the assumed distribution only; a normal simulation cannot produce crashes the model excludes. |
| Historical Expected Shortfall 95% | Historical | $9,482 (0.95%) | Answers 'how bad is it when VaR is exceeded?'; always at least as large as VaR. |
| Historical Expected Shortfall 99% | Historical | $13,930 (1.39%) | Answers 'how bad is it when VaR is exceeded?'; always at least as large as VaR. |
| Parametric Expected Shortfall 95% | Parametric | $8,480 (0.85%) | Answers 'how bad is it when VaR is exceeded?'; always at least as large as VaR. |
| Parametric Expected Shortfall 99% | Parametric | $11,006 (1.10%) | Answers 'how bad is it when VaR is exceeded?'; always at least as large as VaR. |
| Monte Carlo Expected Shortfall 95% | Monte Carlo | $8,477 (0.85%) | Answers 'how bad is it when VaR is exceeded?'; always at least as large as VaR. |
| Monte Carlo Expected Shortfall 99% | Monte Carlo | $10,680 (1.07%) | Answers 'how bad is it when VaR is exceeded?'; always at least as large as VaR. |
| Maximum Drawdown | Historical | 12.28% ($135,634) | Worst cumulative loss an investor holding through the period would have experienced. |
| Sharpe Ratio (rf = 2.0%) | Historical | 0.33 | Higher is better; depends on the assumed risk-free rate and is noisy on short samples. |
| Diversification Benefit | Historical | 3.10% of annual vol (31.8% reduction) | Larger when correlations are low or negative; zero if all correlations equal +1. |

## 5. Monte Carlo Analysis

10,000 simulated one-day outcomes with a fixed seed. The normal assumption makes this essentially equal to parametric VaR (differences are sampling noise).

Simulation cannot create tail events that the assumed distribution excludes.

**Simulation summary**

| Statistic | Value |
|---|---|
| Simulations | 10,000 |
| Distribution | normal |
| Seed | 42 |
| Mean simulated return | +0.024% |
| Simulated volatility (daily) | 0.425% |
| 1st percentile return | -0.94% |
| 5th percentile return | -0.68% |
| 10th percentile return | -0.52% |
| Median return | +0.022% |
| Worst simulated outcome | $15,581 loss |
| VaR 95% | $6,814 |
| Expected Shortfall 95% | $8,477 |
| VaR 99% | $9,373 |
| Expected Shortfall 99% | $10,680 |

## 6. Backtesting Results

Rolling backtest: each day's VaR uses only the preceding 250 observations (the estimation window) and is compared with the next day's realized loss. With 1,500 observations there are 1,250 out-of-sample forecasts. A breach is a realized loss larger than the forecast VaR. Too many breaches suggest underestimated risk; too few suggest overly conservative estimates. The Kupiec test compares the breach frequency with 1 - confidence.

A low breach count does not validate a model, and short samples give the test little power.

**All 1,250 out-of-sample days**

| Method | Confidence | Observations | Breaches | Expected breaches | Actual breach % | Expected breach % | Breach ratio | Actual - expected | Kupiec LR | Kupiec p-value | Assessment |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Historical | 95% | 1250 | 64 | 62.5 | 5.12% | 5.00% | 1.02 | +1.5 | 0.038 | 0.846 | Not rejected at 5% (consistent with the confidence level; limited power) |
| Historical | 99% | 1250 | 13 | 12.5 | 1.04% | 1.00% | 1.04 | +0.5 | 0.020 | 0.888 | Not rejected at 5% (consistent with the confidence level; limited power) |
| Parametric | 95% | 1250 | 58 | 62.5 | 4.64% | 5.00% | 0.93 | -4.5 | 0.349 | 0.555 | Not rejected at 5% (consistent with the confidence level; limited power) |
| Parametric | 99% | 1250 | 21 | 12.5 | 1.68% | 1.00% | 1.68 | +8.5 | 4.848 | 0.028 | Rejected at 5%: too many breaches (risk underestimated) |
| Monte Carlo | 95% | 1250 | 55 | 62.5 | 4.40% | 5.00% | 0.88 | -7.5 | 0.986 | 0.321 | Not rejected at 5% (consistent with the confidence level; limited power) |
| Monte Carlo | 99% | 1250 | 24 | 12.5 | 1.92% | 1.00% | 1.92 | +11.5 | 8.419 | 0.004 | Rejected at 5%: too many breaches (risk underestimated) |

**Most recent 250 out-of-sample days**

| Method | Confidence | Observations | Breaches | Expected breaches | Actual breach % | Expected breach % | Breach ratio | Actual - expected | Kupiec LR | Kupiec p-value | Assessment |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Historical | 95% | 250 | 13 | 12.5 | 5.20% | 5.00% | 1.04 | +0.5 | 0.021 | 0.885 | Not rejected at 5% (consistent with the confidence level; limited power) |
| Historical | 99% | 250 | 2 | 2.5 | 0.80% | 1.00% | 0.80 | -0.5 | 0.108 | 0.742 | Not rejected at 5% (consistent with the confidence level; limited power) |
| Parametric | 95% | 250 | 12 | 12.5 | 4.80% | 5.00% | 0.96 | -0.5 | 0.021 | 0.884 | Not rejected at 5% (consistent with the confidence level; limited power) |
| Parametric | 99% | 250 | 4 | 2.5 | 1.60% | 1.00% | 1.60 | +1.5 | 0.769 | 0.380 | Not rejected at 5% (consistent with the confidence level; limited power) |
| Monte Carlo | 95% | 250 | 12 | 12.5 | 4.80% | 5.00% | 0.96 | -0.5 | 0.021 | 0.884 | Not rejected at 5% (consistent with the confidence level; limited power) |
| Monte Carlo | 99% | 250 | 4 | 2.5 | 1.60% | 1.00% | 1.60 | +1.5 | 0.769 | 0.380 | Not rejected at 5% (consistent with the confidence level; limited power) |

## 7. Correlation and Diversification

Low or negative correlations reduce portfolio volatility because losses on one asset are partly offset by others; correlations near +1 remove the benefit. Correlations also rise in crises, so the benefit measured in calm periods can shrink when it is needed most.

**Correlation matrix**

|  | Equity Index ETF | Government Bond ETF | Gold ETF |
|---|---|---|---|
| Equity Index ETF | 1.0 | -0.148 | 0.029 |
| Government Bond ETF | -0.148 | 1.0 | 0.308 |
| Gold ETF | 0.029 | 0.308 | 1.0 |

**Diversification**

| Measure | Value |
|---|---|
| Weighted standalone volatility (annual) | 9.75% |
| Actual portfolio volatility (annual) | 6.65% |
| Diversification benefit (annual vol points) | 3.10% |
| Volatility reduction | 31.8% |
| Diversification ratio | 1.47 |

**Risk contribution by asset**

| Asset | Weight | Standalone vol (ann.) | Share of portfolio risk |
|---|---|---|---|
| Equity Index ETF | 50.0% | 12.19% | 81.9% |
| Government Bond ETF | 30.0% | 4.84% | 4.0% |
| Gold ETF | 20.0% | 11.04% | 14.1% |

## 8. Model Assumptions

- Simple daily returns; annualisation with 252 trading days (volatility x sqrt(252)); Sharpe ratio uses a 2.0% annual risk-free rate (user input).
- Historical: empirical quantile with linear interpolation; ES = mean return in the tail at or below that quantile.
- Parametric: normal portfolio returns with sample mean and sqrt(w' Sigma w); ES uses the normal tail formula.
- Monte Carlo: normal shocks, Cholesky factor of the sample covariance, seed 42.
- Backtest: 250-day rolling window, one-day-ahead forecasts, no look-ahead; Monte Carlo backtest uses 5,000 draws per window.
- Data: SYNTHETIC data (simulated, not market data).

## 9. Limitations and Recommendations

- One-day horizon only; multi-day VaR by square-root-of-time scaling is not applied and would assume independent returns.
- Parametric and normal Monte Carlo VaR assume normally distributed returns, which understates tail risk for fat-tailed assets.
- Historical VaR assumes the sample is representative of the future and reacts slowly to regime changes; it cannot show losses worse than anything in the sample.
- Monte Carlo draws come from a distribution fitted to the sample mean and covariance; they do not capture crashes, correlation breakdown or liquidity stress unless the assumed distribution contains them.
- Volatility clustering is ignored by all three estimators (no EWMA or GARCH weighting).
- Constant-weight (daily rebalanced) long-only portfolio; no transaction costs, leverage, derivatives or FX risk.
- The Kupiec test checks only the breach count, not whether breaches cluster, and has low power on short samples; passing it does not validate a model.
- Sample data in this project are synthetic. Results using them illustrate the methods and say nothing about real markets.
- Risk-management considerations (not investment advice):
- Equity Index ETF contributes 82% of portfolio risk; review concentration of risk, not just of capital.
- Use Expected Shortfall alongside VaR, because VaR says nothing about losses beyond the threshold.
- Complement VaR with stress tests and scenario analysis for events outside the sample.
- Monte Carlo VaR at 99% breached 1.9x more often than expected; consider fat-tailed or volatility-weighted models.
