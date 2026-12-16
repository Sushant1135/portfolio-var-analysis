# Portfolio Value at Risk (VaR) Analysis

Portfolio Value at Risk analysis using Historical, Parametric and Monte Carlo simulation methods, with rolling backtesting, risk metrics and an interactive Streamlit dashboard.

> **All data in this repository are SYNTHETIC (simulated).** They are not the performance of any real ETF, index or market. Results illustrate the methods; they say nothing about real-world risk.

## 1. Project overview

A modular Python risk engine and a seven-page Streamlit dashboard that estimate the one-day loss a three-asset portfolio (equity, government bond, gold) could suffer, using three VaR methods at 95% and 99% confidence, plus Expected Shortfall, drawdown, Sharpe ratio, diversification and risk-contribution analysis, a rolling 250-day backtest with the Kupiec test, and exportable PDF / Markdown / CSV reports.

## 2. Business problem

Risk managers, treasurers and investors need a single comparable number for "how much could we lose on a bad day", and need to know whether the model producing it can be trusted. Different VaR methods give different answers, especially in the tails, and a model that looks reasonable can systematically under-report risk. This project makes those differences and the evidence for or against each model visible.

## 3. Project objectives

- Implement Historical, Parametric and Monte Carlo VaR (95% and 99%) with documented conventions.
- Add Expected Shortfall, maximum drawdown, Sharpe ratio, annualised volatility, diversification benefit and risk contributions.
- Backtest all three methods on a rolling 250-day window without look-ahead, and test breach frequency with the Kupiec test.
- Let users change weights, volatilities, correlations, seed, sample size and upload their own returns.
- Prove correctness with an automated test suite that uses hand-computed examples.

## 4. Value at Risk explained

The one-day VaR at confidence *c* is the loss that should be exceeded on only a fraction 1 - *c* of days. A 95% VaR of $6,800 means: on about 19 days in 20 the loss is expected to be smaller than $6,800. It is **not** the maximum possible loss. In this project VaR is always reported as a **positive loss amount**, and VaR(99%) >= VaR(95%) for the same loss distribution.

## 5. Historical VaR methodology

Uses the empirical distribution of the portfolio's daily returns, with no distributional assumption.

`VaR_c = -Q_(1-c)(R_p) x V`, where Q is the empirical quantile (NumPy linear interpolation) and V the portfolio value.
`ES_c = -mean(R_p | R_p <= Q_(1-c)) x V`.

## 6. Parametric (variance-covariance) VaR methodology

Assumes portfolio returns are normal with the sample mean and standard deviation.

`VaR_c = -(mu_p + z_(1-c) sigma_p) x V`, with `z = Phi^-1(1-c)` (about -1.645 at 95%, -2.326 at 99%) and `sigma_p = sqrt(w' Sigma w)`.
`ES_c = V x (-mu_p + sigma_p phi(z)/(1-c))`.

## 7. Monte Carlo VaR methodology

Simulates correlated asset returns from the sample mean vector and covariance matrix:

1. validate Sigma (symmetric, positive semi-definite), then take its Cholesky factor `L` (eigen-decomposition fallback if only PSD);
2. draw standardised shocks `Z` (10,000 by default, seeded, vectorised): normal, or Student-t scaled to unit variance;
3. `R = mu + Z L'`, portfolio return `R w`;
4. VaR and ES are the quantile and tail mean of the simulated losses.

With normal shocks the result converges to parametric VaR by construction. Student-t shocks give fatter tails with the same covariance.

## 8. Portfolio construction

- Assets: Equity Index ETF, Government Bond ETF, Gold ETF (names only; the data are synthetic).
- Default weights 50% / 30% / 20%, long-only, must total 100%; default value $1,000,000; configurable.
- Constant weights (daily rebalanced); simple daily returns.
- Synthetic data generator: correlated shocks via Cholesky, Student-t (df = 5) fat tails and a common GARCH(1,1)-style volatility scale. Defaults: annual volatility 16% / 6% / 14%, correlations -0.20 (equity/bond), 0.05 (equity/gold), 0.25 (bond/gold), 1,500 business days, seed 42.

## 9. Mathematical formulas

| Quantity | Formula |
|---|---|
| Portfolio return | R_p = w' R |
| Portfolio variance | sigma_p^2 = w' Sigma w |
| Covariance | Sigma_ij = rho_ij sigma_i sigma_j (sample, n-1) |
| Annualised volatility | sigma_daily x sqrt(252) |
| Sharpe ratio | (mean(R_p - rf/252) x 252) / (sigma_daily x sqrt(252)); rf is an explicit input (default 2%) |
| Max drawdown | max over t of 1 - W_t / max_(s<=t) W_s |
| Diversification benefit | sum_i w_i sigma_i - sigma_p (also shown as ratio and % reduction) |
| Risk contribution | CTR_i = w_i (Sigma w)_i / sigma_p; the CTRs sum to sigma_p |

## 10. Risk metrics and their interpretations

| Metric | Basis | Interpretation |
|---|---|---|
| Historical / Parametric / Monte Carlo VaR | empirical / normal / simulated | Loss threshold exceeded with probability 1 - c in one day |
| Expected Shortfall (95%, 99%) | same method as the VaR | Average loss on days beyond the VaR; always >= VaR |
| Annualised volatility | historical | Typical yearly swing of the portfolio |
| Maximum drawdown | historical | Worst peak-to-trough fall in the sample |
| Sharpe ratio | historical, explicit rf | Excess return per unit of risk; noisy on short samples |
| Diversification benefit | historical | Volatility removed by imperfect correlation |
| Risk contribution | historical | Share of portfolio volatility from each asset |

Hover over a KPI card in the dashboard for its definition, formula and interpretation.

## 11. Rolling 250-day backtesting

- For forecast day *t* the VaR uses **only** the 250 observations `t-250 ... t-1` (estimation window); the realised loss on day *t* is `-R_p,t`.
- A **breach** is a realised loss **greater than** the forecast VaR.
- The window is not the sample: with 1,500 observations there are **1,250 out-of-sample forecasts**; the first 250 days are used only for estimation. Results are shown for all out-of-sample days and for the latest 250.
- Reported: observations, breaches, expected breaches, actual and expected breach %, breach ratio and actual - expected.
- Historical and parametric use the window mean/std/quantile; Monte Carlo re-estimates mean and covariance in each window and simulates 5,000 draws per window with common random numbers.
- Tests prove there is no look-ahead (a shock on the last day does not change any earlier forecast, nor the forecast for that same day).

## 12. Kupiec backtesting methodology

The proportion-of-failures test checks whether the breach frequency matches 1 - c. With *x* breaches in *N* days and p = 1 - c:

`LR = -2 [ (N-x) ln(1-p) + x ln p - (N-x) ln(1-x/N) - x ln(x/N) ]`, compared with chi-square(1).

p < 0.05 rejects the model: too many breaches mean risk is understated, too few mean it is overly conservative. **Not rejecting is not validation**: the test ignores breach clustering and has low power on short samples. The Basel traffic-light zone for the latest 250 days is shown for information only.

## 13. Correlation and diversification analysis

The dashboard shows five views: correlation heatmap, rolling 60-day pairwise correlation, capital weight vs risk contribution, portfolio volatility vs a common correlation, and a diversification waterfall. A what-if panel lets you move each pairwise correlation (or add a crisis-style shift to all) and see the effect on volatility, parametric VaR and the diversification benefit; matrices that are not positive semi-definite are rejected.

## 14. Tech stack

Python, NumPy, Pandas, SciPy, Matplotlib, Plotly, Streamlit, ReportLab (PDF), Pytest, Playwright (screenshots), Git/GitHub.

## 15. Folder structure

```text
portfolio-var-analysis/
├── app.py                      # Streamlit entry point (sidebar controls, navigation)
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── portfolio.py            # portfolio, covariance, synthetic data generator
│   ├── historical_var.py
│   ├── parametric_var.py
│   ├── monte_carlo_var.py
│   ├── backtesting.py          # rolling backtest, Kupiec, Basel zones
│   ├── risk_metrics.py         # drawdown, Sharpe, metric definitions
│   ├── correlation.py          # correlation, diversification, risk contributions
│   ├── validation.py           # input validation, CSV parsing
│   ├── pipeline.py             # one-call analysis used by app and tests
│   ├── reporting.py            # report sections, PDF / Markdown / CSV export
│   └── formatting.py
├── dashboard/                  # one module per page + shared components
├── data/
│   ├── README.md
│   └── sample_data/synthetic_daily_returns.csv
├── tests/                      # 63 tests across 6 files + conftest.py
├── reports/                    # sample PDF, Markdown and CSV report (synthetic data)
├── scripts/                    # data, report and screenshot generators
└── assets/dashboard_screenshots/
```

## 16. Installation

```bash
git clone https://github.com/Sushant1135/portfolio-var-analysis.git
cd portfolio-var-analysis
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 17. Run the dashboard

```bash
streamlit run app.py
```

Seven pages: Executive Risk Summary, Portfolio Overview, VaR Methodology Comparison, Monte Carlo Analysis, Backtesting and Model Validation, Correlation and Diversification, Risk Reporting (PDF / Markdown / CSV downloads). Pages can be opened directly with `?page=summary|portfolio|methods|montecarlo|backtest|correlation|report`.

Regenerate extras: `python scripts/generate_report.py` (reports/), `python scripts/capture_screenshots.py` (with the app running; needs `playwright install chromium`, the script uses a local Chrome at `/usr/bin/google-chrome`, edit the path for your system).

## 18. Input CSV format

First column dates, other columns assets (at least two); daily simple returns as decimals (or percent / prices, selectable in the sidebar); no missing values; more than 250 rows for backtesting. Full rules in [`data/README.md`](data/README.md).

```csv
date,EQUITY,BOND,GOLD
2019-01-02,0.005051,-0.006172,0.006476
```

## 19. Sample results

Default **synthetic** data (1,500 days, seed 42, weights 50/30/20, V = $1,000,000, rf = 2%, 10,000 Monte Carlo draws, normal shocks):

| Method | VaR 95% | VaR 99% | ES 95% | ES 99% |
|---|---|---|---|---|
| Historical | $6,773 | $10,693 | $9,482 | $13,930 |
| Parametric | $6,729 | $9,585 | $8,480 | $11,006 |
| Monte Carlo | $6,814 | $9,373 | $8,477 | $10,680 |

Annualised volatility 6.65%, Sharpe ratio 0.33, maximum drawdown 12.28% ($135,634; peak 12 Nov 2020, trough 29 Nov 2021), diversification reduces volatility by 31.8% (weighted standalone 9.75% vs portfolio 6.65%). The equity sleeve is 50% of capital but 81.9% of risk.

Rolling 250-day backtest over **1,250 out-of-sample days** (expected breaches: 62.5 at 95%, 12.5 at 99%):

| Method | Conf. | Breaches | Actual % | Breach ratio | Kupiec p | Result at 5% |
|---|---|---|---|---|---|---|
| Historical | 95% | 64 | 5.12% | 1.02 | 0.846 | not rejected |
| Historical | 99% | 13 | 1.04% | 1.04 | 0.888 | not rejected |
| Parametric | 95% | 58 | 4.64% | 0.93 | 0.555 | not rejected |
| Parametric | 99% | 21 | 1.68% | 1.68 | 0.028 | **rejected** (too many breaches) |
| Monte Carlo | 95% | 55 | 4.40% | 0.88 | 0.321 | not rejected |
| Monte Carlo | 99% | 24 | 1.92% | 1.92 | 0.004 | **rejected** (too many breaches) |

Reading: the synthetic data have fat tails and volatility clustering, so the normal-based parametric and Monte Carlo models underestimate 99% risk while historical VaR does not get rejected. Non-rejection for historical VaR is consistent with the data but does not prove the model is correct. Over only the latest 250 days no method is rejected, an example of the test's low power on short samples. Full tables are in [`reports/`](reports/).

### Dashboard screenshots

Real screenshots of the running app, captured with Playwright on the default synthetic data.

![Executive Risk Summary](assets/dashboard_screenshots/01_executive_risk_summary.png)

![Portfolio Overview](assets/dashboard_screenshots/02_portfolio_overview.png)

![VaR Methodology Comparison](assets/dashboard_screenshots/03_var_methodology_comparison.png)

![Monte Carlo Analysis](assets/dashboard_screenshots/04_monte_carlo_analysis.png)

![Backtesting and Model Validation](assets/dashboard_screenshots/05_backtesting_validation.png)

![Correlation and Diversification](assets/dashboard_screenshots/06_correlation_diversification.png)

![Risk Reporting](assets/dashboard_screenshots/07_risk_reporting.png)

## 20. Testing

```bash
python -m pytest -q
```

63 tests in `tests/` cover portfolio return/variance, covariance validation, historical/parametric/Monte Carlo VaR against hand-computed values (for example parametric 95% VaR with mu = 0.1%, sigma = 1% is 1.5448536%), Monte Carlo reproducibility and moment matching, Expected Shortfall, window alignment, breach identification, no look-ahead, expected breaches, Kupiec values (for example 0 breaches in 250 days at 99% gives LR = 5.025), max drawdown, Sharpe, correlation, diversification, risk contributions, report/PDF generation, CSV parsing and invalid-input handling.

## 21. Assumptions and limitations

- One-day horizon; no square-root-of-time scaling to longer horizons.
- Parametric and normal Monte Carlo VaR assume normal returns and understate fat-tail risk; Monte Carlo cannot produce events its assumed distribution excludes.
- Historical VaR assumes the sample is representative and cannot show losses worse than the sample.
- No volatility weighting (EWMA/GARCH) in the estimators.
- Constant-weight, long-only portfolio; no costs, leverage, derivatives or FX.
- Kupiec tests only breach counts, not clustering; the Monte Carlo backtest uses 5,000 draws per window for speed.
- The bundled data are synthetic: 99% results from 1,250 days rest on about 12 expected breaches, so they are noisy.

## 22. Financial risk disclaimer

This project is for education and demonstration. It is not investment, trading or risk-management advice. VaR is a statistical estimate under stated assumptions, not a maximum loss, and actual losses can be larger. Synthetic data do not describe any real market. Validate any model on your own data and with qualified professionals before relying on it.
