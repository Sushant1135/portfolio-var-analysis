import numpy as np
import pandas as pd
import pytest

from src.correlation import (
    correlation_matrix, covariance_matrix, diversification, risk_contributions, shift_correlations, uniform_correlation_curve,
)
from src.pipeline import RiskConfig, analyze
from src.reporting import build_pdf, build_report, make_figures, metrics_table, report_to_markdown
from src.risk_metrics import METRIC_DEFINITIONS, core_metrics, drawdown_series, max_drawdown, sharpe_ratio, wealth_path
from src.validation import ValidationError, parse_returns_csv, validate_returns

IDX = pd.bdate_range("2022-01-03", periods=5)


def test_max_drawdown_hand_example():
    # wealth: 100 -> 110 -> 99 -> 108.9 -> 87.12: peak 110.0 ... wait recompute via returns
    r = pd.Series([0.10, -0.10, 0.10, -0.20, 0.05], index=IDX)
    # path (start 1): 1.1, 0.99, 1.089, 0.8712, 0.91476 ; peak 1.1 ; trough 0.8712 -> MDD = 1 - 0.8712/1.1 = 0.208
    md = max_drawdown(r)
    assert md["max_drawdown"] == pytest.approx(1 - 0.8712 / 1.1)
    assert md["trough_date"] == IDX[3] and md["peak_date"] == IDX[0]
    assert max_drawdown(r, 1_000_000)["amount"] == pytest.approx((1.1 - 0.8712) * 1e6)
    assert drawdown_series(r).min() == pytest.approx(-(1 - 0.8712 / 1.1))
    assert max_drawdown(pd.Series([0.01, 0.02, 0.01], index=IDX[:3]))["max_drawdown"] == 0.0


def test_wealth_path_compounding():
    w = wealth_path(pd.Series([0.1, 0.1], index=IDX[:2]), 100)
    assert list(w.round(6)) == [100, 110, 121]


def test_sharpe_hand_example_and_rf_is_explicit():
    r = np.array([0.01, -0.01, 0.02, 0.0, 0.005])
    daily_excess = r - 0.02 / 252
    expected = daily_excess.mean() / r.std(ddof=1) * np.sqrt(252)
    assert sharpe_ratio(r, 0.02) == pytest.approx(expected)
    assert sharpe_ratio(r, 0.0) > sharpe_ratio(r, 0.05)       # higher risk-free -> lower Sharpe
    with pytest.raises(ValidationError):
        sharpe_ratio([0.01, 0.01, 0.01])                      # zero variance


def test_core_metrics_annual_vol(returns, weights):
    pr = pd.Series(returns.to_numpy() @ weights, index=returns.index)
    m = core_metrics(pr, 1e6)
    assert m["vol_annual"] == pytest.approx(pr.std(ddof=1) * np.sqrt(252))
    assert m["total_return"] == pytest.approx((1 + pr).prod() - 1)
    assert 0 <= m["max_drawdown"] < 1


def test_diversification_two_asset_hand_example(cov2):
    d = diversification([0.6, 0.4], cov2)
    # weighted vols: 0.6*0.2 + 0.4*0.1 = 0.16 ; portfolio vol sqrt(0.01888) = 0.137402
    assert d["weighted_standalone_vol"] == pytest.approx(0.16)
    assert d["portfolio_vol"] == pytest.approx(np.sqrt(0.01888))
    assert d["benefit_abs"] == pytest.approx(0.16 - np.sqrt(0.01888))
    assert d["diversification_ratio"] == pytest.approx(0.16 / np.sqrt(0.01888))


def test_perfect_correlation_gives_no_benefit():
    cov = np.array([[0.04, 0.02], [0.02, 0.01]])
    assert diversification([0.5, 0.5], cov)["benefit_abs"] == pytest.approx(0.0, abs=1e-12)


def test_risk_contributions_sum_to_portfolio_vol(returns, weights):
    cov = covariance_matrix(returns).to_numpy()
    rc = risk_contributions(weights, cov, list(returns.columns))
    sigma_p = np.sqrt(weights @ cov @ weights)
    assert rc["Contribution to vol"].sum() == pytest.approx(sigma_p)
    assert rc["Share of risk"].sum() == pytest.approx(1.0)


def test_risk_contribution_hand_example(cov2):
    rc = risk_contributions([0.6, 0.4], cov2, ["a", "b"])
    # Sigma w = (0.04*.6+0.006*.4, 0.006*.6+0.01*.4) = (0.0264, 0.0076); CTR_i = w_i (Sigma w)_i / sigma_p
    s = np.sqrt(0.01888)
    assert rc["Contribution to vol"].iloc[0] == pytest.approx(0.6 * 0.0264 / s)
    assert rc["Contribution to vol"].iloc[1] == pytest.approx(0.4 * 0.0076 / s)


def test_correlation_matrix_properties(returns):
    c = correlation_matrix(returns).to_numpy()
    np.testing.assert_allclose(c, c.T)
    np.testing.assert_allclose(np.diag(c), 1.0)
    assert np.linalg.eigvalsh(c).min() > -1e-10


def test_correlation_shift_stays_valid_and_curve_monotone():
    base = np.array([[1, -0.2, 0.05], [-0.2, 1, 0.25], [0.05, 0.25, 1]])
    shifted = shift_correlations(base, 0.5)
    assert np.allclose(np.diag(shifted), 1) and np.abs(shifted).max() <= 1 + 1e-12
    assert np.linalg.eigvalsh(shifted).min() > -1e-9
    curve = uniform_correlation_curve([0.5, 0.3, 0.2], [0.16, 0.06, 0.14])
    vol_col = [c for c in curve.columns if "ol" in c][-1]
    assert curve[vol_col].is_monotonic_increasing


def test_pipeline_end_to_end_invariants(returns, weights):
    a = analyze(returns, weights, RiskConfig(backtest_sims=1000))
    for m in ("Historical", "Parametric", "Monte Carlo"):
        assert a.var(m, 0.99).var_amount >= a.var(m, 0.95).var_amount > 0
        assert a.var(m, 0.95).es_amount >= a.var(m, 0.95).var_amount
    assert a.simulation.portfolio_returns.size == 10_000
    assert set(a.backtests) == {"historical", "parametric", "monte_carlo"}
    assert a.backtests["historical"].n_forecasts == len(returns) - 250
    assert len(a.var_table) == 6


def test_pipeline_rejects_bad_inputs(returns):
    with pytest.raises(ValidationError):
        analyze(returns, [0.5, 0.5, 0.5])
    with pytest.raises(ValidationError):
        analyze(returns, [0.5, 0.5])
    with pytest.raises(ValidationError):
        analyze(returns.iloc[:30], [0.5, 0.3, 0.2])


def test_pipeline_short_sample_skips_backtests_and_report_still_builds(returns, weights):
    a = analyze(returns.iloc[:200], weights, RiskConfig(backtest_sims=1000))
    assert a.backtests == {}
    assert "Not enough observations" in " ".join(p for s in build_report(a) for p in s.paragraphs)


def test_report_pdf_markdown_and_exports(returns, weights):
    a = analyze(returns, weights, RiskConfig(backtest_sims=1000))
    sections = a.report()
    assert len(sections) == 9
    assert "synthetic" in report_to_markdown("t", sections).lower()
    mt = metrics_table(a)
    assert {"Basis", "Interpretation"} <= set(mt.columns)
    for needle in ("Historical VaR 95%", "Monte Carlo VaR 99%", "Parametric Expected Shortfall 95%", "Maximum Drawdown", "Sharpe", "Diversification Benefit"):
        assert mt["Metric"].str.contains(needle, regex=False).any(), needle
    pdf = build_pdf("Test", sections, make_figures(a))
    assert pdf[:4] == b"%PDF" and len(pdf) > 10_000
    tables = a.export_tables()
    assert {"var_summary", "risk_metrics", "backtest_summary"} <= set(tables)


def test_metric_definitions_complete():
    for k, v in METRIC_DEFINITIONS.items():
        assert {"basis", "unit", "formula", "definition", "meaning"} <= set(v), k


def test_csv_parsing_and_validation(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(0, 0.01, (120, 3)), index=pd.bdate_range("2023-01-02", periods=120), columns=list("XYZ"))
    df.index.name = "date"
    p = tmp_path / "r.csv"; df.to_csv(p)
    res = parse_returns_csv(str(p))
    assert res.returns.shape == (120, 3) and list(res.returns.columns) == list("XYZ")
    pct = tmp_path / "pct.csv"; (df * 100).to_csv(pct)
    np.testing.assert_allclose(parse_returns_csv(str(pct), units="percent").returns.to_numpy(), df.to_numpy(), atol=1e-12)
    prices = tmp_path / "px.csv"; (100 * (1 + df).cumprod()).to_csv(prices)
    got = parse_returns_csv(str(prices), kind="prices").returns
    np.testing.assert_allclose(got.to_numpy(), df.iloc[1:].to_numpy(), atol=1e-9)


def test_returns_validation_failures():
    base = pd.DataFrame(np.random.default_rng(0).normal(0, 0.01, (100, 2)), index=pd.bdate_range("2023-01-02", periods=100), columns=["a", "b"])
    validate_returns(base)
    with pytest.raises(ValidationError):
        validate_returns(base.iloc[:20])                                      # too short
    bad = base.copy(); bad.iloc[3, 0] = np.nan
    with pytest.raises(ValidationError):
        validate_returns(bad)
    bad = base.copy(); bad.iloc[3, 0] = -1.5
    with pytest.raises(ValidationError):
        validate_returns(bad)
    bad = base.copy(); bad["a"] = 0.001
    with pytest.raises(ValidationError):
        validate_returns(bad)
    bad = base.copy(); bad["b"] = "x"
    with pytest.raises(ValidationError):
        validate_returns(bad)
