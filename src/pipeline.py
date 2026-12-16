"""One-call analysis pipeline shared by the dashboard, the CLI and the tests."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .backtesting import BACKTEST_SIMS, METHODS, BacktestResult, backtest_table, rolling_backtest
from .correlation import correlation_matrix, covariance_matrix, diversification, risk_contributions
from .historical_var import VaRResult, historical_var
from .monte_carlo_var import MCConfig, MCSimulation, simulate, var_from_simulation
from .parametric_var import parametric_var_from_assets
from .portfolio import Portfolio, asset_moments, portfolio_returns, portfolio_statistics
from .risk_metrics import core_metrics, drawdown_series, wealth_path
from .validation import validate_confidence, validate_returns, validate_weights, validate_window

CONFIDENCES = (0.95, 0.99)


@dataclass(frozen=True)
class RiskConfig:
    value: float = 1_000_000.0
    currency: str = "USD"
    rf_annual: float = 0.02
    window: int = 250
    mc: MCConfig = field(default_factory=MCConfig)
    backtest_sims: int = BACKTEST_SIMS
    run_mc_backtest: bool = True
    data_label: str = "Synthetic data"


@dataclass(frozen=True)
class Analysis:
    config: RiskConfig
    asset_returns: pd.DataFrame
    portfolio: Portfolio
    port_returns: pd.Series
    stats: dict
    metrics: dict
    var_results: dict  # (method, confidence) -> VaRResult
    simulation: MCSimulation
    corr: pd.DataFrame
    cov: pd.DataFrame
    risk_contrib: pd.DataFrame
    diversification: dict
    drawdown: pd.Series
    wealth: pd.Series
    backtests: dict  # method key -> BacktestResult

    @property
    def var_table(self) -> pd.DataFrame:
        rows = []
        for (m, c), r in self.var_results.items():
            rows.append({"Method": m, "Confidence": c, "VaR %": r.var_pct, "VaR": r.var_amount,
                         "ES %": r.es_pct, "ES": r.es_amount})
        return pd.DataFrame(rows)

    def var(self, method: str, confidence: float) -> VaRResult:
        return self.var_results[(method, confidence)]

    def backtest_table(self, last_n: int | None = None) -> pd.DataFrame:
        return backtest_table(self.backtests, CONFIDENCES, last_n)

    def report(self):
        from .reporting import build_report
        return build_report(self)

    def export_tables(self) -> dict[str, pd.DataFrame]:
        from .reporting import collect_export_tables
        return collect_export_tables(self)


def analyze(asset_returns: pd.DataFrame, weights, config: RiskConfig | None = None, run_backtests: bool = True) -> Analysis:
    """Run every part of the analysis for one portfolio. Raises ValidationError for bad inputs."""
    cfg = config or RiskConfig()
    validate_returns(asset_returns)
    w = validate_weights(weights, asset_returns.shape[1])
    pf = Portfolio(tuple(asset_returns.columns), w, cfg.value, cfg.currency)
    pr = portfolio_returns(asset_returns, w)
    mu, cov = asset_moments(asset_returns)
    stats = portfolio_statistics(asset_returns, w)
    metrics = core_metrics(pr, cfg.value, cfg.rf_annual)

    sim = simulate(mu, cov, w, cfg.value, cfg.mc)
    results = {}
    for c in CONFIDENCES:
        results[("Historical", c)] = historical_var(pr, c, cfg.value)
        results[("Parametric", c)] = parametric_var_from_assets(mu, cov, w, c, cfg.value)
        results[("Monte Carlo", c)] = var_from_simulation(sim, c)

    cov_df = covariance_matrix(asset_returns)
    backtests = {}
    if run_backtests and len(asset_returns) > cfg.window:
        validate_window(cfg.window, len(asset_returns))
        for m in METHODS:
            if m == "monte_carlo" and not cfg.run_mc_backtest:
                continue
            backtests[m] = rolling_backtest(asset_returns, w, m, cfg.window, CONFIDENCES, cfg.mc, cfg.backtest_sims)

    return Analysis(
        config=cfg, asset_returns=asset_returns, portfolio=pf, port_returns=pr, stats=stats, metrics=metrics,
        var_results=results, simulation=sim, corr=correlation_matrix(asset_returns), cov=cov_df,
        risk_contrib=risk_contributions(w, cov, list(asset_returns.columns)),
        diversification=diversification(w, cov), drawdown=drawdown_series(pr),
        wealth=wealth_path(pr, cfg.value), backtests=backtests,
    )
