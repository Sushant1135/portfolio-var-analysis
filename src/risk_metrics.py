"""Additional portfolio risk metrics (drawdown, Sharpe, volatility) and metric definitions."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .portfolio import TRADING_DAYS, annualize_vol
from .validation import ValidationError

# kind: how the number is produced. Used for the "Basis" column and tooltips.
METRIC_DEFINITIONS: dict[str, dict[str, str]] = {
    "Portfolio Value": dict(basis="Assumption", unit="currency", formula="User input",
        definition="Current assumed market value of the portfolio.",
        meaning="All monetary VaR and ES figures are fractions of this amount."),
    "Portfolio Daily Return": dict(basis="Historical", unit="%", formula="R_p = sum w_i R_i (daily mean shown)",
        definition="Average one-day return of the constant-weight portfolio over the sample.",
        meaning="Typical daily gain or loss; small relative to volatility for most portfolios."),
    "Portfolio Volatility": dict(basis="Historical", unit="% per day", formula="sqrt(w' Sigma w)",
        definition="Standard deviation of daily portfolio returns from the covariance matrix.",
        meaning="Typical size of a daily move; the input to parametric VaR."),
    "Annualized Volatility": dict(basis="Historical", unit="% per year", formula="daily vol x sqrt(252)",
        definition="Daily volatility scaled with the square-root-of-time rule (252 trading days, independent daily returns).",
        meaning="Comparable with quoted annual volatilities; understates risk if returns are autocorrelated."),
    "Historical VaR": dict(basis="Historical", unit="currency", formula="-Q_(1-c)(R_p) x V",
        definition="Loss exceeded on only (1-c) of days in the observed sample; no distribution assumed.",
        meaning="With 95% confidence, a one-day loss should not exceed this amount on about 19 of 20 days."),
    "Parametric VaR": dict(basis="Parametric", unit="currency", formula="-(mu + z_(1-c) sigma) x V",
        definition="VaR if portfolio returns were normal with the sample mean and volatility.",
        meaning="Smooth and fast but understates tail risk when real returns are fat-tailed."),
    "Monte Carlo VaR": dict(basis="Simulated", unit="currency", formula="-Q_(1-c)(simulated R_p) x V",
        definition="VaR from 10,000+ simulated correlated returns drawn with the sample mean and covariance.",
        meaning="Reflects the assumed distribution only; a normal simulation cannot produce crashes the model excludes."),
    "Expected Shortfall": dict(basis="Same as VaR method", unit="currency", formula="average loss on days when loss >= VaR",
        definition="Mean loss in the worst (1-c) tail, computed by the same method as the matching VaR.",
        meaning="Answers 'how bad is it when VaR is exceeded?'; always at least as large as VaR."),
    "Maximum Drawdown": dict(basis="Historical", unit="%", formula="max over t of (peak_t - value_t) / peak_t",
        definition="Largest peak-to-trough fall of the portfolio value path in the sample.",
        meaning="Worst cumulative loss an investor holding through the period would have experienced."),
    "Sharpe Ratio": dict(basis="Historical", unit="ratio", formula="(mean daily excess return x 252) / (daily vol x sqrt(252))",
        definition="Annualised excess return over the stated risk-free rate per unit of volatility.",
        meaning="Higher is better; depends on the assumed risk-free rate and is noisy on short samples."),
    "Diversification Benefit": dict(basis="Historical", unit="% / pp", formula="sum w_i sigma_i - sigma_p",
        definition="Volatility removed because assets are not perfectly correlated (vs weighted standalone volatility).",
        meaning="Larger when correlations are low or negative; zero if all correlations equal +1."),
}


def wealth_path(returns: pd.Series, initial_value: float = 1.0) -> pd.Series:
    """Portfolio value path starting from ``initial_value`` before the first return."""
    path = initial_value * (1.0 + returns).cumprod()
    start = pd.Series([initial_value], index=[returns.index[0] - pd.Timedelta(days=1)])
    return pd.concat([start, path])


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Drawdown at each date as a non-positive fraction of the running peak (includes the starting value as a peak)."""
    w = wealth_path(returns, 1.0)
    return (w / w.cummax() - 1.0).iloc[1:]


def max_drawdown(returns: pd.Series, initial_value: float = 1.0) -> dict[str, float | pd.Timestamp]:
    """Maximum drawdown (positive fraction), its monetary size and the peak / trough dates."""
    w = wealth_path(returns, initial_value)
    peak = w.cummax()
    dd = w / peak - 1.0
    trough = dd.idxmin()
    peak_date = w.loc[:trough].idxmax()
    return {"max_drawdown": float(-dd.min()), "amount": float(peak.loc[trough] - w.loc[trough]),
            "peak_date": peak_date, "trough_date": trough}


def sharpe_ratio(returns, rf_annual: float = 0.02, trading_days: int = TRADING_DAYS) -> float:
    """Annualised Sharpe: (mean excess daily return x 252) / (daily std x sqrt(252)); risk-free converted as rf/252."""
    r = np.asarray(returns, float)
    if r.size < 2 or r.std(ddof=1) == 0:
        raise ValidationError("Sharpe ratio needs at least two returns with non-zero variance.")
    excess = r - rf_annual / trading_days
    return float(excess.mean() * trading_days / (r.std(ddof=1) * np.sqrt(trading_days)))


def core_metrics(returns: pd.Series, value: float, rf_annual: float = 0.02, trading_days: int = TRADING_DAYS) -> dict[str, float]:
    vol = float(returns.std(ddof=1))
    dd = max_drawdown(returns, value)
    return {
        "mean_daily": float(returns.mean()), "vol_daily": vol, "vol_annual": annualize_vol(vol, trading_days),
        "sharpe": sharpe_ratio(returns, rf_annual, trading_days), "rf_annual": rf_annual,
        "max_drawdown": dd["max_drawdown"], "max_drawdown_amount": dd["amount"],
        "mdd_peak": dd["peak_date"], "mdd_trough": dd["trough_date"],
        "total_return": float((1 + returns).prod() - 1), "worst_day": float(returns.min()), "best_day": float(returns.max()),
    }
