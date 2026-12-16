"""Portfolio construction, synthetic correlated-return generation and portfolio statistics.

Conventions
-----------
* Returns are **simple daily returns** (0.01 = 1%).
* The portfolio is rebalanced daily to constant weights, so  Rp_t = w' R_t  exactly.
* One year = 252 trading days (``TRADING_DAYS``): annual vol = daily vol * sqrt(252), annual mean = daily mean * 252.
* Covariance matrices are sample covariances (ddof = 1) unless stated otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .validation import (
    ValidationError, validate_correlation, validate_covariance, validate_returns, validate_value, validate_weights,
)

TRADING_DAYS = 252

DEFAULT_ASSETS = ("Equity Index ETF", "Government Bond ETF", "Gold ETF")
DEFAULT_ANNUAL_MEAN = (0.08, 0.03, 0.05)
DEFAULT_ANNUAL_VOL = (0.16, 0.06, 0.14)
DEFAULT_CORR = np.array([[1.00, -0.20, 0.05], [-0.20, 1.00, 0.25], [0.05, 0.25, 1.00]])
DEFAULT_WEIGHTS = (0.50, 0.30, 0.20)


@dataclass(frozen=True)
class Portfolio:
    """Assets, long-only weights summing to 1, and the current portfolio value."""

    assets: tuple[str, ...]
    weights: np.ndarray
    value: float = 1_000_000.0
    currency: str = "USD"

    def __post_init__(self) -> None:
        object.__setattr__(self, "assets", tuple(self.assets))
        object.__setattr__(self, "weights", validate_weights(self.weights, len(self.assets)))
        object.__setattr__(self, "value", validate_value(self.value))

    @property
    def allocation(self) -> pd.Series:
        """Monetary allocation per asset."""
        return pd.Series(self.weights * self.value, index=list(self.assets), name="Allocation")


# ----------------------------------------------------------------- calculations ------
def portfolio_returns(asset_returns: pd.DataFrame, weights) -> pd.Series:
    """Rp_t = sum_i w_i R_i,t."""
    w = validate_weights(weights, asset_returns.shape[1])
    return pd.Series(asset_returns.to_numpy(float) @ w, index=asset_returns.index, name="Portfolio")


def asset_moments(asset_returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Sample mean vector and covariance matrix (ddof = 1) of daily asset returns."""
    return asset_returns.mean().to_numpy(), asset_returns.cov().to_numpy()


def portfolio_variance(weights, cov) -> float:
    """w' Sigma w."""
    w = np.asarray(weights, float)
    return float(w @ np.asarray(cov, float) @ w)


def portfolio_volatility(weights, cov) -> float:
    return float(np.sqrt(portfolio_variance(weights, cov)))


def annualize_vol(daily_vol: float, trading_days: int = TRADING_DAYS) -> float:
    return daily_vol * np.sqrt(trading_days)


def portfolio_statistics(asset_returns: pd.DataFrame, weights, trading_days: int = TRADING_DAYS) -> dict[str, float]:
    """Mean and volatility of portfolio returns from the covariance framework (w' Sigma w)."""
    mu, cov = asset_moments(asset_returns)
    w = validate_weights(weights, len(mu))
    vol = portfolio_volatility(w, cov)
    mean = float(w @ mu)
    return {
        "mean_daily": mean,
        "vol_daily": vol,
        "vol_annual": annualize_vol(vol, trading_days),
        "mean_annual": mean * trading_days,
        "n_obs": int(len(asset_returns)),
    }


# --------------------------------------------------------------- matrix factor ------
def cov_factor(cov) -> np.ndarray:
    """Matrix L with L L' = cov. Cholesky when positive definite, eigen-decomposition if only PSD (singular)."""
    s = validate_covariance(cov)
    try:
        return np.linalg.cholesky(s)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh((s + s.T) / 2)
        return vecs * np.sqrt(np.clip(vals, 0.0, None))


def covariance_from_vols_corr(vols, corr) -> np.ndarray:
    """Sigma = D C D with D = diag(vols)."""
    v = np.asarray(vols, float)
    if (v <= 0).any() or not np.isfinite(v).all():
        raise ValidationError("Volatilities must be positive and finite.")
    c = validate_correlation(corr)
    if c.shape[0] != v.size:
        raise ValidationError("Correlation matrix size does not match the number of assets.")
    return np.outer(v, v) * c


# ---------------------------------------------------------- synthetic data ------
def generate_synthetic_returns(
    assets=DEFAULT_ASSETS,
    annual_mean=DEFAULT_ANNUAL_MEAN,
    annual_vol=DEFAULT_ANNUAL_VOL,
    corr=DEFAULT_CORR,
    n_obs: int = 1500,
    seed: int | None = 42,
    trading_days: int = TRADING_DAYS,
    fat_tails: bool = True,
    df: float = 5.0,
    vol_clustering: bool = True,
    garch_alpha: float = 0.10,
    garch_beta: float = 0.88,
    start: str = "2019-01-02",
) -> pd.DataFrame:
    """**SYNTHETIC** correlated daily returns (not market data).

    Daily mean = annual_mean / 252, daily vol = annual_vol / sqrt(252), covariance = D C D, correlated shocks are
    ``L z`` with ``L = chol(Sigma)``. Options:

    * ``fat_tails``      : z ~ Student-t(df) scaled to unit variance instead of standard normal.
    * ``vol_clustering`` : a common GARCH(1,1)-style scale factor (unconditional variance 1) multiplies every shock, so
                           volatility is clustered in time but the unconditional covariance still equals the target.
    """
    n_assets = len(assets)
    mean_d = np.asarray(annual_mean, float) / trading_days
    vol_d = np.asarray(annual_vol, float) / np.sqrt(trading_days)
    if mean_d.size != n_assets or vol_d.size != n_assets:
        raise ValidationError("Means and volatilities must match the number of assets.")
    if not isinstance(n_obs, (int, np.integer)) or n_obs < 2:
        raise ValidationError("Number of observations must be an integer >= 2.")
    if fat_tails and df <= 2:
        raise ValidationError("Student-t degrees of freedom must exceed 2 (finite variance).")
    if vol_clustering and not (0 <= garch_alpha and 0 <= garch_beta and garch_alpha + garch_beta < 1):
        raise ValidationError("GARCH parameters must be non-negative with alpha + beta < 1 (stationarity).")
    cov = covariance_from_vols_corr(vol_d, corr)
    L = cov_factor(cov)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_obs, n_assets))
    if fat_tails:
        z = z / np.sqrt(rng.chisquare(df, size=(n_obs, 1)) / df) * np.sqrt((df - 2) / df)
    scale = np.ones(n_obs)
    if vol_clustering:
        omega = 1.0 - garch_alpha - garch_beta
        h = 1.0
        for t in range(n_obs):
            scale[t] = np.sqrt(h)
            h = omega + garch_alpha * h * float(np.mean(z[t] ** 2)) + garch_beta * h
    rets = mean_d + scale[:, None] * (z @ L.T)
    out = pd.DataFrame(rets, index=pd.bdate_range(start, periods=n_obs, name="date"), columns=list(assets))
    validate_returns(out)
    return out
