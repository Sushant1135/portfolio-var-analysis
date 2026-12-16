"""Correlation, covariance, risk contribution and diversification analysis.

Definitions (w = weights, Sigma = covariance, sigma_i = asset volatility, sigma_p = sqrt(w' Sigma w)):
    Weighted standalone volatility   S = sum_i w_i sigma_i       (portfolio vol if all correlations were +1)
    Diversification benefit (abs)    S - sigma_p                 (volatility removed by imperfect correlation)
    Diversification benefit (%)      1 - sigma_p / S
    Diversification ratio            S / sigma_p
    Marginal contribution            MCR_i = (Sigma w)_i / sigma_p
    Component contribution to risk   CTR_i = w_i * MCR_i         (sums exactly to sigma_p)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .portfolio import TRADING_DAYS, annualize_vol
from .validation import ValidationError, make_psd, validate_correlation, validate_covariance, validate_weights


def correlation_matrix(asset_returns: pd.DataFrame) -> pd.DataFrame:
    return asset_returns.corr()


def covariance_matrix(asset_returns: pd.DataFrame, annualize: bool = False, trading_days: int = TRADING_DAYS) -> pd.DataFrame:
    cov = asset_returns.cov()
    return cov * trading_days if annualize else cov


def asset_volatilities(cov: pd.DataFrame | np.ndarray) -> np.ndarray:
    return np.sqrt(np.diag(np.asarray(cov, float)))


def risk_contributions(weights, cov, names=None) -> pd.DataFrame:
    """Marginal and component contribution of each asset to portfolio volatility (daily units)."""
    w = validate_weights(weights)
    s = validate_covariance(cov)
    port_vol = float(np.sqrt(w @ s @ w))
    mcr = (s @ w) / port_vol
    ctr = w * mcr
    return pd.DataFrame(
        {"Weight": w, "Standalone vol": np.sqrt(np.diag(s)), "Marginal contribution": mcr,
         "Contribution to vol": ctr, "Share of risk": ctr / port_vol},
        index=names if names is not None else [f"Asset {i + 1}" for i in range(w.size)],
    )


def diversification(weights, cov, trading_days: int = TRADING_DAYS) -> dict[str, float]:
    """Diversification metrics (daily and annualised volatility)."""
    w = validate_weights(weights)
    s = validate_covariance(cov)
    vols = np.sqrt(np.diag(s))
    weighted = float(w @ vols)
    port = float(np.sqrt(w @ s @ w))
    return {
        "weighted_standalone_vol": weighted,
        "portfolio_vol": port,
        "benefit_abs": weighted - port,
        "benefit_pct": 1.0 - port / weighted,
        "diversification_ratio": weighted / port,
        "weighted_standalone_vol_annual": annualize_vol(weighted, trading_days),
        "portfolio_vol_annual": annualize_vol(port, trading_days),
        "benefit_abs_annual": annualize_vol(weighted - port, trading_days),
    }


def corr_to_cov(vols, corr) -> np.ndarray:
    v = np.asarray(vols, float)
    return np.outer(v, v) * validate_corr(corr)


def validate_corr(corr) -> np.ndarray:
    return validate_correlation(corr)


def shift_correlations(corr, delta: float) -> np.ndarray:
    """Add ``delta`` to every off-diagonal correlation, clip to [-0.99, 0.99] and repair PSD if needed (stress what-if)."""
    c = np.array(validate_correlation(corr), dtype=float)
    off = ~np.eye(c.shape[0], dtype=bool)
    c[off] = np.clip(c[off] + delta, -0.99, 0.99)
    if np.linalg.eigvalsh(c).min() < 0:
        c = make_psd(c)
        d = np.sqrt(np.diag(c))
        c = c / np.outer(d, d)
    return c


def uniform_correlation_curve(weights, vols, rhos=None, trading_days: int = TRADING_DAYS) -> pd.DataFrame:
    """Portfolio volatility when every pair has the same correlation rho (only PSD-valid rho are returned)."""
    w = validate_weights(weights)
    v = np.asarray(vols, float)
    k = w.size
    rhos = np.linspace(-1.0 / (k - 1) + 1e-6, 1.0, 41) if rhos is None else np.asarray(rhos, float)
    rows = []
    for rho in rhos:
        c = np.full((k, k), rho)
        np.fill_diagonal(c, 1.0)
        if np.linalg.eigvalsh(c).min() < -1e-9:
            continue
        s = np.outer(v, v) * c
        pv = float(np.sqrt(w @ s @ w))
        rows.append({"rho": float(rho), "portfolio_vol": pv, "portfolio_vol_annual": annualize_vol(pv, trading_days),
                     "benefit_pct": 1.0 - pv / float(w @ v)})
    return pd.DataFrame(rows)
