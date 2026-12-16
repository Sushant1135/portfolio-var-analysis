"""Historical simulation VaR and Expected Shortfall.

Uses the empirical distribution of portfolio returns; no distributional assumption (normality is NOT assumed).

Convention: VaR and ES are reported as **positive loss amounts**.
    VaR_c  = - Q_{1-c}(R_p) * V        (Q = empirical quantile, linear interpolation, numpy default)
    ES_c   = - mean(R_p | R_p <= Q_{1-c}(R_p)) * V
A negative value would mean the quantile is a gain, i.e. no loss at that confidence level.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .validation import ValidationError, validate_confidence, validate_value


@dataclass(frozen=True)
class VaRResult:
    """One-day VaR / ES at one confidence level. ``*_pct`` are fractions of portfolio value."""

    method: str
    confidence: float
    var_pct: float
    var_amount: float
    es_pct: float
    es_amount: float


def _clean(returns) -> np.ndarray:
    r = np.asarray(returns, dtype=float).ravel()
    r = r[np.isfinite(r)]
    if r.size < 2:
        raise ValidationError("At least two valid returns are required.")
    return r


def tail_stats(returns, confidence: float) -> tuple[float, float]:
    """(VaR fraction, ES fraction) from an array of returns; both positive for a loss."""
    c = validate_confidence(confidence)
    r = _clean(returns)
    q = np.quantile(r, 1.0 - c)
    tail = r[r <= q]
    return float(-q), float(-tail.mean())


def historical_var(returns, confidence: float, value: float = 1.0) -> VaRResult:
    v = validate_value(value)
    var_pct, es_pct = tail_stats(returns, confidence)
    return VaRResult("Historical", float(confidence), var_pct, var_pct * v, es_pct, es_pct * v)


def loss_distribution(returns, value: float = 1.0) -> np.ndarray:
    """Portfolio losses in money (positive = loss): -R_p * V."""
    return -_clean(returns) * validate_value(value)


def worst_observations(returns: pd.Series, value: float = 1.0, n: int = 10) -> pd.DataFrame:
    """The n worst daily outcomes (largest losses)."""
    r = returns.dropna()
    worst = r.nsmallest(n)
    return pd.DataFrame({"Return": worst.to_numpy(), "Loss": -worst.to_numpy() * value}, index=worst.index)
