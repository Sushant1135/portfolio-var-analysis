"""Input validation: weights, confidence levels, returns data, correlation / covariance matrices, CSV parsing."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

MIN_OBSERVATIONS = 60  # absolute minimum rows for any analysis
WEIGHT_TOL = 1e-6


class ValidationError(ValueError):
    """Raised for invalid inputs; ``errors`` lists every problem found."""

    def __init__(self, errors: Iterable[str] | str):
        self.errors = [errors] if isinstance(errors, str) else list(errors)
        super().__init__("; ".join(self.errors))


# ------------------------------------------------------------------ scalars ------
def validate_confidence(confidence: float) -> float:
    if not isinstance(confidence, (int, float, np.floating)) or isinstance(confidence, bool) or not math.isfinite(confidence):
        raise ValidationError(f"Confidence level must be a number (got {confidence!r}).")
    if not 0.5 < confidence < 1.0:
        raise ValidationError(f"Confidence level must be between 0.5 and 1 exclusive (got {confidence}).")
    return float(confidence)


def validate_value(value: float) -> float:
    if not isinstance(value, (int, float, np.floating)) or isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValidationError(f"Initial investment value must be a positive number (got {value!r}).")
    return float(value)


def validate_weights(weights, n_assets: int | None = None, tol: float = WEIGHT_TOL) -> np.ndarray:
    """Weights must be finite, non-negative (long-only) and sum to 1 (100%)."""
    errors: list[str] = []
    try:
        w = np.asarray(weights, dtype=float).ravel()
    except (TypeError, ValueError):
        raise ValidationError("Weights must be numeric.")
    if w.size == 0:
        raise ValidationError("At least one weight is required.")
    if not np.isfinite(w).all():
        errors.append("Weights must be finite numbers (no NaN or infinity).")
    else:
        if n_assets is not None and w.size != n_assets:
            errors.append(f"Expected {n_assets} weights, got {w.size}.")
        if (w < -tol).any():
            errors.append("Negative weights (short positions) are not supported; weights must be >= 0.")
        if abs(w.sum() - 1.0) > tol:
            errors.append(f"Weights must sum to 100% (they sum to {w.sum():.4%}).")
    if errors:
        raise ValidationError(errors)
    return w


def validate_window(window: int, n_obs: int | None = None) -> int:
    if not isinstance(window, (int, np.integer)) or isinstance(window, bool) or window < 20:
        raise ValidationError(f"Estimation window must be an integer >= 20 (got {window!r}).")
    if n_obs is not None and n_obs <= window:
        raise ValidationError(f"Need more than {window} observations to run a rolling backtest (have {n_obs}).")
    return int(window)


# ------------------------------------------------------------------ matrices ------
def validate_correlation(corr, tol: float = 1e-8) -> np.ndarray:
    """Correlation matrix: square, symmetric, unit diagonal, entries in [-1, 1], positive semi-definite."""
    c = np.asarray(corr, dtype=float)
    errors: list[str] = []
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValidationError("Correlation matrix must be square.")
    if not np.isfinite(c).all():
        raise ValidationError("Correlation matrix contains NaN or infinite values.")
    if not np.allclose(c, c.T, atol=tol):
        errors.append("Correlation matrix must be symmetric.")
    if not np.allclose(np.diag(c), 1.0, atol=tol):
        errors.append("Correlation matrix must have ones on the diagonal.")
    if (np.abs(c) > 1 + tol).any():
        errors.append("Correlations must lie between -1 and 1.")
    if not errors and np.linalg.eigvalsh((c + c.T) / 2).min() < -1e-9:
        errors.append("Correlation matrix is not positive semi-definite (the correlations are mutually inconsistent).")
    if errors:
        raise ValidationError(errors)
    return c


def validate_covariance(cov, tol: float = 1e-10) -> np.ndarray:
    """Covariance matrix: square, finite, symmetric, positive variances, positive semi-definite."""
    s = np.asarray(cov, dtype=float)
    errors: list[str] = []
    if s.ndim != 2 or s.shape[0] != s.shape[1]:
        raise ValidationError("Covariance matrix must be square.")
    if not np.isfinite(s).all():
        raise ValidationError("Covariance matrix contains NaN or infinite values.")
    if not np.allclose(s, s.T, rtol=1e-8, atol=tol * max(1.0, np.abs(s).max()) * 1e-2):
        errors.append("Covariance matrix must be symmetric.")
    if (np.diag(s) <= 0).any():
        errors.append("Covariance matrix diagonal (variances) must be positive.")
    if not errors:
        eig = np.linalg.eigvalsh((s + s.T) / 2)
        if eig.min() < -tol * max(1.0, abs(eig.max())) - 1e-18:
            errors.append(f"Covariance matrix is not positive semi-definite (smallest eigenvalue {eig.min():.3e}).")
    if errors:
        raise ValidationError(errors)
    return s


def make_psd(cov) -> np.ndarray:
    """Repair a (near-)PSD matrix by clipping negative eigenvalues to zero. Use only for tiny numerical errors."""
    s = (np.asarray(cov, float) + np.asarray(cov, float).T) / 2
    vals, vecs = np.linalg.eigh(s)
    return (vecs * np.clip(vals, 0.0, None)) @ vecs.T


# --------------------------------------------------------------- returns data ------
def validate_returns(df: pd.DataFrame, min_obs: int = MIN_OBSERVATIONS) -> list[str]:
    """Validate a DataFrame of daily simple returns (decimals). Returns warnings; raises on errors."""
    errors: list[str] = []
    warnings: list[str] = []
    if not isinstance(df, pd.DataFrame) or df.shape[1] < 2:
        raise ValidationError("Returns data needs at least two asset columns.")
    if len(df) < min_obs:
        errors.append(f"At least {min_obs} observations are required (got {len(df)}).")
    non_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        errors.append(f"Non-numeric asset column(s): {', '.join(map(str, non_numeric))}.")
    else:
        nans = df.isna().sum()
        if nans.any():
            errors.append("Missing values found in: " + ", ".join(f"{c} ({n})" for c, n in nans[nans > 0].items()) + ".")
        if not np.isfinite(df.to_numpy(float)[~df.isna().to_numpy()]).all():
            errors.append("Returns contain infinite values.")
        if (df <= -1).any().any():
            errors.append("Found returns <= -100%, which is impossible for a long position; check units (decimal vs percent).")
        elif (df.abs() > 0.5).any().any():
            warnings.append("Some daily returns exceed +/-50%; check that returns are decimals (0.01 = 1%), not percentages.")
        if (df.std() < 1e-12).any():
            errors.append("An asset has zero variance (constant returns).")
        if (df.abs().mean() > 0.2).any():
            warnings.append("Average absolute daily return is above 20%: the data may be in percent units.")
    if df.columns.duplicated().any():
        errors.append("Duplicate asset column names.")
    if not df.index.is_unique:
        errors.append("Duplicate dates in the index.")
    if errors:
        raise ValidationError(errors)
    if len(df) < 300:
        warnings.append(f"Only {len(df)} observations: a 250-day rolling backtest leaves {max(len(df) - 250, 0)} out-of-sample days.")
    return warnings


@dataclass
class ReturnsParseResult:
    returns: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def parse_returns_csv(source, kind: str = "returns", units: str = "decimal") -> ReturnsParseResult:
    """Read a CSV whose first column is the date and the others are asset returns (or prices).

    ``kind``  : "returns" (daily simple returns) or "prices" (converted with pct_change).
    ``units`` : "decimal" (0.01 = 1%) or "percent" (1 = 1%); only used for returns.
    Raises ValidationError with every problem found.
    """
    if kind not in ("returns", "prices"):
        raise ValidationError("kind must be 'returns' or 'prices'.")
    if units not in ("decimal", "percent"):
        raise ValidationError("units must be 'decimal' or 'percent'.")
    try:
        raw = pd.read_csv(source)
    except Exception as exc:
        raise ValidationError(f"Could not read CSV: {exc}")
    if raw.shape[1] < 3:
        raise ValidationError("CSV needs a date column plus at least two asset columns.")
    warnings: list[str] = []
    date_col = raw.columns[0]
    try:
        dates = pd.to_datetime(raw[date_col], errors="raise")
    except Exception:
        raise ValidationError(f"First column '{date_col}' must contain dates (e.g. 2024-01-31).")
    data = raw.drop(columns=date_col)
    data.index = pd.DatetimeIndex(dates, name="date")
    bad = [c for c in data.columns if pd.to_numeric(data[c], errors="coerce").isna().sum() > data[c].isna().sum()]
    if bad:
        raise ValidationError("Non-numeric values in column(s): " + ", ".join(map(str, bad)) + ".")
    data = data.apply(pd.to_numeric)
    if not data.index.is_monotonic_increasing:
        data = data.sort_index()
        warnings.append("Dates were not in ascending order and have been sorted.")
    if data.index.has_duplicates:
        raise ValidationError("Duplicate dates in the CSV.")
    if kind == "prices":
        if (data <= 0).any().any():
            raise ValidationError("Prices must be positive.")
        if data.isna().any().any():
            raise ValidationError("Missing prices found; clean the file first.")
        data = data.pct_change().dropna()
        warnings.append("Prices were converted to simple daily returns with pct_change.")
    elif units == "percent":
        data = data / 100.0
        warnings.append("Returns were divided by 100 (percent units).")
    warnings += validate_returns(data)
    return ReturnsParseResult(data, warnings)
