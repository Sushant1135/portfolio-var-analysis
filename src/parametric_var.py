"""Parametric (variance-covariance) VaR and Expected Shortfall under a normal return assumption.

    R_p ~ Normal(mu_p, sigma_p),   mu_p = w'mu,   sigma_p = sqrt(w' Sigma w)
    VaR_c = -(mu_p + z_{1-c} sigma_p) * V      with z_{1-c} = Phi^{-1}(1-c) (negative)
    ES_c  = ( -mu_p + sigma_p * phi(z_{1-c}) / (1-c) ) * V

Positive numbers are losses. The mean is included by default (``include_mean=False`` gives the common zero-mean
shortcut). Limitation: real returns have fatter tails and volatility clustering, so normal VaR tends to understate
extreme (99%+) risk.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .historical_var import VaRResult
from .validation import ValidationError, validate_confidence, validate_value, validate_weights, validate_covariance


def parametric_var(mean: float, std: float, confidence: float, value: float = 1.0, include_mean: bool = True) -> VaRResult:
    c = validate_confidence(confidence)
    v = validate_value(value)
    if not np.isfinite(mean) or not np.isfinite(std) or std < 0:
        raise ValidationError("Mean must be finite and standard deviation must be finite and non-negative.")
    m = mean if include_mean else 0.0
    z = norm.ppf(1.0 - c)
    var_pct = -(m + z * std)
    es_pct = -m + std * norm.pdf(z) / (1.0 - c)
    return VaRResult("Parametric", c, float(var_pct), float(var_pct * v), float(es_pct), float(es_pct * v))


def parametric_var_from_assets(mu, cov, weights, confidence: float, value: float = 1.0, include_mean: bool = True) -> VaRResult:
    """Variance-covariance VaR from asset means, the asset covariance matrix and weights."""
    mu = np.asarray(mu, float)
    cov = validate_covariance(cov)
    w = validate_weights(weights, mu.size)
    return parametric_var(float(w @ mu), float(np.sqrt(w @ cov @ w)), confidence, value, include_mean)
