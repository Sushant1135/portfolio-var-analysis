"""Monte Carlo VaR: simulate correlated asset returns from the covariance structure.

Method: draw standardised shocks Z (n x k), correlate them with the Cholesky factor L of Sigma (eigen-decomposition
fallback when Sigma is only positive semi-definite), add the mean:  R = mu + Z L'.  Portfolio returns are R w.
Distribution:
    * ``normal``     (default): Z ~ N(0, I). Statistically equivalent to parametric VaR; it does NOT generate crashes
                      or tail risk that the assumed distribution does not contain.
    * ``student_t``  : Z ~ multivariate Student-t(df) scaled to unit variance, so covariance is still Sigma but tails are fatter.
Everything is vectorised NumPy; a fixed seed makes results reproducible.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .historical_var import VaRResult, tail_stats
from .portfolio import cov_factor
from .validation import ValidationError, validate_confidence, validate_covariance, validate_value, validate_weights

MIN_SIMULATIONS = 1_000


@dataclass(frozen=True)
class MCConfig:
    n_simulations: int = 10_000
    seed: int | None = 42
    distribution: str = "normal"  # "normal" | "student_t"
    df: float = 5.0

    def __post_init__(self) -> None:
        if not isinstance(self.n_simulations, (int, np.integer)) or isinstance(self.n_simulations, bool) \
                or self.n_simulations < MIN_SIMULATIONS:
            raise ValidationError(f"n_simulations must be an integer >= {MIN_SIMULATIONS}.")
        if self.distribution not in ("normal", "student_t"):
            raise ValidationError("distribution must be 'normal' or 'student_t'.")
        if self.distribution == "student_t" and not self.df > 2:
            raise ValidationError("Student-t degrees of freedom must be greater than 2.")


def standard_draws(rng: np.random.Generator, n: int, k: int, distribution: str = "normal", df: float = 5.0) -> np.ndarray:
    """(n, k) uncorrelated draws with zero mean and unit variance."""
    z = rng.standard_normal((n, k))
    if distribution == "student_t":
        z = z / np.sqrt(rng.chisquare(df, size=(n, 1)) / df) * np.sqrt((df - 2) / df)
    return z


@dataclass(frozen=True)
class MCSimulation:
    """Simulated outcomes. ``portfolio_returns`` has length n_simulations."""

    config: MCConfig
    asset_returns: np.ndarray
    portfolio_returns: np.ndarray
    value: float

    @property
    def losses(self) -> np.ndarray:
        """Simulated portfolio losses in money (positive = loss)."""
        return -self.portfolio_returns * self.value

    def summary(self) -> dict[str, float]:
        r = self.portfolio_returns
        pct = np.percentile(r, [1, 5, 10, 25, 50, 75, 90, 95, 99])
        return {
            "n_simulations": int(r.size), "mean_return": float(r.mean()), "volatility": float(r.std(ddof=1)),
            "min_return": float(r.min()), "max_return": float(r.max()),
            **{f"return_p{p}": float(x) for p, x in zip([1, 5, 10, 25, 50, 75, 90, 95, 99], pct)},
        }


def simulate(mu, cov, weights, value: float = 1.0, config: MCConfig | None = None) -> MCSimulation:
    config = config or MCConfig()
    mu = np.asarray(mu, float)
    cov = validate_covariance(cov)
    w = validate_weights(weights, mu.size)
    if cov.shape[0] != mu.size:
        raise ValidationError("Mean vector and covariance matrix sizes differ.")
    v = validate_value(value)
    L = cov_factor(cov)
    rng = np.random.default_rng(config.seed)
    z = standard_draws(rng, config.n_simulations, mu.size, config.distribution, config.df)
    asset = mu + z @ L.T
    return MCSimulation(config, asset, asset @ w, v)


def var_from_simulation(sim: MCSimulation, confidence: float) -> VaRResult:
    """VaR and ES (mean of simulated losses beyond the VaR quantile) from simulated portfolio returns."""
    c = validate_confidence(confidence)
    var_pct, es_pct = tail_stats(sim.portfolio_returns, c)
    return VaRResult("Monte Carlo", c, var_pct, var_pct * sim.value, es_pct, es_pct * sim.value)


def monte_carlo_var(mu, cov, weights, confidence: float, value: float = 1.0, config: MCConfig | None = None) -> VaRResult:
    return var_from_simulation(simulate(mu, cov, weights, value, config), confidence)
