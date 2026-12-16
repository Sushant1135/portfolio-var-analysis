"""Rolling-window VaR backtesting with the Kupiec proportion-of-failures test.

Design (no look-ahead bias)
---------------------------
For forecast date t (index position t >= window) the VaR forecast uses ONLY the ``window`` observations
    returns[t - window : t]        (positions t-window ... t-1, i.e. strictly before t)
and is compared with the realised loss on day t:  loss_t = -R_p,t.  A breach occurs when  loss_t > VaR_t.
With n observations there are  n - window  out-of-sample forecasts; the 250-day *estimation window* is not the same
thing as the number of backtest observations.

All VaR values here are **fractions of portfolio value** (multiply by the portfolio value for money).
Methods: ``historical`` (empirical quantile of the window), ``parametric`` (normal, window mean and std) and
``monte_carlo`` (re-estimate asset mean / covariance in each window, simulate with common random numbers).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.special import xlogy
from scipy.stats import chi2, norm

from .monte_carlo_var import MCConfig, standard_draws
from .portfolio import cov_factor
from .validation import ValidationError, validate_confidence, validate_weights, validate_window

METHODS = ("historical", "parametric", "monte_carlo")
METHOD_LABELS = {"historical": "Historical", "parametric": "Parametric", "monte_carlo": "Monte Carlo"}
BACKTEST_SIMS = 5_000  # simulations per window for Monte Carlo backtests (computationally practical)


@dataclass(frozen=True)
class BacktestResult:
    method: str
    window: int
    confidences: tuple[float, ...]
    data: pd.DataFrame  # index = forecast date; columns: realized_loss, var_95, var_99, breach_95, breach_99 ...

    @property
    def n_forecasts(self) -> int:
        return len(self.data)

    def label(self, c: float) -> str:
        return f"{int(round(c * 100))}"


def _forecasts(method: str, asset_arr: np.ndarray, weights: np.ndarray, window: int, confidences, mc_sims: int,
               seed: int | None, distribution: str, df: float) -> dict[float, np.ndarray]:
    n, k = asset_arr.shape
    port = asset_arr @ weights
    wins = sliding_window_view(port[:-1], window)  # (n-window, window); window j covers port[j : j+window], forecasts port[j+window]
    out: dict[float, np.ndarray] = {}
    if method == "historical":
        for c in confidences:
            out[c] = -np.quantile(wins, 1.0 - c, axis=1)
    elif method == "parametric":
        mu, sd = wins.mean(axis=1), wins.std(axis=1, ddof=1)
        for c in confidences:
            out[c] = -(mu + norm.ppf(1.0 - c) * sd)
    elif method == "monte_carlo":
        z = standard_draws(np.random.default_rng(seed), mc_sims, k, distribution, df)  # common random numbers
        asset_wins = sliding_window_view(asset_arr[:-1], window, axis=0)  # (n-window, k, window)
        res = {c: np.empty(asset_wins.shape[0]) for c in confidences}
        for j in range(asset_wins.shape[0]):
            block = asset_wins[j]  # (k, window)
            mu = block.mean(axis=1)
            L = cov_factor(np.cov(block))
            sim = float(weights @ mu) + z @ (L.T @ weights)  # portfolio returns of the simulated draws
            for c in confidences:
                res[c][j] = -np.quantile(sim, 1.0 - c)
        out = res
    else:
        raise ValidationError(f"Unknown method '{method}'. Choose from {METHODS}.")
    return out


def rolling_backtest(
    asset_returns: pd.DataFrame,
    weights,
    method: str,
    window: int = 250,
    confidences=(0.95, 0.99),
    mc_config: MCConfig | None = None,
    mc_sims: int = BACKTEST_SIMS,
) -> BacktestResult:
    """Rolling one-day-ahead VaR backtest. See module docstring for the exact alignment."""
    n = len(asset_returns)
    validate_window(window, n)
    w = validate_weights(weights, asset_returns.shape[1])
    confs = tuple(validate_confidence(c) for c in confidences)
    cfg = mc_config or MCConfig()
    arr = asset_returns.to_numpy(float)
    f = _forecasts(method, arr, w, window, confs, mc_sims, cfg.seed, cfg.distribution, cfg.df)
    loss = -(arr @ w)[window:]
    df = pd.DataFrame({"realized_loss": loss}, index=asset_returns.index[window:])
    for c in confs:
        tag = f"{int(round(c * 100))}"
        df[f"var_{tag}"] = f[c]
        df[f"breach_{tag}"] = loss > f[c]
    return BacktestResult(method, window, confs, df)


def kupiec_pof(n_obs: int, n_breaches: int, confidence: float) -> dict[str, float | bool]:
    """Kupiec proportion-of-failures likelihood-ratio test.

    H0: breach probability = p = 1 - confidence.  With x breaches in N observations,
        LR = -2 [ (N-x) ln(1-p) + x ln p - (N-x) ln(1-x/N) - x ln(x/N) ]  ~  chi-square(1) under H0.
    Terms with x = 0 or x = N use 0 ln 0 = 0.  Rejection (p-value < 0.05) means the breach frequency is statistically
    inconsistent with the confidence level; non-rejection is NOT proof the model is correct (the test has low power
    on short samples and ignores clustering of breaches).
    """
    c = validate_confidence(confidence)
    if n_obs <= 0 or n_breaches < 0 or n_breaches > n_obs:
        raise ValidationError("Need N > 0 and 0 <= breaches <= N.")
    p = 1.0 - c
    x, N = int(n_breaches), int(n_obs)
    ll_null = xlogy(N - x, 1 - p) + xlogy(x, p)
    pi_hat = x / N
    ll_alt = xlogy(N - x, 1 - pi_hat) + xlogy(x, pi_hat)
    lr = float(max(-2.0 * (ll_null - ll_alt), 0.0))
    pval = float(chi2.sf(lr, df=1))
    return {"lr_statistic": lr, "p_value": pval, "reject_5pct": bool(pval < 0.05), "expected_breaches": N * p, "breaches": x}


def breach_summary(bt: BacktestResult, confidence: float, last_n: int | None = None) -> dict[str, float | bool | int]:
    """Breach statistics at one confidence level (optionally on the most recent ``last_n`` out-of-sample days)."""
    tag = bt.label(confidence)
    d = bt.data if last_n is None else bt.data.iloc[-last_n:]
    n = len(d)
    x = int(d[f"breach_{tag}"].sum())
    p = 1.0 - confidence
    k = kupiec_pof(n, x, confidence)
    exp = n * p
    return {
        "n_obs": n, "breaches": x, "expected_breaches": exp, "actual_pct": x / n, "expected_pct": p,
        "breach_ratio": x / exp, "difference": x - exp, "kupiec_lr": k["lr_statistic"], "kupiec_p": k["p_value"],
        "reject_5pct": k["reject_5pct"],
        "assessment": assess(x, exp, k["reject_5pct"]),
    }


def assess(breaches: int, expected: float, reject: bool) -> str:
    if not reject:
        return "Not rejected at 5% (consistent with the confidence level; limited power)"
    return "Rejected at 5%: too many breaches (risk underestimated)" if breaches > expected \
        else "Rejected at 5%: too few breaches (overly conservative)"


def basel_zone(breaches_in_250: int) -> str:
    """Basel traffic-light zone for 99% VaR on 250 observations (informational): green 0-4, yellow 5-9, red 10+."""
    return "Green" if breaches_in_250 <= 4 else "Yellow" if breaches_in_250 <= 9 else "Red"


def backtest_table(results: dict[str, BacktestResult], confidences=(0.95, 0.99), last_n: int | None = None) -> pd.DataFrame:
    """One row per method and confidence level."""
    rows = []
    for m, bt in results.items():
        for c in confidences:
            s = breach_summary(bt, c, last_n)
            rows.append({"Method": METHOD_LABELS[m], "Confidence": c, "Observations": s["n_obs"], "Breaches": s["breaches"],
                         "Expected breaches": s["expected_breaches"], "Actual breach %": s["actual_pct"],
                         "Expected breach %": s["expected_pct"], "Breach ratio": s["breach_ratio"],
                         "Actual - expected": s["difference"], "Kupiec LR": s["kupiec_lr"], "Kupiec p-value": s["kupiec_p"],
                         "Assessment": s["assessment"]})
    return pd.DataFrame(rows)
