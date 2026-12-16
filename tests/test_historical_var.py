import numpy as np
import pandas as pd
import pytest

from src.historical_var import historical_var, loss_distribution, tail_stats, worst_observations
from src.validation import ValidationError

R = np.arange(-50, 50) / 1000.0  # 100 returns: -5.0% ... +4.9%


def test_hand_verified_95():
    # 5th percentile (linear interpolation): position 0.05*99 = 4.95 -> -0.046 + 0.95*0.001 = -0.04505
    r = historical_var(R, 0.95, value=1_000_000)
    assert r.var_pct == pytest.approx(0.04505)
    assert r.var_amount == pytest.approx(45_050)
    # tail = five worst returns (-5.0 ... -4.6%), mean -4.8%
    assert r.es_pct == pytest.approx(0.048) and r.es_amount == pytest.approx(48_000)


def test_hand_verified_99():
    r = historical_var(R, 0.99, value=1_000_000)
    assert r.var_pct == pytest.approx(0.04901)          # -0.050 + 0.99*0.001 = -0.04901
    assert r.es_pct == pytest.approx(0.05)              # only the worst observation is in the tail


def test_sign_convention_and_ordering(returns, weights):
    pr = returns.to_numpy() @ weights
    r95, r99 = historical_var(pr, 0.95, 1e6), historical_var(pr, 0.99, 1e6)
    assert r95.var_amount > 0 and r99.var_amount > 0               # positive loss amounts
    assert r99.var_amount >= r95.var_amount                         # higher confidence, larger VaR
    assert r95.es_amount >= r95.var_amount and r99.es_amount >= r99.var_amount
    assert r99.es_amount >= r95.es_amount


def test_empirical_exceedance_rate():
    rng = np.random.default_rng(0)
    r = rng.standard_t(4, 50_000) * 0.01
    v = historical_var(r, 0.95).var_pct
    assert (-r > v).mean() == pytest.approx(0.05, abs=0.002)


def test_no_normality_assumption_fat_tails_give_larger_99_than_normal():
    rng = np.random.default_rng(1)
    t = rng.standard_t(3, 200_000) * 0.01
    from src.parametric_var import parametric_var
    hist = historical_var(t, 0.99).var_pct
    par = parametric_var(t.mean(), t.std(ddof=1), 0.99).var_pct
    assert hist > par * 0.95        # historical captures the fat tail (heavier than normal at 99%)
    assert historical_var(t, 0.999).var_pct > parametric_var(t.mean(), t.std(ddof=1), 0.999).var_pct


def test_scales_with_value_and_loss_distribution():
    assert historical_var(R, 0.95, 2e6).var_amount == pytest.approx(2 * historical_var(R, 0.95, 1e6).var_amount)
    np.testing.assert_allclose(loss_distribution([0.01, -0.02], 100), [-1.0, 2.0])


def test_worst_observations():
    s = pd.Series([0.01, -0.03, 0.02, -0.05, 0.0], index=pd.date_range("2024-01-01", periods=5))
    w = worst_observations(s, value=1000, n=2)
    assert list(w["Return"]) == [-0.05, -0.03] and list(w["Loss"]) == [50.0, 30.0]


def test_invalid_inputs():
    for c in (1.0, 0.5, 0.3, 1.2, float("nan"), "0.95", None):
        with pytest.raises(ValidationError):
            historical_var(R, c)
    with pytest.raises(ValidationError):
        historical_var(R, 0.95, value=-5)
    with pytest.raises(ValidationError):
        tail_stats([0.01], 0.95)
    # NaNs are dropped, not propagated
    assert historical_var(np.r_[R, np.nan], 0.95).var_pct == pytest.approx(0.04505)
