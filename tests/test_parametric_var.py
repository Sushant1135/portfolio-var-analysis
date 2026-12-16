import numpy as np
import pytest
from scipy.stats import norm

from src.parametric_var import parametric_var, parametric_var_from_assets
from src.validation import ValidationError


def test_hand_verified_values():
    # mu = 0.1%, sigma = 1%: VaR95 = -(0.001 - 1.644854*0.01) = 1.5448536%
    r95 = parametric_var(0.001, 0.01, 0.95, value=1_000_000)
    assert r95.var_pct == pytest.approx(0.015448536, abs=1e-8)
    assert r95.var_amount == pytest.approx(15_448.536, abs=1e-3)
    assert parametric_var(0.001, 0.01, 0.99).var_pct == pytest.approx(0.022263479, abs=1e-8)
    # ES95 = -mu + sigma*phi(1.644854)/0.05 = -0.001 + 0.01*2.0627128 = 1.962713%
    assert r95.es_pct == pytest.approx(0.01962713, abs=1e-7)


def test_zero_mean_option():
    assert parametric_var(0.001, 0.01, 0.95, include_mean=False).var_pct == pytest.approx(0.01644854, abs=1e-8)


def test_ordering_and_sign():
    for mean, std in [(0.0, 0.01), (0.0005, 0.02), (-0.001, 0.015)]:
        r95, r99 = parametric_var(mean, std, 0.95), parametric_var(mean, std, 0.99)
        assert r99.var_pct > r95.var_pct > 0
        assert r95.es_pct > r95.var_pct and r99.es_pct > r99.var_pct


def test_es_is_conditional_expectation_of_normal_tail():
    mean, std, c = 0.0004, 0.012, 0.975
    r = parametric_var(mean, std, c)
    draws = np.random.default_rng(0).normal(mean, std, 4_000_000)
    q = np.quantile(draws, 1 - c)
    assert r.var_pct == pytest.approx(-q, rel=0.01)
    assert r.es_pct == pytest.approx(-draws[draws <= q].mean(), rel=0.01)


def test_from_assets_uses_covariance_formula(cov2):
    mu = np.array([0.0004, 0.0002])
    w = np.array([0.6, 0.4])
    r = parametric_var_from_assets(mu, cov2, w, 0.95, value=1.0)
    sigma = np.sqrt(0.01888)
    assert r.var_pct == pytest.approx(-(w @ mu + norm.ppf(0.05) * sigma))


def test_invalid_inputs(cov2):
    with pytest.raises(ValidationError):
        parametric_var(0.0, -0.01, 0.95)
    with pytest.raises(ValidationError):
        parametric_var(float("nan"), 0.01, 0.95)
    with pytest.raises(ValidationError):
        parametric_var(0.0, 0.01, 1.0)
    with pytest.raises(ValidationError):
        parametric_var_from_assets([0.0, 0.0], cov2, [0.7, 0.7], 0.95)
    with pytest.raises(ValidationError):
        parametric_var_from_assets([0.0, 0.0], [[0.01, 0.02], [0.02, 0.01]], [0.5, 0.5], 0.95)
