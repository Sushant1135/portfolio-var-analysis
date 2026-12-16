import numpy as np
import pytest

from src.monte_carlo_var import MCConfig, monte_carlo_var, simulate, var_from_simulation
from src.parametric_var import parametric_var_from_assets
from src.validation import ValidationError


@pytest.fixture
def params(cov2):
    return np.array([0.0004, 0.0002]), cov2, np.array([0.6, 0.4])


def test_default_is_10000_simulations(params):
    mu, cov, w = params
    sim = simulate(mu, cov, w)
    assert sim.portfolio_returns.shape == (10_000,) and sim.asset_returns.shape == (10_000, 2)


def test_reproducible_with_seed(params):
    mu, cov, w = params
    a = simulate(mu, cov, w, config=MCConfig(seed=5))
    b = simulate(mu, cov, w, config=MCConfig(seed=5))
    c = simulate(mu, cov, w, config=MCConfig(seed=6))
    np.testing.assert_array_equal(a.portfolio_returns, b.portfolio_returns)
    assert not np.array_equal(a.portfolio_returns, c.portfolio_returns)


def test_simulated_moments_match_inputs(params):
    mu, cov, w = params
    sim = simulate(mu, cov, w, config=MCConfig(n_simulations=400_000, seed=1))
    np.testing.assert_allclose(sim.asset_returns.mean(axis=0), mu, atol=3e-4)
    np.testing.assert_allclose(np.cov(sim.asset_returns.T), cov, rtol=0.02)
    assert sim.portfolio_returns.std(ddof=1) == pytest.approx(np.sqrt(0.01888), rel=0.01)
    assert np.corrcoef(sim.asset_returns.T)[0, 1] == pytest.approx(0.3, abs=0.01)   # correlation preserved


def test_normal_mc_converges_to_parametric(params):
    mu, cov, w = params
    for c in (0.95, 0.99):
        mc = monte_carlo_var(mu, cov, w, c, 1e6, MCConfig(n_simulations=500_000, seed=2))
        par = parametric_var_from_assets(mu, cov, w, c, 1e6)
        assert mc.var_amount == pytest.approx(par.var_amount, rel=0.02)
        assert mc.es_amount == pytest.approx(par.es_amount, rel=0.02)


def test_ordering_sign_and_es(params):
    mu, cov, w = params
    sim = simulate(mu, cov, w, 1e6)
    r95, r99 = var_from_simulation(sim, 0.95), var_from_simulation(sim, 0.99)
    assert r99.var_amount > r95.var_amount > 0
    assert r95.es_amount > r95.var_amount and r99.es_amount > r99.var_amount
    # ES = mean of simulated losses at or beyond VaR
    losses = sim.losses
    assert r95.es_amount == pytest.approx(losses[losses >= r95.var_amount - 1e-9].mean(), rel=1e-6)
    assert r95.var_amount == pytest.approx(np.quantile(losses, 0.95))   # loss-quantile == return-quantile view


def test_student_t_has_same_covariance_but_fatter_tails(params):
    mu, cov, w = params
    t = simulate(mu, cov, w, config=MCConfig(n_simulations=400_000, seed=3, distribution="student_t", df=4))
    n = simulate(mu, cov, w, config=MCConfig(n_simulations=400_000, seed=3, distribution="normal"))
    np.testing.assert_allclose(np.cov(t.asset_returns.T), cov, rtol=0.08)
    assert var_from_simulation(t, 0.99).var_pct > var_from_simulation(n, 0.99).var_pct
    assert var_from_simulation(t, 0.99).es_pct > var_from_simulation(n, 0.99).es_pct


def test_singular_covariance_handled():
    cov = np.array([[0.04, 0.02], [0.02, 0.01]])          # perfectly correlated, PSD but singular
    sim = simulate([0.0, 0.0], cov, [0.5, 0.5], config=MCConfig(n_simulations=5000))
    assert np.isfinite(sim.portfolio_returns).all()
    assert np.corrcoef(sim.asset_returns.T)[0, 1] == pytest.approx(1.0, abs=1e-6)


def test_invalid_inputs(params):
    mu, cov, w = params
    with pytest.raises(ValidationError):
        MCConfig(n_simulations=500)
    with pytest.raises(ValidationError):
        MCConfig(distribution="cauchy")
    with pytest.raises(ValidationError):
        MCConfig(distribution="student_t", df=2.0)
    with pytest.raises(ValidationError):
        simulate(mu, [[0.01, 0.02], [0.02, 0.01]], w)       # not PSD
    with pytest.raises(ValidationError):
        simulate(mu, cov, [0.9, 0.2])                       # weights != 1
    with pytest.raises(ValidationError):
        simulate([0.0], cov, w)
