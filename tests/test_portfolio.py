import numpy as np
import pandas as pd
import pytest

from src.portfolio import (
    Portfolio, annualize_vol, asset_moments, covariance_from_vols_corr, cov_factor, generate_synthetic_returns,
    portfolio_returns, portfolio_statistics, portfolio_variance, portfolio_volatility,
)
from src.validation import ValidationError, validate_covariance, validate_weights


def test_portfolio_return_hand_example():
    r = pd.DataFrame({"a": [0.01], "b": [-0.02], "c": [0.03]})
    # 0.5*0.01 + 0.3*(-0.02) + 0.2*0.03 = 0.005
    assert portfolio_returns(r, [0.5, 0.3, 0.2]).iloc[0] == pytest.approx(0.005)


def test_portfolio_variance_hand_example(cov2):
    # w = (0.6, 0.4): 0.36*0.04 + 0.16*0.01 + 2*0.6*0.4*0.006 = 0.01888
    assert portfolio_variance([0.6, 0.4], cov2) == pytest.approx(0.01888)
    assert portfolio_volatility([0.6, 0.4], cov2) == pytest.approx(np.sqrt(0.01888))


def test_covariance_volatility_equals_std_of_portfolio_returns(returns, weights):
    _, cov = asset_moments(returns)
    assert portfolio_volatility(weights, cov) == pytest.approx(portfolio_returns(returns, weights).std(ddof=1))


def test_annualisation():
    assert annualize_vol(0.01) == pytest.approx(0.01 * np.sqrt(252))
    s = portfolio_statistics(pd.DataFrame(np.random.default_rng(1).normal(0, 0.01, (100, 2))), [0.5, 0.5])
    assert s["vol_annual"] == pytest.approx(s["vol_daily"] * np.sqrt(252))


def test_covariance_from_vols_corr():
    c = covariance_from_vols_corr([0.2, 0.1], [[1, 0.3], [0.3, 1]])
    np.testing.assert_allclose(c, [[0.04, 0.006], [0.006, 0.01]])


def test_covariance_validation(cov2):
    validate_covariance(cov2)
    with pytest.raises(ValidationError, match="symmetric"):
        validate_covariance([[0.04, 0.006], [0.001, 0.01]])
    with pytest.raises(ValidationError, match="positive semi-definite"):
        validate_covariance([[0.01, 0.02], [0.02, 0.01]])       # |cov| > sigma1*sigma2
    with pytest.raises(ValidationError, match="positive"):
        validate_covariance([[0.0, 0.0], [0.0, 0.01]])
    with pytest.raises(ValidationError):
        validate_covariance([[1, np.nan], [np.nan, 1]])
    with pytest.raises(ValidationError):
        validate_covariance(np.ones((2, 3)))


def test_singular_psd_covariance_uses_eigen_fallback():
    # perfectly correlated assets: PSD but singular -> Cholesky fails, factor must still reproduce the matrix
    cov = np.array([[0.04, 0.02], [0.02, 0.01]])
    L = cov_factor(cov)
    np.testing.assert_allclose(L @ L.T, cov, atol=1e-12)


def test_weights_validation():
    np.testing.assert_allclose(validate_weights([0.5, 0.3, 0.2], 3), [0.5, 0.3, 0.2])
    for bad in ([0.5, 0.3, 0.3], [0.5, 0.5, 0.2], [1.2, -0.2, 0.0], [0.5, np.nan, 0.5], []):
        with pytest.raises(ValidationError):
            validate_weights(bad)
    with pytest.raises(ValidationError, match="Expected 3"):
        validate_weights([0.5, 0.5], 3)
    with pytest.raises(ValidationError, match="sum to 100%"):
        Portfolio(("a", "b"), [0.5, 0.4])
    with pytest.raises(ValidationError, match="positive"):
        Portfolio(("a", "b"), [0.5, 0.5], value=0)


def test_synthetic_reproducible_and_matches_targets():
    a = generate_synthetic_returns(n_obs=300, seed=3)
    b = generate_synthetic_returns(n_obs=300, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(generate_synthetic_returns(n_obs=300, seed=4))
    big = generate_synthetic_returns(n_obs=200_000, seed=1, vol_clustering=False, fat_tails=False)
    np.testing.assert_allclose(big.std() * np.sqrt(252), [0.16, 0.06, 0.14], rtol=0.02)
    np.testing.assert_allclose(big.corr().to_numpy()[0, 1:], [-0.20, 0.05], atol=0.01)
    np.testing.assert_allclose(big.mean() * 252, [0.08, 0.03, 0.05], atol=0.01)


def test_synthetic_fat_tails_and_clustering_options():
    fat = generate_synthetic_returns(n_obs=100_000, seed=2, vol_clustering=False, fat_tails=True, df=4)
    normal = generate_synthetic_returns(n_obs=100_000, seed=2, vol_clustering=False, fat_tails=False)
    assert fat["EQUITY" if "EQUITY" in fat else fat.columns[0]].kurt() > normal[normal.columns[0]].kurt() + 1
    clustered = generate_synthetic_returns(n_obs=20_000, seed=2, fat_tails=False, vol_clustering=True)
    sq = clustered.iloc[:, 0].pow(2)
    assert sq.autocorr(1) > 0.05                                # volatility clustering present
    assert generate_synthetic_returns(n_obs=20_000, seed=2, fat_tails=False, vol_clustering=False).iloc[:, 0].pow(2).autocorr(1) < 0.05


def test_synthetic_invalid_inputs():
    with pytest.raises(ValidationError):
        generate_synthetic_returns(corr=[[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]])   # not PSD
    with pytest.raises(ValidationError):
        generate_synthetic_returns(annual_vol=(0.1, 0.1))
    with pytest.raises(ValidationError):
        generate_synthetic_returns(df=2.0)
    with pytest.raises(ValidationError):
        generate_synthetic_returns(garch_alpha=0.6, garch_beta=0.5)
    with pytest.raises(ValidationError):
        generate_synthetic_returns(n_obs=1)
