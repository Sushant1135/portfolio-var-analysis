import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2

from src.backtesting import (
    BACKTEST_SIMS, basel_zone, backtest_table, breach_summary, kupiec_pof, rolling_backtest,
)
from src.monte_carlo_var import MCConfig
from src.validation import ValidationError


@pytest.fixture(scope="module")
def data():
    return pd.DataFrame(
        np.random.default_rng(11).normal(0, 0.01, (400, 2)) @ np.array([[1, 0.3], [0, 0.95]]),
        index=pd.bdate_range("2020-01-01", periods=400), columns=["a", "b"])


W = np.array([0.6, 0.4])


def test_window_vs_out_of_sample_counts(data):
    bt = rolling_backtest(data, W, "historical", window=250)
    assert bt.n_forecasts == 400 - 250                      # estimation window is NOT the backtest count
    assert bt.data.index[0] == data.index[250]              # first forecast date is the 251st observation
    assert bt.data.index[-1] == data.index[-1]


def test_historical_forecast_hand_check_and_no_lookahead(data):
    port = data.to_numpy() @ W
    bt = rolling_backtest(data, W, "historical", window=250)
    for t in (250, 300, 399):
        expected = -np.quantile(port[t - 250:t], 0.05)      # window excludes day t
        assert bt.data["var_95"].iloc[t - 250] == pytest.approx(expected)
        assert bt.data["realized_loss"].iloc[t - 250] == pytest.approx(-port[t])


def test_no_lookahead_future_shock_does_not_change_past_forecasts(data):
    base = rolling_backtest(data, W, "parametric", window=250)
    shocked = data.copy()
    shocked.iloc[-1] = -0.5                                  # catastrophic last day
    new = rolling_backtest(shocked, W, "parametric", window=250)
    np.testing.assert_allclose(new.data["var_95"].iloc[:-1], base.data["var_95"].iloc[:-1])   # earlier forecasts unchanged
    assert new.data["breach_99"].iloc[-1]                    # the shock is a breach on the day it occurs
    # forecast for the shock day itself must not depend on the shock
    assert new.data["var_95"].iloc[-1] == pytest.approx(base.data["var_95"].iloc[-1])


def test_breach_definition_strict_inequality():
    # constant -1% return days: loss 1% exactly; VaR forecast equals 1% -> NOT a breach (loss must exceed VaR)
    d = pd.DataFrame({"a": np.full(300, -0.01)}, index=pd.bdate_range("2021-01-01", periods=300))
    d2 = d.copy(); d2["b"] = np.random.default_rng(0).normal(0, 0.001, 300)
    bt = rolling_backtest(d2, [1.0, 0.0], "historical", window=250)
    assert not bt.data["breach_95"].any()
    np.testing.assert_allclose(bt.data["var_95"], 0.01)


def test_breach_counts_match_flags_and_expected(data):
    bt = rolling_backtest(data, W, "historical", window=250)
    s = breach_summary(bt, 0.95)
    assert s["breaches"] == int((bt.data["realized_loss"] > bt.data["var_95"]).sum())
    assert s["expected_breaches"] == pytest.approx(150 * 0.05)
    assert s["actual_pct"] == pytest.approx(s["breaches"] / 150)
    assert s["breach_ratio"] == pytest.approx(s["breaches"] / 7.5)
    assert s["difference"] == pytest.approx(s["breaches"] - 7.5)
    last = breach_summary(bt, 0.95, last_n=100)
    assert last["n_obs"] == 100 and last["breaches"] == int(bt.data["breach_95"].iloc[-100:].sum())


def test_all_methods_run_and_99_exceeds_95(data):
    for m in ("historical", "parametric", "monte_carlo"):
        bt = rolling_backtest(data, W, m, window=250, mc_sims=2000)
        assert (bt.data["var_95"] > 0).all()                  # VaR is a positive loss
        assert (bt.data["var_99"] >= bt.data["var_95"]).all()
        assert bt.data["breach_99"].sum() <= bt.data["breach_95"].sum()


def test_monte_carlo_backtest_matches_parametric_roughly_and_is_seeded(data):
    mc = rolling_backtest(data, W, "monte_carlo", 250, mc_config=MCConfig(seed=3), mc_sims=20_000)
    par = rolling_backtest(data, W, "parametric", 250)
    np.testing.assert_allclose(mc.data["var_95"], par.data["var_95"], rtol=0.05)
    mc2 = rolling_backtest(data, W, "monte_carlo", 250, mc_config=MCConfig(seed=3), mc_sims=20_000)
    pd.testing.assert_frame_equal(mc.data, mc2.data)
    assert BACKTEST_SIMS >= 1000


def test_kupiec_hand_values():
    # 250 obs, 0 breaches at 99%: LR = -2*250*ln(0.99) = 5.0252
    k = kupiec_pof(250, 0, 0.99)
    assert k["lr_statistic"] == pytest.approx(-2 * 250 * np.log(0.99), rel=1e-9)
    assert k["p_value"] == pytest.approx(chi2.sf(5.0252, 1), rel=1e-3) and k["reject_5pct"]
    # exactly the expected count -> LR = 0, p = 1
    k = kupiec_pof(1000, 50, 0.95)
    assert k["lr_statistic"] == pytest.approx(0.0, abs=1e-9) and k["p_value"] == pytest.approx(1.0) and not k["reject_5pct"]
    assert k["expected_breaches"] == pytest.approx(50)
    # 250 obs, 5 breaches at 99%: p = 0.162 (not rejected)
    assert kupiec_pof(250, 5, 0.99)["p_value"] == pytest.approx(0.162, abs=0.002)
    # every observation a breach -> overwhelmingly rejected, finite statistic
    k = kupiec_pof(10, 10, 0.95)
    assert np.isfinite(k["lr_statistic"]) and k["p_value"] < 1e-10 and k["reject_5pct"]


def test_kupiec_invalid_inputs():
    for args in [(0, 0, 0.95), (10, -1, 0.95), (10, 11, 0.95), (10, 1, 1.0), (10, 1, 0.4)]:
        with pytest.raises(ValidationError):
            kupiec_pof(*args)


def test_few_breaches_is_not_called_validated():
    from src.backtesting import assess
    text = assess(0, 12.5, True)
    assert "too few" in text and "validated" not in text.lower()
    assert "limited power" in assess(12, 12.5, False)


def test_basel_zones():
    assert [basel_zone(x) for x in (0, 4, 5, 9, 10)] == ["Green", "Green", "Yellow", "Yellow", "Red"]


def test_backtest_table_shape(data):
    res = {m: rolling_backtest(data, W, m, 250, mc_sims=1000) for m in ("historical", "parametric")}
    t = backtest_table(res)
    assert len(t) == 4 and {"Breach ratio", "Kupiec p-value", "Actual - expected"} <= set(t.columns)


def test_invalid_inputs(data):
    with pytest.raises(ValidationError):
        rolling_backtest(data, W, "historical", window=400)            # window must be < observations
    with pytest.raises(ValidationError):
        rolling_backtest(data, W, "historical", window=5)
    with pytest.raises(ValidationError):
        rolling_backtest(data, [0.5, 0.6], "historical")
    with pytest.raises(ValidationError):
        rolling_backtest(data, W, "garch")
    with pytest.raises(ValidationError):
        rolling_backtest(data, W, "historical", confidences=(0.95, 1.0))
