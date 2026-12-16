"""Portfolio Value at Risk Analysis: Streamlit dashboard.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from dashboard import (
    backtesting_page, diversification_page, executive_summary, monte_carlo_page, portfolio_overview, reporting_page, var_comparison,
)
from dashboard.components import inject_css
from src.monte_carlo_var import MCConfig
from src.pipeline import Analysis, RiskConfig, analyze
from src.portfolio import (
    DEFAULT_ANNUAL_MEAN, DEFAULT_ANNUAL_VOL, DEFAULT_ASSETS, DEFAULT_CORR, DEFAULT_WEIGHTS, generate_synthetic_returns,
)
from src.validation import ValidationError, parse_returns_csv

ROOT = Path(__file__).parent
SAMPLE_CSV = ROOT / "data" / "sample_data" / "synthetic_daily_returns.csv"
PAGES = ["Executive Risk Summary", "Portfolio Overview", "VaR Methodology Comparison", "Monte Carlo Analysis",
         "Backtesting and Model Validation", "Correlation and Diversification", "Risk Reporting"]
PAGE_KEYS = ["summary", "portfolio", "methods", "montecarlo", "backtest", "correlation", "report"]
SYNTH_LABEL = "SYNTHETIC data (simulated, not market data)"

st.set_page_config(page_title="Portfolio VaR Analysis", page_icon=None, layout="wide", initial_sidebar_state="expanded")
inject_css()


@st.cache_data(show_spinner=False)
def synth(n_obs: int, seed: int, mean: tuple, vol: tuple, corr: tuple, fat: bool, clustering: bool) -> pd.DataFrame:
    k = len(mean)
    return generate_synthetic_returns(DEFAULT_ASSETS, mean, vol, np.array(corr).reshape(k, k), n_obs=n_obs, seed=seed,
                                      fat_tails=fat, vol_clustering=clustering)


@st.cache_data(show_spinner="Running VaR methods and rolling backtests...", max_entries=12)
def cached_analysis(returns: pd.DataFrame, weights: tuple, value: float, currency: str, rf: float, window: int, n_sims: int, seed: int,
                    dist: str, df: float, bt_sims: int, label: str) -> Analysis:
    cfg = RiskConfig(value=value, currency=currency, rf_annual=rf, window=window, mc=MCConfig(n_simulations=n_sims, seed=seed, distribution=dist, df=df),
                     backtest_sims=bt_sims, data_label=label)
    return analyze(returns, np.array(weights), cfg)


def pct(label, value, key, lo=0.0, hi=100.0, step=0.5, help=None):
    return st.number_input(label, value=round(value * 100, 4), min_value=lo, max_value=hi, step=step, key=key, format="%.2f", help=help) / 100.0


def sidebar():
    st.sidebar.markdown("# Portfolio VaR")
    st.sidebar.caption("Historical, parametric and Monte Carlo Value at Risk")
    qp = st.query_params
    if "nav" not in st.session_state:
        st.session_state["nav"] = PAGES[PAGE_KEYS.index(qp["page"])] if qp.get("page") in PAGE_KEYS else PAGES[0]
    page = st.sidebar.radio("Navigation", PAGES, key="nav")
    st.query_params["page"] = PAGE_KEYS[PAGES.index(page)]

    st.sidebar.divider()
    st.sidebar.markdown("**Return data**")
    mode = st.sidebar.radio("Source", ["Synthetic (simulated)", "Upload CSV"], label_visibility="collapsed")
    if mode == "Upload CSV":
        st.sidebar.download_button("Download sample CSV", SAMPLE_CSV.read_bytes(), "synthetic_daily_returns.csv", "text/csv")
        up = st.sidebar.file_uploader("Daily returns or prices", type=["csv"], help="First column = date, other columns = assets. See data/README.md.")
        kind = st.sidebar.radio("File contains", ["returns", "prices"], horizontal=True)
        units = st.sidebar.radio("Return units", ["decimal", "percent"], horizontal=True, help="Decimal: 0.01 = 1%. Percent: 1 = 1%.") if kind == "returns" else "decimal"
        if up is None:
            st.info("Upload a CSV (a template is in the sidebar) or switch to *Synthetic (simulated)*.")
            st.stop()
        parsed = parse_returns_csv(up, kind=kind, units=units)
        data, label = parsed.returns, f"User-uploaded data ({up.name})"
        for w in parsed.warnings:
            st.sidebar.warning(w)
        names = list(data.columns)
    else:
        names = list(DEFAULT_ASSETS)
        with st.sidebar.expander("Synthetic data settings", expanded=False):
            n_obs = int(st.number_input("Observations (days)", 300, 10000, 1500, 100, key="n_obs", help="Rolling backtest uses n - 250 out-of-sample days."))
            gseed = int(st.number_input("Data seed", 0, 2**31 - 1, 42, 1, key="gseed"))
            means, vols = [], []
            for i, nme in enumerate(names):
                c = st.columns(2)
                means.append(c[0].number_input(f"{nme[:12]} return %", value=DEFAULT_ANNUAL_MEAN[i] * 100, step=0.5, key=f"mu{i}", format="%.1f") / 100)
                vols.append(c[1].number_input(f"{nme[:12]} vol %", value=DEFAULT_ANNUAL_VOL[i] * 100, min_value=0.5, max_value=80.0, step=0.5, key=f"vol{i}", format="%.1f") / 100)
            st.caption("Pairwise correlations")
            corr = np.eye(3)
            pairs = [(0, 1), (0, 2), (1, 2)]
            for (i, j) in pairs:
                corr[i, j] = corr[j, i] = st.slider(f"{names[i][:10]} / {names[j][:10]}", -0.95, 0.95, float(DEFAULT_CORR[i][j]), 0.05, key=f"rho{i}{j}")
            fat = st.checkbox("Fat tails (Student-t, df = 5)", True, key="fat")
            clus = st.checkbox("Volatility clustering (GARCH-style)", True, key="clus")
        try:
            data = synth(n_obs, gseed, tuple(means), tuple(vols), tuple(corr.ravel()), fat, clus)
        except ValidationError as exc:
            st.error("The synthetic data settings are invalid, so nothing was run:")
            for e in exc.errors:
                st.markdown(f"- {e}")
            st.stop()
        label = SYNTH_LABEL

    st.sidebar.divider()
    with st.sidebar.expander("Portfolio", expanded=True):
        value = st.number_input("Initial investment", 1_000.0, 1e12, 1_000_000.0, 50_000.0, key="value", format="%.0f")
        currency = st.selectbox("Currency", ["USD", "EUR", "GBP", "INR", "JPY"], key="ccy")
        st.caption("Weights (%), long-only, must total 100%")
        k = len(names)
        defaults = [w * 100 for w in DEFAULT_WEIGHTS] if (mode != "Upload CSV" and k == 3) else \
            [round(100 / k, 2)] * (k - 1) + [round(100 - round(100 / k, 2) * (k - 1), 2)]
        scope = "|".join(names)
        wts = [st.number_input(n[:22], 0.0, 100.0, float(defaults[i]), 1.0, key=f"w|{scope}|{i}", format="%.2f") for i, n in enumerate(names)]
        total = sum(wts)
        if abs(total - 100) > 1e-6:
            st.error(f"Weights total {total:.2f}%; they must total 100%.")
        else:
            st.caption(f"Total: {total:.2f}%")
        rf = pct("Risk-free rate (annual, %)", 0.02, "rf", 0.0, 20.0, 0.25, "Used only for the Sharpe ratio.")

    with st.sidebar.expander("Model settings"):
        window = int(st.number_input("Backtest estimation window (days)", 60, 1000, 250, 10, key="window", help="Observations used to estimate each day's VaR."))
        n_sims = int(st.number_input("Monte Carlo simulations", 10_000, 500_000, 10_000, 10_000, key="n_sims", help="At least 10,000."))
        seed = int(st.number_input("Monte Carlo seed", 0, 2**31 - 1, 42, 1, key="mcseed", help="Same seed gives identical results."))
        dist = st.selectbox("Shock distribution", ["normal", "student_t"], key="dist", format_func=lambda x: "Normal" if x == "normal" else "Student-t (fat tails)")
        df = float(st.number_input("Student-t degrees of freedom", 3.0, 50.0, 5.0, 1.0, key="df")) if dist == "student_t" else 5.0
        bt_sims = int(st.number_input("Simulations per backtest window", 1000, 20000, 5000, 1000, key="btsims", help="Monte Carlo backtest only."))
    st.sidebar.divider()
    st.sidebar.caption("Educational model, not investment advice. Synthetic data do not describe real markets.")
    return page, data, names, wts, total, value, currency, rf, window, n_sims, seed, dist, df, bt_sims, label


def main() -> None:
    page, data, names, wts, total, value, currency, rf, window, n_sims, seed, dist, df, bt_sims, label = sidebar()
    if abs(total - 100) > 1e-6:
        st.error("Weights must total 100% before the analysis can run. Adjust the weights in the sidebar.")
        st.stop()
    try:
        a = cached_analysis(data, tuple(w / 100 for w in wts), float(value), currency, rf, window, n_sims, seed, dist, df, bt_sims, label)
    except ValidationError as exc:
        st.error("The inputs are not valid, so no analysis was run:")
        for e in exc.errors:
            st.markdown(f"- {e}")
        st.stop()
    except ValueError as exc:
        st.error(f"The analysis could not be completed: {exc}")
        st.stop()

    if page == PAGES[0]:
        executive_summary.render(a)
    elif page == PAGES[1]:
        portfolio_overview.render(a)
    elif page == PAGES[2]:
        var_comparison.render(a)
    elif page == PAGES[3]:
        monte_carlo_page.render(a)
    elif page == PAGES[4]:
        backtesting_page.render(a)
    elif page == PAGES[5]:
        diversification_page.render(a)
    else:
        reporting_page.render(a, hashlib.md5(repr((wts, value, currency, rf, window, n_sims, seed, dist, df, label, len(data), float(data.iloc[:, 0].sum()))).encode()).hexdigest())


main()
