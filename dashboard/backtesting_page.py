"""Page 5: Backtesting and Model Validation."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.backtesting import METHOD_LABELS, basel_zone, breach_summary
from src.pipeline import Analysis
from src.reporting import backtest_table_formatted

from .components import GREY, NAVY, RED, TEAL, callout, disclaimer, page_header, show_table, style_fig


def render(a: Analysis) -> None:
    ccy, V, win = a.config.currency, a.config.value, a.config.window
    page_header("Backtesting and Model Validation", f"Rolling {win}-day estimation window, one-day-ahead forecasts, no look-ahead",
                synthetic="synthetic" in a.config.data_label.lower())
    if not a.backtests:
        st.warning(f"Backtesting needs more than {win} observations (you have {len(a.asset_returns)}). Increase the sample size or reduce the window.")
        return
    n_oos = next(iter(a.backtests.values())).n_forecasts
    callout(f"<b>Design.</b> Each day's VaR is estimated from the previous <b>{win}</b> observations only (the estimation window) and compared with that day's realized loss. "
            f"From {len(a.asset_returns):,} observations this gives <b>{n_oos:,}</b> out-of-sample forecasts; the first {win} days are used only for estimation. "
            "A <b>breach</b> is a realized loss greater than the forecast VaR. At 95% about 5% of days should breach, at 99% about 1%.")
    st.write("")
    t1, t2 = st.tabs([f"All {n_oos:,} out-of-sample days", f"Latest {win} days"])
    with t1:
        show_table(backtest_table_formatted(a))
    with t2:
        show_table(backtest_table_formatted(a, win))
        if "historical" in a.backtests:
            z = {m: basel_zone(breach_summary(bt, 0.99, win)["breaches"]) for m, bt in a.backtests.items()}
            st.caption("Basel traffic-light zone for 99% VaR on the latest 250 days (informational): " + ", ".join(f"{METHOD_LABELS[m]} {v}" for m, v in z.items()))

    c1, c2 = st.columns(2)
    keys = list(a.backtests)
    method = c1.selectbox("Method", keys, format_func=lambda k: METHOD_LABELS[k])
    conf = c2.radio("Confidence", [0.95, 0.99], format_func=lambda c: f"{c:.0%}", horizontal=True)
    bt = a.backtests[method]
    tag = bt.label(conf)
    d = bt.data
    br = d[d[f"breach_{tag}"]]
    fig = go.Figure()
    fig.add_scatter(x=d.index, y=d["realized_loss"] * V, mode="lines", name="Realized loss", line=dict(color=GREY, width=0.8),
                    hovertemplate="%{x|%d %b %Y}<br>Loss %{y:,.0f}<extra></extra>")
    fig.add_scatter(x=d.index, y=d[f"var_{tag}"] * V, mode="lines", name=f"{conf:.0%} VaR forecast", line=dict(color=NAVY, width=1.6),
                    hovertemplate="%{x|%d %b %Y}<br>VaR %{y:,.0f}<extra></extra>")
    fig.add_scatter(x=br.index, y=br["realized_loss"] * V, mode="markers", name=f"Breach ({len(br)})", marker=dict(color=RED, size=7, symbol="x"),
                    hovertemplate="%{x|%d %b %Y}<br>Breach: loss %{y:,.0f}<extra></extra>")
    st.plotly_chart(style_fig(fig, f"{METHOD_LABELS[method]} VaR {conf:.0%}: realized loss vs forecast", "", f"Loss ({ccy}; negative = gain)", 430), width="stretch")

    l, r = st.columns(2)
    with l:
        exp = np.arange(1, len(d) + 1) * (1 - conf)
        fig = go.Figure()
        fig.add_scatter(x=d.index, y=d[f"breach_{tag}"].cumsum(), mode="lines", name="Actual cumulative breaches", line=dict(color=RED, width=2))
        fig.add_scatter(x=d.index, y=exp, mode="lines", name="Expected", line=dict(color=TEAL, width=2, dash="dash"))
        st.plotly_chart(style_fig(fig, "Cumulative breaches vs expected", "", "Breaches", 340), width="stretch")
    with r:
        fig = go.Figure()
        for m, b in a.backtests.items():
            s = b.data[f"breach_{tag}"].rolling(win).sum()
            fig.add_scatter(x=s.index, y=s, mode="lines", name=METHOD_LABELS[m], hovertemplate="%{x|%d %b %Y}<br>%{y:.0f} breaches<extra></extra>")
        fig.add_hline(y=win * (1 - conf), line=dict(color="#1B2430", dash="dot"), annotation_text="Expected", annotation_position="top left")
        st.plotly_chart(style_fig(fig, f"Breaches in the trailing {win} days ({conf:.0%})", "", "Breaches", 340), width="stretch")

    s = breach_summary(bt, conf)
    st.markdown("#### Kupiec proportion-of-failures test")
    st.markdown(f"Observed **{s['breaches']}** breaches in **{s['n_obs']:,}** days against **{s['expected_breaches']:.1f}** expected "
                f"({s['actual_pct']:.2%} vs {s['expected_pct']:.2%}). LR = **{s['kupiec_lr']:.3f}**, p-value = **{s['kupiec_p']:.3f}**. {s['assessment']}.")
    callout("<b>Interpretation limits.</b> The Kupiec test checks only the number of breaches. It ignores whether breaches cluster, has little power on short samples, and "
            "a model that is not rejected is not thereby validated. Too few breaches also fails the test: that signals an overly conservative model.", warn=True)
    disclaimer()
