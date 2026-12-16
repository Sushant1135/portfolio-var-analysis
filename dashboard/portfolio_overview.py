"""Page 2: Portfolio Overview."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.formatting import fmt_money, fmt_pct
from src.pipeline import Analysis
from src.reporting import composition_table

from .components import GREY, NAVY, RED, TEAL, disclaimer, kpi_card, page_header, show_table, style_fig

PALETTE = [NAVY, TEAL, "#B7791F", "#7A5C99", "#5B7DA8", "#8A94A6"]


def render(a: Analysis) -> None:
    ccy, V = a.config.currency, a.config.value
    page_header("Portfolio Overview", "Composition, return history and drawdown of the constant-weight portfolio",
                synthetic="synthetic" in a.config.data_label.lower())
    m = a.metrics
    c = st.columns(4)
    with c[0]:
        kpi_card("Portfolio Value", fmt_money(V, ccy), "initial investment")
    with c[1]:
        kpi_card("Mean Daily Return", fmt_pct(m["mean_daily"], 3, True), "sample average", help_metric="Portfolio Daily Return")
    with c[2]:
        kpi_card("Daily Volatility", fmt_pct(m["vol_daily"], 3), "sample std (n-1)", help_metric="Portfolio Volatility")
    with c[3]:
        kpi_card("Total Return", fmt_pct(m["total_return"], 1, True), f"over {len(a.port_returns):,} days")
    st.write("")
    l, r = st.columns([1, 1.4])
    with l:
        fig = go.Figure(go.Pie(labels=list(a.portfolio.assets), values=list(a.portfolio.weights), hole=0.55, sort=False,
                               marker=dict(colors=PALETTE[: len(a.portfolio.assets)]), textinfo="percent",
                               hovertemplate="%{label}<br>%{percent}<extra></extra>"))
        style_fig(fig, "Allocation", height=340)
        fig.update_layout(legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center"))
        st.plotly_chart(fig, width="stretch")
    with r:
        st.markdown("##### Holdings")
        show_table(composition_table(a))
        st.caption("Weights are constant (rebalanced daily); returns are simple daily returns. Portfolio return R_p = sum of w_i x R_i.")
    w = a.wealth
    fig = go.Figure(go.Scatter(x=w.index, y=w.values, mode="lines", line=dict(color=NAVY, width=2),
                               hovertemplate="%{x|%d %b %Y}<br>Value " + ccy + " %{y:,.0f}<extra></extra>"))
    st.plotly_chart(style_fig(fig, "Portfolio value over the sample", "", f"Value ({ccy})", 340), width="stretch")
    l, r = st.columns(2)
    with l:
        dd = a.drawdown
        fig = go.Figure(go.Scatter(x=dd.index, y=dd.values * 100, fill="tozeroy", mode="lines", line=dict(color=RED, width=1),
                                   hovertemplate="%{x|%d %b %Y}<br>Drawdown %{y:.2f}%<extra></extra>"))
        style_fig(fig, f"Drawdown (maximum {fmt_pct(m['max_drawdown'])})", "", "% below running peak", 340)
        st.plotly_chart(fig, width="stretch")
    with r:
        fig = go.Figure()
        for i, col in enumerate(a.asset_returns.columns):
            cum = (1 + a.asset_returns[col]).cumprod()
            fig.add_scatter(x=cum.index, y=cum.values, mode="lines", name=col, line=dict(color=PALETTE[i % len(PALETTE)], width=1.5))
        st.plotly_chart(style_fig(fig, "Growth of 1 in each asset (synthetic)" if "ynthetic" in a.config.data_label else "Growth of 1 in each asset", "", "Index", 340), width="stretch")
    disclaimer()
