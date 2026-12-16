"""Page 4: Monte Carlo Analysis."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.formatting import fmt_money, fmt_pct
from src.pipeline import Analysis
from src.reporting import mc_summary_table

from .components import AMBER, NAVY, RED, TEAL, callout, disclaimer, kpi_card, page_header, show_table, style_fig


def render(a: Analysis) -> None:
    ccy, V = a.config.currency, a.config.value
    sim = a.simulation
    r95, r99 = a.var("Monte Carlo", 0.95), a.var("Monte Carlo", 0.99)
    page_header("Monte Carlo Analysis", f"{sim.portfolio_returns.size:,} correlated one-day scenarios | {sim.config.distribution.replace('_', '-')} shocks | seed {sim.config.seed}",
                synthetic="synthetic" in a.config.data_label.lower())
    c = st.columns(4)
    with c[0]:
        kpi_card("Monte Carlo VaR", fmt_money(r95.var_amount, ccy), "95%", help_metric="Monte Carlo VaR")
    with c[1]:
        kpi_card("Monte Carlo VaR", fmt_money(r99.var_amount, ccy), "99%", help_metric="Monte Carlo VaR")
    with c[2]:
        kpi_card("Expected Shortfall", fmt_money(r95.es_amount, ccy), "95% simulated tail", help_metric="Expected Shortfall")
    with c[3]:
        kpi_card("Expected Shortfall", fmt_money(r99.es_amount, ccy), "99% simulated tail", help_metric="Expected Shortfall")
    st.write("")
    pnl = sim.portfolio_returns * V
    fig = go.Figure(go.Histogram(x=pnl, nbinsx=80, marker_color="#C9D3E3", hovertemplate="P&L %{x:,.0f}<br>%{y} scenarios<extra></extra>"))
    for r, col, name, pos in ((r95, AMBER, "VaR 95%", "top right"), (r99, RED, "VaR 99%", "top left")):
        fig.add_vline(x=-r.var_amount, line=dict(color=col, width=2, dash="dash"), annotation_text=f"{name}: {fmt_money(r.var_amount, ccy)}", annotation_position=pos)
    st.plotly_chart(style_fig(fig, "Simulated one-day portfolio P&L", f"P&L ({ccy}; losses on the left)", "Scenarios", 400), width="stretch")

    l, r = st.columns(2)
    with l:
        st.markdown("##### Simulation summary")
        show_table(mc_summary_table(a))
    with r:
        n = sim.portfolio_returns.size
        grid = np.unique(np.linspace(500, n, 40).astype(int))
        loss = sim.losses
        fig = go.Figure()
        for q, col, name in ((0.95, AMBER, "VaR 95%"), (0.99, RED, "VaR 99%")):
            fig.add_scatter(x=grid, y=[np.quantile(loss[:k], q) for k in grid], mode="lines", name=name, line=dict(color=col, width=2),
                            hovertemplate="%{x:,} sims<br>%{y:,.0f}<extra></extra>")
        st.plotly_chart(style_fig(fig, "Convergence: VaR as simulations accumulate", "Simulations used", f"VaR ({ccy})", 380), width="stretch")
        st.caption("Stable curves show enough simulations; 99% VaR needs more draws than 95% because it rests on fewer tail points.")

    assets = list(a.asset_returns.columns)
    if len(assets) >= 2:
        i, j = 0, 1
        sample = sim.asset_returns[:2500]
        fig = go.Figure(go.Scattergl(x=sample[:, i], y=sample[:, j], mode="markers", marker=dict(size=3, color=TEAL, opacity=0.4),
                                     hovertemplate=f"{assets[i]} %{{x:.2%}}<br>{assets[j]} %{{y:.2%}}<extra></extra>"))
        st.plotly_chart(style_fig(fig, f"Simulated joint returns: {assets[i]} vs {assets[j]} (first 2,500 draws)", f"{assets[i]} daily return", f"{assets[j]} daily return", 380), width="stretch")
    callout("Draws are generated as R = mu + Z L', where L is the Cholesky factor of the sample covariance matrix, so simulated correlations match the data. "
            "Monte Carlo cannot produce tail events that the assumed distribution excludes; with normal shocks it is close to parametric VaR by construction.")
    disclaimer()
