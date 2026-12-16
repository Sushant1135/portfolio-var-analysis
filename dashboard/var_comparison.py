"""Page 3: VaR Methodology Comparison."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.formatting import fmt_money
from src.pipeline import Analysis
from src.reporting import metrics_table, var_comparison_table

from .components import METHOD_COLORS, NAVY, disclaimer, page_header, show_table, style_fig

METHODS = ("Historical", "Parametric", "Monte Carlo")


def render(a: Analysis) -> None:
    ccy, V = a.config.currency, a.config.value
    page_header("VaR Methodology Comparison", "Historical, parametric (variance-covariance) and Monte Carlo VaR and Expected Shortfall side by side",
                synthetic="synthetic" in a.config.data_label.lower())
    show_table(var_comparison_table(a))
    l, r = st.columns(2)
    for col, key, title in ((l, "var_amount", "Value at Risk"), (r, "es_amount", "Expected Shortfall")):
        with col:
            fig = go.Figure()
            for m in METHODS:
                fig.add_bar(x=["95%", "99%"], y=[getattr(a.var(m, c), key) for c in (0.95, 0.99)], name=m, marker_color=METHOD_COLORS[m],
                            hovertemplate=f"{m}<br>%{{x}}: {ccy} %{{y:,.0f}}<extra></extra>")
            fig.update_layout(barmode="group")
            st.plotly_chart(style_fig(fig, f"{title} by method", "Confidence level", f"Loss ({ccy})", 340), width="stretch")

    conf = st.radio("Confidence level for the distribution view", [0.95, 0.99], format_func=lambda c: f"{c:.0%}", horizontal=True)
    loss = -a.port_returns.to_numpy() * V
    fig = go.Figure(go.Histogram(x=loss, nbinsx=70, marker_color="#C9D3E3", name="Historical losses",
                                 hovertemplate="Loss %{x:,.0f}<br>%{y} days<extra></extra>"))
    ymax = np.histogram(loss, bins=70)[0].max()
    for i, m in enumerate(METHODS):
        v = a.var(m, conf).var_amount
        fig.add_vline(x=v, line=dict(color=METHOD_COLORS[m], width=2.5, dash="dash"))
        fig.add_scatter(x=[v], y=[ymax * (0.95 - 0.1 * i)], mode="markers+text", text=[f"{m}: {fmt_money(v, ccy)}"], textposition="middle right",
                        marker=dict(color=METHOD_COLORS[m], size=8), showlegend=False, hoverinfo="skip")
    st.plotly_chart(style_fig(fig, f"VaR thresholds at {conf:.0%} on the historical loss distribution", f"Daily loss ({ccy}, positive = loss)", "Days", 400), width="stretch")

    h, p, mc = (a.var(m, 0.99).var_amount for m in METHODS)
    st.markdown("#### Reading the differences")
    st.markdown(
        f"- **Historical** uses the empirical quantile of {len(a.port_returns):,} observed returns; it makes no distributional assumption but cannot show losses worse than the sample.\n"
        f"- **Parametric** assumes normal returns with the sample mean and volatility, so it is smooth and fast but understates fat tails. At 99% it is "
        f"{fmt_money(p, ccy)} against {fmt_money(h, ccy)} for historical ({(p / h - 1):+.1%}).\n"
        f"- **Monte Carlo** draws {a.simulation.portfolio_returns.size:,} correlated scenarios from the fitted covariance "
        f"({a.simulation.config.distribution.replace('_', '-')} shocks); with normal shocks it converges to parametric (99%: {fmt_money(mc, ccy)}), "
        "with Student-t shocks it captures fatter tails.\n"
        "- **Expected Shortfall** is always at least VaR because it averages the losses beyond the threshold.")
    with st.expander("Definitions, formulas and basis of every risk metric"):
        show_table(metrics_table(a))
    disclaimer()
