"""Page 1: Executive Risk Summary."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.backtesting import breach_summary
from src.formatting import fmt_money, fmt_pct
from src.pipeline import Analysis
from src.reporting import backtest_table_formatted

from .components import METHOD_COLORS, NAVY, RED, callout, disclaimer, kpi_card, page_header, show_table, style_fig

METHODS = ("Historical", "Parametric", "Monte Carlo")


def var_bar(a: Analysis) -> go.Figure:
    ccy = a.config.currency
    fig = go.Figure()
    for m in METHODS:
        r95, r99 = a.var(m, 0.95), a.var(m, 0.99)
        fig.add_bar(x=["95% confidence", "99% confidence"], y=[r95.var_amount, r99.var_amount], name=m, marker_color=METHOD_COLORS[m],
                    hovertemplate=f"{m} VaR<br>%{{x}}: {ccy} %{{y:,.0f}}<extra></extra>")
    fig.update_layout(barmode="group")
    return style_fig(fig, "One-day VaR by method", "", f"Loss ({ccy})", 360)


def render(a: Analysis) -> None:
    ccy, V = a.config.currency, a.config.value
    page_header("Executive Risk Summary", f"{a.config.data_label} | {len(a.asset_returns):,} daily observations | portfolio {fmt_money(V, ccy)} | one-day horizon",
                synthetic="synthetic" in a.config.data_label.lower())
    h95, h99, m = a.var("Historical", 0.95), a.var("Historical", 0.99), a.metrics
    cols = st.columns(6)
    with cols[0]:
        kpi_card("Historical VaR", fmt_money(h95.var_amount, ccy), f"95% | {fmt_pct(h95.var_pct)} of value", help_metric="Historical VaR")
    with cols[1]:
        kpi_card("Historical VaR", fmt_money(h99.var_amount, ccy), f"99% | {fmt_pct(h99.var_pct)} of value", help_metric="Historical VaR")
    with cols[2]:
        kpi_card("Expected Shortfall", fmt_money(h95.es_amount, ccy), "95% historical", help_metric="Expected Shortfall")
    with cols[3]:
        kpi_card("Annualized Volatility", fmt_pct(m["vol_annual"]), "daily x sqrt(252)", help_metric="Annualized Volatility")
    with cols[4]:
        kpi_card("Maximum Drawdown", fmt_pct(m["max_drawdown"]), fmt_money(m["max_drawdown_amount"], ccy), help_metric="Maximum Drawdown")
    with cols[5]:
        kpi_card("Sharpe Ratio", f"{m['sharpe']:.2f}", f"rf = {a.config.rf_annual:.1%}", help_metric="Sharpe Ratio")

    st.write("")
    callout(f"On roughly 19 of 20 trading days the portfolio should lose <b>less than {fmt_money(h95.var_amount, ccy)}</b> (95% historical VaR); "
            f"on 1 day in 100 the loss should exceed <b>{fmt_money(h99.var_amount, ccy)}</b>. When the 95% threshold is breached, the average loss is about "
            f"<b>{fmt_money(h95.es_amount, ccy)}</b> (Expected Shortfall). Diversification lowers volatility by "
            f"<b>{fmt_pct(a.diversification['benefit_pct'], 1)}</b> versus holding each asset alone.")
    st.write("")
    left, right = st.columns([1, 1])
    with left:
        st.plotly_chart(var_bar(a), width="stretch")
    with right:
        loss = -a.port_returns * V
        fig = go.Figure(go.Histogram(x=loss, nbinsx=60, marker_color=NAVY, opacity=0.85, hovertemplate="Loss %{x:,.0f}<br>%{y} days<extra></extra>"))
        fig.add_vline(x=h95.var_amount, line=dict(color="#8A94A6", dash="dash"), annotation_text="VaR 95%", annotation_position="top left")
        fig.add_vline(x=h99.var_amount, line=dict(color=RED, dash="dash"), annotation_text="VaR 99%", annotation_position="top right")
        st.plotly_chart(style_fig(fig, "Historical daily P&L distribution (loss positive)", f"Daily loss ({ccy})", "Days", 360), width="stretch")

    st.markdown("#### Method comparison")
    from src.reporting import var_comparison_table
    show_table(var_comparison_table(a))
    st.markdown("#### Model validation snapshot")
    if a.backtests:
        n = a.config.window
        st.caption(f"Breaches over the most recent {n} out-of-sample days, with all-sample Kupiec results on the Backtesting page.")
        t = backtest_table_formatted(a, n)[["Method", "Confidence", "Observations", "Breaches", "Expected breaches", "Breach ratio", "Kupiec p-value"]]
        show_table(t)
        worst = {mm: breach_summary(bt, 0.99) for mm, bt in a.backtests.items()}
        rejected = [mm.replace("_", " ").title() for mm, s in worst.items() if s["reject_5pct"]]
        if rejected:
            callout("Over the full out-of-sample period the Kupiec test rejects 99% VaR for: <b>" + ", ".join(rejected) +
                    "</b>. These models breached more often than 1 day in 100; their tail risk looks underestimated.", warn=True)
        else:
            callout("No method is rejected by the Kupiec test at 99% over this sample. That does not prove the models are correct; the test has limited power.")
    else:
        st.info("The sample is too short for the rolling backtest (needs more observations than the estimation window).")
    disclaimer()
