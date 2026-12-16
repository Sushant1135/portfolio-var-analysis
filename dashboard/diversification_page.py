"""Page 6: Correlation and Diversification (interactive what-if)."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

from src.correlation import risk_contributions, uniform_correlation_curve
from src.formatting import fmt_money, fmt_pct
from src.pipeline import Analysis
from src.portfolio import TRADING_DAYS, portfolio_volatility
from src.reporting import diversification_table, risk_contrib_formatted
from src.validation import ValidationError, validate_correlation

from .components import GREY, NAVY, RED, TEAL, callout, disclaimer, page_header, show_table, style_fig


def render(a: Analysis) -> None:
    ccy, V = a.config.currency, a.config.value
    names = list(a.asset_returns.columns)
    page_header("Correlation and Diversification", "How correlations drive portfolio risk; adjust them below to see the effect",
                synthetic="synthetic" in a.config.data_label.lower())
    corr = a.corr
    l, r = st.columns(2)
    with l:
        fig = go.Figure(go.Heatmap(z=corr.to_numpy(), x=names, y=names, zmin=-1, zmax=1, colorscale="RdBu_r", reversescale=False,
                                   text=np.round(corr.to_numpy(), 2), texttemplate="%{text}", hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_fig(fig, "1. Correlation matrix (sample)", "", "", 360), width="stretch")
    with r:
        roll = pd.DataFrame({f"{x} / {y}": a.asset_returns[x].rolling(60).corr(a.asset_returns[y]) for x, y in itertools.combinations(names, 2)}).dropna()
        fig = go.Figure()
        for c in roll:
            fig.add_scatter(x=roll.index, y=roll[c], mode="lines", name=c, hovertemplate="%{x|%d %b %Y}<br>%{y:.2f}<extra></extra>")
        fig.update_yaxes(range=[-1, 1])
        fig.update_layout(legend=dict(orientation="h", y=-0.15, x=0))
        style_fig(fig, "2. Rolling 60-day pairwise correlation", "", "Correlation", 360); fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.2, xanchor="left", x=0, font=dict(size=10)), margin=dict(l=60, r=20, t=55, b=110)); st.plotly_chart(fig, width="stretch")

    l, r = st.columns(2)
    rc = a.risk_contrib
    with l:
        fig = go.Figure()
        fig.add_bar(x=names, y=rc["Weight"] * 100, name="Capital weight", marker_color="#C9D3E3", hovertemplate="%{x}<br>Weight %{y:.1f}%<extra></extra>")
        fig.add_bar(x=names, y=rc["Share of risk"] * 100, name="Share of portfolio risk", marker_color=NAVY, hovertemplate="%{x}<br>Risk share %{y:.1f}%<extra></extra>")
        fig.update_layout(barmode="group")
        st.plotly_chart(style_fig(fig, "3. Capital weight vs contribution to risk", "", "%", 360), width="stretch")
    with r:
        vols = a.asset_returns.std().to_numpy()
        curve = uniform_correlation_curve(a.portfolio.weights, vols)
        fig = go.Figure(go.Scatter(x=curve["rho"], y=curve["portfolio_vol_annual"] * 100, mode="lines", name="Portfolio vol at a common correlation", line=dict(color=TEAL, width=2.5),
                                   hovertemplate="Uniform correlation %{x:.2f}<br>Annual vol %{y:.2f}%<extra></extra>"))
        avg = float(corr.to_numpy()[np.triu_indices(len(names), 1)].mean())
        fig.add_scatter(x=[avg], y=[portfolio_volatility(a.portfolio.weights, a.cov.to_numpy()) * np.sqrt(TRADING_DAYS) * 100], mode="markers",
                        marker=dict(color=RED, size=11), name="Actual portfolio (avg correlation)")
        style_fig(fig, "4. Portfolio volatility vs a common correlation", "Common pairwise correlation", "Annualized volatility (%)", 360); fig.update_layout(legend=dict(orientation="h", yanchor="top", y=-0.25, xanchor="left", x=0, font=dict(size=10)), margin=dict(l=60, r=20, t=55, b=95)); st.plotly_chart(fig, width="stretch")

    d = a.diversification
    fig = go.Figure(go.Waterfall(x=["Weighted standalone vol", "Diversification benefit", "Portfolio vol"], measure=["absolute", "relative", "total"],
                                 y=[d["weighted_standalone_vol_annual"] * 100, -d["benefit_abs_annual"] * 100, 0], textfont=dict(color="white"),
                                 connector=dict(line=dict(color=GREY)), decreasing=dict(marker=dict(color=TEAL)), totals=dict(marker=dict(color=NAVY)),
                                 increasing=dict(marker=dict(color=RED)), text=[f"{d['weighted_standalone_vol_annual'] * 100:.2f}%", f"-{d['benefit_abs_annual'] * 100:.2f}%", f"{d['portfolio_vol_annual'] * 100:.2f}%"], textposition="inside", hovertemplate="%{x}<extra></extra>"))
    a1, a2 = st.columns([1.3, 1])
    with a1:
        st.plotly_chart(style_fig(fig, "5. Diversification benefit (annualized volatility)", "", "% annualized", 340), width="stretch")
    with a2:
        st.markdown("##### Diversification and risk contribution")
        show_table(diversification_table(a))
        show_table(risk_contrib_formatted(a))

    st.markdown("### What-if: change the correlations")
    st.caption("Sliders start at the sample correlations. Volatilities and weights stay fixed; VaR here is parametric (normal), one day.")
    base = corr.to_numpy()
    scen = np.eye(len(names))
    cols = st.columns(max(1, min(3, len(names) * (len(names) - 1) // 2)))
    for k, (i, j) in enumerate(itertools.combinations(range(len(names)), 2)):
        with cols[k % len(cols)]:
            v = st.slider(f"{names[i]} / {names[j]}", -0.99, 0.99, float(round(base[i, j], 2)), 0.01, key=f"corr_{i}_{j}")
        scen[i, j] = scen[j, i] = v
    shift = st.slider("Add the same shift to every pair (crisis stress)", -0.5, 0.5, 0.0, 0.05, help="Added after the sliders above and clipped to +/-0.99.")
    if shift:
        off = ~np.eye(len(names), dtype=bool)
        scen[off] = np.clip(scen[off] + shift, -0.99, 0.99)
    try:
        validate_correlation(scen)
    except ValidationError as exc:
        st.error("That correlation matrix is not valid (it must be positive semi-definite): " + "; ".join(exc.errors))
        return
    sd = np.sqrt(np.diag(a.cov.to_numpy()))
    cov_s = np.outer(sd, sd) * scen
    w = a.portfolio.weights
    mu = float(w @ a.asset_returns.mean().to_numpy())
    rows = []
    for label, cov in (("Sample", a.cov.to_numpy()), ("What-if", cov_s)):
        sp = portfolio_volatility(w, cov)
        wv = float(w @ sd)
        rows.append({"Scenario": label, "Annual volatility": fmt_pct(sp * np.sqrt(TRADING_DAYS)), "Parametric VaR 95%": fmt_money(-(mu + norm.ppf(0.05) * sp) * V, ccy),
                     "Parametric VaR 99%": fmt_money(-(mu + norm.ppf(0.01) * sp) * V, ccy), "Diversification benefit": fmt_pct(1 - sp / wv, 1)})
    show_table(pd.DataFrame(rows))
    callout("Higher correlations leave less offsetting between assets, raising volatility and VaR. In market stress correlations tend to rise, so diversification measured in calm periods can overstate the protection available.")
    disclaimer()
