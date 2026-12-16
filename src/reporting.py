"""Risk report: structured sections, metric table, Markdown / CSV / PDF export.

``build_report`` produces :class:`Section` objects rendered both by the Streamlit page and by the PDF exporter.
"""
from __future__ import annotations

import io
import math
import zipfile
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

from .backtesting import METHOD_LABELS, basel_zone, breach_summary
from .formatting import fmt_money, fmt_pct
from .risk_metrics import METRIC_DEFINITIONS

if TYPE_CHECKING:  # pragma: no cover
    from .pipeline import Analysis

DISCLAIMER = ("This report comes from an educational risk model. VaR is a statistical estimate of a loss threshold under "
              "stated assumptions; it is not a maximum loss, a forecast of returns or investment advice.")


@dataclass
class Section:
    title: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)
    figures: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ tables ------
def metrics_table(a: "Analysis") -> pd.DataFrame:
    """Every required risk metric with its basis, value (money and %), and interpretation."""
    ccy, V = a.config.currency, a.config.value
    m, rc = a.metrics, a.config
    rows = [("Portfolio Value", "Assumption", fmt_money(V, ccy), METRIC_DEFINITIONS["Portfolio Value"]["meaning"]),
            ("Portfolio Daily Return (mean)", "Historical", fmt_pct(m["mean_daily"], 3, True), METRIC_DEFINITIONS["Portfolio Daily Return"]["meaning"]),
            ("Portfolio Volatility (daily)", "Historical", fmt_pct(m["vol_daily"], 3), METRIC_DEFINITIONS["Portfolio Volatility"]["meaning"]),
            ("Annualized Volatility", "Historical", fmt_pct(m["vol_annual"], 2), METRIC_DEFINITIONS["Annualized Volatility"]["meaning"])]
    for meth, key in (("Historical", "Historical VaR"), ("Parametric", "Parametric VaR"), ("Monte Carlo", "Monte Carlo VaR")):
        for c in (0.95, 0.99):
            r = a.var(meth, c)
            rows.append((f"{meth} VaR {int(c * 100)}%", METRIC_DEFINITIONS[key]["basis"],
                         f"{fmt_money(r.var_amount, ccy)} ({fmt_pct(r.var_pct, 2)})", METRIC_DEFINITIONS[key]["meaning"]))
    for meth in ("Historical", "Parametric", "Monte Carlo"):
        for c in (0.95, 0.99):
            r = a.var(meth, c)
            rows.append((f"{meth} Expected Shortfall {int(c * 100)}%", METRIC_DEFINITIONS["Expected Shortfall"]["basis"].replace("Same as VaR method", meth),
                         f"{fmt_money(r.es_amount, ccy)} ({fmt_pct(r.es_pct, 2)})", METRIC_DEFINITIONS["Expected Shortfall"]["meaning"]))
    rows += [("Maximum Drawdown", "Historical", f"{fmt_pct(m['max_drawdown'], 2)} ({fmt_money(m['max_drawdown_amount'], ccy)})",
              METRIC_DEFINITIONS["Maximum Drawdown"]["meaning"]),
             (f"Sharpe Ratio (rf = {rc.rf_annual:.1%})", "Historical", f"{m['sharpe']:.2f}", METRIC_DEFINITIONS["Sharpe Ratio"]["meaning"]),
             ("Diversification Benefit", "Historical",
              f"{fmt_pct(a.diversification['benefit_abs_annual'], 2)} of annual vol ({fmt_pct(a.diversification['benefit_pct'], 1)} reduction)",
              METRIC_DEFINITIONS["Diversification Benefit"]["meaning"])]
    return pd.DataFrame(rows, columns=["Metric", "Basis", "Value", "Interpretation"])


def var_comparison_table(a: "Analysis") -> pd.DataFrame:
    ccy = a.config.currency
    rows = []
    for meth in ("Historical", "Parametric", "Monte Carlo"):
        r95, r99 = a.var(meth, 0.95), a.var(meth, 0.99)
        rows.append({"Method": meth, "VaR 95%": fmt_money(r95.var_amount, ccy), "VaR 99%": fmt_money(r99.var_amount, ccy),
                     "ES 95%": fmt_money(r95.es_amount, ccy), "ES 99%": fmt_money(r99.es_amount, ccy),
                     "VaR 95% (% of value)": fmt_pct(r95.var_pct), "VaR 99% (% of value)": fmt_pct(r99.var_pct)})
    return pd.DataFrame(rows)


def composition_table(a: "Analysis") -> pd.DataFrame:
    ccy = a.config.currency
    ann = a.asset_returns.mean() * 252
    vol = a.asset_returns.std() * np.sqrt(252)
    return pd.DataFrame({"Asset": a.portfolio.assets, "Weight": [fmt_pct(x, 1) for x in a.portfolio.weights],
                         "Allocation": [fmt_money(x, ccy) for x in a.portfolio.allocation],
                         "Mean return (ann.)": [fmt_pct(ann[c]) for c in a.portfolio.assets],
                         "Volatility (ann.)": [fmt_pct(vol[c]) for c in a.portfolio.assets]})


def backtest_table_formatted(a: "Analysis", last_n: int | None = None) -> pd.DataFrame:
    t = a.backtest_table(last_n).copy()
    t["Confidence"] = t["Confidence"].map(lambda c: f"{c:.0%}")
    t["Expected breaches"] = t["Expected breaches"].map(lambda x: f"{x:.1f}")
    t["Actual breach %"] = t["Actual breach %"].map(lambda x: fmt_pct(x, 2))
    t["Expected breach %"] = t["Expected breach %"].map(lambda x: fmt_pct(x, 2))
    t["Breach ratio"] = t["Breach ratio"].map(lambda x: f"{x:.2f}")
    t["Actual - expected"] = t["Actual - expected"].map(lambda x: f"{x:+.1f}")
    t["Kupiec LR"] = t["Kupiec LR"].map(lambda x: f"{x:.3f}")
    t["Kupiec p-value"] = t["Kupiec p-value"].map(lambda x: f"{x:.3f}")
    return t


def mc_summary_table(a: "Analysis") -> pd.DataFrame:
    s, ccy, V = a.simulation.summary(), a.config.currency, a.config.value
    rows = [("Simulations", f"{s['n_simulations']:,}"), ("Distribution", a.simulation.config.distribution.replace("_", "-") +
            (f" (df = {a.simulation.config.df:g})" if a.simulation.config.distribution == "student_t" else "")),
            ("Seed", str(a.simulation.config.seed)), ("Mean simulated return", fmt_pct(s["mean_return"], 3, True)),
            ("Simulated volatility (daily)", fmt_pct(s["volatility"], 3)),
            ("1st percentile return", fmt_pct(s["return_p1"], 2)), ("5th percentile return", fmt_pct(s["return_p5"], 2)),
            ("10th percentile return", fmt_pct(s["return_p10"], 2)), ("Median return", fmt_pct(s["return_p50"], 3, True)),
            ("Worst simulated outcome", f"{fmt_money(-s['min_return'] * V, ccy)} loss")]
    for c in (0.95, 0.99):
        r = a.var("Monte Carlo", c)
        rows += [(f"VaR {int(c * 100)}%", fmt_money(r.var_amount, ccy)), (f"Expected Shortfall {int(c * 100)}%", fmt_money(r.es_amount, ccy))]
    return pd.DataFrame(rows, columns=["Statistic", "Value"])


def diversification_table(a: "Analysis") -> pd.DataFrame:
    d = a.diversification
    rows = [("Weighted standalone volatility (annual)", fmt_pct(d["weighted_standalone_vol_annual"])),
            ("Actual portfolio volatility (annual)", fmt_pct(d["portfolio_vol_annual"])),
            ("Diversification benefit (annual vol points)", fmt_pct(d["benefit_abs_annual"])),
            ("Volatility reduction", fmt_pct(d["benefit_pct"], 1)), ("Diversification ratio", f"{d['diversification_ratio']:.2f}")]
    return pd.DataFrame(rows, columns=["Measure", "Value"])


def risk_contrib_formatted(a: "Analysis") -> pd.DataFrame:
    rc = a.risk_contrib
    return pd.DataFrame({"Asset": rc.index, "Weight": rc["Weight"].map(lambda x: fmt_pct(x, 1)),
                         "Standalone vol (ann.)": (rc["Standalone vol"] * np.sqrt(252)).map(lambda x: fmt_pct(x, 2)),
                         "Share of portfolio risk": rc["Share of risk"].map(lambda x: fmt_pct(x, 1))})


def corr_formatted(df: pd.DataFrame) -> pd.DataFrame:
    return df.round(3).reset_index().rename(columns={"index": ""})


# -------------------------------------------------------------------- report ------
def limitations() -> list[str]:
    return [
        "One-day horizon only; multi-day VaR by square-root-of-time scaling is not applied and would assume independent returns.",
        "Parametric and normal Monte Carlo VaR assume normally distributed returns, which understates tail risk for fat-tailed assets.",
        "Historical VaR assumes the sample is representative of the future and reacts slowly to regime changes; it cannot show losses worse than anything in the sample.",
        "Monte Carlo draws come from a distribution fitted to the sample mean and covariance; they do not capture crashes, correlation breakdown or liquidity stress unless the assumed distribution contains them.",
        "Volatility clustering is ignored by all three estimators (no EWMA or GARCH weighting).",
        "Constant-weight (daily rebalanced) long-only portfolio; no transaction costs, leverage, derivatives or FX risk.",
        "The Kupiec test checks only the breach count, not whether breaches cluster, and has low power on short samples; passing it does not validate a model.",
        "Sample data in this project are synthetic. Results using them illustrate the methods and say nothing about real markets.",
    ]


def build_report(a: "Analysis") -> list[Section]:
    ccy, V = a.config.currency, a.config.value
    h95, h99 = a.var("Historical", 0.95), a.var("Historical", 0.99)
    p95, p99 = a.var("Parametric", 0.95), a.var("Parametric", 0.99)
    m95, m99 = a.var("Monte Carlo", 0.95), a.var("Monte Carlo", 0.99)
    d = a.diversification
    last = a.config.window

    s1 = Section("1. Executive Risk Summary", paragraphs=[
        f"Data: {a.config.data_label}, {len(a.asset_returns):,} daily observations "
        f"({a.asset_returns.index[0]:%d %b %Y} to {a.asset_returns.index[-1]:%d %b %Y}). Portfolio value {fmt_money(V, ccy)}.",
        f"One-day 95% VaR is {fmt_money(h95.var_amount, ccy)} (historical), {fmt_money(p95.var_amount, ccy)} (parametric) and "
        f"{fmt_money(m95.var_amount, ccy)} (Monte Carlo): on about 19 of 20 days the loss should be smaller than this. "
        f"At 99% the figures are {fmt_money(h99.var_amount, ccy)}, {fmt_money(p99.var_amount, ccy)} and {fmt_money(m99.var_amount, ccy)}.",
        f"Beyond the 95% threshold the average historical loss (Expected Shortfall) is {fmt_money(h95.es_amount, ccy)}. "
        f"Annualized volatility is {fmt_pct(a.metrics['vol_annual'])}; the largest peak-to-trough decline in the sample was "
        f"{fmt_pct(a.metrics['max_drawdown'])}.",
        f"Diversification cuts portfolio volatility by {fmt_pct(d['benefit_pct'], 1)} compared with the weighted standalone asset volatilities.",
        DISCLAIMER])
    s2 = Section("2. Portfolio Composition", paragraphs=["Constant weights, rebalanced daily, long-only. Portfolio return R_p = w1 R1 + w2 R2 + w3 R3."],
                 tables=[("Allocation and asset statistics", composition_table(a))])
    s3 = Section("3. VaR Methodology Comparison", paragraphs=[
        "Historical VaR is the empirical return quantile and assumes nothing about the distribution. Parametric VaR assumes normal returns with the sample mean "
        "and volatility. Monte Carlo VaR simulates correlated returns from the sample mean and covariance under the stated distribution. "
        "VaR and ES are positive loss amounts for one day."], tables=[("One-day VaR and Expected Shortfall", var_comparison_table(a))],
        figures=["distribution"])
    s4 = Section("4. Risk Metrics", paragraphs=["Every metric is labelled by basis (historical, parametric, simulated, assumption)."],
                 tables=[("Risk metrics and interpretation", metrics_table(a))])
    s5 = Section("5. Monte Carlo Analysis", paragraphs=[
        f"{a.simulation.config.n_simulations:,} simulated one-day outcomes with a fixed seed. "
        + ("The normal assumption makes this essentially equal to parametric VaR (differences are sampling noise)."
           if a.simulation.config.distribution == "normal" else
           f"Student-t shocks (df = {a.simulation.config.df:g}) give fatter tails with the same covariance."),
        "Simulation cannot create tail events that the assumed distribution excludes."],
        tables=[("Simulation summary", mc_summary_table(a))])
    s6 = Section("6. Backtesting Results")
    if a.backtests:
        n_oos = len(next(iter(a.backtests.values())).data)
        s6.paragraphs = [
            f"Rolling backtest: each day's VaR uses only the preceding {last} observations (the estimation window) and is compared with the next day's realized loss. "
            f"With {len(a.asset_returns):,} observations there are {n_oos:,} out-of-sample forecasts. A breach is a realized loss larger than the forecast VaR. "
            "Too many breaches suggest underestimated risk; too few suggest overly conservative estimates. The Kupiec test compares the breach frequency with 1 - confidence.",
            "A low breach count does not validate a model, and short samples give the test little power."]
        s6.tables = [(f"All {n_oos:,} out-of-sample days", backtest_table_formatted(a)),
                     (f"Most recent {last} out-of-sample days", backtest_table_formatted(a, last))]
        s6.figures = ["backtest"]
    else:
        s6.paragraphs = [f"Not enough observations for a {last}-day rolling backtest."]
    s7 = Section("7. Correlation and Diversification", paragraphs=[
        "Low or negative correlations reduce portfolio volatility because losses on one asset are partly offset by others; correlations near +1 remove the benefit. "
        "Correlations also rise in crises, so the benefit measured in calm periods can shrink when it is needed most."],
        tables=[("Correlation matrix", corr_formatted(a.corr)), ("Diversification", diversification_table(a)),
                ("Risk contribution by asset", risk_contrib_formatted(a))], figures=["correlation"])
    rc = a.risk_contrib["Share of risk"]
    s8 = Section("8. Model Assumptions", bullets=[
        f"Simple daily returns; annualisation with 252 trading days (volatility x sqrt(252)); Sharpe ratio uses a {a.config.rf_annual:.1%} annual risk-free rate (user input).",
        "Historical: empirical quantile with linear interpolation; ES = mean return in the tail at or below that quantile.",
        "Parametric: normal portfolio returns with sample mean and sqrt(w' Sigma w); ES uses the normal tail formula.",
        f"Monte Carlo: {a.simulation.config.distribution.replace('_', '-')} shocks, Cholesky factor of the sample covariance, seed {a.simulation.config.seed}.",
        f"Backtest: {last}-day rolling window, one-day-ahead forecasts, no look-ahead; Monte Carlo backtest uses {a.config.backtest_sims:,} draws per window.",
        f"Data: {a.config.data_label}."])
    recs = [f"{rc.idxmax()} contributes {rc.max():.0%} of portfolio risk; review concentration of risk, not just of capital.",
            "Use Expected Shortfall alongside VaR, because VaR says nothing about losses beyond the threshold.",
            "Complement VaR with stress tests and scenario analysis for events outside the sample."]
    if a.backtests:
        worst = max((breach_summary(bt, 0.99)["breach_ratio"], m) for m, bt in a.backtests.items())
        if worst[0] > 1.5:
            recs.append(f"{METHOD_LABELS[worst[1]]} VaR at 99% breached {worst[0]:.1f}x more often than expected; consider fat-tailed or volatility-weighted models.")
    s9 = Section("9. Limitations and Recommendations", bullets=limitations() + ["Risk-management considerations (not investment advice):"] + recs)
    return [s1, s2, s3, s4, s5, s6, s7, s8, s9]


# ----------------------------------------------------------------------- export ------
def _df_to_md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(str(v) for v in r.tolist()) + " |" for _, r in df.iterrows()]
    return "\n".join(out)


def report_to_markdown(title: str, sections: list[Section]) -> str:
    lines = [f"# {title}", ""]
    for s in sections:
        lines += [f"## {s.title}", ""] + [p + "\n" for p in s.paragraphs] + [f"- {b}" for b in s.bullets] + ([""] if s.bullets else [])
        for cap, df in s.tables:
            lines += [f"**{cap}**", "", _df_to_md(df), ""]
    return "\n".join(lines)


def df_to_csv_bytes(df: pd.DataFrame, index: bool = False) -> bytes:
    return df.to_csv(index=index).encode("utf-8")


def export_tables_zip(tables: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in tables.items():
            z.writestr(f"{name}.csv", df.to_csv(index=not isinstance(df.index, pd.RangeIndex)))
    return buf.getvalue()


def collect_export_tables(a: "Analysis") -> dict[str, pd.DataFrame]:
    out = {"var_summary": a.var_table, "risk_metrics": metrics_table(a), "portfolio_returns": a.port_returns.to_frame("portfolio_return"),
           "mc_simulated_returns": pd.DataFrame({"simulated_portfolio_return": a.simulation.portfolio_returns}),
           "correlation_matrix": a.corr, "covariance_matrix": a.cov, "risk_contribution": a.risk_contrib,
           "drawdown": a.drawdown.to_frame("drawdown")}
    if a.backtests:
        out["backtest_summary"] = a.backtest_table()
        out["backtest_summary_last_window"] = a.backtest_table(a.config.window)
        for m, bt in a.backtests.items():
            out[f"backtest_{m}"] = bt.data
    return out


def make_figures(a: "Analysis") -> dict[str, bytes]:
    """Static matplotlib PNGs for the PDF."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    navy, red, grey, green = "#1F3A5F", "#C0392B", "#8A94A6", "#2E7D32"
    figs: dict[str, bytes] = {}

    def png(fig):
        b = io.BytesIO()
        fig.savefig(b, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        return b.getvalue()

    ccy = a.config.currency
    loss = -a.port_returns.to_numpy() * a.config.value
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.hist(loss, bins=60, color=navy, alpha=0.85)
    for (m, c), col, ls in [(("Historical", 0.95), grey, "--"), (("Historical", 0.99), red, "--"), (("Parametric", 0.99), green, ":")]:
        ax.axvline(a.var(m, c).var_amount, color=col, ls=ls, lw=1.6, label=f"{m} VaR {int(c * 100)}%: {fmt_money(a.var(m, c).var_amount, ccy)}")
    ax.set_xlabel(f"Daily portfolio loss ({ccy}, positive = loss)"); ax.set_ylabel("Days"); ax.set_title("Historical loss distribution and VaR thresholds")
    ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
    figs["distribution"] = png(fig)

    if "historical" in a.backtests:
        bt = a.backtests["historical"].data
        fig, ax = plt.subplots(figsize=(7.2, 3.3))
        ax.plot(bt.index, bt["realized_loss"] * a.config.value, color=grey, lw=0.7, label="Realized loss")
        ax.plot(bt.index, bt["var_95"] * a.config.value, color=navy, lw=1.0, label="VaR 95% forecast")
        ax.plot(bt.index, bt["var_99"] * a.config.value, color=red, lw=1.0, label="VaR 99% forecast")
        br = bt[bt["breach_99"]]
        ax.scatter(br.index, br["realized_loss"] * a.config.value, color=red, s=14, zorder=3, label="99% breach")
        ax.set_ylabel(f"Loss ({ccy})"); ax.set_title(f"Rolling {a.config.window}-day historical VaR backtest")
        ax.legend(frameon=False, fontsize=8, ncol=2); ax.spines[["top", "right"]].set_visible(False)
        figs["backtest"] = png(fig)

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    c = a.corr.to_numpy()
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c))); ax.set_yticks(range(len(c)))
    ax.set_xticklabels(a.corr.columns, rotation=30, ha="right", fontsize=7); ax.set_yticklabels(a.corr.index, fontsize=7)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Asset correlation")
    figs["correlation"] = png(fig)
    return figs


def _sanitize(t) -> str:
    return str(t).replace("₹", "Rs ").replace("‑", "-").replace("–", "-").replace("—", "-")


def build_pdf(title: str, sections: list[Section], figures: dict[str, bytes] | None = None) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    figures = figures or {}
    ss = getSampleStyleSheet()
    navy = colors.HexColor("#1F3A5F")
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=navy, fontSize=19, alignment=0, spaceAfter=6)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=navy, fontSize=12.5, spaceBefore=11, spaceAfter=4)
    cap = ParagraphStyle("cap", parent=ss["Normal"], fontName="Helvetica-Bold", fontSize=9, spaceBefore=6, spaceAfter=3)
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9, leading=12.5, spaceAfter=4)
    cell = ParagraphStyle("cell", parent=body, fontSize=7, leading=9, spaceAfter=0)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=14 * mm, rightMargin=14 * mm, topMargin=14 * mm, bottomMargin=14 * mm,
                            title=_sanitize(title), author="Portfolio VaR Analysis")
    width = A4[0] - 28 * mm
    story = [Paragraph(escape(_sanitize(title)), h1)]

    def table(df):
        data = [[Paragraph(escape(_sanitize(c)), cellb) for c in df.columns]]
        data += [[Paragraph(escape(_sanitize(v)), cell) for v in r.tolist()] for _, r in df.iterrows()]
        widths = None
        if list(df.columns) == ["Metric", "Basis", "Value", "Interpretation"]:
            widths = [width * f for f in (0.24, 0.10, 0.22, 0.44)]
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), navy), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F5F8")]),
                               ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C9CFD8")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                               ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
        return t

    for s in sections:
        story.append(Paragraph(escape(_sanitize(s.title)), h2))
        story += [Paragraph(escape(_sanitize(p)), body) for p in s.paragraphs]
        story += [Paragraph("&bull; " + escape(_sanitize(b)), body) for b in s.bullets]
        for key in s.figures:
            if key in figures:
                img = Image(io.BytesIO(figures[key]))
                k = min(width / img.imageWidth, 68 * mm / img.imageHeight)
                img.drawWidth, img.drawHeight = img.imageWidth * k, img.imageHeight * k
                story += [Spacer(1, 3), img]
        for caption, df in s.tables:
            story.append(KeepTogether([Paragraph(escape(_sanitize(caption)), cap), table(df)]))
    doc.build(story)
    return buf.getvalue()
