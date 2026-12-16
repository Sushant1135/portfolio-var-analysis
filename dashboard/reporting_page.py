"""Page 7: Risk Reporting (PDF / CSV / Markdown export)."""
from __future__ import annotations

import streamlit as st

from src.pipeline import Analysis
from src.reporting import (
    build_pdf, df_to_csv_bytes, export_tables_zip, make_figures, metrics_table, report_to_markdown, var_comparison_table,
)

from .components import disclaimer, page_header, show_table

TITLE = "Portfolio Value at Risk Report"


@st.cache_data(show_spinner="Building PDF...", max_entries=4)
def _pdf(_a: Analysis, key: str) -> bytes:
    return build_pdf(TITLE, _a.report(), make_figures(_a))


def render(a: Analysis, key: str) -> None:
    page_header("Risk Reporting", "Export the full risk report and underlying tables", synthetic="synthetic" in a.config.data_label.lower())
    sections = a.report()
    c = st.columns(4)
    c[0].download_button("Download PDF report", _pdf(a, key), "portfolio_var_report.pdf", "application/pdf", width="stretch")
    c[1].download_button("Download Markdown", report_to_markdown(TITLE, sections).encode(), "portfolio_var_report.md", "text/markdown", width="stretch")
    c[2].download_button("Download all tables (ZIP of CSV)", export_tables_zip(a.export_tables()), "portfolio_var_tables.zip", "application/zip", width="stretch")
    c[3].download_button("Download VaR summary (CSV)", df_to_csv_bytes(a.var_table), "var_summary.csv", "text/csv", width="stretch")
    st.write("")
    t1, t2 = st.tabs(["Report preview", "Risk metrics table"])
    with t1:
        for s in sections:
            st.markdown(f"### {s.title}")
            for p in s.paragraphs:
                st.markdown(p)
            for b in s.bullets:
                st.markdown(f"- {b}")
            for cap, df in s.tables:
                st.markdown(f"**{cap}**")
                show_table(df)
    with t2:
        show_table(metrics_table(a))
    disclaimer()
