"""Write the sample risk report (PDF, Markdown, CSV tables) for the default SYNTHETIC portfolio into reports/."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import RiskConfig, analyze  # noqa: E402
from src.portfolio import DEFAULT_WEIGHTS, generate_synthetic_returns  # noqa: E402
from src.reporting import build_pdf, export_tables_zip, make_figures, report_to_markdown  # noqa: E402

out = ROOT / "reports"
out.mkdir(exist_ok=True)
a = analyze(generate_synthetic_returns(), DEFAULT_WEIGHTS, RiskConfig(data_label="SYNTHETIC data (simulated, not market data)"))
title = "Portfolio Value at Risk Report (synthetic sample data)"
(out / "sample_risk_report.pdf").write_bytes(build_pdf(title, a.report(), make_figures(a)))
(out / "sample_risk_report.md").write_text(report_to_markdown(title, a.report()), encoding="utf-8")
(out / "sample_tables.zip").write_bytes(export_tables_zip({k: v for k, v in a.export_tables().items() if not k.startswith(("mc_simulated", "portfolio_returns", "drawdown"))}))
print("wrote", sorted(p.name for p in out.iterdir()))
