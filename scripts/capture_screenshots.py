"""Capture real screenshots of the running Streamlit dashboard with Playwright.

Usage:  streamlit run app.py --server.port 8501   (in another terminal)
        python scripts/capture_screenshots.py [--url http://localhost:8501]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path(__file__).resolve().parents[1] / "assets" / "dashboard_screenshots"
PAGES = {
    "01_executive_risk_summary": "summary",
    "02_portfolio_overview": "portfolio",
    "03_var_methodology_comparison": "methods",
    "04_monte_carlo_analysis": "montecarlo",
    "05_backtesting_validation": "backtest",
    "06_correlation_diversification": "correlation",
    "07_risk_reporting": "report",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8501")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--height", type=int, default=1500)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1500, "height": args.height}, device_scale_factor=1.5)
        for name, key in PAGES.items():
            if args.only and name not in args.only:
                continue
            page.goto(f"{args.url}/?page={key}")
            page.wait_for_selector("[data-testid='stMain'] h1", timeout=90000)
            page.wait_for_function("document.querySelectorAll('[data-testid=\"stSpinner\"]').length === 0", timeout=90000)
            page.wait_for_timeout(3000)
            errs = page.locator("[data-testid='stException']").count()
            if errs:
                bad += 1
                print("EXCEPTION on", name, page.locator("[data-testid='stException']").first.inner_text()[:600])
            target = OUT / f"{name}.png"
            page.screenshot(path=str(target), full_page=False)
            print("saved", target)
        browser.close()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
