"""Number formatting helpers shared by the dashboard and the reports."""
from __future__ import annotations

import math

CURRENCY_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹", "JPY": "¥", "CAD": "C$", "AUD": "A$"}


def currency_symbol(code: str) -> str:
    return CURRENCY_SYMBOLS.get(str(code).upper(), f"{str(code).upper()} ")


def fmt_money(x: float, code: str = "USD", decimals: int = 0) -> str:
    if x is None or not math.isfinite(x):
        return "n/a"
    sign = "-" if x < 0 else ""
    return f"{sign}{currency_symbol(code)}{abs(x):,.{decimals}f}"


def fmt_pct(x: float, decimals: int = 2, signed: bool = False) -> str:
    if x is None or not math.isfinite(x):
        return "n/a"
    return f"{x:+.{decimals}%}" if signed else f"{x:.{decimals}%}"
