"""Utilidades de formato para la interfaz de usuario."""

from __future__ import annotations

from typing import Any, Dict, Optional

_SIGNAL_COLORS: Dict[str, str] = {
    "COMPRAR": "#00c853",
    "MANTENER": "#ffab40",
    "REDUCIR": "#ff6d00",
    "VENDER": "#ff1744",
}


def format_currency(value: Any, decimals: int = 2, prefix: str = "$") -> str:
    if value is None:
        return "N/D"
    try:
        v = float(value)
        formatted = f"{v:,.{decimals}f}"
        return f"{prefix}{formatted}"
    except (TypeError, ValueError):
        return "N/D"


def format_pct(value: Any, decimals: int = 1) -> str:
    if value is None:
        return "N/D"
    try:
        v = float(value)
        sign = "+" if v >= 0 else ""
        return f"{sign}{v:.{decimals}f}%"
    except (TypeError, ValueError):
        return "N/D"


def color_for_signal(signal: str) -> str:
    return _SIGNAL_COLORS.get(signal, "#888888")


def format_large_number(value: Any) -> str:
    if value is None:
        return "N/D"
    try:
        v = float(value)
        if abs(v) >= 1_000_000:
            return f"{v / 1_000_000:.1f}M"
        if abs(v) >= 1_000:
            return f"{v / 1_000:.1f}K"
        return f"{v:.0f}"
    except (TypeError, ValueError):
        return "N/D"


def ticker_display_name(ticker: str, names_dict: Optional[Dict[str, str]] = None) -> str:
    if names_dict is not None:
        return names_dict.get(ticker, ticker)
    try:
        from src.analysis.opportunity_screener import TICKER_NAMES
        return TICKER_NAMES.get(ticker, ticker)
    except ImportError:
        return ticker
