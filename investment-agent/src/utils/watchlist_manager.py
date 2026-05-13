"""Gestión de watchlist personalizada y alertas de precio."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

WATCHLIST_FILE: Path = Path(__file__).resolve().parents[2] / "watchlist.json"

_DEFAULT: Dict[str, Any] = {"tickers": [], "alertas": {}}


def load() -> Dict[str, Any]:
    if not WATCHLIST_FILE.exists():
        return {"tickers": [], "alertas": {}}
    try:
        with open(WATCHLIST_FILE, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        data.setdefault("tickers", [])
        data.setdefault("alertas", {})
        return data
    except (json.JSONDecodeError, OSError):
        return {"tickers": [], "alertas": {}}


def _save(data: Dict[str, Any]) -> None:
    with open(WATCHLIST_FILE, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


def add_ticker(ticker: str) -> None:
    ticker = ticker.upper()
    data = load()
    if ticker not in data["tickers"]:
        data["tickers"].append(ticker)
        _save(data)


def remove_ticker(ticker: str) -> None:
    ticker = ticker.upper()
    data = load()
    data["tickers"] = [t for t in data["tickers"] if t != ticker]
    data["alertas"].pop(ticker, None)
    _save(data)


def set_alert(ticker: str, tipo: str, umbral: float) -> None:
    ticker = ticker.upper()
    data = load()
    alerts = data["alertas"].setdefault(ticker, [])
    alerts.append({"tipo": tipo, "umbral": float(umbral)})
    _save(data)


def get_alerts_for_ticker(ticker: str) -> List[Dict[str, Any]]:
    ticker = ticker.upper()
    return load()["alertas"].get(ticker, [])


def check_alert(ticker: str, precio_actual: float) -> List[Dict[str, Any]]:
    triggered = []
    for alert in get_alerts_for_ticker(ticker):
        tipo = alert.get("tipo")
        umbral = alert.get("umbral", 0.0)
        if tipo == "precio_sobre" and precio_actual > umbral:
            triggered.append(alert)
        elif tipo == "precio_bajo" and precio_actual < umbral:
            triggered.append(alert)
    return triggered
