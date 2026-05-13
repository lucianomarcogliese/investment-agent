"""Registro dinámico de CEDEARs: ratios y tickers subyacentes desde BYMA API."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Optional

import requests

BYMA_CEDEARS_URL = (
    "https://open.bymadata.com.ar/vanoms-be-core/rest/api/bymadata/free/cedears"
)
CACHE_TTL_HOURS = 24
_CACHE_FILE = os.path.join(os.path.dirname(__file__), ".cedear_ratios_cache.json")

_HARDCODED_FALLBACK: dict[str, tuple[str, int]] = {
    "AAPL": ("AAPL", 20), "AMZN": ("AMZN", 14), "BRKB": ("BRK-B", 22),
    "GOOGL": ("GOOGL", 54), "INTC": ("INTC", 5), "MELI": ("MELI", 112),
    "META": ("META", 5), "MSFT": ("MSFT", 30), "NFLX": ("NFLX", 40),
    "NVDA": ("NVDA", 10), "NU": ("NU", 2), "TSLA": ("TSLA", 10),
    "GLOB": ("GLOB", 1), "JPM": ("JPM", 5), "BAC": ("BAC", 2),
    "DIS": ("DIS", 2), "PYPL": ("PYPL", 2), "XOM": ("XOM", 2),
    "CVX": ("CVX", 2), "KO": ("KO", 2), "PEP": ("PEP", 2),
    "WMT": ("WMT", 10), "BABA": ("BABA", 10), "UBER": ("UBER", 2),
    "AMD": ("AMD", 5), "ORCL": ("ORCL", 5), "IBM": ("IBM", 2),
    "QCOM": ("QCOM", 5), "AVGO": ("AVGO", 40), "SPY": ("SPY", 15),
    "QQQ": ("QQQ", 10),
}


class CedearRegistry:
    def __init__(self) -> None:
        self._ratios: dict[str, tuple[str, int]] = {}
        self._loaded = False

    def get_ratio(self, ticker: str) -> Optional[tuple[str, int]]:
        """Retorna (underlying_yfinance_ticker, ratio) o None si no es CEDEAR conocido."""
        if not self._loaded:
            self._load()
        return self._ratios.get(ticker.upper())

    def _load(self) -> None:
        if self._load_from_cache():
            self._loaded = True
            return
        if self._load_from_byma():
            self._save_cache()
            self._loaded = True
            return
        self._load_hardcoded_fallback()
        self._loaded = True

    def _load_from_byma(self) -> bool:
        try:
            r = requests.get(
                BYMA_CEDEARS_URL, timeout=8,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if r.status_code != 200:
                return False
            data = r.json()
            items = data if isinstance(data, list) else data.get("data", [])
            parsed: dict[str, tuple[str, int]] = {}
            for item in items:
                sym = str(item.get("symbol", "")).strip().upper()
                underlying = str(
                    item.get("underlying") or item.get("subyacente", "")
                ).strip().upper()
                ratio_raw = item.get("ratio") or item.get("cFactor", 0)
                if sym and underlying and ratio_raw:
                    yf_ticker = self._normalize_yf_ticker(underlying)
                    parsed[sym] = (yf_ticker, int(ratio_raw))
            if parsed:
                self._ratios = parsed
                print(f"[CEDEAR REGISTRY] BYMA: {len(parsed)} CEDEARs cargados")
                return True
        except Exception as exc:
            print(f"[CEDEAR REGISTRY] BYMA falló: {exc}")
        return False

    def _load_from_cache(self) -> bool:
        try:
            if not os.path.exists(_CACHE_FILE):
                return False
            with open(_CACHE_FILE, "r") as f:
                cache = json.load(f)
            cached_at = datetime.fromisoformat(cache.get("cached_at", "2000-01-01"))
            if datetime.now() - cached_at > timedelta(hours=CACHE_TTL_HOURS):
                print("[CEDEAR REGISTRY] Cache expirado, actualizando...")
                return False
            self._ratios = {k: tuple(v) for k, v in cache.get("ratios", {}).items()}
            print(f"[CEDEAR REGISTRY] Cache: {len(self._ratios)} CEDEARs")
            return bool(self._ratios)
        except Exception as exc:
            print(f"[CEDEAR REGISTRY] Error leyendo cache: {exc}")
        return False

    def _save_cache(self) -> None:
        try:
            cache = {
                "cached_at": datetime.now().isoformat(),
                "ratios": {k: list(v) for k, v in self._ratios.items()},
            }
            with open(_CACHE_FILE, "w") as f:
                json.dump(cache, f, indent=2)
            print(f"[CEDEAR REGISTRY] Cache guardado: {len(self._ratios)} CEDEARs")
        except Exception as exc:
            print(f"[CEDEAR REGISTRY] Error guardando cache: {exc}")

    def _load_hardcoded_fallback(self) -> None:
        self._ratios.update(_HARDCODED_FALLBACK)
        print(f"[CEDEAR REGISTRY] Fallback: {len(self._ratios)} CEDEARs")

    @staticmethod
    def _normalize_yf_ticker(ticker: str) -> str:
        return ticker.replace(" ", "-").upper()


_registry = CedearRegistry()


def get_cedear_ratio(ticker: str) -> Optional[tuple[str, int]]:
    """Retorna (underlying_yfinance_ticker, ratio) o None si no es CEDEAR conocido."""
    return _registry.get_ratio(ticker)


def reload_registry() -> None:
    """Fuerza recarga desde API. Útil para testing o recarga manual."""
    global _registry
    _registry = CedearRegistry()
    _registry._load()
