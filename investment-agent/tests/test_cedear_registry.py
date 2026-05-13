"""Pruebas del módulo CedearRegistry."""

from __future__ import annotations

import json

import pytest
import requests

from src.data.cedear_registry import CedearRegistry, get_cedear_ratio, reload_registry


def test_get_ratio_desde_fallback():
    """Desde el fallback hardcodeado, GOOGL retorna ("GOOGL", 54)."""
    reg = CedearRegistry()
    reg._load_hardcoded_fallback()
    reg._loaded = True
    resultado = reg.get_ratio("GOOGL")
    assert resultado == ("GOOGL", 54)


def test_get_ratio_ticker_desconocido():
    """Ticker desconocido retorna None."""
    reg = CedearRegistry()
    reg._load_hardcoded_fallback()
    reg._loaded = True
    assert reg.get_ratio("XYZABC") is None


def test_normalize_yf_ticker():
    """'BRK B' se normaliza a 'BRK-B'."""
    assert CedearRegistry._normalize_yf_ticker("BRK B") == "BRK-B"
    assert CedearRegistry._normalize_yf_ticker("AAPL") == "AAPL"


def test_cache_guardado_y_leido(tmp_path, monkeypatch):
    """Guarda cache en tmp_path y lo vuelve a leer correctamente."""
    cache_path = str(tmp_path / ".cedear_ratios_cache.json")
    import src.data.cedear_registry as mod
    monkeypatch.setattr(mod, "_CACHE_FILE", cache_path)

    reg = CedearRegistry()
    reg._ratios = {"AAPL": ("AAPL", 20), "MELI": ("MELI", 112)}
    reg._save_cache()

    reg2 = CedearRegistry()
    assert reg2._load_from_cache()
    assert reg2._ratios.get("AAPL") == ("AAPL", 20)
    assert reg2._ratios.get("MELI") == ("MELI", 112)


def test_cache_expirado_fuerza_reload(tmp_path, monkeypatch):
    """Cache con fecha antigua no se usa (retorna False)."""
    cache_path = str(tmp_path / ".cedear_ratios_cache.json")
    import src.data.cedear_registry as mod
    monkeypatch.setattr(mod, "_CACHE_FILE", cache_path)

    old_cache = {
        "cached_at": "2000-01-01T00:00:00",
        "ratios": {"AAPL": ["AAPL", 20]},
    }
    with open(cache_path, "w") as f:
        json.dump(old_cache, f)

    reg = CedearRegistry()
    assert not reg._load_from_cache()


def test_byma_falla_usa_fallback(monkeypatch):
    """Cuando BYMA falla, get_ratio sigue funcionando con fallback hardcodeado."""
    def fake_get(*args, **kwargs):
        raise requests.ConnectionError("test")
    monkeypatch.setattr(requests, "get", fake_get)

    reg = CedearRegistry()
    reg._load()
    resultado = reg.get_ratio("BRKB")
    assert resultado == ("BRK-B", 22)


def _make_mock_ticker(last_price: float):
    """Returns a callable that mimics yf.Ticker, yielding fast_info.last_price."""
    from unittest.mock import MagicMock
    fi = MagicMock()
    fi.last_price = last_price
    ticker_mock = MagicMock()
    ticker_mock.fast_info = fi
    return lambda *args, **kwargs: ticker_mock


def test_inferir_ratio_correcto(monkeypatch):
    """INTC $116, precio_usuario=32000 ARS, TC=1387 → ratio inferido=5 (diff ≈0.6%)."""
    import src.data.market_data as md
    monkeypatch.setattr(md.yf, "Ticker", _make_mock_ticker(116.0))

    result = md._inferir_ratio_cedear("INTC", 32_000.0, 1387.0)
    assert result is not None
    assert result[1] == 5


def test_inferir_ratio_falla_si_diff_alta(monkeypatch):
    """Si el precio del usuario no coincide con ningún ratio estándar, retorna None."""
    import src.data.market_data as md
    monkeypatch.setattr(md.yf, "Ticker", _make_mock_ticker(116.0))

    result = md._inferir_ratio_cedear("INTC", 999_999.0, 1387.0)
    assert result is None
