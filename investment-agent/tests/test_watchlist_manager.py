"""Tests para watchlist_manager."""

from __future__ import annotations

import pytest
from unittest.mock import patch

from src.utils import watchlist_manager


@pytest.fixture(autouse=True)
def wm_path(tmp_path):
    """Redirige WATCHLIST_FILE a un archivo temporal para cada test."""
    new_path = tmp_path / "wl.json"
    with patch.object(watchlist_manager, "WATCHLIST_FILE", new_path):
        yield new_path


def test_load_returns_defaults_when_missing() -> None:
    """load() sin archivo existente retorna estructura vacía."""
    data = watchlist_manager.load()
    assert data["tickers"] == []
    assert data["alertas"] == {}


def test_add_ticker() -> None:
    """add_ticker agrega el ticker a la lista."""
    watchlist_manager.add_ticker("aapl")
    assert "AAPL" in watchlist_manager.load()["tickers"]


def test_add_ticker_idempotent() -> None:
    """Agregar el mismo ticker dos veces no duplica."""
    watchlist_manager.add_ticker("AAPL")
    watchlist_manager.add_ticker("AAPL")
    tickers = watchlist_manager.load()["tickers"]
    assert tickers.count("AAPL") == 1


def test_remove_ticker() -> None:
    """remove_ticker elimina el ticker de la lista."""
    watchlist_manager.add_ticker("AAPL")
    watchlist_manager.remove_ticker("AAPL")
    assert "AAPL" not in watchlist_manager.load()["tickers"]


def test_set_and_get_alert() -> None:
    """set_alert + get_alerts_for_ticker devuelve la alerta guardada."""
    watchlist_manager.set_alert("AAPL", "precio_sobre", 200.0)
    alerts = watchlist_manager.get_alerts_for_ticker("AAPL")
    assert len(alerts) == 1
    assert alerts[0]["tipo"] == "precio_sobre"
    assert alerts[0]["umbral"] == pytest.approx(200.0)


def test_check_alert_precio_sobre() -> None:
    """check_alert dispara cuando precio > umbral (precio_sobre)."""
    watchlist_manager.set_alert("AAPL", "precio_sobre", 100.0)
    triggered = watchlist_manager.check_alert("AAPL", 120.0)
    assert len(triggered) == 1


def test_check_alert_no_trigger() -> None:
    """check_alert no dispara cuando precio < umbral para precio_sobre."""
    watchlist_manager.set_alert("AAPL", "precio_sobre", 100.0)
    triggered = watchlist_manager.check_alert("AAPL", 80.0)
    assert triggered == []
