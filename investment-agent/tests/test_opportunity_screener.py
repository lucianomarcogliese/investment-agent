"""Tests para el screener de oportunidades."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.analysis.opportunity_screener import screen_opportunities
from src.data.market_data import EnrichedPosition


def _make_enriched(ticker: str = "AAPL") -> EnrichedPosition:
    return EnrichedPosition(
        ticker=ticker,
        cantidad=10,
        tipo_activo="accion",
        valor_actual=150.0,
        rsi_14=55.0,
        ma_20=145.0,
        ma_50=140.0,
        precio_52w_max=200.0,
        precio_52w_min=100.0,
        retorno_1m=5.0,
        retorno_3m=10.0,
        retorno_6m=15.0,
        volumen_relativo=1.2,
        historico_1m=[140.0 + i * 0.5 for i in range(33)],
        historico_3m=[],
        historico_6m=[],
    )


def _make_analysis(score: float = 72.0) -> dict:
    return {
        "score_tecnico": score,
        "señal": "COMPRAR",
        "conviction": "media",
        "tendencia": "alcista",
        "rsi_zona": "neutral",
        "resumen_tecnico": "Test resumen.",
        "precio_entrada_sugerido": 145.0,
        "stop_loss_sugerido": 138.0,
        "target_price_sugerido": 170.0,
        "momentum_1m": "alcista",
        "momentum_3m": "alcista",
        "momentum_6m": "alcista",
        "esta_sobre_ma20": True,
        "esta_sobre_ma50": True,
        "cruce_dorado": False,
        "cruce_muerte": False,
        "volumen_confirmacion": True,
        "distancia_52w_max_pct": 25.0,
        "distancia_52w_min_pct": 50.0,
    }


@pytest.fixture(autouse=True)
def mock_screener_deps(monkeypatch):
    """Parchea enrich_portfolio y analyze_ticker_technical para todos los tests."""
    def fake_enrich(positions):
        return [_make_enriched(p["ticker"] if isinstance(p, dict) else p.ticker)
                for p in positions]

    monkeypatch.setattr(
        "src.analysis.opportunity_screener.enrich_portfolio", fake_enrich
    )
    monkeypatch.setattr(
        "src.analysis.opportunity_screener.analyze_ticker_technical",
        lambda pos: _make_analysis(72.0),
    )


def test_screen_returns_list() -> None:
    """screen_opportunities retorna una lista."""
    result = screen_opportunities(watchlist=["AAPL", "MSFT"], top_n=10)
    assert isinstance(result, list)


def test_screen_respects_top_n() -> None:
    """top_n limita el número de resultados."""
    result = screen_opportunities(watchlist=["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"], top_n=3)
    assert len(result) <= 3


def test_screen_score_threshold() -> None:
    """Solo pasan oportunidades con score >= 55 (el mock devuelve 72, que pasa)."""
    result = screen_opportunities(watchlist=["AAPL"], top_n=10)
    for opp in result:
        assert opp["score_tecnico"] >= 55


def test_orden_descendente() -> None:
    """Los resultados están ordenados por score_tecnico descendente."""
    result = screen_opportunities(watchlist=["AAPL", "MSFT", "GOOGL"], top_n=10)
    scores = [opp["score_tecnico"] for opp in result]
    assert scores == sorted(scores, reverse=True)


def test_screen_empty_watchlist() -> None:
    """Watchlist vacía retorna lista vacía."""
    result = screen_opportunities(watchlist=[], top_n=10)
    assert result == []
