"""Tests para ClaudeAgent."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock, patch

from src.agent.llm_agent import ClaudeAgent
from src.data.market_data import EnrichedPosition


def _make_mock_client(text: str = "Análisis de prueba") -> MagicMock:
    mock_client = MagicMock()
    msg = MagicMock()
    msg.content = [MagicMock(type="text", text=text)]
    mock_client.messages.create.return_value = msg
    return mock_client


def _make_position() -> EnrichedPosition:
    return EnrichedPosition(
        ticker="AAPL",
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


def test_agent_instantiation() -> None:
    """ClaudeAgent se instancia sin error con API key ficticia."""
    agent = ClaudeAgent(api_key="fake-key-test")
    assert agent.api_key == "fake-key-test"


def test_used_web_search_false_by_default() -> None:
    """used_web_search es False al instanciar."""
    agent = ClaudeAgent(api_key="fake-key-test")
    assert agent.used_web_search is False


def test_last_query_empty_by_default() -> None:
    """last_query es string vacío al instanciar."""
    agent = ClaudeAgent(api_key="fake-key-test")
    assert agent.last_query == ""


def test_generate_recommendation_returns_string() -> None:
    """generate_recommendation devuelve string con mock de anthropic."""
    mock_client = _make_mock_client("Análisis de prueba generado")

    with patch("anthropic.Anthropic", return_value=mock_client):
        agent = ClaudeAgent(api_key="fake-key-test")
        position = _make_position()
        analysis = {"señal": "MANTENER", "score_tecnico": 60.0, "resumen_tecnico": "OK"}
        result = agent.generate_recommendation(
            mode="analisis_ticker_individual",
            position=position,
            technical_analysis=analysis,
            use_web_search=False,
        )

    assert isinstance(result, str)
    assert len(result) > 0


def test_generate_resets_state_between_calls() -> None:
    """used_web_search y last_query se resetean al inicio de cada generate_recommendation."""
    mock_client = _make_mock_client()

    with patch("anthropic.Anthropic", return_value=mock_client):
        agent = ClaudeAgent(api_key="fake-key-test")
        agent.used_web_search = True
        agent.last_query = "query anterior"

        position = _make_position()
        analysis = {"señal": "MANTENER", "score_tecnico": 60.0, "resumen_tecnico": "OK"}
        agent.generate_recommendation(
            mode="analisis_ticker_individual",
            position=position,
            technical_analysis=analysis,
            use_web_search=False,
        )

    assert agent.used_web_search is False
    assert agent.last_query == ""
