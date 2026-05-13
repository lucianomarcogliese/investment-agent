"""Pruebas del módulo del agente LLM."""

from unittest.mock import MagicMock, patch

import pytest

from src.analysis.portfolio_analyzer import PortfolioDiagnosis
from src.agent.llm_agent import ClaudeAgent
from src.data.market_data import EnrichedPosition
from src.profile.investor_profile import InvestorProfile


# ---------------------------------------------------------------------------
# Fixtures de datos
# ---------------------------------------------------------------------------

def _make_profile() -> InvestorProfile:
    return InvestorProfile(
        nombre="Ana",
        edad=40,
        perfil_riesgo="moderado",
        objetivos=["Preservar capital"],
        horizonte_plazo=24,
        patrimonio_actual=1_000_000.0,
    )


def _make_diagnosis() -> PortfolioDiagnosis:
    return PortfolioDiagnosis(
        riesgo="moderado",
        rentabilidad_estimada=0.08,
        resumen_diagnostico="Cartera balanceada con riesgo moderado.",
        alertas=["Ninguna alerta crítica"],
    )


def _make_position() -> EnrichedPosition:
    return EnrichedPosition(
        ticker="AAPL",
        cantidad=10,
        tipo_activo="accion",
        valor_actual=180.0,
        sector="Technology",
        mercado="NASDAQ",
        moneda="USD",
        rsi_14=55.0,
        ma_20=175.0,
        ma_50=170.0,
        precio_52w_max=200.0,
        precio_52w_min=140.0,
        retorno_1m=3.5,
        retorno_3m=8.0,
        retorno_6m=15.0,
        historico_1m=[160.0, 165.0, 170.0, 175.0, 180.0],
        historico_3m=[],
        historico_6m=[],
    )


def _make_technical_analysis() -> dict:
    return {
        "señal": "COMPRAR",
        "conviction": "media",
        "score_tecnico": 70.0,
        "tendencia": "alcista",
        "rsi_zona": "neutral",
        "cruce_dorado": True,
        "cruce_muerte": False,
        "momentum_1m": "alcista",
        "momentum_3m": "fuerte_alcista",
        "stop_loss_sugerido": 165.6,
        "target_price_sugerido": 216.6,
        "resumen_tecnico": "Señal moderada de compra con tendencia alcista.",
    }


def _mock_anthropic_client(monkeypatch, response_text: str = "RESPUESTA DE PRUEBA") -> dict:
    """Parcha anthropic.Anthropic y captura los kwargs de messages.create."""
    captured: dict = {}

    mock_message = MagicMock()
    mock_message.content = [MagicMock(text=response_text)]

    mock_client = MagicMock()
    mock_client.messages.create.side_effect = lambda **kwargs: (
        captured.update(kwargs) or mock_message
    )

    monkeypatch.setattr("src.agent.llm_agent.anthropic.Anthropic", lambda **kw: mock_client)
    return captured


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_claude_agent_has_methods() -> None:
    """Verifica que el agente Claude expone los métodos básicos."""
    agent = ClaudeAgent(api_key="test")
    assert hasattr(agent, "build_system_prompt")
    assert hasattr(agent, "build_template")
    assert hasattr(agent, "generate_recommendation")
    assert hasattr(agent, "request_analysis")


def test_generate_recommendation_analisis_cartera(monkeypatch) -> None:
    """El prompt del modo analisis_cartera incluye perfil y diagnóstico."""
    captured = _mock_anthropic_client(monkeypatch)
    agent = ClaudeAgent(api_key="test-key")

    output = agent.generate_recommendation(
        _make_profile(), _make_diagnosis(), mode="analisis_cartera"
    )

    assert output == "RESPUESTA DE PRUEBA"
    user_content = captured["messages"][0]["content"]
    assert "moderado" in user_content
    assert "Cartera balanceada con riesgo moderado." in user_content
    assert captured["model"] == "claude-sonnet-4-20250514"
    assert captured["temperature"] == 0
    assert captured["max_tokens"] == 2000


def test_generate_recommendation_ticker_individual(monkeypatch) -> None:
    """El prompt del modo analisis_ticker_individual incluye ticker e indicadores."""
    captured = _mock_anthropic_client(monkeypatch)
    agent = ClaudeAgent(api_key="test-key")

    output = agent.generate_recommendation(
        mode="analisis_ticker_individual",
        position=_make_position(),
        technical_analysis=_make_technical_analysis(),
    )

    assert output == "RESPUESTA DE PRUEBA"
    user_content = captured["messages"][0]["content"]
    assert "AAPL" in user_content
    assert "COMPRAR" in user_content
    assert "55" in user_content          # rsi_14
    assert "alcista" in user_content


def test_generate_recommendation_screening(monkeypatch) -> None:
    """El prompt del modo screening_oportunidades incluye perfil y oportunidades."""
    captured = _mock_anthropic_client(monkeypatch)
    agent = ClaudeAgent(api_key="test-key")

    opps = [
        {
            "ticker": "NVDA",
            "nombre": "NVIDIA",
            "sector": "Technology",
            "mercado": "NASDAQ",
            "score_tecnico": 85.0,
            "señal": "COMPRAR",
            "conviction": "alta",
            "tendencia": "alcista",
            "retorno_1m": 12.0,
            "retorno_3m": 30.0,
            "rsi_14": 62.0,
            "stop_loss_sugerido": 800.0,
            "target_price_sugerido": 1040.0,
            "resumen_tecnico": "Señal fuerte de compra.",
        }
    ]

    output = agent.generate_recommendation(
        mode="screening_oportunidades",
        opportunities=opps,
        perfil_riesgo="moderado",
    )

    assert output == "RESPUESTA DE PRUEBA"
    user_content = captured["messages"][0]["content"]
    assert "moderado" in user_content
    assert "NVDA" in user_content
    assert "COMPRAR" in user_content


def test_generate_recommendation_diagnostico_global(monkeypatch) -> None:
    """El prompt del modo diagnostico_cartera_global incluye análisis técnico por posición."""
    captured = _mock_anthropic_client(monkeypatch)
    agent = ClaudeAgent(api_key="test-key")

    ta = {"AAPL": _make_technical_analysis()}

    output = agent.generate_recommendation(
        _make_profile(),
        _make_diagnosis(),
        mode="diagnostico_cartera_global",
        technical_analyses=ta,
    )

    assert output == "RESPUESTA DE PRUEBA"
    user_content = captured["messages"][0]["content"]
    assert "AAPL" in user_content
    assert "COMPRAR" in user_content
    assert "moderado" in user_content
    assert "Cartera balanceada con riesgo moderado." in user_content


def test_generate_recommendation_unknown_mode(monkeypatch) -> None:
    """Un modo desconocido lanza ValueError con mensaje descriptivo."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    agent = ClaudeAgent(api_key="test-key")

    with pytest.raises(ValueError, match="Modo desconocido"):
        agent.generate_recommendation(mode="modo_inventado")
