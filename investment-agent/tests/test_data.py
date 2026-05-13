"""Pruebas del módulo de datos de mercado."""

import requests

from src.data import market_data
from src.data.market_data import DataFetchError, EnrichedPosition, MarketData, enrich_portfolio


def test_market_data_model() -> None:
    """Verifica la creación de un objeto MarketData."""
    market_data_item = MarketData(fecha="2026-05-04", ticker="GGAL", precio_cierre=125.0)
    assert market_data_item.ticker == "GGAL"
    assert market_data_item.precio_cierre == 125.0
    assert market_data_item.to_dict()["precio_cierre"] == 125.0


def test_enriched_position_model() -> None:
    """Verifica el modelo de posición enriquecida."""
    position = EnrichedPosition(
        ticker="ALUA",
        cantidad=10,
        tipo_activo="accion",
        precio_promedio=20.0,
    )
    assert position.ticker == "ALUA"
    assert position.cantidad == 10
    assert position.tipo_activo == "accion"


def test_enrich_portfolio_price_valid(monkeypatch) -> None:
    """Verifica que el enriquecimiento calcule un precio válido y un P&L correcto."""

    def fake_yfinance_data(ticker: str):
        return {
            "precio_actual": 150.0,
            "cambio_1d": 1.5,
            "volatilidad_30d": 10.0,
            "volumen_promedio": 300000,
            "fecha_actualizacion": "2026-05-04T12:00:00",
            "fuente": "yfinance",
        }

    monkeypatch.setattr(market_data, "fetch_yfinance_data", fake_yfinance_data)

    positions = [
        {"ticker": "GGAL.BA", "cantidad": 2, "precio_promedio": 100.0, "tipo_activo": "accion"}
    ]
    enriched = enrich_portfolio(positions)

    assert len(enriched) == 1
    assert enriched[0].valor_actual == 300.0
    assert enriched[0].pl == 100.0
    assert enriched[0].fuente == "yfinance"
    assert enriched[0].peso_cartera == 100.0


def test_fetch_yfinance_fallback_on_primary_failure(monkeypatch) -> None:
    """Verifica el fallback cuando falla la fuente principal de yfinance."""

    class FakeTicker:
        def __init__(self, *_args, **_kwargs):
            raise ValueError("Fallo de prueba en yfinance")

    def fake_backup(ticker: str):
        return {
            "precio_actual": 120.0,
            "cambio_1d": 0.5,
            "volatilidad_30d": 8.0,
            "volumen_promedio": 200000,
            "fecha_actualizacion": "2026-05-04T12:00:00",
            "fuente": "yahoo_backup",
        }

    monkeypatch.setattr(market_data.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(market_data, "fetch_yahoo_backup", fake_backup)

    data = market_data.fetch_yfinance_data("GGAL.BA")
    assert data["precio_actual"] == 120.0
    assert data["fuente"] == "yahoo_backup"


def test_timeout_handled_without_crashing(monkeypatch) -> None:
    """Verifica que un timeout no rompa el enriquecimiento de la cartera."""

    class FakeTicker:
        def __init__(self, *_args, **_kwargs):
            raise ValueError("Fallo de prueba en yfinance")

    def raise_timeout(*args, **kwargs):
        raise requests.Timeout("Timeout de prueba")

    monkeypatch.setattr(market_data.yf, "Ticker", FakeTicker)
    monkeypatch.setattr(market_data, "request_with_retry", raise_timeout)

    positions = [
        {"ticker": "GGAL.BA", "cantidad": 5, "precio_promedio": 200.0, "tipo_activo": "accion"}
    ]
    enriched = enrich_portfolio(positions)

    assert len(enriched) == 1
    # Con fallback, valor_actual se calcula como precio_promedio * cantidad = 200 * 5 = 1000
    assert enriched[0].valor_actual == 1000.0
    assert enriched[0].error is not None
    assert "Timeout" in enriched[0].error
    assert enriched[0].peso_cartera == 100.0  # Es la única posición, 100%


def test_enrich_portfolio_output_schema() -> None:
    """Verifica el schema de salida de EnrichedPosition para bono soberano ARG.

    AL30 es interceptado por el early-exit de BONOS_ARG: se usa precio_promedio
    directamente sin llamar a ninguna API.
    """
    positions = [
        {"ticker": "AL30", "cantidad": 1, "precio_promedio": 90.0, "tipo_activo": "bono"}
    ]
    enriched = enrich_portfolio(positions)
    assert isinstance(enriched[0], EnrichedPosition)
    assert enriched[0].ticker == "AL30"
    assert enriched[0].cantidad == 1
    # valor_actual = precio_promedio * cantidad = 90.0 * 1
    assert enriched[0].valor_actual == 90.0
    assert enriched[0].moneda == "ARS"
    assert enriched[0].sector == "Renta Fija"
    assert enriched[0].mercado == "BCBA"
    assert enriched[0].fuente == "manual_bono_arg"
