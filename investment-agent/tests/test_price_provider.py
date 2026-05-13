"""Pruebas del módulo PriceProvider."""

import requests
import pytest
from src.data.price_provider import PriceProvider


def test_rava_returns_float_or_none(monkeypatch):
    """Cuando Rava responde correctamente, retorna float."""
    def fake_get(url, **kwargs):
        class R:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return {"ul": 1250.0}
        return R()
    monkeypatch.setattr(requests, "get", fake_get)
    provider = PriceProvider()
    precio = provider._get_rava_price("GGAL")
    assert isinstance(precio, float)
    assert precio == 1250.0


def test_twelve_data_returns_float_or_none(monkeypatch):
    """Cuando Twelve Data responde correctamente, retorna float."""
    def fake_get(url, **kwargs):
        class R:
            def raise_for_status(self): pass
            def json(self): return {"price": "182.34"}
        return R()
    monkeypatch.setattr(requests, "get", fake_get)
    provider = PriceProvider(api_key="test-key")
    precio = provider._get_twelve_data_price("AAPL")
    assert isinstance(precio, float)
    assert abs(precio - 182.34) < 0.01


def test_es_valido_rechaza_precio_anomalo():
    provider = PriceProvider()
    assert not provider._es_valido(0.0)
    assert not provider._es_valido(-5.0)
    assert not provider._es_valido(float("nan"))


def test_es_valido_acepta_precio_normal():
    provider = PriceProvider()
    assert provider._es_valido(150.0)
    assert provider._es_valido(0.01)


def test_fallback_a_usuario_cuando_todo_falla(monkeypatch):
    """Cuando todas las fuentes fallan, get_price devuelve (None, 'sin_datos', 'baja')."""
    def fake_get(*args, **kwargs):
        raise requests.ConnectionError("test")
    monkeypatch.setattr(requests, "get", fake_get)
    # GGAL.BA es .BA — no tiene fallback yfinance en el provider (solo USD lo tiene)
    provider = PriceProvider(api_key="test-key")
    precio, fuente, confianza = provider.get_price("GGAL.BA")
    assert precio is None
    assert fuente == "sin_datos"
    assert confianza == "baja"


def test_bono_arg_usa_rava_si_disponible(monkeypatch):
    """Para un bono ARG, get_price busca en Rava y devuelve precio si disponible."""
    def fake_get(url, **kwargs):
        class R:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return {"ul": 35.5}
        return R()
    monkeypatch.setattr(requests, "get", fake_get)
    provider = PriceProvider()
    precio, fuente, confianza = provider.get_price("GD35")
    assert isinstance(precio, float)
    assert precio == 35.5
    assert fuente == "rava"
    assert confianza == "alta"


def test_bono_arg_fallback_si_rava_falla(monkeypatch):
    """Para un bono ARG, si Rava falla get_price devuelve (None, 'sin_datos', 'baja')."""
    def fake_get(*args, **kwargs):
        raise requests.ConnectionError("test")
    monkeypatch.setattr(requests, "get", fake_get)
    provider = PriceProvider()
    precio, fuente, confianza = provider.get_price("GD35")
    assert precio is None
    assert fuente == "sin_datos"
    assert confianza == "baja"


def test_cache_evita_llamadas_duplicadas(monkeypatch):
    """La segunda llamada para el mismo ticker no hace un request HTTP adicional."""
    call_count = [0]
    def fake_get(url, **kwargs):
        call_count[0] += 1
        class R:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return {"ul": 100.0}
        return R()
    monkeypatch.setattr(requests, "get", fake_get)
    provider = PriceProvider()
    provider.get_price("GGAL.BA")
    provider.get_price("GGAL.BA")
    assert call_count[0] == 1


def test_rava_price_ok(monkeypatch):
    """_get_rava_price retorna el precio del campo 'ul'."""
    def fake_get(url, **kwargs):
        class R:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return {"ul": 45.60, "of": 46.0, "bi": 45.5}
        return R()
    monkeypatch.setattr(requests, "get", fake_get)
    provider = PriceProvider()
    precio = provider._get_rava_price("GD35D")
    assert isinstance(precio, float)
    assert abs(precio - 45.60) < 0.01


def test_rava_price_fail(monkeypatch):
    """_get_rava_price retorna None cuando hay un timeout."""
    def fake_get(url, **kwargs):
        raise requests.Timeout("timeout")
    monkeypatch.setattr(requests, "get", fake_get)
    provider = PriceProvider()
    precio = provider._get_rava_price("GGAL")
    assert precio is None


def test_brk_prueba_variante_slash(monkeypatch):
    """_get_twelve_data_price prueba 'BRK/B' cuando 'BRK-B' falla."""
    llamadas = []
    def fake_get(url, params=None, **kwargs):
        sym = params.get("symbol", "")
        llamadas.append(sym)
        class R:
            def raise_for_status(self): pass
            def json(self_inner):
                if sym == "BRK/B":
                    return {"price": "420.00"}
                return {}  # BRK-B devuelve sin precio
        return R()
    monkeypatch.setattr(requests, "get", fake_get)
    provider = PriceProvider(api_key="test-key")
    precio = provider._get_twelve_data_price("BRK-B")
    assert "BRK-B" in llamadas
    assert "BRK/B" in llamadas
    assert isinstance(precio, float)
    assert abs(precio - 420.0) < 0.01


def test_intc_excluido_de_td(monkeypatch):
    """INTC no debe consultar Twelve Data porque tiene precio incorrecto allí."""
    td_llamado = [False]
    original_td = PriceProvider._get_twelve_data_price
    def spy_td(self, ticker):
        td_llamado[0] = True
        return original_td(self, ticker)
    monkeypatch.setattr(PriceProvider, "_get_twelve_data_price", spy_td)
    monkeypatch.setattr(PriceProvider, "_get_yfinance_price", lambda self, t: None)

    def fake_get(*args, **kwargs):
        raise requests.ConnectionError("test")
    monkeypatch.setattr(requests, "get", fake_get)

    provider = PriceProvider(api_key="test-key")
    precio, fuente, confianza = provider.get_price("INTC")
    assert not td_llamado[0], "Twelve Data NO debe consultarse para INTC"
    assert precio is None
    assert fuente == "sin_datos"


def test_fd_price_ok(monkeypatch):
    """_get_fd_price parsea correctamente {"snapshot": {"price": 290.91}}."""
    def fake_get(url, params=None, **kwargs):
        class R:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return {"snapshot": {"price": 290.91, "day_change": 3.4}}
        return R()
    monkeypatch.setattr(requests, "get", fake_get)
    provider = PriceProvider(fd_api_key="test-fd-key")
    precio = provider._get_fd_price("AAPL")
    assert isinstance(precio, float)
    assert abs(precio - 290.91) < 0.01


def test_fd_price_fail_sin_key(monkeypatch):
    """_get_fd_price retorna None sin llamar a requests cuando no hay FD key."""
    llamado = [False]
    def fake_get(*args, **kwargs):
        llamado[0] = True
        raise AssertionError("No debería llamar a requests sin API key")
    monkeypatch.setattr(requests, "get", fake_get)
    provider = PriceProvider(fd_api_key="")
    precio = provider._get_fd_price("AAPL")
    assert precio is None
    assert not llamado[0]


def test_fd_history_ok(monkeypatch):
    """_get_fd_history parsea {"prices": [...]} y retorna DataFrame con columna Close."""
    def fake_get(url, params=None, **kwargs):
        class R:
            status_code = 200
            def raise_for_status(self): pass
            def json(self):
                return {"prices": [
                    {"time": "2024-01-02", "close": 150.0, "open": 148.0, "high": 152.0, "low": 147.0},
                    {"time": "2024-01-03", "close": 155.0, "open": 150.0, "high": 157.0, "low": 149.0},
                ]}
        return R()
    monkeypatch.setattr(requests, "get", fake_get)
    provider = PriceProvider(fd_api_key="test-fd-key")
    df = provider._get_fd_history("AAPL", dias=30)
    assert not df.empty
    assert "Close" in df.columns
    assert len(df) == 2
    assert abs(df["Close"].iloc[0] - 150.0) < 0.01


def test_fd_es_fuente_primaria(monkeypatch):
    """Cuando FD retorna precio válido para un ticker USD, Twelve Data NO se consulta."""
    td_llamado = [False]
    original_td = PriceProvider._get_twelve_data_price
    def spy_td(self, ticker):
        td_llamado[0] = True
        return original_td(self, ticker)
    monkeypatch.setattr(PriceProvider, "_get_twelve_data_price", spy_td)

    def fake_get(url, params=None, **kwargs):
        class R:
            status_code = 200
            def raise_for_status(self): pass
            def json(self): return {"snapshot": {"price": 182.50}}
        return R()
    monkeypatch.setattr(requests, "get", fake_get)

    provider = PriceProvider(api_key="td-key", fd_api_key="fd-key")
    precio, fuente, confianza = provider.get_price("AAPL")
    assert fuente == "financial_datasets"
    assert abs(precio - 182.50) < 0.01
    assert not td_llamado[0], "Twelve Data NO debe consultarse cuando FD tiene precio"


def test_yfinance_fallback_cuando_fd_y_td_fallan(monkeypatch):
    """Cuando FD y TD fallan para un ticker USD, se usa yfinance con confianza='media'."""
    def fake_get(*args, **kwargs):
        raise requests.ConnectionError("test")
    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(PriceProvider, "_get_yfinance_price", lambda self, t: 21.35)

    provider = PriceProvider(api_key="td-key", fd_api_key="fd-key")
    precio, fuente, confianza = provider.get_price("INTC")
    assert isinstance(precio, float)
    assert abs(precio - 21.35) < 0.01
    assert fuente == "yfinance"
    assert confianza == "media"
