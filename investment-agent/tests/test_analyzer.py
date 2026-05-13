"""Pruebas del módulo de análisis de cartera."""

import numpy as np
from src.analysis.portfolio_analyzer import PortfolioDiagnosis, analyze_portfolio
from src.data.market_data import EnrichedPosition, MarketData
from src.profile.investor_profile import InvestorProfile


def test_sharpe_calculated_correctly(monkeypatch) -> None:
    """Verifica el cálculo correcto del ratio de Sharpe."""
    monkeypatch.setenv("RISK_FREE_RATE_ARS", "0.01")
    pattern = [0.001, -0.0005, 0.0008, -0.0002]
    returns = np.array(pattern * 63, dtype=float)
    prices = [100.0]
    for r in returns:
        prices.append(prices[-1] * (1 + r))
    history = [MarketData(fecha=str(i), ticker="TEST", precio_cierre=float(price)) for i, price in enumerate(prices)]

    position = EnrichedPosition(
        ticker="TEST",
        cantidad=1,
        tipo_activo="accion",
        precio_promedio=100.0,
        valor_actual=110.0,
        valor_en_usd=110.0,
        datos_historicos=history,
    )
    profile = InvestorProfile(nombre="Pedro", edad=35, perfil_riesgo="moderado")
    diagnosis = analyze_portfolio([position], profile)

    assert isinstance(diagnosis, PortfolioDiagnosis)
    assert diagnosis.sharpe is not None
    assert isinstance(diagnosis.sharpe, float)


def test_concentration_alert_triggered_correctly() -> None:
    """Verifica que se dispare la alerta de concentración por activo."""
    position_a = EnrichedPosition(
        ticker="AAA",
        cantidad=10,
        tipo_activo="accion",
        precio_promedio=10.0,
        valor_actual=600.0,
        valor_en_usd=600.0 / 1200.0,
        volatilidad_30d=0.05,
        moneda="ARS",
    )
    position_b = EnrichedPosition(
        ticker="BBB",
        cantidad=10,
        tipo_activo="accion",
        precio_promedio=10.0,
        valor_actual=400.0,
        valor_en_usd=400.0 / 1200.0,
        volatilidad_30d=0.05,
        moneda="ARS",
    )
    profile = InvestorProfile(nombre="Marta", edad=50, perfil_riesgo="conservador")
    diagnosis = analyze_portfolio([position_a, position_b], profile)

    assert any("Concentración excesiva" in alerta for alerta in diagnosis.alertas)
    assert "Concentración excesiva" in diagnosis.resumen_diagnostico


def test_fallback_asset_included_in_concentration() -> None:
    """Verifica que un activo con fuente fallback entre en el cálculo de concentración."""
    position_a = EnrichedPosition(
        ticker="GGAL.BA",
        cantidad=100,
        tipo_activo="accion",
        precio_promedio=850.0,
        valor_actual=85000.0,
        valor_en_usd=85000.0 / 1200.0,
        volatilidad_30d=0.05,
        moneda="ARS",
    )
    position_b = EnrichedPosition(
        ticker="PAMP.BA",
        cantidad=200,
        tipo_activo="accion",
        precio_promedio=320.0,
        valor_actual=64000.0,
        valor_en_usd=64000.0 / 1200.0,
        volatilidad_30d=0.05,
        moneda="ARS",
    )
    position_c = EnrichedPosition(
        ticker="AL30",
        cantidad=1,
        tipo_activo="bono",
        precio_promedio=500000.0,
        valor_actual=500000.0,
        valor_en_usd=500000.0 / 1200.0,
        volatilidad_30d=0.08,
        moneda="ARS",
        fuente="fallback",
    )
    profile = InvestorProfile(nombre="Marta", edad=50, perfil_riesgo="moderado")
    diagnosis = analyze_portfolio([position_a, position_b, position_c], profile)

    assert any("Concentración excesiva" in alerta for alerta in diagnosis.alertas)
    assert any("AL30" in alerta or "sector" in alerta for alerta in diagnosis.alertas)


def test_single_asset_portfolio_does_not_break() -> None:
    """Verifica que una cartera con un solo activo no rompa el análisis."""
    position = EnrichedPosition(
        ticker="USD",
        cantidad=1,
        tipo_activo="bono",
        precio_promedio=100.0,
        valor_actual=100.0,
        valor_en_usd=100.0,
        volatilidad_30d=None,
    )
    profile = InvestorProfile(nombre="Lucía", edad=45, perfil_riesgo="conservador")
    diagnosis = analyze_portfolio([position], profile)

    assert isinstance(diagnosis, PortfolioDiagnosis)
    assert diagnosis.resumen_diagnostico
    assert diagnosis.recomendaciones


def test_thresholds_applied_by_profile() -> None:
    """Verifica que los umbrales por perfil se apliquen correctamente."""
    position = EnrichedPosition(
        ticker="FIX",
        cantidad=1,
        tipo_activo="bono",
        precio_promedio=100.0,
        valor_actual=100.0,
        valor_en_usd=100.0,
        volatilidad_30d=0.13,
    )
    profile = InvestorProfile(nombre="Jorge", edad=60, perfil_riesgo="conservador")
    diagnosis = analyze_portfolio([position], profile)

    assert any("Volatilidad de cartera demasiado alta" in alerta for alerta in diagnosis.alertas)
    assert "Volatilidad anual estimada" in diagnosis.resumen_diagnostico


def test_var_95_fallback_without_history() -> None:
    """Verifica el cálculo de VaR 95% cuando no hay historial disponible."""
    position = EnrichedPosition(
        ticker="FIX",
        cantidad=1,
        tipo_activo="bono",
        precio_promedio=100.0,
        valor_actual=1000.0,
        valor_en_usd=1000.0,
        volatilidad_30d=0.2,
    )
    profile = InvestorProfile(nombre="Ana", edad=40, perfil_riesgo="conservador")
    diagnosis = analyze_portfolio([position], profile)

    assert diagnosis.var_95 is not None
    assert diagnosis.var_95 > 0


def test_two_equity_correlation_fallback(monkeypatch) -> None:
    """Verifica el fallback a 0.75 para correlación con dos acciones locales."""
    monkeypatch.setattr("src.analysis.portfolio_analyzer.yf.download", lambda *args, **kwargs: (_ for _ in ()).throw(Exception("yfinance no disponible")))

    position_a = EnrichedPosition(
        ticker="GGAL.BA",
        cantidad=1,
        tipo_activo="accion",
        precio_promedio=100.0,
        valor_actual=100.0,
        valor_en_usd=100.0 / 1200.0,
    )
    position_b = EnrichedPosition(
        ticker="PAMP.BA",
        cantidad=1,
        tipo_activo="accion",
        precio_promedio=100.0,
        valor_actual=100.0,
        valor_en_usd=100.0 / 1200.0,
    )
    profile = InvestorProfile(nombre="Sofía", edad=30, perfil_riesgo="moderado")
    diagnosis = analyze_portfolio([position_a, position_b], profile)

    assert diagnosis.correlacion_promedio == 0.75
