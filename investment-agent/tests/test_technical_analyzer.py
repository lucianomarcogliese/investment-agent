"""Tests para el módulo de análisis técnico."""

import pytest
from src.analysis.technical_analyzer import (
    analyze_ticker_technical,
    analyze_ticker_multitimeframe,
    _classify_rsi_zone,
    _classify_momentum,
    _signal_from_score,
    _conviction_from_score,
    _calculate_macd,
    _calculate_bollinger,
    _calculate_atr,
    _calculate_support_resistance,
    _apply_advanced_adjustments,
    _calcular_fibonacci,
    _calcular_soportes_resistencias,
    _calcular_entrada_profesional,
)
from src.data.market_data import EnrichedPosition


def test_rsi_zone_classification() -> None:
    """Verifica la clasificación de zonas RSI."""
    assert _classify_rsi_zone(None) == "neutral"
    assert _classify_rsi_zone(25) == "sobrevendido"
    assert _classify_rsi_zone(50) == "neutral"
    assert _classify_rsi_zone(75) == "sobrecomprado"


def test_momentum_classification() -> None:
    """Verifica la clasificación de momentum."""
    assert _classify_momentum(None) == "neutral"
    assert _classify_momentum(15) == "fuerte_alcista"
    assert _classify_momentum(5) == "alcista"
    assert _classify_momentum(1) == "neutral"
    assert _classify_momentum(-5) == "bajista"
    assert _classify_momentum(-15) == "fuerte_bajista"


def test_signal_from_score() -> None:
    """Verifica la determinación de señal desde score."""
    assert _signal_from_score(80) == "COMPRAR"
    assert _signal_from_score(60) == "MANTENER"
    assert _signal_from_score(40) == "REDUCIR"
    assert _signal_from_score(15) == "VENDER"


def test_conviction_from_score() -> None:
    """Verifica la determinación de convicción desde score."""
    assert _conviction_from_score(90) == "alta"
    assert _conviction_from_score(10) == "alta"
    assert _conviction_from_score(70) == "media"
    assert _conviction_from_score(50) == "baja"


def test_analyze_bullish_position() -> None:
    """Test de posición claramente alcista."""
    position = EnrichedPosition(
        ticker="SPY",
        cantidad=10,
        tipo_activo="etf",
        valor_actual=500.0,
        rsi_14=65.0,  # Neutral-alto pero no sobrecomprado
        ma_20=480.0,  # Precio está sobre MA20
        ma_50=470.0,  # Precio está sobre MA50
        precio_52w_max=520.0,
        precio_52w_min=300.0,
        retorno_1m=8.0,  # Positivo
        retorno_3m=12.0,  # Positivo
        retorno_6m=15.0,  # Positivo
        volumen_relativo=1.8,  # Alto
        historico_1m=[450, 455, 460, 465, 470, 475, 480, 485, 490, 495, 500] * 3,
        historico_3m=[],
        historico_6m=[],
    )
    
    result = analyze_ticker_technical(position)
    
    assert result["señal"] in {"COMPRAR", "MANTENER"}
    assert result["score_tecnico"] > 65
    assert result["tendencia"] == "alcista"
    assert result["esta_sobre_ma20"] is True
    assert result["esta_sobre_ma50"] is True
    assert result["rsi_zona"] == "neutral"
    assert result["volumen_confirmacion"] is True
    assert result["momentum_1m"] == "alcista"
    assert result["stop_loss_sugerido"] is not None
    assert result["target_price_sugerido"] is not None
    assert result["stop_loss_sugerido"] < position.valor_actual


def test_analyze_bearish_position() -> None:
    """Test de posición claramente bajista."""
    position = EnrichedPosition(
        ticker="GGAL.BA",
        cantidad=100,
        tipo_activo="accion",
        valor_actual=800.0,
        rsi_14=20.0,  # Sobrevendido (pero es alcista técnicamente)
        ma_20=850.0,  # Precio está BAJO MA20
        ma_50=900.0,  # Precio está BAJO MA50
        precio_52w_max=1200.0,
        precio_52w_min=600.0,
        retorno_1m=-12.0,  # Negativo
        retorno_3m=-20.0,  # Negativo
        retorno_6m=-15.0,  # Negativo
        volumen_relativo=0.6,  # Bajo
        historico_1m=[1000, 980, 960, 940, 920, 900, 880, 860, 840, 820, 800] * 3,
        historico_3m=[],
        historico_6m=[],
    )
    
    result = analyze_ticker_technical(position)
    
    # RSI sobrevendido suma puntos, pero tendencias negativas dominan
    assert result["tendencia"] == "bajista"
    assert result["esta_sobre_ma20"] is False
    assert result["esta_sobre_ma50"] is False
    assert result["momentum_1m"] == "fuerte_bajista"
    assert result["momentum_3m"] == "fuerte_bajista"
    assert result["resumen_tecnico"] != ""


def test_analyze_neutral_position() -> None:
    """Test de posición neutra/lateral."""
    position = EnrichedPosition(
        ticker="BOND",
        cantidad=1,
        tipo_activo="bono",
        valor_actual=100.0,
        rsi_14=50.0,  # Neutral
        ma_20=100.0,
        ma_50=100.0,
        precio_52w_max=150.0,  # Más alejado del precio actual
        precio_52w_min=50.0,
        retorno_1m=None,  # Sin información
        retorno_3m=None,  # Sin información
        retorno_6m=None,  # Sin información
        volumen_relativo=1.0,
        historico_1m=[100.0] * 30,
        historico_3m=[],
        historico_6m=[],
    )
    
    result = analyze_ticker_technical(position)
    
    assert result["señal"] in {"COMPRAR", "MANTENER"}
    assert result["tendencia"] == "lateral"
    assert result["rsi_zona"] == "neutral"
    assert 50 <= result["score_tecnico"] <= 80  # Score neutral/moderadamente positivo


def test_missing_data_handling() -> None:
    """Test que maneja datos faltantes sin crashes."""
    position = EnrichedPosition(
        ticker="UNKNOWN",
        cantidad=10,
        tipo_activo="accion",
        valor_actual=50.0,
        rsi_14=None,
        ma_20=None,
        ma_50=None,
        precio_52w_max=None,
        precio_52w_min=None,
        retorno_1m=None,
        retorno_3m=None,
        retorno_6m=None,
        volumen_relativo=None,
        historico_1m=[],
        historico_3m=[],
        historico_6m=[],
    )
    
    result = analyze_ticker_technical(position)
    
    # Debe retornar sin crashes
    assert "señal" in result
    assert "score_tecnico" in result
    assert result["score_tecnico"] == 50.0  # Score neutral por defecto
    assert result["rsi_zona"] == "neutral"


def test_stop_loss_calculation_equity() -> None:
    """Test que stop loss es 8% para acciones."""
    position = EnrichedPosition(
        ticker="STOCK",
        cantidad=10,
        tipo_activo="accion",
        valor_actual=100.0,
        rsi_14=50.0,
        ma_20=100.0,
        ma_50=100.0,
        precio_52w_max=110.0,
        precio_52w_min=90.0,
        retorno_1m=0.0,
        retorno_3m=0.0,
        retorno_6m=0.0,
        volumen_relativo=1.0,
        historico_1m=[100.0] * 20,
        historico_3m=[],
        historico_6m=[],
    )
    
    result = analyze_ticker_technical(position)
    
    expected_stop_loss = 100.0 * 0.92  # 8% debajo
    assert result["stop_loss_sugerido"] == pytest.approx(expected_stop_loss, rel=0.01)


def test_stop_loss_calculation_bond() -> None:
    """Sin historico_6m, stop loss usa fallback simple (8%)."""
    position = EnrichedPosition(
        ticker="BOND",
        cantidad=1,
        tipo_activo="bono",
        valor_actual=100.0,
        rsi_14=50.0,
        ma_20=100.0,
        ma_50=100.0,
        precio_52w_max=110.0,
        precio_52w_min=90.0,
        retorno_1m=0.0,
        retorno_3m=0.0,
        retorno_6m=0.0,
        volumen_relativo=1.0,
        historico_1m=[100.0] * 20,
        historico_3m=[],
        historico_6m=[],
    )

    result = analyze_ticker_technical(position)

    expected_stop_loss = 100.0 * 0.92  # fallback simple 8%
    assert result["stop_loss_sugerido"] == pytest.approx(expected_stop_loss, rel=0.01)


def test_target_price_calculation() -> None:
    """Sin historico_6m, target usa fallback simple (precio_actual * 1.15)."""
    position = EnrichedPosition(
        ticker="STOCK",
        cantidad=10,
        tipo_activo="accion",
        valor_actual=100.0,
        rsi_14=50.0,
        ma_20=100.0,
        ma_50=100.0,
        precio_52w_max=110.0,
        precio_52w_min=90.0,
        retorno_1m=0.0,
        retorno_3m=0.0,
        retorno_6m=0.0,
        volumen_relativo=1.0,
        historico_1m=[100.0] * 20,
        historico_3m=[],
        historico_6m=[],
    )

    result = analyze_ticker_technical(position)

    expected_target = 100.0 * 1.15  # fallback simple
    assert result["target_price_sugerido"] == pytest.approx(expected_target, rel=0.01)


def test_resumen_tecnico_generation() -> None:
    """Test que resumen técnico se genera correctamente."""
    position = EnrichedPosition(
        ticker="SPY",
        cantidad=10,
        tipo_activo="etf",
        valor_actual=500.0,
        rsi_14=65.0,
        ma_20=480.0,
        ma_50=470.0,
        precio_52w_max=520.0,
        precio_52w_min=300.0,
        retorno_1m=8.0,
        retorno_3m=12.0,
        retorno_6m=15.0,
        volumen_relativo=1.8,
        historico_1m=[450, 455, 460, 465, 470, 475, 480, 485, 490, 495, 500] * 3,
        historico_3m=[],
        historico_6m=[],
    )
    
    result = analyze_ticker_technical(position)
    
    assert len(result["resumen_tecnico"]) > 10
    assert "Señal" in result["resumen_tecnico"] or "Posición" in result["resumen_tecnico"]
    assert isinstance(result["resumen_tecnico"], str)


# ---------------------------------------------------------------------------
# Fixture base
# ---------------------------------------------------------------------------

@pytest.fixture
def base_position() -> EnrichedPosition:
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
        historico_3m=[120.0 + i * 0.5 for i in range(60)],
        historico_6m=[],
    )


# ---------------------------------------------------------------------------
# Tests nuevos
# ---------------------------------------------------------------------------

def test_base_fixture_valid(base_position: EnrichedPosition) -> None:
    """analyze_ticker_technical no crashea con posición estándar y señal es válida."""
    result = analyze_ticker_technical(base_position)
    assert result["señal"] in {"COMPRAR", "MANTENER", "REDUCIR", "VENDER"}
    assert 0 <= result["score_tecnico"] <= 100


def test_calculate_macd_insufficient_data() -> None:
    """MACD retorna todos None con menos de 35 precios."""
    result = _calculate_macd([100.0] * 10)
    assert result["macd_linea"] is None
    assert result["macd_señal"] is None
    assert result["macd_histograma"] is None


def test_calculate_macd_sufficient_data() -> None:
    """MACD retorna floats con serie suficiente (40 precios)."""
    prices = [100.0 + i * 0.1 for i in range(40)]
    result = _calculate_macd(prices)
    assert isinstance(result["macd_linea"], float)
    assert isinstance(result["macd_señal"], float)
    assert isinstance(result["macd_histograma"], float)


def test_calculate_bollinger_insufficient_data() -> None:
    """Bollinger retorna todos None con menos de 20 precios."""
    result = _calculate_bollinger([100.0] * 5, 100.0)
    assert result["bb_superior"] is None
    assert result["bb_posicion"] is None


def test_calculate_bollinger_with_data() -> None:
    """bb_posicion está en [0, 1] con datos suficientes."""
    prices = [100.0 + i * 0.2 for i in range(25)]
    result = _calculate_bollinger(prices, prices[-1])
    assert result["bb_posicion"] is not None
    assert 0.0 <= result["bb_posicion"] <= 1.0


def test_calculate_atr_insufficient_data() -> None:
    """ATR retorna None con menos de 15 precios."""
    result = _calculate_atr([100.0] * 5, 100.0)
    assert result["atr_14"] is None
    assert result["atr_pct"] is None


def test_calculate_atr_with_data() -> None:
    """ATR retorna valor positivo con datos suficientes."""
    prices = [100.0 + (i % 3) * 2.0 for i in range(20)]
    result = _calculate_atr(prices, 100.0)
    assert result["atr_14"] is not None
    assert result["atr_14"] >= 0


def test_apply_advanced_adjustments_macd_alcista() -> None:
    """macd_cruce_alcista=True agrega 10 puntos al score base."""
    macd = {"macd_cruce_alcista": True, "macd_cruce_bajista": False}
    bb = {"bb_posicion": 0.5, "bb_compresion": False}
    result = _apply_advanced_adjustments(50.0, macd, bb, None, None)
    assert result == pytest.approx(60.0)


def test_calculate_support_resistance_empty() -> None:
    """Lista vacía retorna (None, None)."""
    soporte, resistencia = _calculate_support_resistance([])
    assert soporte is None
    assert resistencia is None


# ---------------------------------------------------------------------------
# Tests: _calcular_fibonacci, _calcular_soportes_resistencias, _calcular_entrada_profesional
# ---------------------------------------------------------------------------

def test_fibonacci_niveles_correctos() -> None:
    """Historico [0..100], precio_actual=50 → fib_382≈38.2, fib_618≈61.8, fib_500==50.0."""
    historico = list(range(101))  # 0..100
    result = _calcular_fibonacci(historico, 50.0)
    assert result["niveles"]["fib_382"] == pytest.approx(38.2, abs=0.01)
    assert result["niveles"]["fib_618"] == pytest.approx(61.8, abs=0.01)
    assert result["niveles"]["fib_500"] == pytest.approx(50.0, abs=0.01)
    assert result["soporte_fib"] is not None
    assert result["soporte_fib"] < 50.0
    assert result["resistencia_fib"] is not None
    assert result["resistencia_fib"] > 50.0


def test_soporte_resistencia_detectados() -> None:
    """Histórico con zig-zag: soportes < precio_actual, resistencias > precio_actual."""
    import math
    historico = [50.0 + 20.0 * math.sin(i * 0.4) for i in range(80)]
    precio_actual = 50.0
    result = _calcular_soportes_resistencias(historico, precio_actual)
    assert len(result["soportes"]) > 0
    assert len(result["resistencias"]) > 0
    for s in result["soportes"]:
        assert s < precio_actual
    for r in result["resistencias"]:
        assert r > precio_actual


def test_entrada_usa_soporte_real_si_disponible() -> None:
    """Histórico con mínimo local bajo precio_actual → precio_entrada_sugerido < precio_actual."""
    import math
    historico = [50.0 + 20.0 * math.sin(i * 0.4) for i in range(80)]
    precio_actual = 50.0
    result = _calcular_entrada_profesional(precio_actual, historico, None, None, None)
    assert result["precio_entrada_sugerido"] is not None
    # Debe haber detectado al menos un soporte o nivel fibonacci bajo el precio
    tiene_soporte = bool(result["soportes_detectados"]) or result["nivel_soporte_fib"] is not None
    assert tiene_soporte
    assert result["precio_entrada_sugerido"] < precio_actual


def test_rr_ratio_calculado_correctamente() -> None:
    """Historico plano → cae en fallback stop=92%, target=entrada+riesgo*2.5, rr_ratio=2.5."""
    historico = [100.0] * 50  # plano, sin picos detectables
    precio_actual = 100.0
    result = _calcular_entrada_profesional(precio_actual, historico, None, None, None)
    assert result["stop_loss_sugerido"] == pytest.approx(precio_actual * 0.92, abs=0.1)
    riesgo = result["precio_entrada_sugerido"] - result["stop_loss_sugerido"]
    expected_target = result["precio_entrada_sugerido"] + riesgo * 2.5
    assert result["target_price_sugerido"] == pytest.approx(expected_target, abs=0.1)
    assert result["rr_ratio"] == pytest.approx(2.5, abs=0.01)


def test_sin_historico_usa_metodo_simple() -> None:
    """historico_6m=[] → metodo_entrada=='simple', stop==precio_actual*0.92."""
    precio_actual = 150.0
    result = _calcular_entrada_profesional(precio_actual, [], None, None, None)
    assert result["metodo_entrada"] == "simple"
    assert result["stop_loss_sugerido"] == round(precio_actual * 0.92, 2)
    assert result["precio_entrada_sugerido"] == precio_actual


# ---------------------------------------------------------------------------
# Tests: analyze_ticker_multitimeframe
# ---------------------------------------------------------------------------

def test_multitf_returns_valid_structure(base_position: EnrichedPosition) -> None:
    """analyze_ticker_multitimeframe retorna dict con todas las claves requeridas."""
    result = analyze_ticker_multitimeframe(base_position, horizonte_meses=12)
    required = {
        "señal_cp", "señal_mp", "señal_lp", "señal_combinada", "score_combinado",
        "peso_cp", "peso_mp", "peso_lp", "conviction_multitf", "sobre_ma200_semanal",
    }
    assert required <= result.keys()


def test_multitf_señal_combinada_valida(base_position: EnrichedPosition) -> None:
    """señal_combinada siempre es una de las 4 señales válidas."""
    result = analyze_ticker_multitimeframe(base_position, horizonte_meses=24)
    assert result["señal_combinada"] in {"COMPRAR", "MANTENER", "REDUCIR", "VENDER"}


def test_multitf_horizonte_corto_pondera_cp(base_position: EnrichedPosition) -> None:
    """horizonte=6 → peso_cp=0.7."""
    result = analyze_ticker_multitimeframe(base_position, horizonte_meses=6)
    assert result["peso_cp"] == pytest.approx(0.7)


def test_multitf_horizonte_largo_pondera_lp(base_position: EnrichedPosition) -> None:
    """horizonte=48 → peso_lp=0.5."""
    result = analyze_ticker_multitimeframe(base_position, horizonte_meses=48)
    assert result["peso_lp"] == pytest.approx(0.5)


def test_multitf_sobre_ma200_mejora_score_lp() -> None:
    """Precio por encima de MA200 semanal → score_lp > 50."""
    pos = EnrichedPosition(
        ticker="TEST",
        cantidad=1,
        tipo_activo="accion",
        valor_actual=120.0,
        ma_200_semanal=100.0,
        historico_1m=[],
        historico_3m=[],
        historico_6m=[],
    )
    result = analyze_ticker_multitimeframe(pos, horizonte_meses=24)
    assert result["score_lp"] > 50
