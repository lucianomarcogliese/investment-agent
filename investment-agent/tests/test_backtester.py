"""Tests para el módulo Backtester."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.analysis.backtester import Backtester


def _make_backtester(prices: list[float]) -> Backtester:
    """Crea un Backtester con datos sintéticos sin llamar a yfinance."""
    bt = Backtester("TEST", "2022-01-01", "2024-01-01")
    idx = pd.date_range("2022-01-01", periods=len(prices), freq="D")
    bt.data = pd.DataFrame({"Close": prices}, index=idx)
    return bt


def _zigzag(n: int = 200, amplitude: float = 20.0, base: float = 100.0) -> list[float]:
    """Serie oscilante que genera cruces de medias y señales RSI."""
    import math
    return [base + amplitude * math.sin(i * 0.15) for i in range(n)]


# ---------------------------------------------------------------------------
# test 1
# ---------------------------------------------------------------------------

def test_ma_crossover_genera_trades() -> None:
    """Serie con cruces claros genera al menos 1 trade con MA Crossover."""
    # Fase bajista (signal → -1), alcista (crossover +2 → compra),
    # bajista (crossover -2 → venta): garantiza al menos 1 trade completo.
    prices = (
        [100.0 - i * 1.5 for i in range(50)]   # baja: fast < slow → signal=-1
        + [25.0 + i * 2.0 for i in range(80)]  # sube: fast cruza sobre slow → crossover=2
        + [185.0 - i * 2.0 for i in range(70)] # baja: fast cruza bajo slow → crossover=-2
    )
    bt = _make_backtester(prices)
    result = bt.run_strategy("ma_crossover", {"ma_fast": 10, "ma_slow": 30})
    assert "error" not in result
    assert result["total_trades"] >= 1


# ---------------------------------------------------------------------------
# test 2
# ---------------------------------------------------------------------------

def test_rsi_strategy_genera_trades() -> None:
    """Serie oscilante genera al menos 1 trade con la estrategia RSI."""
    prices = _zigzag(300, amplitude=25.0)
    bt = _make_backtester(prices)
    result = bt.run_strategy("rsi_divergence", {"rsi_period": 14, "oversold": 35, "overbought": 65})
    assert "error" not in result
    assert result["total_trades"] >= 1


# ---------------------------------------------------------------------------
# test 3
# ---------------------------------------------------------------------------

def test_calcular_metricas_win_rate_correcto() -> None:
    """3 ganadores / 1 perdedor → win_rate == 75.0."""
    trades = [
        {"entry_date": "2022-01-01", "exit_date": "2022-01-10",
         "entry_price": 100.0, "exit_price": 110.0, "pl_pct": 10.0, "ganador": True},
        {"entry_date": "2022-02-01", "exit_date": "2022-02-10",
         "entry_price": 100.0, "exit_price": 105.0, "pl_pct": 5.0, "ganador": True},
        {"entry_date": "2022-03-01", "exit_date": "2022-03-10",
         "entry_price": 100.0, "exit_price": 108.0, "pl_pct": 8.0, "ganador": True},
        {"entry_date": "2022-04-01", "exit_date": "2022-04-10",
         "entry_price": 100.0, "exit_price": 94.0, "pl_pct": -6.0, "ganador": False},
    ]
    bt = _make_backtester([100.0] * 10)
    result = bt._calcular_metricas(trades, bt.data)
    assert result["win_rate"] == 75.0


# ---------------------------------------------------------------------------
# test 4
# ---------------------------------------------------------------------------

def test_calcular_metricas_max_drawdown() -> None:
    """Equity [100 → 120 → 80] implica drawdown de (120-80)/120 ≈ 33.3%."""
    # pl_pct que reproduce esa equity: +20% luego -33.33...%
    trades = [
        {"entry_date": "d1", "exit_date": "d2",
         "entry_price": 100.0, "exit_price": 120.0, "pl_pct": 20.0, "ganador": True},
        {"entry_date": "d3", "exit_date": "d4",
         "entry_price": 120.0, "exit_price": 80.0,
         "pl_pct": -100 * (120 - 80) / 120, "ganador": False},
    ]
    bt = _make_backtester([100.0] * 10)
    result = bt._calcular_metricas(trades, bt.data)
    assert result["max_drawdown"] == pytest.approx(33.3, abs=0.2)


# ---------------------------------------------------------------------------
# test 5
# ---------------------------------------------------------------------------

def test_equity_curve_longitud_correcta() -> None:
    """N trades → equity_curve tiene N+1 elementos (capital inicial + 1 por trade)."""
    trades = [
        {"entry_date": "d1", "exit_date": "d2",
         "entry_price": 100.0, "exit_price": 110.0, "pl_pct": 10.0, "ganador": True},
        {"entry_date": "d3", "exit_date": "d4",
         "entry_price": 110.0, "exit_price": 105.0, "pl_pct": -4.5, "ganador": False},
        {"entry_date": "d5", "exit_date": "d6",
         "entry_price": 105.0, "exit_price": 112.0, "pl_pct": 6.67, "ganador": True},
    ]
    bt = _make_backtester([100.0] * 10)
    result = bt._calcular_metricas(trades, bt.data)
    assert len(result["equity_curve"]) == len(trades) + 1


# ---------------------------------------------------------------------------
# test 6
# ---------------------------------------------------------------------------

def test_profit_factor_calculado_bien() -> None:
    """Ganancias brutas=30, pérdidas brutas=10 → profit_factor == 3.0."""
    trades = [
        {"entry_date": "d1", "exit_date": "d2",
         "entry_price": 100.0, "exit_price": 115.0, "pl_pct": 15.0, "ganador": True},
        {"entry_date": "d3", "exit_date": "d4",
         "entry_price": 100.0, "exit_price": 115.0, "pl_pct": 15.0, "ganador": True},
        {"entry_date": "d5", "exit_date": "d6",
         "entry_price": 100.0, "exit_price": 90.0, "pl_pct": -10.0, "ganador": False},
    ]
    bt = _make_backtester([100.0] * 10)
    result = bt._calcular_metricas(trades, bt.data)
    assert result["profit_factor"] == pytest.approx(3.0, abs=0.01)


# ---------------------------------------------------------------------------
# test 7
# ---------------------------------------------------------------------------

def test_sin_trades_retorna_error() -> None:
    """Serie plana sin señales → _calcular_metricas retorna dict con 'error'."""
    bt = _make_backtester([100.0] * 10)
    result = bt._calcular_metricas([], bt.data)
    assert "error" in result
