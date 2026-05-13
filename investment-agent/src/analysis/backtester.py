"""Backtesting de estrategias técnicas sobre datos históricos."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd


class Backtester:

    def __init__(self, ticker: str, start_date: str, end_date: str) -> None:
        self.ticker = ticker
        self.start_date = start_date
        self.end_date = end_date
        self.data: pd.DataFrame = pd.DataFrame()

    def load_data(self) -> bool:
        """Carga histórico desde yfinance."""
        try:
            import yfinance as yf
            hist = yf.Ticker(self.ticker).history(
                start=self.start_date, end=self.end_date
            )
            if hist.empty:
                return False
            self.data = hist[["Close"]].copy()
            self.data.index = pd.to_datetime(self.data.index).tz_localize(None)
            return True
        except Exception as exc:
            print(f"[Backtester] load_data error: {exc}")
            return False

    def run_strategy(self, strategy: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Ejecuta backtest de la estrategia especificada."""
        if strategy == "ma_crossover":
            return self._ma_crossover(params)
        elif strategy == "rsi_divergence":
            return self._rsi_strategy(params)
        elif strategy == "bollinger_breakout":
            return self._bollinger_strategy(params)
        elif strategy == "macd_cross":
            return self._macd_strategy(params)
        else:
            raise ValueError(f"Estrategia desconocida: {strategy}")

    # ------------------------------------------------------------------
    # Estrategias
    # ------------------------------------------------------------------

    def _ma_crossover(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Cruce de medias móviles. Compra: ma_fast cruza arriba de ma_slow."""
        df = self.data.copy()
        ma_fast = params.get("ma_fast", 20)
        ma_slow = params.get("ma_slow", 50)

        df["ma_fast"] = df["Close"].rolling(ma_fast).mean()
        df["ma_slow"] = df["Close"].rolling(ma_slow).mean()
        df["signal"] = 0
        df.loc[df["ma_fast"] > df["ma_slow"], "signal"] = 1
        df.loc[df["ma_fast"] < df["ma_slow"], "signal"] = -1
        df["crossover"] = df["signal"].diff()

        trades: List[Dict[str, Any]] = []
        posicion_abierta: Optional[Dict[str, Any]] = None

        for idx, row in df.iterrows():
            if row["crossover"] == 2 and posicion_abierta is None:
                posicion_abierta = {
                    "entry_date": idx,
                    "entry_price": row["Close"],
                    "tipo": "LONG",
                }
            elif row["crossover"] == -2 and posicion_abierta is not None:
                pl_pct = (
                    (row["Close"] - posicion_abierta["entry_price"])
                    / posicion_abierta["entry_price"]
                    * 100
                )
                trades.append({
                    "entry_date": posicion_abierta["entry_date"],
                    "exit_date": idx,
                    "entry_price": posicion_abierta["entry_price"],
                    "exit_price": row["Close"],
                    "pl_pct": pl_pct,
                    "ganador": pl_pct > 0,
                })
                posicion_abierta = None

        return self._calcular_metricas(trades, df)

    def _rsi_strategy(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """RSI divergence. Compra al salir de sobrevendido; vende al entrar en sobrecomprado."""
        df = self.data.copy()
        period = params.get("rsi_period", 14)
        oversold = params.get("oversold", 30)
        overbought = params.get("overbought", 70)

        delta = df["Close"].diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss
        df["rsi"] = 100 - (100 / (1 + rs))

        trades: List[Dict[str, Any]] = []
        posicion_abierta: Optional[Dict[str, Any]] = None

        for i in range(1, len(df)):
            rsi_prev = df["rsi"].iloc[i - 1]
            rsi_curr = df["rsi"].iloc[i]
            precio = df["Close"].iloc[i]
            fecha = df.index[i]

            if rsi_prev < oversold and rsi_curr >= oversold and posicion_abierta is None:
                posicion_abierta = {"entry_date": fecha, "entry_price": precio}

            elif (
                rsi_prev < overbought
                and rsi_curr >= overbought
                and posicion_abierta is not None
            ):
                pl_pct = (
                    (precio - posicion_abierta["entry_price"])
                    / posicion_abierta["entry_price"]
                    * 100
                )
                trades.append({
                    "entry_date": posicion_abierta["entry_date"],
                    "exit_date": fecha,
                    "entry_price": posicion_abierta["entry_price"],
                    "exit_price": precio,
                    "pl_pct": pl_pct,
                    "ganador": pl_pct > 0,
                })
                posicion_abierta = None

        return self._calcular_metricas(trades, df)

    def _bollinger_strategy(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Bollinger Band Breakout. Compra al romper banda superior; vende al volver a la media."""
        df = self.data.copy()
        period = params.get("period", 20)
        std = params.get("std_dev", 2.0)

        df["bb_mid"] = df["Close"].rolling(period).mean()
        df["bb_std"] = df["Close"].rolling(period).std()
        df["bb_upper"] = df["bb_mid"] + std * df["bb_std"]

        trades: List[Dict[str, Any]] = []
        posicion_abierta: Optional[Dict[str, Any]] = None

        for i in range(1, len(df)):
            precio = df["Close"].iloc[i]
            precio_prev = df["Close"].iloc[i - 1]
            bb_upper = df["bb_upper"].iloc[i]
            bb_mid = df["bb_mid"].iloc[i]
            fecha = df.index[i]

            if (
                pd.notna(bb_upper)
                and precio_prev < bb_upper
                and precio >= bb_upper
                and posicion_abierta is None
            ):
                posicion_abierta = {"entry_date": fecha, "entry_price": precio}

            elif (
                pd.notna(bb_mid)
                and precio <= bb_mid
                and posicion_abierta is not None
            ):
                pl_pct = (
                    (precio - posicion_abierta["entry_price"])
                    / posicion_abierta["entry_price"]
                    * 100
                )
                trades.append({
                    "entry_date": posicion_abierta["entry_date"],
                    "exit_date": fecha,
                    "entry_price": posicion_abierta["entry_price"],
                    "exit_price": precio,
                    "pl_pct": pl_pct,
                    "ganador": pl_pct > 0,
                })
                posicion_abierta = None

        return self._calcular_metricas(trades, df)

    def _macd_strategy(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """MACD Signal Cross. Compra cuando MACD cruza arriba de la señal."""
        df = self.data.copy()
        fast = params.get("fast", 12)
        slow = params.get("slow", 26)
        signal = params.get("signal", 9)

        df["ema_fast"] = df["Close"].ewm(span=fast).mean()
        df["ema_slow"] = df["Close"].ewm(span=slow).mean()
        df["macd"] = df["ema_fast"] - df["ema_slow"]
        df["macd_signal"] = df["macd"].ewm(span=signal).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]
        df["macd_cross"] = df["macd_hist"].apply(lambda x: 1 if x > 0 else -1)
        df["macd_crossover"] = df["macd_cross"].diff()

        trades: List[Dict[str, Any]] = []
        posicion_abierta: Optional[Dict[str, Any]] = None

        for idx, row in df.iterrows():
            if row["macd_crossover"] == 2 and posicion_abierta is None:
                posicion_abierta = {"entry_date": idx, "entry_price": row["Close"]}
            elif row["macd_crossover"] == -2 and posicion_abierta is not None:
                pl_pct = (
                    (row["Close"] - posicion_abierta["entry_price"])
                    / posicion_abierta["entry_price"]
                    * 100
                )
                trades.append({
                    "entry_date": posicion_abierta["entry_date"],
                    "exit_date": idx,
                    "entry_price": posicion_abierta["entry_price"],
                    "exit_price": row["Close"],
                    "pl_pct": pl_pct,
                    "ganador": pl_pct > 0,
                })
                posicion_abierta = None

        return self._calcular_metricas(trades, df)

    # ------------------------------------------------------------------
    # Métricas
    # ------------------------------------------------------------------

    def _calcular_metricas(
        self, trades: List[Dict[str, Any]], df: pd.DataFrame
    ) -> Dict[str, Any]:
        """Calcula métricas de performance del backtest."""
        if not trades:
            return {"error": "Sin trades generados en el período"}

        pl_values = [t["pl_pct"] for t in trades]
        ganadores = [p for p in pl_values if p > 0]
        perdedores = [p for p in pl_values if p <= 0]

        win_rate = len(ganadores) / len(trades) * 100

        ganancia_bruta = sum(ganadores) if ganadores else 0.0
        perdida_bruta = abs(sum(perdedores)) if perdedores else 0.001
        profit_factor = ganancia_bruta / perdida_bruta

        # Equity curve
        capital = 100.0
        equity_curve = [capital]
        for pl in pl_values:
            capital *= 1 + pl / 100
            equity_curve.append(capital)

        retorno_total = equity_curve[-1] - 100

        # Max drawdown
        peak = equity_curve[0]
        max_dd = 0.0
        for val in equity_curve:
            if val > peak:
                peak = val
            dd = (peak - val) / peak * 100
            if dd > max_dd:
                max_dd = dd

        # Buy & Hold
        if not df.empty:
            retorno_bh = (
                (df["Close"].iloc[-1] - df["Close"].iloc[0]) / df["Close"].iloc[0] * 100
            )
        else:
            retorno_bh = 0.0

        avg_win = sum(ganadores) / len(ganadores) if ganadores else 0.0
        avg_loss = sum(perdedores) / len(perdedores) if perdedores else 0.0
        expectancy = (win_rate / 100 * avg_win) + ((1 - win_rate / 100) * avg_loss)

        return {
            "trades": trades,
            "total_trades": len(trades),
            "win_rate": round(win_rate, 1),
            "profit_factor": round(profit_factor, 2),
            "max_drawdown": round(max_dd, 1),
            "retorno_total": round(retorno_total, 1),
            "retorno_buy_hold": round(retorno_bh, 1),
            "avg_win": round(avg_win, 2),
            "avg_loss": round(avg_loss, 2),
            "expectancy": round(expectancy, 2),
            "equity_curve": equity_curve,
        }
