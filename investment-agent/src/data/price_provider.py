"""Proveedor de precios en tiempo real: Rava → Financial Datasets → Twelve Data → sin datos."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple

import pandas as pd
import requests

from src.utils.constants import BONOS_ARG as _BONOS_ARG

logger = logging.getLogger(__name__)

_CACHE_TTL_SECONDS = 60  # reutilizar precio dentro del mismo minuto


class PriceProvider:
    """Obtiene el precio actual de un activo desde la mejor fuente disponible.

    Cadena de prioridad:
      1. Rava Bursátil  — para tickers .BA y bonos soberanos ARG
      2. Twelve Data    — para tickers USD (si hay API key)
      3. None           — fallback al precio de yfinance / usuario
    """

    RAVA_URL = "https://www.rava.com/empresas/cotizacion.php"
    TD_PRICE_URL = "https://api.twelvedata.com/price"
    FD_BASE_URL = "https://api.financialdatasets.ai"

    # Tickers USD con precios conocidamente incorrectos en Twelve Data
    TD_EXCLUDED_TICKERS: frozenset = frozenset({"INTC"})

    def __init__(self, api_key: Optional[str] = None, fd_api_key: Optional[str] = None) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("TWELVE_DATA_API_KEY", "")
        self.fd_api_key = fd_api_key if fd_api_key is not None else os.getenv("FINANCIAL_DATASETS_API_KEY", "")
        self._cache: Dict[str, Tuple[float, datetime]] = {}

    # ── Interfaz pública ─────────────────────────────────────────────────────

    def get_price(
        self, ticker: str, tipo_activo: str = ""
    ) -> Tuple[Optional[float], str, str]:
        """Retorna (precio, fuente, confianza). confianza: 'alta' | 'media' | 'baja'."""
        cached = self._cache.get(ticker.upper())
        if cached:
            precio_c, ts_c = cached
            if (datetime.utcnow() - ts_c).total_seconds() < _CACHE_TTL_SECONDS:
                print(f"[PRICE] {ticker}: precio={precio_c:.2f} fuente=cache confianza=alta")
                return precio_c, "cache", "alta"

        ticker_base = ticker.upper().removesuffix(".BA")
        es_ba = ticker.upper().endswith(".BA")

        # ── Bonos soberanos ARG: probar variante D (USD) y luego base (ARS) ─
        if ticker_base in _BONOS_ARG:
            for bond_sym in [ticker_base + "D", ticker_base]:
                precio = self._get_rava_price(bond_sym)
                if precio is not None and self._es_valido(precio):
                    self._cache[ticker.upper()] = (precio, datetime.utcnow())
                    print(f"[PRICE] {ticker}: precio={precio:.2f} fuente=rava confianza=alta")
                    return precio, "rava", "alta"
            print(f"[PRICE] {ticker}: precio=None fuente=sin_datos confianza=baja")
            return None, "sin_datos", "baja"

        # ── Acciones .BA: Rava per-ticker (sin sufijo .BA) ───────────────────
        if es_ba:
            precio = self._get_rava_price(ticker_base)
            if precio is not None and self._es_valido(precio):
                self._cache[ticker.upper()] = (precio, datetime.utcnow())
                print(f"[PRICE] {ticker}: precio={precio:.2f} fuente=rava confianza=alta")
                return precio, "rava", "alta"

        # ── Tickers USD: Financial Datasets (primario) → Twelve Data (fallback) ─
        if not es_ba:
            fd_ticker = self._map_to_twelve_data(ticker)
            precio = self._get_fd_price(fd_ticker)
            if precio is not None and self._es_valido(precio):
                self._cache[ticker.upper()] = (precio, datetime.utcnow())
                print(f"[PRICE] {ticker}: precio={precio:.2f} fuente=financial_datasets confianza=alta")
                return precio, "financial_datasets", "alta"

            if self.api_key and ticker_base not in self.TD_EXCLUDED_TICKERS:
                td_ticker = self._map_to_twelve_data(ticker)
                precio = self._get_twelve_data_price(td_ticker)
                if precio is not None and self._es_valido(precio):
                    self._cache[ticker.upper()] = (precio, datetime.utcnow())
                    print(f"[PRICE] {ticker}: precio={precio:.2f} fuente=twelve_data confianza=alta")
                    return precio, "twelve_data", "alta"

            precio = self._get_yfinance_price(fd_ticker)
            if precio is not None and self._es_valido(precio):
                self._cache[ticker.upper()] = (precio, datetime.utcnow())
                print(f"[PRICE] {ticker}: precio={precio:.2f} fuente=yfinance confianza=media")
                return precio, "yfinance", "media"

        print(f"[PRICE] {ticker}: precio=None fuente=sin_datos confianza=baja")
        return None, "sin_datos", "baja"

    # ── Helpers internos ─────────────────────────────────────────────────────

    def _map_to_twelve_data(self, ticker: str) -> str:
        """Convierte ticker CEDEAR al subyacente real (ej. BRKB → BRK-B)."""
        from src.data.cedear_registry import get_cedear_ratio
        ticker_base = ticker.upper().removesuffix(".BA")
        info = get_cedear_ratio(ticker_base)
        return info[0] if info else ticker_base

    def _get_rava_price(self, ticker: str) -> Optional[float]:
        """Obtiene precio desde Rava Bursátil (acciones .BA y bonos soberanos ARG)."""
        try:
            r = requests.get(
                self.RAVA_URL,
                params={"e": ticker, "json": "1"},
                timeout=5,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if r.status_code == 200:
                data = r.json()
                price = data.get("ul") or data.get("of") or data.get("bi")
                if price and float(price) > 0:
                    resultado = float(price)
                    print(f"[RAVA] {ticker}: OK {resultado:.2f}")
                    return resultado
        except Exception as exc:
            print(f"[RAVA] {ticker}: FAIL — {exc}")
            return None
        print(f"[RAVA] {ticker}: FAIL")
        return None

    def _get_twelve_data_price(self, ticker: str) -> Optional[float]:
        """Obtiene precio desde Twelve Data. Si el ticker tiene '-', prueba también con '/'."""
        if not self.api_key:
            return None
        variantes = [ticker]
        if "-" in ticker:
            variantes.append(ticker.replace("-", "/"))
        for t in variantes:
            try:
                r = requests.get(
                    self.TD_PRICE_URL,
                    params={"symbol": t, "apikey": self.api_key},
                    timeout=5,
                )
                r.raise_for_status()
                price_str = r.json().get("price")
                if price_str is not None:
                    resultado = float(price_str)
                    if resultado > 0:
                        print(f"[TD] {t}: OK {resultado:.2f}")
                        return resultado
            except Exception as exc:
                logger.debug("[TwelveData] %s: %s", t, exc)
        print(f"[TD] {ticker}: FAIL")
        return None

    def _get_yfinance_price(self, ticker: str) -> Optional[float]:
        """Obtiene precio actual de yfinance (último recurso, confianza media)."""
        try:
            import yfinance as yf
            fi = yf.Ticker(ticker).fast_info
            price = getattr(fi, "last_price", None)
            if price and float(price) > 0:
                resultado = float(price)
                print(f"[YF] {ticker}: OK {resultado:.2f}")
                return resultado
        except Exception as exc:
            print(f"[YF] {ticker}: FAIL — {exc}")
        return None

    def _get_fd_price(self, ticker: str) -> Optional[float]:
        """Obtiene precio actual de Financial Datasets API (/prices/snapshot/)."""
        if not self.fd_api_key:
            return None
        try:
            r = requests.get(
                f"{self.FD_BASE_URL}/prices/snapshot/",
                params={"ticker": ticker},
                headers={"X-API-KEY": self.fd_api_key},
                timeout=5,
            )
            if r.status_code == 200:
                data = r.json()
                price = data.get("snapshot", {}).get("price") or data.get("price")
                if price and float(price) > 0:
                    resultado = float(price)
                    print(f"[FD] {ticker}: OK {resultado:.2f}")
                    return resultado
            print(f"[FD] {ticker}: FAIL status={r.status_code}")
        except Exception as exc:
            print(f"[FD] {ticker}: FAIL — {exc}")
        return None

    def _get_fd_history(self, ticker: str, dias: int = 180) -> pd.DataFrame:
        """Obtiene histórico OHLCV de Financial Datasets API (/prices/)."""
        if not self.fd_api_key:
            return pd.DataFrame()
        try:
            end_date = datetime.now().strftime("%Y-%m-%d")
            start_date = (datetime.now() - timedelta(days=dias)).strftime("%Y-%m-%d")
            r = requests.get(
                f"{self.FD_BASE_URL}/prices/",
                params={"ticker": ticker, "start_date": start_date,
                        "end_date": end_date, "interval": "day"},
                headers={"X-API-KEY": self.fd_api_key},
                timeout=8,
            )
            if r.status_code == 200:
                prices = r.json().get("prices", [])
                if prices:
                    df = pd.DataFrame(prices)
                    df["Close"] = pd.to_numeric(df["close"])
                    df.index = pd.to_datetime(df["time"])
                    df = df[["Close"]].sort_index()
                    print(f"[FD HIST] {ticker}: OK {len(df)} filas")
                    return df
            print(f"[FD HIST] {ticker}: FAIL status={r.status_code}")
        except Exception as exc:
            print(f"[FD HIST] {ticker}: FAIL — {exc}")
        return pd.DataFrame()

    def _es_valido(self, precio: float) -> bool:
        """Precio > 0 y no NaN."""
        try:
            return precio > 0 and precio == precio  # NaN != NaN
        except (TypeError, ValueError):
            return False
