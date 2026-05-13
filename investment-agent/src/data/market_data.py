"""Modelos para datos de mercado y posiciones enriquecidas."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from ta.momentum import RSIIndicator

from src.utils.constants import BONOS_ARG, EXCHANGE_MAP
from src.data.cedear_registry import get_cedear_ratio as _get_cedear_ratio
from src.data.price_provider import PriceProvider as _PriceProvider

# Hardcoded fallback — funciona aunque el import de src.utils.constants falle
_BONOS_ARG_LOCAL: frozenset = frozenset({
    "AL29", "AL30", "AL35", "AL41",
    "GD29", "GD30", "GD35", "GD38", "GD41", "GD46",
    "TX26", "TX28", "DICP", "CUAP", "AE38",
})

logger = logging.getLogger(__name__)

_price_provider: Optional[_PriceProvider] = None


def _get_provider() -> _PriceProvider:
    global _price_provider
    if _price_provider is None:
        _price_provider = _PriceProvider()
    return _price_provider


FCI_CACHE: Dict[str, tuple[Dict[str, Any], datetime]] = {}
FCI_TTL_SECONDS = 3600
REQUEST_TIMEOUT = 10
FCI_TIMEOUT = 15
MAX_RETRIES = 3
BACKOFF_FACTOR = 0.5

CEDEARS = {
    "AAPL",
    "MSFT",
    "GOOGL",
    "AMZN",
    "META",
    "TSLA",
    "NVDA",
    "JPM",
    "BAC",
    "XOM",
    "CVX",
    "WMT",
    "KO",
    "PEP",
    "DIS",
    "NFLX",
    "UBER",
    "BABA",
    "AMD",
    "INTC",
    "ORCL",
    "IBM",
    "MELI",
    "GLOB",
}

ETF_PREFIXES = {"SPY", "QQQ", "VTI", "IWM", "EEM", "GLD", "TLT", "XLE", "XLF"}
BOND_USA = ["T-BILL", "TNX", "TLT"]


def get_usd_ars_rate() -> float:
    """
    Obtiene tipo de cambio USD/ARS.
    Fuente primaria: yfinance ticker "ARS=X"
    Fallback: valor configurable en .env como USD_ARS_RATE=1200
    """
    try:
        ticker_obj = yf.Ticker("ARS=X")
        history = ticker_obj.history(period="1d", interval="1d", actions=False, auto_adjust=False)
        if not history.empty and "Close" in history.columns:
            precio = float(history["Close"].iloc[-1])
            if precio > 0:
                return precio
    except Exception:
        logger.warning("No se pudo obtener el tipo de cambio USD/ARS desde yfinance, usando fallback.")

    try:
        return float(os.getenv("USD_ARS_RATE", "1200"))
    except ValueError:
        return 1200.0


def detect_instrument_type(ticker: str, explicit_type: Optional[str] = None) -> str:
    ticker_up = ticker.strip().upper()
    if explicit_type:
        explicit = explicit_type.strip().lower()
        if explicit in {"accion", "acciones", "cedear", "accion_usa", "etf", "bono", "bono_usa", "indice", "fci"}:
            return explicit
    if ticker_up.endswith(".BA"):
        symbol = ticker_up.replace(".BA", "")
        if symbol in CEDEARS:
            return "cedear"
        return "accion"
    if ticker_up.startswith("^"):
        return "indice"
    if any(ticker_up.startswith(prefix) for prefix in ETF_PREFIXES):
        return "etf"
    if ticker_up in BONOS_ARG:
        return "bono"
    if any(bond in ticker_up for bond in BOND_USA):
        return "bono_usa"
    if ticker_up.isalpha() and 1 <= len(ticker_up) <= 5:
        return "accion_usa"
    return explicit_type.strip().lower() if explicit_type else "otro"


def detect_market(ticker: str) -> str:
    """Detecta el mercado automáticamente desde el ticker."""
    ticker_up = ticker.strip().upper()
    
    if ticker_up.endswith(".BA"):
        return "BCBA"
    if ticker_up.endswith(".L"):
        return "LSE"
    if ticker_up.endswith(".SA"):
        return "B3"
    if ticker_up.endswith(".TO"):
        return "TSX"
    if ticker_up.endswith(".AX"):
        return "ASX"
    
    # Bonos argentinos especiales
    if _ticker_base(ticker_up) in _BONOS_ARG_LOCAL:
        return "BCBA"
    
    # Si no tiene sufijo, intenta obtener de yfinance
    try:
        ticker_obj = yf.Ticker(ticker)
        info = ticker_obj.info
        exchange = info.get("exchange", "").upper()
        if exchange:
            if "NYSE" in exchange:
                return "NYSE"
            if "NASDAQ" in exchange:
                return "NASDAQ"
            return exchange
    except Exception:
        pass
    
    return "UNKNOWN"


def calculate_technical_indicators(close_prices: List[float]) -> Dict[str, Optional[float]]:
    """Calcula indicadores técnicos RSI, MA20, MA50 desde precios históricos."""
    if not close_prices or len(close_prices) < 14:
        return {"rsi_14": None, "ma_20": None, "ma_50": None}
    
    try:
        df = pd.DataFrame({"close": close_prices})
        
        # RSI 14
        rsi = None
        if len(close_prices) >= 14:
            rsi_calc = RSIIndicator(close=pd.Series(close_prices), window=14)
            rsi_values = rsi_calc.rsi()
            if not rsi_values.empty:
                rsi = float(rsi_values.iloc[-1])
        
        # Media móvil 20
        ma_20 = None
        if len(close_prices) >= 20:
            ma_20 = float(pd.Series(close_prices).rolling(20).mean().iloc[-1])
        
        # Media móvil 50
        ma_50 = None
        if len(close_prices) >= 50:
            ma_50 = float(pd.Series(close_prices).rolling(50).mean().iloc[-1])
        
        return {"rsi_14": rsi, "ma_20": ma_20, "ma_50": ma_50}
    except Exception as e:
        logger.warning("Error calculando indicadores técnicos: %s", e)
        return {"rsi_14": None, "ma_20": None, "ma_50": None}


def calculate_returns(close_prices: List[float]) -> Dict[str, Optional[float]]:
    """Calcula retornos para 1m, 3m, 6m."""
    if not close_prices or len(close_prices) < 2:
        return {"retorno_1m": None, "retorno_3m": None, "retorno_6m": None}
    
    precio_actual = close_prices[-1]
    resultado = {}
    
    # Retorno 1 mes (últimos ~21 días)
    if len(close_prices) >= 21:
        resultado["retorno_1m"] = (precio_actual / close_prices[-21] - 1.0) * 100.0
    else:
        resultado["retorno_1m"] = None
    
    # Retorno 3 meses (últimos ~63 días)
    if len(close_prices) >= 63:
        resultado["retorno_3m"] = (precio_actual / close_prices[-63] - 1.0) * 100.0
    else:
        resultado["retorno_3m"] = None
    
    # Retorno 6 meses (últimos ~126 días)
    if len(close_prices) >= 126:
        resultado["retorno_6m"] = (precio_actual / close_prices[-126] - 1.0) * 100.0
    else:
        resultado["retorno_6m"] = None
    
    return resultado


class DataFetchError(Exception):
    """Error cuando no se puede recuperar información de mercado."""


@dataclass
class MarketData:
    """Datos básicos de mercado para un activo."""

    fecha: str
    ticker: str
    precio_cierre: float
    volumen: Optional[int] = None

    def to_dict(self) -> dict[str, float]:
        """Convierte los datos de mercado a un diccionario simple."""
        return {
            "fecha": self.fecha,
            "ticker": self.ticker,
            "precio_cierre": self.precio_cierre,
            "volumen": self.volumen if self.volumen is not None else 0,
        }


@dataclass
class EnrichedPosition:
    """Representa una posición en cartera enriquecida con datos de mercado."""

    ticker: str
    cantidad: int
    tipo_activo: str
    precio_promedio: Optional[float] = None
    precio_promedio_original: Optional[float] = None  # valor ingresado por el usuario, sin convertir
    valor_actual: float = 0.0
    valor_en_ars: float = 0.0
    valor_en_usd: float = 0.0
    costo_usd: float = 0.0
    pl: Optional[float] = None
    peso_cartera: Optional[float] = None
    cambio_porcentual: Optional[float] = None
    volatilidad_30d: Optional[float] = None
    volumen_promedio: Optional[float] = None
    rendimiento_30d: Optional[float] = None
    rendimiento_1y: Optional[float] = None
    tasa: Optional[float] = None
    moneda: Optional[str] = None
    vencimiento: Optional[str] = None
    fuente: Optional[str] = None
    fecha_actualizacion: Optional[str] = None
    error: Optional[str] = None
    datos_historicos: List[MarketData] = field(default_factory=list)
    # Nuevos campos globales
    mercado: Optional[str] = None
    sector: Optional[str] = None
    industria: Optional[str] = None
    pais: Optional[str] = None
    precio_52w_max: Optional[float] = None
    precio_52w_min: Optional[float] = None
    rsi_14: Optional[float] = None
    ma_20: Optional[float] = None
    ma_50: Optional[float] = None
    volumen_relativo: Optional[float] = None
    historico_1m: List[float] = field(default_factory=list)
    historico_3m: List[float] = field(default_factory=list)
    historico_6m: List[float] = field(default_factory=list)
    retorno_1m: Optional[float] = None
    retorno_3m: Optional[float] = None
    retorno_6m: Optional[float] = None
    # Datos semanales para análisis MP/LP
    ma_50_semanal: Optional[float] = None
    ma_200_semanal: Optional[float] = None
    rsi_semanal: Optional[float] = None
    retorno_1y: Optional[float] = None
    retorno_2y: Optional[float] = None
    dist_ma200_semanal: Optional[float] = None
    historico_semanal: List[float] = field(default_factory=list)
    tiene_valor_usd_directo: bool = False  # True cuando valor_en_usd proviene del CSV del usuario
    tiene_valor_ars_directo: bool = False  # True cuando valor_en_ars proviene del CSV del usuario
    precio_anomalo: bool = False           # True cuando el precio de yfinance fue descartado por anomalía
    prima_ccl: Optional[float] = None     # % prima implícita en el CEDEAR sobre el CCL teórico
    fuente_precio: str = "desconocida"    # 'byma' | 'twelve_data' | 'yfinance' | 'desconocida'
    confianza_precio: str = "baja"        # 'alta' | 'media' | 'baja'

    def enrich(self) -> None:
        """Actualiza la posición con datos de mercado adicionales."""
        pass


def request_with_retry(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    timeout: int = REQUEST_TIMEOUT,
    max_retries: int = MAX_RETRIES,
) -> requests.Response:
    """Realiza una petición HTTP con reintentos exponenciales."""
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response
        except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
            logger.warning(
                "Intento %s falló para %s: %s",
                attempt,
                url,
                exc,
            )
            if attempt == max_retries:
                raise DataFetchError(f"No se pudo obtener datos de {url}: {exc}") from exc
            time.sleep(BACKOFF_FACTOR * (2 ** (attempt - 1)))


def is_recent(timestamp: datetime) -> bool:
    """Valida que un timestamp no tenga más de 24 horas."""
    return datetime.utcnow() - timestamp <= timedelta(hours=24)


def validate_market_price(precio: float, fecha: Optional[datetime] = None) -> None:
    """Valida que el precio sea positivo y que la fecha sea reciente."""
    if precio <= 0:
        raise DataFetchError("El precio debe ser mayor a 0")
    if fecha and not is_recent(fecha):
        raise DataFetchError("Los datos deben ser de las últimas 24 horas")


def fetch_yahoo_backup(ticker: str) -> Dict[str, Any]:
    """Fuente backup de datos para acciones y ETFs usando Yahoo Finance directo."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    try:
        response = request_with_retry(url, params={"interval": "1d", "range": "1y"})
    except Exception as exc:
        raise DataFetchError(f"No se pudo obtener datos de Yahoo Finance backup para {ticker}: {exc}") from exc

    payload = response.json()
    result = payload.get("chart", {}).get("result")
    if not result:
        raise DataFetchError(f"No se obtuvo información de Yahoo Finance backup para {ticker}")

    series = result[0]
    meta = series.get("meta", {})
    regular_price = meta.get("regularMarketPrice")
    previous_close = meta.get("chartPreviousClose")
    timestamps = series.get("timestamp", [])
    indicators = series.get("indicators", {}).get("quote", [])[0]
    closes = indicators.get("close", [])
    volumes = indicators.get("volume", [])

    if regular_price is None or not closes:
        raise DataFetchError(f"Datos incompletos desde Yahoo Finance backup para {ticker}")

    precio_actual = float(regular_price)
    validate_market_price(precio_actual, datetime.utcnow())

    cambio_1d = None
    if previous_close and previous_close > 0:
        cambio_1d = (precio_actual / float(previous_close) - 1.0) * 100.0

    cambio_1m = None
    cambio_1y = None
    if len(closes) >= 2:
        cambio_1m = (precio_actual / float(closes[-21]) - 1.0) * 100.0 if len(closes) >= 22 and closes[-21] else None
        cambio_1y = (precio_actual / float(closes[0]) - 1.0) * 100.0 if closes[0] else None

    retornos = []
    for i in range(1, min(len(closes), 31)):
        if closes[i] and closes[i - 1]:
            retornos.append((closes[i] / closes[i - 1] - 1.0))

    volatilidad_30d = None
    if retornos:
        promedio = sum(retornos) / len(retornos)
        varianza = sum((r - promedio) ** 2 for r in retornos) / len(retornos)
        volatilidad_30d = (varianza ** 0.5) * (252 ** 0.5)

    volumen_promedio = None
    volumen_filtrado = [v for v in volumes[-30:] if v is not None]
    if volumen_filtrado:
        volumen_promedio = sum(volumen_filtrado) / len(volumen_filtrado)

    fuente = "yahoo_backup"
    logger.info("Datos de %s obtenidos desde backup: %s", ticker, fuente)

    return {
        "precio_actual": precio_actual,
        "cambio_1d": cambio_1d,
        "cambio_1m": cambio_1m,
        "cambio_1y": cambio_1y,
        "volatilidad_30d": volatilidad_30d,
        "volumen_promedio": volumen_promedio,
        "fecha_actualizacion": datetime.utcnow().isoformat(),
        "moneda": meta.get("currency"),
        "fuente": fuente,
    }


def fetch_yfinance_data(ticker: str) -> Dict[str, Any]:
    """Obtiene datos de acciones, ETFs y cedears desde yfinance con indicadores técnicos globales."""
    try:
        ticker_obj = yf.Ticker(ticker)
        history = ticker_obj.history(period="2y", interval="1d", actions=False, auto_adjust=False)
        if history.empty:
            raise DataFetchError(f"No se encontró historial para {ticker}")

        closes = history["Close"].dropna()
        if closes.empty:
            raise DataFetchError(f"No hay precios de cierre para {ticker}")

        precio_actual = float(closes.iloc[-1])
        validate_market_price(precio_actual, datetime.utcnow())

        # Cambios porcentuales
        cambio_1d = None
        if len(closes) >= 2:
            cambio_1d = (precio_actual / float(closes.iloc[-2]) - 1.0) * 100.0

        cambio_1m = None
        if len(closes) >= 22:
            cambio_1m = (precio_actual / float(closes.iloc[-22]) - 1.0) * 100.0

        cambio_1y = None
        if len(closes) >= 252:
            cambio_1y = (precio_actual / float(closes.iloc[-252]) - 1.0) * 100.0

        # Volatilidad 30d
        retornos = []
        for i in range(1, min(len(closes), 31)):
            retornos.append(closes.iloc[i] / closes.iloc[i - 1] - 1.0)

        volatilidad_30d = None
        if retornos:
            promedio = sum(retornos) / len(retornos)
            varianza = sum((r - promedio) ** 2 for r in retornos) / len(retornos)
            volatilidad_30d = (varianza ** 0.5) * (252 ** 0.5)

        # Volumen promedio
        volumen_promedio = None
        if "Volume" in history.columns:
            volumen = history["Volume"].dropna().tail(30)
            if not volumen.empty:
                volumen_promedio = float(volumen.mean())

        # Volumen relativo (hoy vs promedio 30d)
        volumen_relativo = None
        if "Volume" in history.columns and not history["Volume"].empty:
            volumen_hoy = history["Volume"].iloc[-1]
            volumen_30d_mean = history["Volume"].tail(30).mean()
            if volumen_30d_mean > 0:
                volumen_relativo = float(volumen_hoy / volumen_30d_mean)

        # Históricos de precios
        close_list = closes.tolist()
        historico_1m = close_list[-30:] if len(close_list) >= 30 else close_list
        historico_3m = close_list[-90:] if len(close_list) >= 90 else close_list
        historico_6m = close_list[-180:] if len(close_list) >= 180 else close_list

        # Indicadores técnicos
        tech_indicators = calculate_technical_indicators(close_list[-252:])
        
        # Retornos período
        returns = calculate_returns(close_list)

        # 52W High/Low
        precio_52w_max = None
        precio_52w_min = None
        if len(close_list) >= 252:
            close_52w = close_list[-252:]
            precio_52w_max = float(max(close_52w))
            precio_52w_min = float(min(close_52w))

        # Información general
        info = ticker_obj.info if hasattr(ticker_obj, "info") else {}

        # Normalizar mercado usando EXCHANGE_MAP
        _exchange = info.get("exchange", "") or ""
        _mercado = EXCHANGE_MAP.get(_exchange, _exchange) or "Global"
        if _mercado == "UNKNOWN":
            _mercado = "Global"

        # Sector/industria — ETFs no tienen sector en yfinance
        if info.get("quoteType") == "ETF":
            _sector = "ETF"
            _industria = "ETF"
        else:
            _sector = info.get("sector")
            _industria = info.get("industry")

        fuente = "yfinance"
        logger.info("Datos de %s obtenidos desde %s", ticker, fuente)

        return {
            "precio_actual": precio_actual,
            "cambio_1d": cambio_1d,
            "cambio_1m": cambio_1m,
            "cambio_1y": cambio_1y,
            "volatilidad_30d": volatilidad_30d,
            "volumen_promedio": volumen_promedio,
            "volumen_relativo": volumen_relativo,
            "fecha_actualizacion": datetime.utcnow().isoformat(),
            "moneda": info.get("currency"),
            "fuente": fuente,
            # Nuevos campos globales
            "mercado": _mercado,
            "sector": _sector,
            "industria": _industria,
            "pais": info.get("country"),
            "precio_52w_max": precio_52w_max,
            "precio_52w_min": precio_52w_min,
            "rsi_14": tech_indicators.get("rsi_14"),
            "ma_20": tech_indicators.get("ma_20"),
            "ma_50": tech_indicators.get("ma_50"),
            "historico_1m": historico_1m,
            "historico_3m": historico_3m,
            "historico_6m": historico_6m,
            "retorno_1m": returns.get("retorno_1m"),
            "retorno_3m": returns.get("retorno_3m"),
            "retorno_6m": returns.get("retorno_6m"),
        }
    except Exception as exc:
        logger.warning("Error en yfinance para %s: %s. Intentando backup.", ticker, exc)
        return fetch_yahoo_backup(ticker)


def fetch_fci_data(ticker: str) -> Dict[str, Any]:
    """Obtiene información de fondos comunes de inversión desde la API pública de CAFCI."""
    now = datetime.utcnow()
    cache_entry = FCI_CACHE.get(ticker)
    if cache_entry:
        data, timestamp = cache_entry
        if (now - timestamp).total_seconds() < FCI_TTL_SECONDS:
            logger.info("Datos de FCI para %s obtenidos desde caché", ticker)
            return data

    params = {"filtro": ticker}
    url = "https://api.cafci.org.ar/fondo"
    response = request_with_retry(url, params=params, timeout=FCI_TIMEOUT)
    payload = response.json()

    fondos = payload if isinstance(payload, list) else payload.get("result", [])
    if not fondos:
        try:
            response = request_with_retry(f"{url}/{ticker}", timeout=FCI_TIMEOUT)
            payload = response.json()
            fondos = [payload] if isinstance(payload, dict) else []
        except DataFetchError as exc:
            raise DataFetchError(f"No se encontró FCI para {ticker}") from exc

    fuente = "cafci"
    resultado = fondos[0]
    data = {
        "precio_actual": float(resultado.get("valor_cuota", 0) or resultado.get("vlr_cuota", 0) or 0),
        "rendimiento_30d": float(resultado.get("rentabilidad_30dias", 0) or resultado.get("rendimiento30dias", 0) or 0),
        "rendimiento_1y": float(resultado.get("rentabilidad_1ano", 0) or resultado.get("rendimiento1ano", 0) or 0),
        "patrimonio": resultado.get("patrimonio"),
        "moneda": resultado.get("moneda"),
        "nombre": resultado.get("denominacion", resultado.get("nombre")),
        "fecha_actualizacion": now.isoformat(),
        "fuente": fuente,
    }
    validate_market_price(data["precio_actual"], now)
    FCI_CACHE[ticker] = (data, now)
    logger.info("Datos de FCI para %s obtenidos desde %s", ticker, fuente)
    return data


def fetch_bond_data(ticker: str) -> Dict[str, Any]:
    """Obtiene datos de bonos y renta fija usando fuentes públicas."""
    url = "https://query1.finance.yahoo.com/v7/finance/quote"
    response = request_with_retry(url, params={"symbols": ticker})
    payload = response.json()
    quote = payload.get("quoteResponse", {}).get("result", [])
    if quote:
        bond = quote[0]
        precio = bond.get("regularMarketPrice")
        if precio is None:
            raise DataFetchError(f"No hay precio disponible para bono {ticker}")
        validate_market_price(float(precio), datetime.utcnow())
        fuente = "yahoo_bond"
        return {
            "precio_actual": float(precio),
            "tasa": bond.get("yield"),
            "moneda": bond.get("currency"),
            "vencimiento": bond.get("maturityDate"),
            "fecha_actualizacion": datetime.utcnow().isoformat(),
            "fuente": fuente,
        }

    backup_url = f"https://api.bolsar.com/v3/bonos/{ticker}"
    response = request_with_retry(backup_url)
    data = response.json()
    precio = data.get("precio") or data.get("ultimoPrecio")
    if precio is None:
        raise DataFetchError(f"No se pudo obtener información de bonos para {ticker}")
    validate_market_price(float(precio), datetime.utcnow())
    fuente = "bolsar"
    return {
        "precio_actual": float(precio),
        "tasa": data.get("tasa"),
        "moneda": data.get("moneda"),
        "vencimiento": data.get("vencimiento"),
        "fecha_actualizacion": datetime.utcnow().isoformat(),
        "fuente": fuente,
    }


def _ticker_base(ticker: str) -> str:
    """Retorna el ticker sin sufijo .BA, en mayúsculas."""
    return ticker.strip().upper().removesuffix(".BA")


def _inferir_ratio_cedear(
    ticker: str, precio_usuario_ars: float, usd_ars_rate: float
) -> Optional[tuple[str, int]]:
    """Infiere ratio CEDEAR comparando precio_usuario_ars con precio subyacente NYSE."""
    try:
        fi = yf.Ticker(ticker).fast_info
        precio_sub = getattr(fi, "last_price", None)
        if not precio_sub or float(precio_sub) <= 0:
            return None
        precio_sub = float(precio_sub)

        ratios_comunes = [1, 2, 3, 4, 5, 8, 10, 15, 20, 25, 30, 40, 50, 54, 80, 100, 112]
        mejor_ratio, menor_diferencia = None, float("inf")

        for ratio in ratios_comunes:
            precio_teorico_ars = (precio_sub / ratio) * usd_ars_rate
            diferencia = abs(precio_usuario_ars - precio_teorico_ars) / precio_teorico_ars
            if diferencia < menor_diferencia:
                menor_diferencia = diferencia
                mejor_ratio = ratio

        if menor_diferencia < 0.30:
            print(f"[CEDEAR INFER] {ticker}: ratio inferido={mejor_ratio} (diff={menor_diferencia:.1%})")
            return (ticker, mejor_ratio)
        else:
            print(f"[CEDEAR INFER] {ticker}: no se pudo inferir ratio (mejor diff={menor_diferencia:.1%})")
            return None
    except Exception as exc:
        print(f"[CEDEAR INFER] {ticker}: error — {exc}")
        return None


def _fetch_weekly_data(
    yf_ticker: str,
    cedear_ratio: int = 1,
    tipo_activo: str = "",
    ticker_base: Optional[str] = None,
) -> Dict[str, Any]:
    """Obtiene histórico semanal 2y de yfinance y calcula MA50/MA200, RSI, retornos 1y/2y."""
    ticker_para_weekly = yf_ticker
    if tipo_activo == "cedear":
        from src.data.cedear_registry import get_cedear_ratio

        cedear_info = get_cedear_ratio(ticker_base or _ticker_base(yf_ticker))
        if cedear_info:
            ticker_para_weekly = cedear_info[0]  # underlying NYSE

    def _fmt(value: Optional[float], spec: str) -> str:
        return format(value, spec) if value is not None else "None"

    try:
        hist = yf.Ticker(ticker_para_weekly).history(
            period="5y", interval="1wk", actions=False, auto_adjust=False
        )
        if hist.empty:
            print(
                f"[WEEKLY] {yf_ticker}: usado={ticker_para_weekly} filas=0 "
                "ma50s=None ma200s=None ret1y=None% ret2y=None% "
                "rsi_s=None dist_ma200=None%"
            )
            return {}
        closes = hist["Close"].dropna()
        if len(closes) < 5:
            print(
                f"[WEEKLY] {yf_ticker}: usado={ticker_para_weekly} filas={len(hist)} "
                "ma50s=None ma200s=None ret1y=None% ret2y=None% "
                "rsi_s=None dist_ma200=None%"
            )
            return {}
        close_list = [float(c) / cedear_ratio for c in closes.tolist()]
        precio_actual = close_list[-1]

        ma_50_semanal = None
        if len(close_list) >= 50:
            ma_50_semanal = float(pd.Series(close_list).rolling(50).mean().iloc[-1])

        ma_200_semanal = None
        if len(close_list) >= 200:
            ma_200_semanal = float(pd.Series(close_list).rolling(200).mean().iloc[-1])

        rsi_semanal = None
        if len(close_list) >= 14:
            rsi_calc = RSIIndicator(close=pd.Series(close_list), window=14)
            rsi_vals = rsi_calc.rsi()
            if not rsi_vals.empty:
                rsi_semanal = float(rsi_vals.iloc[-1])

        retorno_1y = None
        if len(close_list) >= 52:
            retorno_1y = (precio_actual / close_list[-52] - 1.0) * 100.0

        retorno_2y = None
        if len(close_list) >= 104:
            retorno_2y = (precio_actual / close_list[-104] - 1.0) * 100.0

        dist_ma200_semanal = None
        if ma_200_semanal and ma_200_semanal > 0:
            dist_ma200_semanal = round((precio_actual / ma_200_semanal - 1.0) * 100.0, 2)

        print(
            f"[WEEKLY] {yf_ticker}: "
            f"usado={ticker_para_weekly} "
            f"filas={len(hist)} "
            f"ma50s={_fmt(ma_50_semanal, '.2f')} "
            f"ma200s={_fmt(ma_200_semanal, '.2f')} "
            f"ret1y={_fmt(retorno_1y, '.1f')}% "
            f"ret2y={_fmt(retorno_2y, '.1f')}% "
            f"rsi_s={_fmt(rsi_semanal, '.1f')} "
            f"dist_ma200={_fmt(dist_ma200_semanal, '.1f')}%"
        )

        return {
            "historico_semanal": close_list,
            "ma_50_semanal":     round(ma_50_semanal, 4) if ma_50_semanal else None,
            "ma_200_semanal":    round(ma_200_semanal, 4) if ma_200_semanal else None,
            "rsi_semanal":       round(rsi_semanal, 2) if rsi_semanal else None,
            "retorno_1y":        round(retorno_1y, 2) if retorno_1y is not None else None,
            "retorno_2y":        round(retorno_2y, 2) if retorno_2y is not None else None,
            "dist_ma200_semanal": dist_ma200_semanal,
        }
    except Exception as exc:
        print(f"[WEEKLY] {yf_ticker}: FAIL — {exc}")
        return {}


def _enrich_single_position(item: dict, usd_ars_rate: float) -> EnrichedPosition:
    """Enriquece una sola posición con datos de mercado.

    El check de BONOS_ARG es lo primero que se ejecuta — antes de cualquier
    llamada a yfinance — para evitar precios absurdos en bonos soberanos ARG.
    Soporta "GD35" y "GD35.BA" por igual.
    """
    ticker = item.get("ticker", "").strip()
    # DEBUG — borrar después de confirmar el fix
    print(f"[DEBUG enrich] ticker={ticker!r}  base={_ticker_base(ticker)!r}  es_bono_arg={_ticker_base(ticker) in _BONOS_ARG_LOCAL}  precio_promedio={item.get('precio_promedio')}")
    cantidad = int(item.get("cantidad", 0))
    precio_promedio = float(item.get("precio_promedio", 0.0) or 0.0)
    explicit_type = str(item.get("tipo_activo", "")).strip().lower()
    tipo_activo = detect_instrument_type(ticker, explicit_type)

    # ── CEDEARs: el usuario ingresa precio en ARS, yfinance devuelve USD ────
    es_cedear = (tipo_activo == "cedear")
    # precio_promedio_usd: lo que usamos para P&L y costo — en USD
    if es_cedear and usd_ars_rate:
        precio_promedio_usd = round(precio_promedio / usd_ars_rate, 6)
    else:
        precio_promedio_usd = precio_promedio  # para no-cedear: nativo

    # ── BONOS SOBERANOS ARG ─────────────────────────────────────────────────
    if _ticker_base(ticker) in _BONOS_ARG_LOCAL:
        precio_market, fuente_bono, confianza_bono = _get_provider().get_price(
            _ticker_base(ticker), tipo_activo
        )
        if precio_market and confianza_bono == "alta":
            precio_actual_bono = precio_market
            fuente_final = fuente_bono
        else:
            precio_actual_bono = precio_promedio
            fuente_final = "manual_bono_arg"
            confianza_bono = "baja"
        valor_en_ars = round(precio_actual_bono * cantidad, 2)
        valor_en_usd = round(valor_en_ars / usd_ars_rate, 2) if usd_ars_rate else 0.0
        pl_bono = round((precio_actual_bono - precio_promedio) * cantidad, 2) if precio_promedio > 0 else 0.0
        return EnrichedPosition(
            ticker=ticker,
            cantidad=cantidad,
            tipo_activo=tipo_activo,
            precio_promedio=precio_promedio,
            precio_promedio_original=precio_promedio,
            valor_actual=precio_actual_bono,
            valor_en_ars=valor_en_ars,
            valor_en_usd=valor_en_usd,
            costo_usd=valor_en_usd,
            pl=pl_bono,
            moneda="ARS",
            mercado="BCBA",
            sector="Renta Fija",
            industria="Bono Soberano",
            pais="Argentina",
            fuente=fuente_final,
            fecha_actualizacion=datetime.utcnow().isoformat(),
            cambio_porcentual=None,
            volatilidad_30d=None,
            volumen_promedio=None,
            rsi_14=None,
            ma_20=None,
            ma_50=None,
            precio_52w_max=None,
            precio_52w_min=None,
            volumen_relativo=None,
            historico_1m=[],
            historico_3m=[],
            historico_6m=[],
            retorno_1m=None,
            retorno_3m=None,
            retorno_6m=None,
            fuente_precio=fuente_bono,
            confianza_precio=confianza_bono,
        )
    # ───────────────────────────────────────────────────────────────────────

    enriched = EnrichedPosition(
        ticker=ticker,
        cantidad=cantidad,
        tipo_activo=tipo_activo,
        precio_promedio=precio_promedio_usd,   # USD para CEDEARs, nativo para el resto
        precio_promedio_original=precio_promedio,  # siempre el valor ARS ingresado por el usuario
    )

    _resolved_cedear_info: Optional[tuple[str, int]] = None
    _wk_fetch_ticker: Optional[str] = None

    try:
        if tipo_activo in {"accion", "acciones", "etf", "cedear", "accion_usa", "indice", "bono_usa"} or ticker.upper().startswith("^"):
            # Para CEDEARs usar el ticker correcto en yfinance (ej. BRKB → BRK-B)
            if es_cedear:
                ticker_base = ticker.upper().replace(".BA", "")
                _resolved_cedear_info = _get_cedear_ratio(ticker_base)
                if not _resolved_cedear_info and precio_promedio > 0:
                    _resolved_cedear_info = _inferir_ratio_cedear(
                        ticker_base, precio_promedio, usd_ars_rate
                    )
                yf_ticker = _resolved_cedear_info[0] if _resolved_cedear_info else ticker_base
            else:
                yf_ticker = ticker
            datos = fetch_yfinance_data(yf_ticker)
            _wk_fetch_ticker = yf_ticker
        elif tipo_activo in {"fci", "fondo común de inversión", "fondos comunes de inversión"}:
            datos = fetch_fci_data(ticker)
        else:
            datos = fetch_bond_data(ticker)

        precio_actual = float(datos.get("precio_actual", 0.0) or 0.0)
        if precio_actual <= 0 and precio_promedio_usd > 0:
            precio_actual = precio_promedio_usd
            datos["fuente"] = datos.get("fuente") or "fallback"

        # ── Ratio CEDEAR ─────────────────────────────────────────────────────
        prima_ccl: Optional[float] = None
        cedear_ratio = 1  # safe default — overridden below when es_cedear

        if es_cedear:
            cedear_ratio = _resolved_cedear_info[1] if _resolved_cedear_info else 1
            underlying_log = _resolved_cedear_info[0] if _resolved_cedear_info else ticker.upper()
            if not _resolved_cedear_info:
                print(f"[CEDEAR] {ticker}: ratio desconocido, usando precio usuario")
                precio_actual = precio_promedio_usd
            print(
                f"[CEDEAR] {ticker}: underlying={underlying_log} ratio={cedear_ratio} "
                f"precio_sub={precio_actual:.2f} USD "
                f"precio_cedear_usd={precio_actual / cedear_ratio:.2f} USD"
            )

            # ── PRIMA CCL (ANTES de dividir precio_actual por el ratio) ──────
            # precio_actual aquí = precio subyacente NYSE (ej. GOOGL=$395)
            # precio_promedio aquí = precio ARS que ingresó el usuario en el CSV
            if cedear_ratio > 0 and precio_actual > 0 and precio_promedio > 0 and usd_ars_rate > 0:
                precio_usuario_usd = precio_promedio / usd_ars_rate
                precio_teorico_usd = precio_actual / cedear_ratio
                if precio_teorico_usd > 0:
                    prima_ccl = round(
                        (precio_usuario_usd / precio_teorico_usd - 1) * 100, 1
                    )
            # ─────────────────────────────────────────────────────────────────

            # ── Escalar precio y series al nivel del CEDEAR ──────────────────
            if cedear_ratio > 1 and precio_actual > 0:
                precio_actual = precio_actual / cedear_ratio
                for campo in ("historico_1m", "historico_3m", "historico_6m"):
                    datos[campo] = [p / cedear_ratio for p in datos.get(campo, [])]
                for campo in ("ma_20", "ma_50", "precio_52w_max", "precio_52w_min"):
                    if datos.get(campo):
                        datos[campo] = datos[campo] / cedear_ratio
            # ─────────────────────────────────────────────────────────────────

        # ─────────────────────────────────────────────────────────────────────

        # ── Provider: precio real de BYMA o Twelve Data ─────────────────────
        precio_provider, fuente_precio, confianza_precio = _get_provider().get_price(
            ticker if not es_cedear else yf_ticker, tipo_activo
        )
        precio_anomalo = False
        if precio_provider and confianza_precio == "alta" and precio_actual > 0:
            # Para CEDEARs el proveedor devuelve el precio del subyacente NYSE (sin escalar).
            # Dividimos por cedear_ratio para mantenernos en la escala del CEDEAR.
            precio_provider_scaled = (precio_provider / cedear_ratio) if cedear_ratio > 1 else precio_provider
            factor = precio_provider_scaled / precio_actual
            precio_actual = precio_provider_scaled
            for campo in ("historico_1m", "historico_3m", "historico_6m"):
                datos[campo] = [p * factor for p in datos.get(campo, [])]
            for campo in ("ma_20", "ma_50", "precio_52w_max", "precio_52w_min"):
                if datos.get(campo):
                    datos[campo] = datos[campo] * factor
        else:
            fuente_precio = "yfinance"
            confianza_precio = "media"
        # ─────────────────────────────────────────────────────────────────────

        # CEDEARs: yfinance devuelve precio en USD → forzar moneda USD
        if es_cedear:
            moneda = "USD"
        else:
            moneda = str(datos.get("moneda", "") or "").upper()
            if moneda not in {"ARS", "USD"}:
                if tipo_activo in {"accion_usa", "etf", "indice", "bono_usa"}:
                    moneda = "USD"
                else:
                    moneda = "ARS"

        valor_actual = round(precio_actual * cantidad, 2)
        if moneda == "USD":
            valor_en_usd = valor_actual
            valor_en_ars = round(valor_actual * usd_ars_rate, 2)
        else:
            valor_en_ars = valor_actual
            valor_en_usd = round(valor_actual / usd_ars_rate, 2) if usd_ars_rate else 0.0

        # costo_usd usa precio_promedio_usd (ya en USD para CEDEARs)
        costo_usd = round(precio_promedio_usd * cantidad, 2) if moneda == "USD" else (
            round((precio_promedio_usd * cantidad) / usd_ars_rate, 2) if usd_ars_rate else 0.0
        )

        enriched.precio_anomalo = precio_anomalo
        enriched.prima_ccl = prima_ccl
        enriched.fuente_precio = fuente_precio
        enriched.confianza_precio = confianza_precio
        enriched.valor_actual = valor_actual
        enriched.valor_en_ars = valor_en_ars
        enriched.valor_en_usd = valor_en_usd
        enriched.costo_usd = costo_usd
        enriched.cambio_porcentual = datos.get("cambio_1d")
        enriched.volatilidad_30d = datos.get("volatilidad_30d")
        enriched.volumen_promedio = datos.get("volumen_promedio")
        enriched.rendimiento_30d = datos.get("rendimiento_30d")
        enriched.rendimiento_1y = datos.get("rendimiento_1y")
        enriched.tasa = datos.get("tasa")
        enriched.moneda = moneda
        enriched.vencimiento = datos.get("vencimiento")
        enriched.fuente = datos.get("fuente")
        enriched.fecha_actualizacion = datos.get("fecha_actualizacion")
        # pl: precio_actual y precio_promedio_usd están en la misma moneda (USD para CEDEARs)
        enriched.pl = round((precio_actual - precio_promedio_usd) * cantidad, 2) if precio_promedio_usd > 0 else None
        enriched.mercado = datos.get("mercado")
        enriched.sector = datos.get("sector")
        enriched.industria = datos.get("industria")
        enriched.pais = datos.get("pais")
        enriched.precio_52w_max = datos.get("precio_52w_max")
        enriched.precio_52w_min = datos.get("precio_52w_min")
        enriched.rsi_14 = datos.get("rsi_14")
        enriched.ma_20 = datos.get("ma_20")
        enriched.ma_50 = datos.get("ma_50")
        enriched.volumen_relativo = datos.get("volumen_relativo")
        enriched.historico_1m = datos.get("historico_1m", [])
        enriched.historico_3m = datos.get("historico_3m", [])
        enriched.historico_6m = datos.get("historico_6m", [])
        enriched.retorno_1m = datos.get("retorno_1m")
        enriched.retorno_3m = datos.get("retorno_3m")
        enriched.retorno_6m = datos.get("retorno_6m")
        # Weekly data (para análisis multi-timeframe MP/LP)
        if _wk_fetch_ticker:
            try:
                _weekly = _fetch_weekly_data(
                    _wk_fetch_ticker,
                    cedear_ratio if es_cedear else 1,
                    tipo_activo,
                    _ticker_base(ticker),
                )
                enriched.historico_semanal  = _weekly.get("historico_semanal", [])
                enriched.ma_50_semanal      = _weekly.get("ma_50_semanal")
                enriched.ma_200_semanal     = _weekly.get("ma_200_semanal")
                enriched.rsi_semanal        = _weekly.get("rsi_semanal")
                enriched.retorno_1y         = _weekly.get("retorno_1y")
                enriched.retorno_2y         = _weekly.get("retorno_2y")
                enriched.dist_ma200_semanal = _weekly.get("dist_ma200_semanal")
            except Exception:
                pass
    except DataFetchError as exc:
        enriched.error = str(exc)
        enriched.fuente = "fallback"
        enriched.moneda = (
            "USD" if es_cedear or tipo_activo in {"accion_usa", "etf", "indice", "bono_usa"}
            else "ARS"
        )
        enriched.valor_actual = round(precio_promedio_usd * cantidad, 2) if precio_promedio_usd > 0 else 0.0
        if enriched.moneda == "USD":
            enriched.valor_en_usd = enriched.valor_actual
            enriched.valor_en_ars = round(enriched.valor_actual * usd_ars_rate, 2)
            enriched.costo_usd = enriched.valor_actual
        else:
            enriched.valor_en_ars = enriched.valor_actual
            enriched.valor_en_usd = round(enriched.valor_actual / usd_ars_rate, 2) if usd_ars_rate else 0.0
            enriched.costo_usd = round(enriched.valor_actual / usd_ars_rate, 2) if usd_ars_rate else 0.0
        enriched.peso_cartera = 0.0
        enriched.mercado = detect_market(ticker)
        enriched.sector = None
        enriched.industria = None
        enriched.pais = None
        enriched.precio_52w_max = None
        enriched.precio_52w_min = None
        enriched.rsi_14 = None
        enriched.ma_20 = None
        enriched.ma_50 = None
        enriched.volumen_relativo = None
        enriched.historico_1m = []
        enriched.historico_3m = []
        enriched.historico_6m = []
        enriched.retorno_1m = None
        enriched.retorno_3m = None
        enriched.retorno_6m = None

    return enriched


def enrich_portfolio(positions: list[dict]) -> list[EnrichedPosition]:
    """Recibe lista de posiciones y las enriquece con datos de mercado.

    Soporta las columnas opcionales del CSV `valor_usd` y `costo_usd`:
    si están presentes y son > 0, sobreescriben los valores calculados a partir
    de yfinance para P&L y valor total, pero el resto del enriquecimiento
    (RSI, MAs, señal técnica, retornos) sigue ejecutándose normalmente.
    """
    usd_ars_rate = get_usd_ars_rate()
    enriched_positions: list[EnrichedPosition] = []

    for item in positions:
        ep = _enrich_single_position(item, usd_ars_rate)

        # ── Overrides desde CSV ─────────────────────────────────────────────
        def _safe_float(val: object) -> float:
            try:
                return float(val or 0)
            except (ValueError, TypeError):
                return 0.0

        v = _safe_float(item.get("valor_usd"))
        if v > 0:
            ep.valor_en_usd = round(v, 2)
            # valor_actual = total de la posición (consistente con precio*cantidad)
            # → _precio_unitario() divide por cantidad y muestra el precio por unidad correcto
            ep.valor_actual = round(v, 2)
            ep.valor_en_ars = round(v * usd_ars_rate, 2)
            ep.tiene_valor_usd_directo = True

        a = _safe_float(item.get("valor_ars"))
        if a > 0:
            # ARS exacto del broker: sobreescribe la conversión de TC
            ep.valor_en_ars = round(a, 2)
            ep.tiene_valor_ars_directo = True
            # Si no había valor_usd, derivar valor_en_usd a partir del ARS del broker
            if not ep.tiene_valor_usd_directo and usd_ars_rate > 0:
                ep.valor_en_usd = round(a / usd_ars_rate, 2)

        c = _safe_float(item.get("costo_usd"))
        if c > 0:
            ep.costo_usd = round(c, 2)
        # ────────────────────────────────────────────────────────────────────

        enriched_positions.append(ep)

    total_valor_usd = sum(p.valor_en_usd for p in enriched_positions)
    for p in enriched_positions:
        p.peso_cartera = round((p.valor_en_usd / total_valor_usd) * 100.0, 2) if total_valor_usd > 0 else 0.0

    return enriched_positions
