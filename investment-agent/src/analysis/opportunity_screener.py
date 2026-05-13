"""Screener de oportunidades de inversión globales basado en análisis técnico."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Dict, List, Optional

from src.analysis.technical_analyzer import analyze_ticker_technical
from src.data.market_data import enrich_portfolio
from src.utils.balanz_instruments import ACCIONES_BCBA, BONOS_BALANZ

# Nombres legibles para los CEDEARs disponibles en Balanz
_CEDEAR_NOMBRES: Dict[str, str] = {
    "AAPL":  "Apple",
    "MSFT":  "Microsoft",
    "GOOGL": "Alphabet",
    "AMZN":  "Amazon",
    "META":  "Meta Platforms",
    "NVDA":  "NVIDIA",
    "TSLA":  "Tesla",
    "BRKB":  "Berkshire Hathaway B",
    "MELI":  "MercadoLibre",
    "GLOB":  "Globant",
    "JPM":   "JPMorgan Chase",
    "BAC":   "Bank of America",
    "DIS":   "Walt Disney",
    "NFLX":  "Netflix",
    "PYPL":  "PayPal",
    "XOM":   "ExxonMobil",
    "CVX":   "Chevron",
    "KO":    "Coca-Cola",
    "PEP":   "PepsiCo",
    "WMT":   "Walmart",
    "BABA":  "Alibaba",
    "UBER":  "Uber",
    "AMD":   "Advanced Micro Devices",
    "INTC":  "Intel",
    "ORCL":  "Oracle",
    "IBM":   "IBM",
    "QCOM":  "Qualcomm",
    "AVGO":  "Broadcom",
    "SPY":   "SPDR S&P 500 ETF",
    "QQQ":   "Invesco QQQ (Nasdaq 100)",
    "NU":    "Nu Holdings",
}

TICKER_NAMES: Dict[str, str] = {
    # CEDEARs Balanz — screened por subyacente NYSE, precio dividido por ratio
    **_CEDEAR_NOMBRES,
    # Acciones BCBA Panel Líder
    **ACCIONES_BCBA,
    # Bonos soberanos Balanz
    **BONOS_BALANZ,
}

DEFAULT_WATCHLIST: List[str] = list(TICKER_NAMES.keys())

_BOND_TICKERS: set = set(BONOS_BALANZ.keys())


def _screen_single_ticker(ticker: str) -> Optional[Dict]:
    """Enriquece y analiza un ticker. Retorna dict si score >= 55, None en caso contrario."""
    pos_dict: Dict = {"ticker": ticker, "cantidad": 1, "precio_promedio": 0.0}
    if ticker in _BOND_TICKERS:
        pos_dict["tipo_activo"] = "bono"

    positions = enrich_portfolio([pos_dict])
    if not positions:
        print(f"[screener] Sin datos para {ticker}")
        return None

    pos = positions[0]
    tech = analyze_ticker_technical(pos)

    score_m = tech.get("score_momentum", tech["score_tecnico"])
    if score_m < 55:
        return None

    print(
        f"[SCREENER] {ticker}: metodo={tech.get('metodo_entrada')} "
        f"rr={tech.get('rr_ratio')}"
    )
    return {
        "ticker": ticker,
        "nombre": TICKER_NAMES.get(ticker, ticker),
        "sector": pos.sector or "N/D",
        "mercado": pos.mercado or "N/D",
        "precio_actual": pos.valor_actual,
        "moneda": pos.moneda or "N/D",
        "retorno_1m": pos.retorno_1m,
        "retorno_3m": pos.retorno_3m,
        "retorno_6m": pos.retorno_6m,
        "score_momentum": score_m,
        "score_tecnico": tech["score_tecnico"],
        "señal": tech["señal"],
        "conviction": tech["conviction"],
        "rsi_14": pos.rsi_14,
        "tendencia": tech["tendencia"],
        "precio_entrada_sugerido": tech["precio_entrada_sugerido"],
        "stop_loss_sugerido": tech["stop_loss_sugerido"],
        "target_price_sugerido": tech["target_price_sugerido"],
        "resumen_tecnico": tech["resumen_tecnico"],
        "metodo_entrada": tech.get("metodo_entrada"),
        "rr_ratio": tech.get("rr_ratio"),
        "soportes_detectados": tech.get("soportes_detectados", []),
        "resistencias_detectadas": tech.get("resistencias_detectadas", []),
        "nivel_soporte_fib": tech.get("nivel_soporte_fib"),
    }


def screen_opportunities(
    watchlist: Optional[List[str]] = None,
    sectores: Optional[List[str]] = None,
    mercados: Optional[List[str]] = None,
    top_n: int = 10,
) -> List[Dict]:
    """
    Busca los mejores tickers por análisis técnico.

    Args:
        watchlist: Lista de tickers a analizar. Si es None usa DEFAULT_WATCHLIST.
        sectores:  Filtrar resultados a estos sectores (match exacto contra pos.sector).
        mercados:  Filtrar resultados a estos mercados (match exacto contra pos.mercado).
        top_n:     Máximo de resultados a retornar.

    Returns:
        Lista de dicts con análisis técnico, ordenados por score_tecnico descendente.
    """
    tickers = watchlist if watchlist is not None else DEFAULT_WATCHLIST
    results: List[Dict] = []

    with ThreadPoolExecutor(max_workers=10) as executor:
        future_to_ticker = {
            executor.submit(_screen_single_ticker, t): t
            for t in tickers
        }
        for future, ticker in future_to_ticker.items():
            try:
                result = future.result(timeout=8)
                if result is not None:
                    results.append(result)
            except FuturesTimeoutError:
                print(f"[screener] Timeout (8s) procesando {ticker}")
            except Exception as exc:
                print(f"[screener] Error procesando {ticker}: {exc}")

    if sectores:
        results = [r for r in results if r["sector"] in sectores]
    if mercados:
        results = [r for r in results if r["mercado"] in mercados]

    results.sort(key=lambda x: x.get("score_momentum", x["score_tecnico"]), reverse=True)
    return results[:top_n]
