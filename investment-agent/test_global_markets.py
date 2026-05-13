#!/usr/bin/env python
"""Test script para validar soporte de mercados globales."""

from src.data.market_data import enrich_portfolio

# Test portfolio con activos locales, USA y globales
test_portfolio = [
    {"ticker": "GGAL.BA", "cantidad": 100, "precio_promedio": 850.0, "tipo_activo": "accion"},
    {"ticker": "SPY", "cantidad": 10, "precio_promedio": 450.0, "tipo_activo": "etf"},
    {"ticker": "AL30", "cantidad": 1, "precio_promedio": 500000.0, "tipo_activo": "bono"},
]

print("Enriqueciendo cartera global...")
enriched = enrich_portfolio(test_portfolio)

print("\n=== RESULTADOS ===\n")
for pos in enriched:
    print(f"Ticker: {pos.ticker}")
    print(f"  Tipo: {pos.tipo_activo}")
    print(f"  Mercado: {pos.mercado}")
    print(f"  Moneda: {pos.moneda}")
    print(f"  Sector: {pos.sector}")
    print(f"  País: {pos.pais}")
    print(f"  Precio Actual: ${pos.valor_actual:.2f}")
    print(f"  52W High: {pos.precio_52w_max}")
    print(f"  52W Low: {pos.precio_52w_min}")
    print(f"  RSI 14: {pos.rsi_14}")
    print(f"  MA20: {pos.ma_20}")
    print(f"  MA50: {pos.ma_50}")
    print(f"  Retorno 1M: {pos.retorno_1m}%")
    print(f"  Retorno 3M: {pos.retorno_3m}%")
    print(f"  Retorno 6M: {pos.retorno_6m}%")
    print(f"  Volumen Relativo: {pos.volumen_relativo}")
    print(f"  Peso Cartera: {pos.peso_cartera}%")
    print()
