#!/usr/bin/env python
"""Demo del análisis técnico profundo."""

from src.analysis.technical_analyzer import analyze_ticker_technical
from src.data.market_data import enrich_portfolio

# Test portfolio con activos diversos
test_portfolio = [
    {"ticker": "GGAL.BA", "cantidad": 100, "precio_promedio": 850.0, "tipo_activo": "accion"},
    {"ticker": "SPY", "cantidad": 10, "precio_promedio": 450.0, "tipo_activo": "etf"},
    {"ticker": "AL30", "cantidad": 1, "precio_promedio": 500000.0, "tipo_activo": "bono"},
]

print("Enriqueciendo cartera global...")
enriched = enrich_portfolio(test_portfolio)

print("\n=== ANÁLISIS TÉCNICO PROFUNDO ===\n")
for pos in enriched:
    print(f"\n{'='*60}")
    print(f"ACTIVO: {pos.ticker} ({pos.tipo_activo.upper()})")
    print(f"{'='*60}")
    
    # Análisis técnico
    tech_analysis = analyze_ticker_technical(pos)
    
    print(f"\n📊 SEÑAL: {tech_analysis['senial']}")
    print(f"   Convicción: {tech_analysis['conviction'].upper()}")
    print(f"   Score Técnico: {tech_analysis['score_tecnico']}/100")
    print(f"   Tendencia: {tech_analysis['tendencia'].upper()}")
    
    print(f"\n📈 INDICADORES:")
    print(f"   RSI 14: {tech_analysis['rsi_14'] or 'N/A'} ({tech_analysis['rsi_zona']})")
    print(f"   Sobre MA20: {'✓' if tech_analysis['esta_sobre_ma20'] else '✗'}")
    print(f"   Sobre MA50: {'✓' if tech_analysis['esta_sobre_ma50'] else '✗'}")
    print(f"   Cruce Dorado: {'✓' if tech_analysis['cruce_dorado'] else '✗'}")
    print(f"   Cruce Muerte: {'✓' if tech_analysis['cruce_muerte'] else '✗'}")
    
    print(f"\n📊 MOMENTUM:")
    print(f"   1 Mes: {tech_analysis['momentum_1m']}")
    print(f"   3 Meses: {tech_analysis['momentum_3m']}")
    print(f"   6 Meses: {tech_analysis['momentum_6m']}")
    
    print(f"\n🎯 PRECIOS SUGERIDOS:")
    print(f"   Entrada: ${tech_analysis['precio_entrada_sugerido'] or 'N/A'}")
    print(f"   Stop Loss: ${tech_analysis['stop_loss_sugerido'] or 'N/A'}")
    print(f"   Target: ${tech_analysis['target_price_sugerido'] or 'N/A'}")
    
    if tech_analysis['distancia_52w_max_pct'] is not None:
        print(f"\n📍 52 SEMANAS:")
        print(f"   Distancia del Máximo: {tech_analysis['distancia_52w_max_pct']:.1f}%")
        print(f"   Distancia del Mínimo: {tech_analysis['distancia_52w_min_pct']:.1f}%")
    
    print(f"\n💬 RESUMEN:")
    print(f"   {tech_analysis['resumen_tecnico']}")

print(f"\n{'='*60}")
