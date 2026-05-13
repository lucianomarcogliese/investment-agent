from src.profile.investor_profile import InvestorProfile
from src.data.market_data import enrich_portfolio, EnrichedPosition
from src.analysis.portfolio_analyzer import analyze_portfolio
import os

from src.agent.llm_agent import ClaudeAgent
from src.output.formatter import format_recommendation


def main() -> None:
    profile = InvestorProfile(
        nombre="Inversor Moderado",
        edad=38,
        perfil_riesgo="moderado",
        objetivos=["crecimiento del capital"],
        horizonte_plazo=24,
        patrimonio_actual=5_000_000.0,
    )
    print("1. InvestorProfile:")
    print(profile)
    print()

    positions = [
        {"ticker": "GGAL.BA", "cantidad": 100, "precio_promedio": 850.0, "tipo_activo": "accion"},
        {"ticker": "PAMP.BA", "cantidad": 200, "precio_promedio": 320.0, "tipo_activo": "accion"},
        {"ticker": "AL30", "cantidad": 1, "precio_promedio": 500_000.0, "tipo_activo": "bono"},
    ]

    try:
        enriched = enrich_portfolio(positions)
    except Exception as exc:
        print("ERROR en enrich_portfolio:", exc)
        enriched = [
            EnrichedPosition(ticker="GGAL.BA", cantidad=100, tipo_activo="accion", precio_promedio=850.0, valor_actual=85000.0, cambio_porcentual=0.0),
            EnrichedPosition(ticker="PAMP.BA", cantidad=200, tipo_activo="accion", precio_promedio=320.0, valor_actual=64000.0, cambio_porcentual=0.0),
            EnrichedPosition(ticker="AL30", cantidad=1, tipo_activo="bono", precio_promedio=500000.0, valor_actual=500000.0, cambio_porcentual=0.0),
        ]

    for position in enriched:
        if position.error:
            print(f"Usando fallback para {position.ticker}: {position.error}")
            position.valor_actual = position.precio_promedio or position.valor_actual
            position.pl = 0.0
            position.volatilidad_30d = 0.08
            position.fuente = "fallback"
            position.moneda = position.moneda or "ARS"

    total_value = sum(p.valor_actual for p in enriched)
    for position in enriched:
        position.peso_cartera = round((position.valor_actual / total_value) * 100.0, 2) if total_value > 0 else 0.0

    print("2. Enriched portfolio:")
    for position in enriched:
        print(position)
    print()

    diagnosis = analyze_portfolio(enriched, profile)
    print("3. PortfolioDiagnosis:")
    print(diagnosis)
    print()

    agent = ClaudeAgent(api_key=os.getenv("ANTHROPIC_API_KEY", None)) if False else None
    try:
        agent = ClaudeAgent()
        recommendation = agent.generate_recommendation(profile, diagnosis, mode="analisis_cartera")
    except Exception as exc:
        recommendation = f"ERROR en generate_recommendation: {exc}"

    print("4. Raw recommendation:")
    print(recommendation)
    print()

    print("5. Formatted recommendation:")
    print(format_recommendation(recommendation))


if __name__ == "__main__":
    main()
