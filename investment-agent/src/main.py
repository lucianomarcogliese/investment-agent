"""Punto de entrada del sistema de recomendación de inversiones."""

from src.analysis.portfolio_analyzer import PortfolioDiagnosis, analyze_portfolio
from src.agent.llm_agent import ClaudeAgent
from src.output.formatter import format_recommendation
from src.profile.investor_profile import InvestorProfile


def main() -> None:
    """Ejecuta el flujo principal del agente de inversión."""
    agent = ClaudeAgent()
    profile = InvestorProfile(
        nombre="",
        edad=0,
        perfil_riesgo="",
    )
    diagnosis: PortfolioDiagnosis
    diagnosis = analyze_portfolio([], profile)
    mensaje = format_recommendation(diagnosis)
    print(mensaje)


if __name__ == "__main__":
    main()
