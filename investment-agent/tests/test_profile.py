"""Pruebas del módulo de perfil de inversor."""

from src.profile.investor_profile import InvestorProfile


def test_investor_profile_creation() -> None:
    """Comprueba la creación básica del perfil de inversor."""
    profile = InvestorProfile(nombre="Ana", edad=35, perfil_riesgo="moderado")
    assert profile.nombre == "Ana"
    assert profile.edad == 35
    assert profile.perfil_riesgo == "moderado"


def test_investor_profile_validation() -> None:
    """Comprueba que el método validate existe en el perfil."""
    profile = InvestorProfile(nombre="Juan", edad=28, perfil_riesgo="alto")
    profile.validate()
    assert hasattr(profile, "validate")
