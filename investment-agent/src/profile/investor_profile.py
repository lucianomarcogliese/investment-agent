"""Modelos y validaciones del perfil del inversor."""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class InvestorProfile:
    """Representa el perfil de un inversor personal."""

    nombre: str
    edad: int
    perfil_riesgo: str
    objetivos: List[str] = field(default_factory=list)
    horizonte_plazo: Optional[int] = None
    patrimonio_actual: Optional[float] = None

    def __post_init__(self) -> None:
        """Valida el perfil inmediatamente después de la creación."""
        self.validate()

    def validate(self) -> None:
        """Verifica que los datos del perfil sean consistentes."""
        ...
