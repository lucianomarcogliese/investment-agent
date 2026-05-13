"""Formatea los resultados del análisis para mostrar al usuario."""

from typing import List


def format_recommendation(raw_text: str) -> str:
    """Limpia y estructura el texto de recomendación para mostrarlo al usuario."""
    lines: List[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        lines.append(stripped)
    return "\n".join(lines)
