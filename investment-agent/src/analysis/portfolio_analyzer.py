"""Lógica de métricas y diagnóstico de la cartera del inversor."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import yfinance as yf

from src.data.market_data import EnrichedPosition, get_usd_ars_rate
from src.profile.investor_profile import InvestorProfile


@dataclass
class PortfolioDiagnosis:
    """Diagnóstico general de una cartera de inversión."""

    riesgo: str
    rentabilidad_estimada: float
    recomendaciones: List[str] = field(default_factory=list)
    resumen_diagnostico: str = ""
    volatilidad_cartera: Optional[float] = None
    sharpe: Optional[float] = None
    var_95: Optional[float] = None
    hhi: Optional[float] = None
    correlacion_promedio: Optional[float] = None
    valor_total_ars: Optional[float] = None
    valor_total_usd: Optional[float] = None
    exposicion_usd: float = 0.0
    exposicion_ars: float = 0.0
    tipo_cambio_usd_ars: Optional[float] = None
    alertas: List[str] = field(default_factory=list)
    gaps: List[str] = field(default_factory=list)
    rentabilidad_usd: Optional[float] = None
    rentabilidad_ars: Optional[float] = None


def _get_risk_thresholds(profile: InvestorProfile) -> dict[str, float]:
    perfil = profile.perfil_riesgo.lower()
    if perfil == "conservador":
        return {"activo": 0.15, "sector": 0.25, "volatilidad": 0.12, "min_activos": 3}
    if perfil == "moderado":
        return {"activo": 0.20, "sector": 0.35, "volatilidad": 0.20, "min_activos": 4}
    if perfil == "agresivo":
        return {"activo": 0.30, "sector": 0.50, "volatilidad": 0.35, "min_activos": 5}
    return {"activo": 0.20, "sector": 0.35, "volatilidad": 0.20, "min_activos": 4}


def _normalize_currency_values(positions: List[EnrichedPosition], usd_ars_rate: float) -> None:
    """Normalize valor_en_usd, valor_en_ars, and costo_usd for positions without enrichment data."""
    for position in positions:
        if position.valor_en_usd and position.valor_en_usd > 0:
            continue
        if position.moneda and position.moneda.upper() == "USD" and position.valor_actual > 0:
            position.valor_en_usd = position.valor_actual
        elif position.moneda and position.moneda.upper() == "ARS" and position.valor_actual > 0:
            position.valor_en_usd = round(position.valor_actual / usd_ars_rate, 2) if usd_ars_rate else position.valor_actual
        elif position.valor_actual > 0:
            position.valor_en_usd = position.valor_actual
        elif position.precio_promedio and position.cantidad:
            if position.moneda and position.moneda.upper() == "USD":
                position.valor_en_usd = round(position.precio_promedio * position.cantidad, 2)
            else:
                position.valor_en_usd = round((position.precio_promedio * position.cantidad) / usd_ars_rate, 2) if usd_ars_rate else round(position.precio_promedio * position.cantidad, 2)
        else:
            position.valor_en_usd = 0.0

        if not position.valor_en_ars or position.valor_en_ars <= 0:
            if position.moneda and position.moneda.upper() == "ARS":
                position.valor_en_ars = position.valor_actual
            elif position.moneda and position.moneda.upper() == "USD":
                position.valor_en_ars = round(position.valor_actual * usd_ars_rate, 2)
            elif position.valor_en_usd:
                position.valor_en_ars = round(position.valor_en_usd * usd_ars_rate, 2)
            else:
                position.valor_en_ars = 0.0

        if position.costo_usd <= 0 and position.precio_promedio and position.cantidad:
            if position.moneda and position.moneda.upper() == "USD":
                position.costo_usd = round(position.precio_promedio * position.cantidad, 2)
            else:
                position.costo_usd = round((position.precio_promedio * position.cantidad) / usd_ars_rate, 2) if usd_ars_rate else round(position.precio_promedio * position.cantidad, 2)


SECTOR_MAP = {
    "GGAL.BA": "Financiero",
    "BMA.BA": "Financiero",
    "BBAR.BA": "Financiero",
    "PAMP.BA": "Energía",
    "YPF.BA": "Energía",
    "VIST.BA": "Energía",
    "TXAR.BA": "Materiales",
    "ALUA.BA": "Materiales",
    "TECO2.BA": "Telecomunicaciones",
    "TGSU2.BA": "Utilities",
    "BYMA.BA": "Financiero",
    "SUPV.BA": "Financiero",
    "LOMA.BA": "Materiales",
    "CRES.BA": "Consumo",
    "IRSA.BA": "Real Estate",
    "SPY": "ETF - USA Broad Market",
    "QQQ": "ETF - Tecnología USA",
    "VTI": "ETF - USA Total Market",
    "IWM": "ETF - Small Cap USA",
    "EEM": "ETF - Emergentes",
    "GLD": "ETF - Oro",
    "TLT": "ETF - Bonos Tesoro USA",
    "XLE": "ETF - Energía USA",
    "XLF": "ETF - Financiero USA",
    "AAPL": "Tecnología",
    "MSFT": "Tecnología",
    "GOOGL": "Tecnología",
    "AMZN": "Consumo/Tech",
    "META": "Tecnología",
    "TSLA": "Automotriz/Tech",
    "NVDA": "Semiconductores",
    "JPM": "Financiero",
    "BAC": "Financiero",
    "XOM": "Energía",
    "CVX": "Energía",
    "KO": "Consumo",
    "PEP": "Consumo",
    "WMT": "Retail",
    "DIS": "Entretenimiento",
    "MELI": "E-commerce Latam",
    "GLOB": "Tecnología Latam",
}


def _get_risk_free_rate() -> float:
    try:
        return float(os.getenv("RISK_FREE_RATE_ARS", "0.70"))
    except ValueError:
        return 0.70


def _asset_returns(position: EnrichedPosition) -> Optional[np.ndarray]:
    precios = [data.precio_cierre for data in position.datos_historicos if data.precio_cierre is not None]
    if len(precios) < 2:
        return None
    precios_arr = np.array(precios, dtype=float)
    returns = precios_arr[1:] / precios_arr[:-1] - 1.0
    return returns if len(returns) > 0 else None


def _annualized_return(position: EnrichedPosition) -> Optional[float]:
    if position.precio_promedio and position.precio_promedio > 0:
        if position.costo_usd and position.costo_usd > 0 and position.valor_en_usd is not None:
            total_return = position.valor_en_usd / position.costo_usd - 1.0
        else:
            total_return = position.valor_actual / position.precio_promedio - 1.0
        returns = _asset_returns(position)
        if returns is None or len(returns) < 2:
            return total_return
        period_days = len(returns)
        if period_days == 0:
            return total_return
        return (1 + total_return) ** (252 / period_days) - 1.0
    return None


def _valor_ars_pos(position: EnrichedPosition, usd_ars_rate: float) -> float:
    """Valor total en ARS de una posición, priorizando datos directos del broker."""
    if getattr(position, "tiene_valor_ars_directo", False) and position.valor_en_ars > 0:
        return position.valor_en_ars
    if getattr(position, "tiene_valor_usd_directo", False) and position.valor_en_usd > 0:
        return round(position.valor_en_usd * usd_ars_rate, 2)
    if position.valor_en_ars and position.valor_en_ars > 0:
        return position.valor_en_ars
    return 0.0


def calcular_rentabilidad(positions: List[EnrichedPosition], usd_ars_rate: float = 0.0) -> float:
    """Rentabilidad total de la cartera en ARS (retorna porcentaje).

    Prioridades de valor:
      1. valor_en_ars con tiene_valor_ars_directo  → ARS exacto del broker
      2. valor_en_usd con tiene_valor_usd_directo  → USD del broker × TC actual
      3. valor_en_ars de yfinance

    Prioridades de costo para CEDEARs:
      1. costo_usd del CSV × TC actual
      2. precio_promedio_original (ARS ingresado por el usuario) × cantidad
    """
    if not usd_ars_rate or usd_ars_rate <= 0:
        usd_ars_rate = get_usd_ars_rate()

    total_costo = 0.0
    total_valor = 0.0

    for p in positions:
        tipo = (p.tipo_activo or "").lower()
        moneda = (p.moneda or "ARS").upper()
        cantidad = max(p.cantidad, 1)

        # ── Valor actual en ARS ─────────────────────────────────────────────
        if getattr(p, "tiene_valor_ars_directo", False) and p.valor_en_ars > 0:
            valor_ars = p.valor_en_ars
        elif getattr(p, "tiene_valor_usd_directo", False) and p.valor_en_usd > 0:
            valor_ars = p.valor_en_usd * usd_ars_rate
        elif p.valor_en_ars and p.valor_en_ars > 0:
            valor_ars = p.valor_en_ars
        elif moneda == "USD":
            valor_ars = p.valor_actual * usd_ars_rate
        else:
            valor_ars = p.valor_actual

        # ── Costo en ARS ────────────────────────────────────────────────────
        if tipo in {"bono", "bono_usa", "renta fija"}:
            costo_ars = valor_ars  # sin precio de mercado → P&L = 0
        elif tipo == "cedear":
            if p.costo_usd and p.costo_usd > 0:
                costo_ars = p.costo_usd * usd_ars_rate
            elif p.precio_promedio_original and p.precio_promedio_original > 0:
                costo_ars = p.precio_promedio_original * cantidad
            else:
                # precio_promedio para CEDEARs está en USD
                costo_ars = (p.precio_promedio or 0.0) * usd_ars_rate * cantidad
        elif moneda == "USD":
            costo_ars = (p.precio_promedio or 0.0) * usd_ars_rate * cantidad
        else:
            costo_ars = (p.precio_promedio or 0.0) * cantidad

        total_valor += valor_ars
        total_costo += costo_ars

    if total_costo <= 0:
        return 0.0
    return (total_valor - total_costo) / total_costo * 100


def _portfolio_volatility(positions: List[EnrichedPosition], weights: np.ndarray) -> Optional[float]:
    returns_matrix = []
    for position in positions:
        fuente_value = getattr(position, "fuente", "") or ""
        if str(fuente_value).lower() == "fallback":
            continue
        asset_returns = _asset_returns(position)
        if asset_returns is not None:
            returns_matrix.append(asset_returns[-min(len(asset_returns), 252):])

    if len(returns_matrix) == 1:
        asset_std = float(np.std(returns_matrix[0], ddof=1))
        return float(asset_std * np.sqrt(252))
    if len(returns_matrix) == 0:
        volatilities = np.array([float(p.volatilidad_30d or 0.0) for p in positions], dtype=float)
        if volatilities.size == 0:
            return None
        return float(np.dot(np.array(weights, dtype=float), volatilities))

    min_len = min(len(r) for r in returns_matrix)
    aligned = np.array([r[-min_len:] for r in returns_matrix], dtype=float)
    trimmed_weights = np.array(weights[: aligned.shape[0]], dtype=float)
    cov = np.cov(aligned)
    return float(np.sqrt(trimmed_weights.T @ cov @ trimmed_weights) * np.sqrt(252))


def _portfolio_var(positions: List[EnrichedPosition], weights: np.ndarray) -> Optional[float]:
    total_value = sum(
        (p.valor_en_ars if p.valor_en_ars and p.valor_en_ars > 0 else p.valor_actual)
        for p in positions
    )
    returns_matrix = []
    for position in positions:
        fuente_value = getattr(position, "fuente", "") or ""
        if str(fuente_value).lower() == "fallback":
            continue
        asset_returns = _asset_returns(position)
        if asset_returns is not None:
            returns_matrix.append(asset_returns[-min(len(asset_returns), 252):])

    volatility = _portfolio_volatility(positions, weights)
    if len(returns_matrix) < 1 or volatility is None or volatility == 0:
        if total_value <= 0 or volatility is None or volatility == 0:
            return None
        return float(total_value * volatility * 1.645 / np.sqrt(252))

    min_len = min(len(r) for r in returns_matrix)
    aligned = np.array([r[-min_len:] for r in returns_matrix], dtype=float)
    portfolio_returns = np.dot(np.array(weights[: aligned.shape[0]], dtype=float), aligned)
    if portfolio_returns.size == 0:
        return None
    return float(-np.percentile(portfolio_returns, 5) * total_value)


def _is_equity_position(position: EnrichedPosition) -> bool:
    tipo = (position.tipo_activo or "").lower()
    return tipo in {"accion", "acciones", "etf", "cedear"} or position.ticker.upper().endswith(".BA")


def _are_renta_variable_positions(positions: List[EnrichedPosition]) -> bool:
    return all(
        (p.tipo_activo or "").lower() in {"accion", "acciones", "etf", "cedear"} or p.ticker.upper().endswith(".BA")
        for p in positions
    )


def _pair_correlation_from_yfinance(positions: List[EnrichedPosition]) -> float:
    tickers = [p.ticker for p in positions]
    try:
        history = yf.download(tickers, period="30d", interval="1d", actions=False, auto_adjust=False)
        closes = history["Close"].dropna()
        if closes.shape[0] < 2 or closes.shape[1] < 2:
            raise ValueError("Historial insuficiente para correlación")
        returns = closes.pct_change().dropna()
        corr_matrix = returns.corr()
        return float(corr_matrix.iloc[0, 1])
    except Exception:
        return 0.75


def _average_correlation(positions: List[EnrichedPosition]) -> Optional[float]:
    returns_matrix = []
    for position in positions:
        fuente_value = getattr(position, "fuente", "") or ""
        if str(fuente_value).lower() == "fallback":
            continue
        asset_returns = _asset_returns(position)
        if asset_returns is not None:
            returns_matrix.append(asset_returns[-min(len(asset_returns), 252):])
    if len(returns_matrix) < 2:
        return 0.75
    min_len = min(len(r) for r in returns_matrix)
    aligned = np.array([r[-min_len:] for r in returns_matrix], dtype=float)
    corr = np.corrcoef(aligned)
    n = corr.shape[0]
    if n <= 1:
        return 0.75
    upper = corr[np.triu_indices(n, k=1)]
    return float(np.nanmean(upper))


def _asset_sector_totals(positions: List[EnrichedPosition]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for position in positions:
        sector = getattr(position, "sector", None)
        if not sector:
            sector = SECTOR_MAP.get(position.ticker.upper(), "Otro")
        totals[sector] = totals.get(sector, 0.0) + position.valor_en_usd
    return totals


def _detect_gaps(positions: List[EnrichedPosition], profile: InvestorProfile) -> List[str]:
    gaps: List[str] = []
    perfil = profile.perfil_riesgo.lower()
    asset_types = {p.tipo_activo.lower() for p in positions if p.tipo_activo}
    monedas = {p.moneda.upper() for p in positions if p.moneda}

    if perfil in {"moderado", "agresivo"}:
        if not any(tipo in asset_types for tipo in {"accion", "etf", "cedear"}):
            gaps.append("No hay exposición suficiente a renta variable.")
        if not any(moneda == "USD" for moneda in monedas):
            gaps.append("No hay cobertura en USD para el perfil seleccionado.")
    if perfil == "conservador":
        if not any(tipo in asset_types for tipo in {"bono", "renta fija", "fci"}):
            gaps.append("No hay instrumentos de renta fija en la cartera.")
    return gaps


def _build_summary(
    profile: InvestorProfile,
    rentabilidad: float,
    volatility: Optional[float],
    sharpe: Optional[float],
    var_95: Optional[float],
    hhi: Optional[float],
    alerts: List[str],
    gaps: List[str],
    total_ars: Optional[float],
    total_usd: Optional[float],
    exposicion_usd: float,
    exposicion_ars: float,
    tipo_cambio: Optional[float],
) -> str:
    partes = [
        f"Perfil: {profile.perfil_riesgo.capitalize()}.",
        f"Rentabilidad estimada de la cartera: {rentabilidad:.2f}%.",
    ]
    if volatility is not None:
        partes.append(f"Volatilidad anual estimada: {volatility:.2%}.")
    if sharpe is not None:
        partes.append(f"Ratio de Sharpe: {sharpe:.2f}.")
    if var_95 is not None:
        partes.append(f"VaR 95% a 1 día estimado: {var_95:,.2f} ARS.")
    if total_usd is not None and total_ars is not None:
        partes.append(
            f"Valor estimado: {total_ars:,.0f} ARS / {total_usd:,.2f} USD."
        )
    partes.append(f"Exposición aproximada: {exposicion_ars:.2f}% ARS, {exposicion_usd:.2f}% USD.")
    if tipo_cambio is not None:
        partes.append(f"Tipo de cambio usado: 1 USD = {tipo_cambio:,.2f} ARS.")
    if hhi is not None:
        partes.append(f"Índice de concentración HHI: {hhi:.4f}.")
    if alerts:
        partes.append("Alertas principales: " + " ".join(alerts[:2]))
    if gaps:
        partes.append("Gaps detectados: " + " ".join(gaps[:2]))
    return " ".join(partes)


def calculate_metrics(positions: List[EnrichedPosition]) -> dict[str, float]:
    """Calcula métricas clave de la cartera."""
    total_valor = sum(p.valor_en_usd for p in positions)
    weights = np.array([p.valor_en_usd / total_valor if total_valor > 0 else 0.0 for p in positions])
    volatility = _portfolio_volatility(positions, weights)
    hhi = float(np.sum(weights ** 2)) if len(weights) > 0 else 0.0
    avg_corr = _average_correlation(positions)
    return {
        "volatilidad_cartera": float(volatility) if volatility is not None else 0.0,
        "hhi": hhi,
        "correlacion_promedio": float(avg_corr) if avg_corr is not None else 0.0,
    }


def analyze_portfolio(
    positions: List[EnrichedPosition], profile: InvestorProfile
) -> PortfolioDiagnosis:
    """Analiza la cartera y genera un diagnóstico completo."""
    diagnosis = PortfolioDiagnosis(riesgo=profile.perfil_riesgo, rentabilidad_estimada=0.0)
    if not positions:
        diagnosis.resumen_diagnostico = (
            "La cartera está vacía. No hay activos para analizar, por favor agregue posiciones para obtener un diagnóstico completo."
        )
        return diagnosis

    usd_ars_rate = get_usd_ars_rate()
    _normalize_currency_values(positions, usd_ars_rate)

    total_value_usd = sum(p.valor_en_usd for p in positions)
    total_value_ars = sum(_valor_ars_pos(p, usd_ars_rate) for p in positions)
    if total_value_usd <= 0:
        diagnosis.resumen_diagnostico = (
            "La cartera tiene valor cero o negativo en USD. Verifique los datos de las posiciones antes de continuar."
        )
        return diagnosis

    weights = np.array([p.valor_en_usd / total_value_usd for p in positions])
    for position, weight in zip(positions, weights):
        position.peso_cartera = round(weight * 100.0, 2)

    riesgo = profile.perfil_riesgo.lower()
    thresholds = _get_risk_thresholds(profile)
    alerts: List[str] = []
    sector_totals = _asset_sector_totals(positions)
    for position, weight in zip(positions, weights):
        if weight > thresholds["activo"]:
            alerts.append(
                f"Concentración excesiva en {position.ticker}: {weight:.2%}, supera el umbral de {thresholds['activo']:.0%}."
            )
    for sector, value in sector_totals.items():
        if value / total_value_usd > thresholds["sector"]:
            alerts.append(
                f"Concentración excesiva en sector {sector}: {(value/total_value_usd):.2%}, supera el umbral de {thresholds['sector']:.0%}."
            )

    volatility = _portfolio_volatility(positions, weights)
    if volatility is not None and volatility > thresholds["volatilidad"]:
        alerts.append(
            f"Volatilidad de cartera demasiado alta: {volatility:.2%}, el umbral para el perfil es {thresholds['volatilidad']:.0%}."
        )

    avg_corr = _average_correlation(positions)
    if avg_corr is not None and avg_corr > 0.85:
        alerts.append(
            f"Alta correlación entre activos: {avg_corr:.2f}, indica diversificación reducida."
        )

    if len(positions) < thresholds["min_activos"]:
        alerts.append(
            f"La cartera tiene {len(positions)} activos, menos de los {thresholds['min_activos']} recomendados para el perfil {profile.perfil_riesgo}."
        )

    usd_exposure_value = sum(
        p.valor_en_usd
        for p in positions
        if p.moneda == "USD" or p.tipo_activo in {"cedear", "accion_usa", "etf", "indice", "bono_usa"}
    )
    exposicion_usd = float(usd_exposure_value / total_value_usd) if total_value_usd > 0 else 0.0
    exposicion_ars = 1.0 - exposicion_usd

    if riesgo == "moderado" and exposicion_usd < 0.30:
        alerts.append("Baja cobertura cambiaria para el perfil moderado: menos del 30% en USD.")
    if riesgo == "agresivo" and exposicion_usd < 0.50:
        alerts.append("Baja cobertura cambiaria para el perfil agresivo: menos del 50% en USD.")

    gaps = _detect_gaps(positions, profile)
    rentabilidad_pct = calcular_rentabilidad(positions, usd_ars_rate)
    risk_free = _get_risk_free_rate()
    sharpe = None
    if volatility and volatility > 0:
        # Sharpe usa la rentabilidad como fracción anualizada
        sharpe = (rentabilidad_pct / 100.0 - risk_free) / volatility

    var_95 = _portfolio_var(positions, weights)
    hhi = float(np.sum(weights ** 2))

    diagnosis.rentabilidad_estimada = round(rentabilidad_pct, 2)
    diagnosis.rentabilidad_usd = round(rentabilidad_pct, 2)
    diagnosis.rentabilidad_ars = round(rentabilidad_pct, 2)
    diagnosis.volatilidad_cartera = float(volatility) if volatility is not None else None
    diagnosis.sharpe = float(sharpe) if sharpe is not None else None
    diagnosis.var_95 = float(var_95) if var_95 is not None else None
    diagnosis.hhi = float(hhi)
    diagnosis.correlacion_promedio = float(avg_corr) if avg_corr is not None else None
    diagnosis.valor_total_ars = float(total_value_ars)
    diagnosis.valor_total_usd = float(total_value_usd)
    diagnosis.exposicion_usd = round(exposicion_usd * 100.0, 2)
    diagnosis.exposicion_ars = round(exposicion_ars * 100.0, 2)
    diagnosis.tipo_cambio_usd_ars = float(total_value_ars / total_value_usd) if total_value_usd > 0 else None
    diagnosis.alertas = alerts
    diagnosis.gaps = gaps
    diagnosis.recomendaciones = [
        "Revisar la diversificación de activos y sectores.",
        "Alinear la exposición con el perfil de riesgo y el horizonte 12 meses." if riesgo != "conservador" else "Considerar mayor selección de instrumentos de renta fija de calidad."
    ]
    diagnosis.resumen_diagnostico = _build_summary(
        profile,
        rentabilidad_pct,
        volatility,
        sharpe,
        var_95,
        hhi,
        alerts,
        gaps,
        diagnosis.valor_total_ars,
        diagnosis.valor_total_usd,
        diagnosis.exposicion_usd,
        diagnosis.exposicion_ars,
        diagnosis.tipo_cambio_usd_ars,
    )
    return diagnosis
