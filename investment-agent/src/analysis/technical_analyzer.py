"""Análisis técnico profundo para activos individuales."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.market_data import EnrichedPosition

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Indicadores base (sin cambios)
# ---------------------------------------------------------------------------

def _detect_golden_cross(ma_20: Optional[float], ma_50: Optional[float], historico_1m: List[float]) -> bool:
    """Detecta si hubo cruce dorado (MA20 cruzó arriba de MA50) en los últimos 20 días."""
    if not ma_20 or not ma_50 or len(historico_1m) < 20:
        return False

    close_arr = np.array(historico_1m[-20:], dtype=float)
    if len(close_arr) < 20:
        return False

    ma20_recent = pd.Series(close_arr).rolling(20).mean().iloc[-1]
    ma50_recent = pd.Series(close_arr).rolling(50).mean().iloc[-1] if len(close_arr) >= 50 else None

    if ma50_recent is None:
        ma50_recent = ma_50

    if ma20_recent > ma50_recent:
        idx_early = max(0, len(close_arr) // 2)
        ma20_early = pd.Series(close_arr[:idx_early]).rolling(20).mean().iloc[-1] if len(close_arr[:idx_early]) >= 20 else None
        ma50_early = pd.Series(close_arr[:idx_early]).rolling(50).mean().iloc[-1] if len(close_arr[:idx_early]) >= 50 else None

        if ma20_early and ma50_early and ma20_early <= ma50_early:
            return True

    return False


def _detect_death_cross(ma_20: Optional[float], ma_50: Optional[float], historico_1m: List[float]) -> bool:
    """Detecta si hubo cruce de muerte (MA20 cruzó abajo de MA50) en los últimos 20 días."""
    if not ma_20 or not ma_50 or len(historico_1m) < 20:
        return False

    close_arr = np.array(historico_1m[-20:], dtype=float)
    if len(close_arr) < 20:
        return False

    ma20_recent = pd.Series(close_arr).rolling(20).mean().iloc[-1]
    ma50_recent = pd.Series(close_arr).rolling(50).mean().iloc[-1] if len(close_arr) >= 50 else None

    if ma50_recent is None:
        ma50_recent = ma_50

    if ma20_recent < ma50_recent:
        idx_early = max(0, len(close_arr) // 2)
        ma20_early = pd.Series(close_arr[:idx_early]).rolling(20).mean().iloc[-1] if len(close_arr[:idx_early]) >= 20 else None
        ma50_early = pd.Series(close_arr[:idx_early]).rolling(50).mean().iloc[-1] if len(close_arr[:idx_early]) >= 50 else None

        if ma20_early and ma50_early and ma20_early >= ma50_early:
            return True

    return False


def _classify_rsi_zone(rsi: Optional[float]) -> str:
    """Clasifica el RSI en una zona: sobrecomprado, neutral, sobrevendido."""
    if rsi is None:
        return "neutral"
    if rsi > 70:
        return "sobrecomprado"
    if rsi < 30:
        return "sobrevendido"
    return "neutral"


def _classify_momentum(retorno_pct: Optional[float]) -> str:
    """Clasifica el momentum basado en retorno porcentual."""
    if retorno_pct is None:
        return "neutral"
    if retorno_pct > 10:
        return "fuerte_alcista"
    if retorno_pct > 3:
        return "alcista"
    if retorno_pct < -10:
        return "fuerte_bajista"
    if retorno_pct < -3:
        return "bajista"
    return "neutral"


def _calculate_support_resistance(historico: List[float]) -> Tuple[Optional[float], Optional[float]]:
    """Calcula soporte (mínimo reciente 20d) y resistencia (máximo reciente 20d)."""
    if not historico or len(historico) < 5:
        return None, None

    recent = historico[-20:] if len(historico) >= 20 else historico
    arr = np.array(recent, dtype=float)

    return float(np.min(arr)), float(np.max(arr))


def _calculate_score_momentum(
    position: EnrichedPosition, rs_vs_spy: Optional[float] = None
) -> float:
    """Score de momentum de precio puro (0-100). No deriva señales — solo mide fuerza."""
    score = 50.0

    # Tendencia de precio — 1M (peso 20%)
    if position.retorno_1m is not None:
        if position.retorno_1m > 5:      score += 15
        elif position.retorno_1m > 0:    score += 7
        elif position.retorno_1m < -10:  score -= 15
        elif position.retorno_1m < 0:    score -= 7

    # Tendencia de precio — 3M (peso 20%)
    if position.retorno_3m is not None:
        if position.retorno_3m > 10:     score += 15
        elif position.retorno_3m > 0:    score += 7
        elif position.retorno_3m < -20:  score -= 15
        elif position.retorno_3m < 0:    score -= 7

    # Posición relativa a medias móviles (peso 30%)
    sobre_ma20 = bool(position.ma_20 and position.valor_actual and position.valor_actual > position.ma_20)
    sobre_ma50 = bool(position.ma_50 and position.valor_actual and position.valor_actual > position.ma_50)
    bajo_ma20  = bool(position.ma_20 and position.valor_actual and position.valor_actual < position.ma_20)
    bajo_ma50  = bool(position.ma_50 and position.valor_actual and position.valor_actual < position.ma_50)

    if sobre_ma20 and sobre_ma50:   score += 15
    elif sobre_ma20 or sobre_ma50:  score += 7
    elif bajo_ma20 and bajo_ma50:   score -= 15

    # RSI — solo extremos (peso 20%)
    if position.rsi_14 is not None:
        if position.rsi_14 < 30:       score += 10   # sobrevendido → rebote
        elif position.rsi_14 > 80:     score -= 20   # sobrecomprado extremo → riesgo alto
        elif position.rsi_14 > 75:     score -= 12   # sobrecomprado moderado

    # Fuerza relativa vs mercado (peso 10%)
    if rs_vs_spy is not None:
        if rs_vs_spy > 1.1:   score += 5
        elif rs_vs_spy < 0.9: score -= 5

    return float(np.clip(score, 0, 100))


def _signal_from_score(score: float) -> str:
    """Determina señal (COMPRAR, MANTENER, REDUCIR, VENDER) desde score."""
    if score >= 65:
        return "COMPRAR"
    if score >= 45:
        return "MANTENER"
    if score >= 25:
        return "REDUCIR"
    return "VENDER"


def _conviction_from_score(score: float) -> str:
    """Determina convicción (alta, media, baja) desde score."""
    if score >= 75 or score <= 25:
        return "alta"
    if score >= 60 or score <= 40:
        return "media"
    return "baja"


def _determine_signal(
    position: EnrichedPosition, technical_data: Dict[str, Any]
) -> Tuple[str, str]:
    """Determina señal y convicción contando señales positivas y negativas independientes."""
    ret_1m = technical_data.get("retorno_1m") or 0
    ret_3m = technical_data.get("retorno_3m") or 0
    ret_6m = technical_data.get("retorno_6m") or 0
    rsi    = technical_data.get("rsi_14") or 50
    sobre_ma20   = technical_data.get("esta_sobre_ma20", False)
    sobre_ma50   = technical_data.get("esta_sobre_ma50", False)
    bajo_ma20    = technical_data.get("esta_bajo_ma20", False)
    bajo_ma50    = technical_data.get("esta_bajo_ma50", False)
    cruce_dorado = technical_data.get("cruce_dorado", False)
    cruce_muerte = technical_data.get("cruce_muerte", False)
    rs_spy = technical_data.get("rs_vs_spy") or 1.0

    # Override: RSI extremo tiene prioridad sobre el conteo de señales
    if rsi > 80 and ret_1m > 0.5:
        return ("REDUCIR", "alta")

    positivas = 0
    negativas = 0

    if ret_1m > 3:
        positivas += 1
    elif ret_1m < 0 and ret_1m > -5 and ret_3m > 0:
        pass  # corrección menor (-5% a 0%) dentro de tendencia positiva → no penalizar
    elif ret_1m < -5:
        negativas += 1

    if ret_3m > 5:     positivas += 2   # peso doble: 3M es la señal más estable
    elif ret_3m < -10: negativas += 2

    if ret_6m > 10:    positivas += 1
    elif ret_6m < -15: negativas += 1

    if sobre_ma20 and sobre_ma50:  positivas += 2
    elif bajo_ma20 and bajo_ma50:  negativas += 2

    if cruce_dorado: positivas += 2
    if cruce_muerte: negativas += 2

    if rsi < 35:  positivas += 1   # sobrevendido → oportunidad de rebote
    if rsi > 75:  negativas += 1   # sobrecomprado → riesgo de corrección

    if rs_spy > 1.15:  positivas += 1
    if rs_spy < 0.85:  negativas += 1

    diferencia = positivas - negativas

    if diferencia >= 5:   return ("COMPRAR", "alta")
    if diferencia >= 2:   return ("COMPRAR", "media")
    if diferencia >= 1:   return ("MANTENER", "media")
    if diferencia >= -2:  return ("MANTENER", "baja")
    if diferencia >= -3:  return ("REDUCIR", "media")
    return ("VENDER", "alta")


def _calculate_trend(position: EnrichedPosition) -> str:
    """Determina tendencia: alcista, bajista, lateral."""
    if position.retorno_3m is not None:
        if position.retorno_3m > 5:
            return "alcista"
        if position.retorno_3m < -5:
            return "bajista"

    if position.ma_50 and position.valor_actual:
        if position.valor_actual > position.ma_50 * 1.05:
            return "alcista"
        if position.valor_actual < position.ma_50 * 0.95:
            return "bajista"

    return "lateral"


# ---------------------------------------------------------------------------
# Indicadores avanzados (nuevos)
# ---------------------------------------------------------------------------

def _calculate_macd(prices: List[float]) -> Dict[str, Any]:
    """Calcula MACD (EMA12 − EMA26), línea de señal (EMA9) e histograma."""
    null: Dict[str, Any] = {
        "macd_linea": None,
        "macd_señal": None,
        "macd_histograma": None,
        "macd_cruce_alcista": None,
        "macd_cruce_bajista": None,
    }
    if len(prices) < 35:
        return null

    s = pd.Series(prices, dtype=float)
    ema12 = s.ewm(span=12, adjust=False).mean()
    ema26 = s.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    histogram = macd_line - signal_line

    # Cruce en los últimos 3 días: necesitamos 4 valores para detectar un cambio de signo
    diff = macd_line - signal_line
    if len(diff) >= 4:
        last4 = diff.iloc[-4:]
        macd_cruce_alcista = bool(last4.iloc[-1] > 0 and last4.min() < 0)
        macd_cruce_bajista = bool(last4.iloc[-1] < 0 and last4.max() > 0)
    else:
        macd_cruce_alcista = False
        macd_cruce_bajista = False

    return {
        "macd_linea": round(float(macd_line.iloc[-1]), 4),
        "macd_señal": round(float(signal_line.iloc[-1]), 4),
        "macd_histograma": round(float(histogram.iloc[-1]), 4),
        "macd_cruce_alcista": macd_cruce_alcista,
        "macd_cruce_bajista": macd_cruce_bajista,
    }


def _calculate_bollinger(prices: List[float], precio_actual: float) -> Dict[str, Any]:
    """Calcula Bandas de Bollinger (período 20, 2 desviaciones estándar)."""
    null: Dict[str, Any] = {
        "bb_superior": None,
        "bb_media": None,
        "bb_inferior": None,
        "bb_posicion": None,
        "bb_compresion": None,
    }
    if len(prices) < 20 or precio_actual <= 0:
        return null

    s = pd.Series(prices, dtype=float)
    bb_media = float(s.rolling(20).mean().iloc[-1])
    bb_std = float(s.rolling(20).std().iloc[-1])
    bb_superior = bb_media + 2.0 * bb_std
    bb_inferior = bb_media - 2.0 * bb_std

    band_width = bb_superior - bb_inferior
    if band_width > 0:
        bb_posicion = float(np.clip((precio_actual - bb_inferior) / band_width, 0.0, 1.0))
    else:
        bb_posicion = 0.5

    bb_compresion = bool((band_width / precio_actual) < 0.10)

    return {
        "bb_superior": round(bb_superior, 4),
        "bb_media": round(bb_media, 4),
        "bb_inferior": round(bb_inferior, 4),
        "bb_posicion": round(bb_posicion, 3),
        "bb_compresion": bb_compresion,
    }


def _calculate_atr(prices: List[float], precio_actual: float) -> Dict[str, Any]:
    """Calcula ATR aproximado (close-to-close) con EMA de 14 períodos."""
    if len(prices) < 15 or precio_actual <= 0:
        return {"atr_14": None, "atr_pct": None}

    s = pd.Series(prices, dtype=float)
    tr = s.diff().abs().dropna()
    atr = float(tr.ewm(span=14, adjust=False).mean().iloc[-1])
    atr_pct = round((atr / precio_actual) * 100, 2)

    return {"atr_14": round(atr, 4), "atr_pct": atr_pct}


def _find_local_extrema(arr: np.ndarray, window: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Encuentra índices de mínimos y máximos locales. Usa scipy si está disponible."""
    try:
        from scipy.signal import find_peaks  # type: ignore[import]
        maxima, _ = find_peaks(arr, distance=window)
        minima, _ = find_peaks(-arr, distance=window)
        return minima, maxima
    except ImportError:
        s = pd.Series(arr)
        roll_min = s.rolling(2 * window + 1, center=True, min_periods=window).min()
        roll_max = s.rolling(2 * window + 1, center=True, min_periods=window).max()
        minima = np.where((s == roll_min) & (s < s.shift(1)) & (s < s.shift(-1)))[0]
        maxima = np.where((s == roll_max) & (s > s.shift(1)) & (s > s.shift(-1)))[0]
        return minima, maxima


def _calculate_supports_resistances_advanced(
    prices: List[float], precio_actual: float
) -> Dict[str, Any]:
    """Calcula soportes y resistencias automáticos sobre 90 días de histórico."""
    null: Dict[str, Any] = {
        "soporte_1": None,
        "soporte_2": None,
        "resistencia_1": None,
        "resistencia_2": None,
    }
    if len(prices) < 20 or precio_actual <= 0:
        return null

    arr = np.array(prices, dtype=float)
    minima_idx, maxima_idx = _find_local_extrema(arr, window=5)

    supports = sorted(
        [arr[i] for i in minima_idx if arr[i] < precio_actual],
        reverse=True,  # más cercano primero
    )
    resistances = sorted(
        [arr[i] for i in maxima_idx if arr[i] > precio_actual]
    )

    return {
        "soporte_1": round(float(supports[0]), 4) if len(supports) > 0 else None,
        "soporte_2": round(float(supports[1]), 4) if len(supports) > 1 else None,
        "resistencia_1": round(float(resistances[0]), 4) if len(resistances) > 0 else None,
        "resistencia_2": round(float(resistances[1]), 4) if len(resistances) > 1 else None,
    }


def _calcular_soportes_resistencias(historico: list[float], precio_actual: float) -> dict:
    if len(historico) < 20:
        return {"soportes": [], "resistencias": []}
    precios = np.array(historico)
    soportes: list[float] = []
    resistencias: list[float] = []
    try:
        from scipy.signal import find_peaks
        prominence = precios.std() * 0.3
        minimos_idx, _ = find_peaks(-precios, distance=5, prominence=prominence)
        maximos_idx, _ = find_peaks(precios, distance=5, prominence=prominence)
    except ImportError:
        minimos_idx, maximos_idx = _find_local_extrema(precios)
    for idx in minimos_idx:
        nivel = float(precios[idx])
        if nivel < precio_actual:
            soportes.append(round(nivel, 4))
    for idx in maximos_idx:
        nivel = float(precios[idx])
        if nivel > precio_actual:
            resistencias.append(round(nivel, 4))
    return {
        "soportes": sorted(set(soportes), reverse=True)[:3],
        "resistencias": sorted(set(resistencias))[:3],
    }


def _calcular_fibonacci(historico: list[float], precio_actual: float) -> dict:
    if len(historico) < 20:
        return {}
    precios = np.array(historico)
    maximo = float(precios.max())
    minimo = float(precios.min())
    rango = maximo - minimo
    niveles = {
        "fib_0":   round(minimo, 4),
        "fib_236": round(minimo + rango * 0.236, 4),
        "fib_382": round(minimo + rango * 0.382, 4),
        "fib_500": round(minimo + rango * 0.500, 4),
        "fib_618": round(minimo + rango * 0.618, 4),
        "fib_786": round(minimo + rango * 0.786, 4),
        "fib_100": round(maximo, 4),
    }
    soporte_fib = None
    resistencia_fib = None
    for nombre, nivel in sorted(niveles.items(), key=lambda x: x[1]):
        if nivel < precio_actual:
            soporte_fib = (nombre, nivel)
        elif nivel > precio_actual and resistencia_fib is None:
            resistencia_fib = (nombre, nivel)
    return {
        "niveles": niveles,
        "soporte_fib_nombre": soporte_fib[0] if soporte_fib else None,
        "soporte_fib": soporte_fib[1] if soporte_fib else None,
        "resistencia_fib_nombre": resistencia_fib[0] if resistencia_fib else None,
        "resistencia_fib": resistencia_fib[1] if resistencia_fib else None,
    }


def _soporte_medias_moviles(
    precio_actual: float,
    ma_20: Optional[float],
    ma_50: Optional[float],
    ma_200: Optional[float],
) -> dict[str, float]:
    soportes_ma: dict[str, float] = {}
    if ma_20 and ma_20 < precio_actual:
        soportes_ma["ma_20"] = ma_20
    if ma_50 and ma_50 < precio_actual:
        soportes_ma["ma_50"] = ma_50
    if ma_200 and ma_200 < precio_actual:
        soportes_ma["ma_200"] = ma_200
    return soportes_ma


def _calcular_entrada_profesional(
    precio_actual: float,
    historico_6m: list[float],
    ma_20: Optional[float],
    ma_50: Optional[float],
    ma_200: Optional[float],
) -> dict:
    resultado: dict = {
        "precio_entrada_sugerido": None,
        "stop_loss_sugerido": None,
        "target_price_sugerido": None,
        "metodo_entrada": None,
        "nivel_soporte_fib": None,
        "soportes_detectados": [],
        "resistencias_detectadas": [],
        "niveles_fibonacci": {},
        "rr_ratio": None,
    }
    if not historico_6m or len(historico_6m) < 20:
        resultado.update({
            "precio_entrada_sugerido": precio_actual,
            "stop_loss_sugerido": round(precio_actual * 0.92, 2),
            "target_price_sugerido": round(precio_actual * 1.15, 2),
            "metodo_entrada": "simple",
        })
        return resultado

    sr = _calcular_soportes_resistencias(historico_6m, precio_actual)
    resultado["soportes_detectados"] = sr["soportes"]
    resultado["resistencias_detectadas"] = sr["resistencias"]

    fib = _calcular_fibonacci(historico_6m, precio_actual)
    resultado["niveles_fibonacci"] = fib.get("niveles", {})
    resultado["nivel_soporte_fib"] = fib.get("soporte_fib")

    soportes_ma = _soporte_medias_moviles(precio_actual, ma_20, ma_50, ma_200)

    candidatos: list[dict] = []
    if sr["soportes"]:
        candidatos.append({"precio": sr["soportes"][0], "metodo": "soporte_real"})
    if fib.get("soporte_fib"):
        candidatos.append({"precio": fib["soporte_fib"],
                           "metodo": f"fibonacci_{fib.get('soporte_fib_nombre', '')}"})
    if soportes_ma:
        ma_cercana = max(soportes_ma.values())
        ma_nombre = next(k for k, v in soportes_ma.items() if v == ma_cercana)
        candidatos.append({"precio": ma_cercana, "metodo": f"media_movil_{ma_nombre}"})

    if candidatos:
        mejor = max(candidatos, key=lambda x: x["precio"])
        entrada, metodo = mejor["precio"], mejor["metodo"]
    else:
        entrada, metodo = precio_actual, "precio_actual"

    resultado["precio_entrada_sugerido"] = round(entrada, 2)
    resultado["metodo_entrada"] = metodo

    # Stop loss
    stop = None
    soportes_bajo = [s for s in sr["soportes"] if s < entrada * 0.98]
    if soportes_bajo:
        stop = soportes_bajo[0] * 0.99
    elif fib.get("soporte_fib") and fib["soporte_fib"] < entrada * 0.98:
        stop = fib["soporte_fib"] * 0.99
    elif soportes_ma:
        ma_bajo = {k: v for k, v in soportes_ma.items() if v < entrada * 0.98}
        if ma_bajo:
            stop = max(ma_bajo.values()) * 0.99
    if not stop:
        stop = entrada * 0.92
    resultado["stop_loss_sugerido"] = round(stop, 2)

    # Target
    riesgo = entrada - stop
    if sr["resistencias"]:
        target = sr["resistencias"][0]
        if target < entrada + riesgo * 1.5:
            target = entrada + riesgo * 2.0
    elif fib.get("resistencia_fib"):
        target = fib["resistencia_fib"]
    else:
        target = entrada + riesgo * 2.5
    resultado["target_price_sugerido"] = round(target, 2)

    if riesgo > 0:
        resultado["rr_ratio"] = round((target - entrada) / riesgo, 2)

    return resultado


def _score_mp(position: EnrichedPosition) -> float:
    """Score mediano plazo basado en datos semanales (0-100)."""
    score = 50.0
    precio_actual = position.valor_actual or 0.0
    if position.ma_50_semanal:
        if precio_actual > position.ma_50_semanal:
            score += 15
        else:
            score -= 15
    if position.retorno_1y is not None:
        if position.retorno_1y > 20:    score += 15
        elif position.retorno_1y > 5:   score += 7
        elif position.retorno_1y < -20: score -= 15
        elif position.retorno_1y < -5:  score -= 7
    if position.rsi_semanal is not None:
        if position.rsi_semanal < 35:   score += 10
        elif position.rsi_semanal > 75: score -= 10
    if len(getattr(position, "historico_semanal", [])) >= 20:
        fib = _calcular_fibonacci(position.historico_semanal, precio_actual)
        if fib.get("soporte_fib"):
            score += 5
    return float(np.clip(score, 0, 100))


def _score_lp(position: EnrichedPosition) -> float:
    """Score largo plazo basado en MA200 semanal y retorno 2y (0-100)."""
    score = 50.0
    precio_actual = position.valor_actual or 0.0
    if position.ma_200_semanal:
        if precio_actual > position.ma_200_semanal:
            score += 20
        else:
            score -= 20
    if position.retorno_2y is not None:
        if position.retorno_2y > 40:    score += 15
        elif position.retorno_2y > 10:  score += 7
        elif position.retorno_2y < -40: score -= 15
        elif position.retorno_2y < -10: score -= 7
    if position.dist_ma200_semanal is not None and position.dist_ma200_semanal > 30:
        score -= 5
    return float(np.clip(score, 0, 100))


def analyze_ticker_multitimeframe(
    position: EnrichedPosition, horizonte_meses: int = 12
) -> Dict[str, Any]:
    """Analiza el ticker en 3 timeframes y genera señales separadas.
    Combina las señales según el horizonte del inversor."""
    cp = analyze_ticker_technical(position)
    score_cp = float(cp.get("score_momentum", cp.get("score_tecnico", 50.0)))
    señal_cp = cp.get("señal", "MANTENER")

    score_mp_val = _score_mp(position)
    señal_mp = _signal_from_score(score_mp_val)

    score_lp_val = _score_lp(position)
    señal_lp = _signal_from_score(score_lp_val)

    print(
        f"[MULTITF] {position.ticker}: "
        f"ma200s={position.ma_200_semanal} "
        f"ma50s={position.ma_50_semanal} "
        f"ret1y={position.retorno_1y} "
        f"ret2y={position.retorno_2y} "
        f"rsi_s={position.rsi_semanal} "
        f"señal_cp={señal_cp} señal_mp={señal_mp} señal_lp={señal_lp}"
    )

    if horizonte_meses <= 6:
        peso_cp, peso_mp, peso_lp = 0.7, 0.2, 0.1
    elif horizonte_meses <= 18:
        peso_cp, peso_mp, peso_lp = 0.5, 0.4, 0.1
    elif horizonte_meses <= 36:
        peso_cp, peso_mp, peso_lp = 0.3, 0.4, 0.3
    else:
        peso_cp, peso_mp, peso_lp = 0.2, 0.3, 0.5

    score_combinado = score_cp * peso_cp + score_mp_val * peso_mp + score_lp_val * peso_lp
    señal_combinada = _signal_from_score(score_combinado)
    conviction = _conviction_from_score(score_combinado)

    precio_actual = position.valor_actual or 0.0
    return {
        "señal_cp":   señal_cp,   "score_cp":   round(score_cp, 1),
        "señal_mp":   señal_mp,   "score_mp":   round(score_mp_val, 1),
        "señal_lp":   señal_lp,   "score_lp":   round(score_lp_val, 1),
        "señal_combinada":    señal_combinada,
        "score_combinado":    round(score_combinado, 1),
        "conviction_multitf": conviction,
        "horizonte_meses":    horizonte_meses,
        "peso_cp": peso_cp, "peso_mp": peso_mp, "peso_lp": peso_lp,
        "sobre_ma50_semanal":  bool(position.ma_50_semanal and precio_actual > position.ma_50_semanal),
        "sobre_ma200_semanal": bool(position.ma_200_semanal and precio_actual > position.ma_200_semanal),
        "rsi_semanal_zona":    _classify_rsi_zone(getattr(position, "rsi_semanal", None)),
        "retorno_1y":          getattr(position, "retorno_1y", None),
        "retorno_2y":          getattr(position, "retorno_2y", None),
        "dist_ma200_semanal":  getattr(position, "dist_ma200_semanal", None),
        "ma_50_semanal":       getattr(position, "ma_50_semanal", None),
        "ma_200_semanal":      getattr(position, "ma_200_semanal", None),
    }


def _fetch_spy_return_1m() -> Optional[float]:
    """Obtiene el retorno de 30 días de SPY desde yfinance. Retorna None si falla."""
    try:
        import yfinance as yf  # type: ignore[import]
        hist = yf.Ticker("SPY").history(period="35d")
        if len(hist) < 22:
            return None
        return float((hist["Close"].iloc[-1] / hist["Close"].iloc[-22] - 1.0) * 100.0)
    except Exception:
        return None


def _calculate_rs_vs_spy(ticker: str, retorno_1m: Optional[float]) -> Optional[float]:
    """Calcula fuerza relativa del ticker vs SPY en 30 días (retorno_ticker / retorno_SPY)."""
    if ticker.upper() in {"SPY", "^GSPC"} or retorno_1m is None:
        return None
    spy_ret = _fetch_spy_return_1m()
    if spy_ret is None or spy_ret == 0.0:
        return None
    return round(retorno_1m / spy_ret, 3)


def _calculate_volume_context(ticker: str) -> Dict[str, Any]:
    """Calcula días con volumen alto y patrón de acumulación sobre los últimos 30 días."""
    null: Dict[str, Any] = {"dias_volumen_alto": None, "patron_acumulacion": None}
    try:
        import yfinance as yf  # type: ignore[import]
        hist = yf.Ticker(ticker).history(period="35d")
        if len(hist) < 10 or "Volume" not in hist.columns:
            return null

        recent = hist.tail(30).copy()
        vol_mean = recent["Volume"].mean()
        if vol_mean == 0:
            return null

        high_vol = recent[recent["Volume"] > vol_mean * 1.5]
        dias_volumen_alto = int(len(high_vol))

        up_high_vol = int((high_vol["Close"] >= high_vol["Open"]).sum())
        down_high_vol = int((high_vol["Close"] < high_vol["Open"]).sum())
        patron_acumulacion = bool(up_high_vol > down_high_vol)

        return {
            "dias_volumen_alto": dias_volumen_alto,
            "patron_acumulacion": patron_acumulacion,
        }
    except Exception:
        return null


def _apply_advanced_adjustments(
    base_score: float,
    macd: Dict[str, Any],
    bb: Dict[str, Any],
    rs_vs_spy: Optional[float],
    patron_acumulacion: Optional[bool],
) -> float:
    """Aplica ajustes de score por los indicadores avanzados."""
    score = base_score

    # MACD
    if macd.get("macd_cruce_alcista"):
        score += 10
    if macd.get("macd_cruce_bajista"):
        score -= 10

    # Bandas de Bollinger
    bb_pos = bb.get("bb_posicion")
    if bb_pos is not None:
        if bb_pos < 0.2:
            score += 8   # cerca de banda inferior → posible rebote
        elif bb_pos > 0.8:
            score -= 8   # cerca de banda superior → resistencia
    if bb.get("bb_compresion"):
        score += 5       # compresión → potencial breakout

    # Patrón de acumulación institucional
    if patron_acumulacion is True:
        score += 8

    return float(np.clip(score, 0, 100))


# ---------------------------------------------------------------------------
# Función principal
# ---------------------------------------------------------------------------

def analyze_ticker_technical(position: EnrichedPosition) -> Dict[str, Any]:
    """
    Análisis técnico profundo de un activo individual.

    Args:
        position: EnrichedPosition con datos enriquecidos.

    Returns:
        Dict con análisis técnico completo (indicadores base + avanzados).
    """
    # ---- Indicadores base ----
    tendencia = _calculate_trend(position)
    rsi_zona = _classify_rsi_zone(position.rsi_14)

    cruce_dorado = _detect_golden_cross(position.ma_20, position.ma_50, position.historico_1m)
    cruce_muerte = _detect_death_cross(position.ma_20, position.ma_50, position.historico_1m)

    esta_sobre_ma20 = bool(
        position.valor_actual and position.ma_20 and position.valor_actual > position.ma_20
    )
    esta_sobre_ma50 = bool(
        position.valor_actual and position.ma_50 and position.valor_actual > position.ma_50
    )
    esta_bajo_ma20 = bool(
        position.valor_actual and position.ma_20 and position.valor_actual < position.ma_20
    )
    esta_bajo_ma50 = bool(
        position.valor_actual and position.ma_50 and position.valor_actual < position.ma_50
    )

    distancia_52w_max_pct = None
    if position.precio_52w_max and position.valor_actual and position.precio_52w_max > 0:
        distancia_52w_max_pct = (
            (position.precio_52w_max - position.valor_actual) / position.precio_52w_max * 100
        )

    distancia_52w_min_pct = None
    if position.precio_52w_min and position.valor_actual and position.precio_52w_min > 0:
        distancia_52w_min_pct = (
            (position.valor_actual - position.precio_52w_min) / position.precio_52w_min * 100
        )

    volumen_confirmacion = bool(position.volumen_relativo and position.volumen_relativo > 1.0)

    momentum_1m = _classify_momentum(position.retorno_1m)
    momentum_3m = _classify_momentum(position.retorno_3m)
    momentum_6m = _classify_momentum(position.retorno_6m)

    # ---- Indicadores avanzados (usan historico_3m de 90 días) ----
    h3m = position.historico_3m or []
    precio_actual = position.valor_actual or 0.0

    entrada_prof = _calcular_entrada_profesional(
        precio_actual=precio_actual,
        historico_6m=position.historico_6m or [],
        ma_20=position.ma_20,
        ma_50=position.ma_50,
        ma_200=getattr(position, "ma_200", None),
    )

    macd_result = _calculate_macd(h3m)
    bb_result = _calculate_bollinger(h3m, precio_actual)
    atr_result = _calculate_atr(h3m, precio_actual)
    sr_result = _calculate_supports_resistances_advanced(h3m, precio_actual)
    rs_spy = _calculate_rs_vs_spy(position.ticker, position.retorno_1m)
    vol_ctx = _calculate_volume_context(position.ticker)

    # ---- COMPONENTE 1: Score momentum puro ----
    score_momentum = _calculate_score_momentum(position, rs_spy)

    # ---- Score técnico con ajustes avanzados (backward compat para LLM/exportador) ----
    score_tecnico = _apply_advanced_adjustments(
        score_momentum,
        macd_result,
        bb_result,
        None,  # RS ya está en score_momentum
        vol_ctx.get("patron_acumulacion"),
    )

    # ---- COMPONENTE 2: Señal contextual (no deriva de score) ----
    señal, conviction = _determine_signal(position, {
        "retorno_1m":    position.retorno_1m,
        "retorno_3m":    position.retorno_3m,
        "retorno_6m":    position.retorno_6m,
        "rsi_14":        position.rsi_14,
        "esta_sobre_ma20": esta_sobre_ma20,
        "esta_sobre_ma50": esta_sobre_ma50,
        "esta_bajo_ma20":  esta_bajo_ma20,
        "esta_bajo_ma50":  esta_bajo_ma50,
        "cruce_dorado":  cruce_dorado,
        "cruce_muerte":  cruce_muerte,
        "rs_vs_spy":     rs_spy,
    })

    resumen_tecnico = _generate_technical_summary(
        position, señal, conviction, tendencia, score_momentum,
        cruce_dorado, cruce_muerte, rsi_zona, momentum_3m,
    )

    return {
        "señal": señal,
        "conviction": conviction,
        "score_momentum": float(round(score_momentum, 2)),
        "score_tecnico": float(round(score_tecnico, 2)),  # backward compat
        "tendencia": tendencia,
        "distancia_52w_max_pct": float(round(distancia_52w_max_pct, 2)) if distancia_52w_max_pct is not None else None,
        "distancia_52w_min_pct": float(round(distancia_52w_min_pct, 2)) if distancia_52w_min_pct is not None else None,
        "esta_sobre_ma20": esta_sobre_ma20,
        "esta_sobre_ma50": esta_sobre_ma50,
        "cruce_dorado": cruce_dorado,
        "cruce_muerte": cruce_muerte,
        "rsi_zona": rsi_zona,
        "volumen_confirmacion": volumen_confirmacion,
        "momentum_1m": momentum_1m,
        "momentum_3m": momentum_3m,
        "momentum_6m": momentum_6m,
        "precio_entrada_sugerido": entrada_prof["precio_entrada_sugerido"],
        "stop_loss_sugerido":      entrada_prof["stop_loss_sugerido"],
        "target_price_sugerido":   entrada_prof["target_price_sugerido"],
        "metodo_entrada":          entrada_prof["metodo_entrada"],
        "rr_ratio":                entrada_prof["rr_ratio"],
        "soportes_detectados":     entrada_prof["soportes_detectados"],
        "resistencias_detectadas": entrada_prof["resistencias_detectadas"],
        "niveles_fibonacci":       entrada_prof["niveles_fibonacci"],
        "nivel_soporte_fib":       entrada_prof["nivel_soporte_fib"],
        "resumen_tecnico": resumen_tecnico,
        # ---- MACD ----
        "macd_linea": macd_result.get("macd_linea"),
        "macd_señal": macd_result.get("macd_señal"),
        "macd_histograma": macd_result.get("macd_histograma"),
        "macd_cruce_alcista": macd_result.get("macd_cruce_alcista"),
        "macd_cruce_bajista": macd_result.get("macd_cruce_bajista"),
        # ---- Bandas de Bollinger ----
        "bb_superior": bb_result.get("bb_superior"),
        "bb_media": bb_result.get("bb_media"),
        "bb_inferior": bb_result.get("bb_inferior"),
        "bb_posicion": bb_result.get("bb_posicion"),
        "bb_compresion": bb_result.get("bb_compresion"),
        # ---- ATR ----
        "atr_14": atr_result.get("atr_14"),
        "atr_pct": atr_result.get("atr_pct"),
        # ---- Soportes y resistencias (90d) ----
        "soporte_1": sr_result.get("soporte_1"),
        "soporte_2": sr_result.get("soporte_2"),
        "resistencia_1": sr_result.get("resistencia_1"),
        "resistencia_2": sr_result.get("resistencia_2"),
        # ---- Fuerza relativa vs SPY ----
        "rs_vs_spy": rs_spy,
        # ---- Contexto de volumen ----
        "dias_volumen_alto": vol_ctx.get("dias_volumen_alto"),
        "patron_acumulacion": vol_ctx.get("patron_acumulacion"),
    }


def _generate_technical_summary(
    position: EnrichedPosition,
    señal: str,
    conviction: str,
    tendencia: str,
    score: float,
    cruce_dorado: bool,
    cruce_muerte: bool,
    rsi_zona: str,
    momentum_3m: str,
) -> str:
    """Genera resumen técnico en español de 2-3 oraciones."""
    partes = []

    adjetivo = "fuerte" if conviction == "alta" else "moderada"

    if señal == "COMPRAR":
        partes.append(f"Señal {adjetivo} de compra con tendencia {tendencia}.")
    elif señal == "VENDER":
        partes.append(f"Señal {adjetivo} de venta ante tendencia {tendencia}.")
    else:
        partes.append(f"Posición de {señal.lower()} con tendencia {tendencia}.")

    rsi_comment = f"RSI en zona {rsi_zona}"
    if cruce_dorado:
        rsi_comment += " con cruce dorado reciente"
    elif cruce_muerte:
        rsi_comment += " con cruce de muerte reciente"
    partes.append(rsi_comment + ".")

    if momentum_3m != "neutral":
        partes.append(f"Momentum de 3 meses {momentum_3m.replace('_', ' ')} sostiene la posición.")

    return " ".join(partes)
