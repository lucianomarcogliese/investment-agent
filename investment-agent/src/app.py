"""Sistema de recomendación de inversiones — Interfaz Streamlit."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src.agent.llm_agent import ClaudeAgent
from src.output.report_exporter import export_to_excel, export_to_pdf, export_plan_to_pdf
from src.analysis.backtester import Backtester
from src.analysis.opportunity_screener import DEFAULT_WATCHLIST, screen_opportunities
from src.analysis.portfolio_analyzer import PortfolioDiagnosis, analyze_portfolio
from src.analysis.technical_analyzer import analyze_ticker_technical, analyze_ticker_multitimeframe
from src.data.market_data import EnrichedPosition, enrich_portfolio, get_usd_ars_rate
from src.profile.investor_profile import InvestorProfile


ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SIGNAL_COLOR: Dict[str, str] = {
    "COMPRAR": "#00c853",
    "MANTENER": "#ffab40",
    "REDUCIR": "#ff6d00",
    "VENDER": "#ff1744",
}
_SIGNAL_BG: Dict[str, str] = {
    "COMPRAR": "#1b3a2b",
    "MANTENER": "#3a2e00",
    "REDUCIR": "#3a1e00",
    "VENDER": "#3a0010",
}
_METODO_LABEL: Dict[str, str] = {
    "soporte_real":       "📍 soporte real",
    "fibonacci_fib_618":  "📐 fib 61.8%",
    "fibonacci_fib_500":  "📐 fib 50%",
    "fibonacci_fib_382":  "📐 fib 38.2%",
    "media_movil_ma_20":  "〰️ MA20",
    "media_movil_ma_50":  "〰️ MA50",
    "media_movil_ma_200": "〰️ MA200",
    "precio_actual":      "📌 precio actual",
    "simple":             "📌 estimado",
}
_DEFAULT_POSITIONS = pd.DataFrame(
    [
        {"ticker": "GGAL.BA", "cantidad": 100, "precio_promedio": 850.0, "tipo_activo": "accion"},
        {"ticker": "PAMP.BA", "cantidad": 200, "precio_promedio": 320.0, "tipo_activo": "accion"},
        {"ticker": "AL30", "cantidad": 1, "precio_promedio": 500000.0, "tipo_activo": "bono"},
    ]
)
_CUSTOM_CSS = """
<style>
div[data-testid="metric-container"] {
    background: #1a1f2e;
    border: 1px solid #2a3040;
    border-radius: 8px;
    padding: 12px;
}
.ticker-card {
    background: #1a1f2e;
    border: 1px solid #2a3040;
    border-radius: 8px;
    padding: 14px;
    margin-bottom: 10px;
}
</style>
"""


# ---------------------------------------------------------------------------
# Card renderers
# ---------------------------------------------------------------------------

def _precio_distancia_html(precio: float, moneda: str, precio_entrada: float) -> str:
    """Bloque HTML con precio actual, distancia a la entrada y etiqueta de momento."""
    if precio <= 0:
        return ""
    entrada_html = ""
    if precio_entrada > 0:
        distancia_pct = (precio - precio_entrada) / precio_entrada * 100
        distancia_str = f"+{distancia_pct:.1f}% sobre entrada" if distancia_pct > 0 else f"{distancia_pct:.1f}% bajo entrada"
        distancia_color = "#ef4444" if distancia_pct > 0 else "#10b981"
        if distancia_pct <= 5:
            entrada_label, entrada_color = "✅ Buen momento de entrada", "#10b981"
        elif distancia_pct <= 15:
            entrada_label, entrada_color = "⚠️ Entrada aceptable", "#f59e0b"
        elif distancia_pct <= 30:
            entrada_label, entrada_color = "⏳ Esperá corrección", "#f97316"
        else:
            entrada_label, entrada_color = "🚫 No perseguir — alejado del soporte", "#ef4444"
        entrada_html = (
            f'<div style="margin-top:4px;font-size:11px;color:{entrada_color};">'
            f'{entrada_label}</div>'
        )
    else:
        distancia_str, distancia_color = "", "#6b7280"
    return (
        f'<div style="margin:8px 0;padding:8px;background:rgba(255,255,255,0.05);border-radius:6px;">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;">'
        f'<span style="color:#e2e8f0;font-size:14px;font-weight:500;">'
        f'💲 Precio actual: <b>{"U$D" if moneda == "USD" else "$"} {precio:,.2f}</b> <span style="color:#94a3b8;font-size:12px;">({moneda})</span></span>'
        f'<span style="color:{distancia_color};font-size:12px;">{distancia_str}</span>'
        f'</div>'
        f'{entrada_html}'
        f'</div>'
    )


def render_ticker_card(
    ticker: str, signal: str, signal_color: str,
    sector: str, mercado: str, score: float, resumen: str,
    precio: float = 0.0, moneda: str = "ARS", precio_entrada: float = 0.0,
    prima_ccl: float | None = None,
    multitf: Optional[Dict[str, Any]] = None,
) -> str:
    precio_html = _precio_distancia_html(precio, moneda, precio_entrada)

    if prima_ccl is not None:
        if prima_ccl < -5:
            prima_color = "#00c853"
            prima_label = f"compraste más barato ✅"
        elif prima_ccl > 5:
            prima_color = "#ff1744"
            prima_label = f"compraste con prima ⚠️"
        else:
            prima_color = "#888888"
            prima_label = "a paridad"
        prima_html = (
            f'<div style="margin:6px 0;font-size:12px;color:{prima_color}">'
            f'📊 Compra vs paridad actual: <b>{prima_ccl:+.1f}%</b> ({prima_label})'
            f'</div>'
        )
    else:
        prima_html = ""

    multitf_html = ""
    if multitf:
        def _tf_box(label: str, señal: str) -> str:
            color = _SIGNAL_COLOR.get(señal, "#888888")
            bg = _SIGNAL_BG.get(señal, "#1a1f2e")
            return (
                f'<div style="background:{bg};border:1px solid {color}55;border-radius:4px;'
                f'padding:4px 2px;text-align:center;">'
                f'<div style="font-size:10px;color:#94a3b8">{label}</div>'
                f'<div style="font-size:11px;color:{color};font-weight:600">{señal}</div>'
                f'</div>'
            )
        multitf_html = (
            f'<div style="margin-top:8px;display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px;">'
            + _tf_box("CP", multitf.get("señal_cp", "N/D"))
            + _tf_box("MP", multitf.get("señal_mp", "N/D"))
            + _tf_box("LP", multitf.get("señal_lp", "N/D"))
            + f'</div>'
        )

    return (
        f'<div class="ticker-card">'
        f'<h4 style="margin:0">{ticker}'
        f'  <span style="color:{signal_color};font-size:0.8em;float:right">{signal}</span>'
        f'</h4>'
        f'<p style="color:#888;font-size:0.8em;margin:4px 0">'
        f'  {sector} &nbsp;·&nbsp; {mercado}'
        f'</p>'
        f'<b>Momentum:</b> {score:.0f}/100<br>'
        f'<small>{resumen}</small>'
        f'{prima_html}'
        f'{precio_html}'
        f'{multitf_html}'
        f'</div>'
    )


def render_opportunity_card(
    ticker: str, signal: str, signal_color: str,
    nombre: str, sector: str,
    precio: float = 0.0, moneda: str = "USD", precio_entrada: float = 0.0,
) -> str:
    precio_html = _precio_distancia_html(precio, moneda, precio_entrada)
    return (
        f'<div class="ticker-card">'
        f'<h4 style="margin:0">{ticker}'
        f'  <span style="color:{signal_color};font-size:0.8em;float:right">{signal}</span>'
        f'</h4>'
        f'<small style="color:#888">{nombre} · {sector}</small>'
        f'{precio_html}'
        f'</div>'
    )


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def _init_state() -> None:
    defaults: Dict[str, Any] = {
        "positions_df": _DEFAULT_POSITIONS.copy(),
        "enriched_positions": [],
        "technical_analyses": {},
        "diagnosis": None,
        "portfolio_analyzed": False,
        "diagnosis_text": "",
        "ticker_analyses": {},
        "opportunities": [],
        "screening_text": "",
        "custom_watchlist": list(DEFAULT_WATCHLIST),
        "display_currency": "ARS",
        "api_key_input": "",
        "perfil_riesgo_last": "moderado",
        "diagnosis_web_search": False,
        "ticker_ws": {},
        "screening_web_search": False,
        "diagnosis_last_query": "",
        "ticker_last_queries": {},
        "screening_last_query": "",
        "_excel_bytes": None,
        "_pdf_bytes": None,
        "contexto_diario": None,
        "contexto_diario_ts": None,
        "plan_trading": None,
        "plan_trading_ts": None,
        "backtest_result": None,
        "backtest_ai_text": None,
        "multitf_analyses": {},
        "ticker_esp_ticker": None,
        "ticker_esp_pos": None,
        "ticker_esp_tech": None,
        "ticker_esp_multitf": None,
        "ticker_esp_ia": None,
        "ticker_esp_ia_ws": False,
        "ticker_esp_ia_query": "",
        "ticker_esp_backtest": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _get_api_key() -> Optional[str]:
    override = st.session_state.get("api_key_input", "").strip()
    return override if override else os.getenv("ANTHROPIC_API_KEY")


# ---------------------------------------------------------------------------
# Helpers de formato
# ---------------------------------------------------------------------------

def _fmt(val: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "N/D"
    return f"{val:,.{decimals}f}{suffix}"


def _precio_unitario(pos: EnrichedPosition) -> float:
    """Retorna el precio unitario actual en la moneda nativa del ticker."""
    if pos.fuente == "manual_bono_arg":
        return pos.valor_actual  # ya es precio unitario (= precio_promedio)
    if pos.cantidad and pos.cantidad > 0:
        return pos.valor_actual / pos.cantidad
    return pos.valor_actual


def _formatear_precio_con_moneda(pos: EnrichedPosition, usd_ars: float = 0.0) -> str:
    """Retorna el precio unitario con moneda explícita, indicador de confianza y equivalente ARS para CEDEARs."""
    precio = _precio_unitario(pos)
    moneda = getattr(pos, "moneda", None) or "ARS"
    confianza = getattr(pos, "confianza_precio", "baja")
    prefijo = "⚠️ " if confianza == "baja" else ""

    if moneda == "USD":
        precio_str = f"{prefijo}U$D {precio:,.2f}"
        if usd_ars > 0 and precio > 0:
            precio_ars_unit = precio * usd_ars
            precio_str += f" (${precio_ars_unit:,.0f})"
    else:
        precio_str = f"{prefijo}$ {precio:,.2f}"

    return precio_str


def _price_display(pos: EnrichedPosition) -> float:
    if st.session_state.get("display_currency") == "USD":
        return pos.valor_en_usd or 0.0
    return pos.valor_en_ars or pos.valor_actual or 0.0


def _currency_symbol() -> str:
    return "U$D" if st.session_state.get("display_currency") == "USD" else "$"


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def _build_profile() -> InvestorProfile:
    st.sidebar.header("👤 Perfil del inversor")
    nombre = st.sidebar.text_input("Nombre", value="Inversor")
    perfil_riesgo = st.sidebar.selectbox(
        "Tolerancia al riesgo",
        ["conservador", "moderado", "agresivo"],
        index=1,
    )
    horizonte = st.sidebar.slider("Horizonte (meses)", min_value=6, max_value=60, value=24, step=6)
    if horizonte <= 6:
        st.sidebar.caption("📊 Horizonte CP: ponderación mayor en señales diarias (70%)")
    elif horizonte <= 18:
        st.sidebar.caption("📊 Horizonte mixto: CP 50% / MP 40% / LP 10%")
    elif horizonte <= 36:
        st.sidebar.caption("📊 Horizonte MP: CP 30% / MP 40% / LP 30%")
    else:
        st.sidebar.caption("📊 Horizonte LP: mayor peso en tendencia semanal/anual (50%)")
    objetivo = st.sidebar.selectbox(
        "Objetivo", ["preservar capital", "crecimiento", "renta"], index=1
    )
    capital = st.sidebar.number_input(
        "Capital total (ARS)",
        min_value=0.0,
        value=5_000_000.0,
        step=100_000.0,
        format="%.2f",
    )
    st.session_state.perfil_riesgo_last = perfil_riesgo
    return InvestorProfile(
        nombre=nombre or "Inversor",
        edad=35,
        perfil_riesgo=perfil_riesgo,
        objetivos=[objetivo],
        horizonte_plazo=horizonte,
        patrimonio_actual=capital,
    )


def _build_positions_editor() -> pd.DataFrame:
    st.sidebar.header("📋 Posiciones")
    uploaded = st.sidebar.file_uploader("Cargar CSV", type=["csv"])
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            required = {"ticker", "cantidad", "precio_promedio", "tipo_activo"}
            if not required.issubset(df.columns):
                st.sidebar.error(f"CSV debe tener columnas: {', '.join(sorted(required))}")
            else:
                optional = [c for c in ("valor_usd", "costo_usd", "valor_ars") if c in df.columns]
                st.session_state.positions_df = df[list(required) + optional].copy()
        except Exception as exc:
            st.sidebar.error(f"Error leyendo CSV: {exc}")

    edited = st.sidebar.data_editor(
        st.session_state.positions_df,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "ticker": st.column_config.TextColumn("Ticker"),
            "cantidad": st.column_config.NumberColumn("Cant.", min_value=0),
            "precio_promedio": st.column_config.NumberColumn("P. Prom.", min_value=0.0, format="%.2f"),
            "tipo_activo": st.column_config.SelectboxColumn(
                "Tipo",
                options=["accion", "etf", "cedear", "bono", "fci"],
            ),
        },
    )
    st.session_state.positions_df = edited
    return edited


def _build_opportunity_filters() -> Dict[str, Any]:
    with st.sidebar.expander("🔍 Filtros de oportunidades", expanded=False):
        mercados = st.multiselect(
            "Mercados",
            options=["NASDAQ", "NYSE", "BCBA", "B3", "LSE", "TSX", "UNKNOWN"],
            default=[],
        )
        sectores = st.multiselect(
            "Sectores",
            options=[
                "Technology", "Financials", "Health Care", "Energy",
                "Consumer Discretionary", "Consumer Staples",
                "Industrials", "Materials", "Communication Services",
                "Financiero", "Energía", "Renta Fija",
            ],
            default=[],
        )
        score_min = st.slider("Score mínimo", min_value=50, max_value=90, value=55, step=5)
        solo_entradas_favorables = st.checkbox(
            "Solo entradas favorables (≤15% sobre entrada sugerida)",
            value=False,
        )
    return {
        "mercados": mercados or None,
        "sectores": sectores or None,
        "score_min": score_min,
        "solo_entradas_favorables": solo_entradas_favorables,
    }


# ---------------------------------------------------------------------------
# Análisis de cartera (acción del botón principal)
# ---------------------------------------------------------------------------

def _normalize_positions(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ticker"] = df["ticker"].astype(str).str.strip()
    for col in ["cantidad", "precio_promedio", "valor_usd", "costo_usd", "valor_ars"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    if "tipo_activo" in df.columns:
        df["tipo_activo"] = (
            df["tipo_activo"]
            .astype(str)
            .str.lower()
            .replace({"acción": "accion", "acciones": "accion"})
        )
    return df


def _run_portfolio_analysis(positions_df: pd.DataFrame, profile: InvestorProfile) -> None:
    df = _normalize_positions(positions_df)
    valid = df[df["ticker"].astype(bool) & (df["cantidad"] > 0)]
    if valid.empty:
        st.sidebar.error("No hay posiciones válidas para analizar.")
        return

    with st.spinner("Obteniendo datos de mercado..."):
        enriched: List[EnrichedPosition] = enrich_portfolio(valid.to_dict("records"))

    with st.spinner("Calculando indicadores técnicos..."):
        tech: Dict[str, Dict] = {}
        for pos in enriched:
            try:
                tech[pos.ticker] = analyze_ticker_technical(pos)
            except Exception as exc:
                st.warning(f"Indicadores técnicos no disponibles para {pos.ticker}: {exc}")
                tech[pos.ticker] = {}

    with st.spinner("Calculando análisis multi-timeframe..."):
        horizonte = profile.horizonte_plazo or 12
        multitf_analyses: Dict[str, Dict] = {}
        for pos in enriched:
            try:
                multitf_analyses[pos.ticker] = analyze_ticker_multitimeframe(pos, horizonte)
            except Exception:
                pass
        st.session_state["multitf_analyses"] = multitf_analyses

    with st.spinner("Ejecutando diagnóstico de cartera..."):
        diagnosis = analyze_portfolio(enriched, profile)

    st.session_state.enriched_positions = enriched
    st.session_state.technical_analyses = tech
    st.session_state.diagnosis = diagnosis
    st.session_state.portfolio_analyzed = True
    st.session_state.diagnosis_text = ""
    st.session_state.ticker_analyses = {}


# ---------------------------------------------------------------------------
# Contexto de mercado diario
# ---------------------------------------------------------------------------

def _render_contexto_diario(api_key: Optional[str]) -> None:
    """Widget de briefing diario de mercado, visible siempre en TAB 1."""
    from datetime import datetime as _dt
    import streamlit as st

    with st.expander("📰 Contexto de mercado hoy", expanded=False):
        ts = st.session_state.get("contexto_diario_ts")
        texto = st.session_state.get("contexto_diario")

        col_btn, col_info = st.columns([2, 5])
        with col_btn:
            actualizar = st.button(
                "🔄 Actualizar contexto del día",
                key="btn_contexto_diario",
                disabled=not bool(api_key),
            )
        with col_info:
            if ts:
                st.caption(f"Generado: {ts}")
            elif not api_key:
                st.caption("⚠️ Configurá tu API key para activar este widget.")

        if actualizar and api_key:
            with st.spinner("Buscando contexto de mercado..."):
                try:
                    agent = ClaudeAgent(api_key=api_key)
                    texto = agent.generate_recommendation(mode="contexto_mercado_diario")
                    st.session_state["contexto_diario"] = texto
                    st.session_state["contexto_diario_ts"] = (
                        _dt.now().strftime("%d/%m/%Y %H:%M")
                    )
                    if agent.used_web_search:
                        st.caption(f"🌐 Enriquecido con búsqueda web · {agent.last_query}")
                except Exception as exc:
                    st.error(f"Error al generar contexto: {exc}")

        if texto:
            st.markdown(texto)


# ---------------------------------------------------------------------------
# TAB 1 — Mi Cartera
# ---------------------------------------------------------------------------

def _render_tab_cartera(profile: InvestorProfile) -> None:
    _render_contexto_diario(_get_api_key())

    if not st.session_state.portfolio_analyzed:
        st.info("Presioná **🔍 Analizar Cartera** en la barra lateral para ver los resultados.")
        return

    positions: List[EnrichedPosition] = st.session_state.enriched_positions
    tech: Dict[str, Dict] = st.session_state.technical_analyses
    diagnosis: PortfolioDiagnosis = st.session_state.diagnosis
    sym = _currency_symbol()

    # --- Métricas principales ---
    total_val = sum(_price_display(p) for p in positions)
    has_valor_usd = any(getattr(p, "tiene_valor_usd_directo", False) for p in positions)

    c1, c2, c3, c4, c5, c6 = st.columns(6)

    if has_valor_usd:
        total_usd = sum(p.valor_en_usd for p in positions)
        total_costo = sum(p.costo_usd for p in positions if p.costo_usd > 0)
        total_pl = total_usd - total_costo if total_costo > 0 else None
        rentab_directa = (total_pl / total_costo * 100) if (total_pl is not None and total_costo > 0) else None
        c1.metric("Valor total (USD)", f"U$D {total_usd:,.0f}")
        c2.metric(
            "Ganancia/Pérdida (USD)",
            f"U$D {total_pl:+,.0f}" if total_pl is not None else "N/D",
        )
        c3.metric("Rentab. en USD", f"{rentab_directa:.1f}%" if rentab_directa is not None else "N/D")
    else:
        c1.metric(f"Valor total ({st.session_state.display_currency})", f"{sym} {total_val:,.0f}")
        rentab_usd = diagnosis.rentabilidad_usd if diagnosis.rentabilidad_usd is not None else diagnosis.rentabilidad_estimada
        rentab_ars = diagnosis.rentabilidad_ars
        c2.metric("Rentab. en USD (aprox.)*", f"{rentab_usd:.1f}%" if rentab_usd is not None else "N/D")
        c3.metric("Rentab. en ARS*", f"{rentab_ars:.1f}%" if rentab_ars is not None else "N/D")

    c4.metric(
        "Volatilidad anual",
        f"{diagnosis.volatilidad_cartera:.1%}" if diagnosis.volatilidad_cartera else "N/D",
    )
    c5.metric("Sharpe", f"{diagnosis.sharpe:.2f}" if diagnosis.sharpe else "N/D")
    c6.metric(
        "VaR 95% (1d)",
        f"{sym} {diagnosis.var_95:,.0f}" if diagnosis.var_95 else "N/D",
    )
    usd_ars = get_usd_ars_rate()
    if usd_ars:
        st.caption(f"💱 USD/ARS: {usd_ars:,.0f}")
    if not has_valor_usd:
        st.caption(
            "\\* Rentabilidad aproximada. USD: usa tipo de cambio actual como costo (no el histórico de compra). "
            "ARS: incluye efecto devaluación. Para el valor exacto consultá tu broker."
        )

    st.markdown("---")

    # --- Tabla de posiciones con señales técnicas ---
    st.subheader("Posiciones y señales técnicas")

    rows = []
    for pos in positions:
        ta = tech.get(pos.ticker, {})
        signal = ta.get("señal", "N/D")
        precio_str = _formatear_precio_con_moneda(pos, usd_ars)
        prima = getattr(pos, "prima_ccl", None)
        rows.append(
            {
                "Ticker": pos.ticker,
                "Mercado": pos.mercado or "N/D",
                "Sector": pos.sector or "N/D",
                "Precio": precio_str,
                "Rend 1M%": _fmt(pos.retorno_1m, 1, "%") if pos.retorno_1m is not None else "N/D",
                "RSI": _fmt(pos.rsi_14, 1) if pos.rsi_14 is not None else "N/D",
                "Señal": signal,
                "Momentum": ta.get("score_momentum", ta.get("score_tecnico", 0.0)),
                "Compra vs Paridad": f"{prima:+.1f}%" if prima is not None else "—",
            }
        )

    has_prima = any(getattr(p, "prima_ccl", None) is not None for p in positions)
    df_results = pd.DataFrame(rows)
    cols_display = ["Ticker", "Mercado", "Sector", "Precio", "Rend 1M%", "RSI", "Señal", "Momentum"]
    if has_prima:
        cols_display.append("Compra vs Paridad")
    df_results = df_results[cols_display]

    def _style_signal(val: str) -> str:
        bg = _SIGNAL_BG.get(val, "")
        color = _SIGNAL_COLOR.get(val, "")
        return f"background-color:{bg};color:{color};font-weight:bold" if bg else ""

    def _style_score(val: float) -> str:
        if val >= 70:
            return "background-color:#1b3a2b;color:#00c853"
        if val >= 50:
            return "background-color:#3a2e00;color:#ffab40"
        return "background-color:#3a0010;color:#ff1744"

    def _style_paridad(val: str) -> str:
        if val == "—":
            return ""
        try:
            v = float(val.replace("%", "").replace("+", ""))
        except ValueError:
            return ""
        if v < -5:
            return "background-color:#1b3a2b;color:#00c853"
        if v > 5:
            return "background-color:#3a0010;color:#ff1744"
        return "color:#888888"

    style_subset = ["Señal", "Momentum"] + (["Compra vs Paridad"] if has_prima else [])
    styled = (
        df_results.style
        .map(_style_signal, subset=["Señal"])
        .map(_style_score, subset=["Momentum"])
        .format({"Momentum": "{:.0f}"})
    )
    if has_prima:
        styled = styled.map(_style_paridad, subset=["Compra vs Paridad"])
    st.dataframe(styled, use_container_width=True, hide_index=True)
    if has_prima:
        st.caption(
            "\\* **Compra vs Paridad**: diferencia entre tu precio de compra y la paridad teórica "
            "actual del CEDEAR (subyacente NYSE / ratio / TC). "
            "🟢 Negativo = compraste más barato que la paridad actual. "
            "🔴 Positivo = compraste con prima sobre paridad."
        )

    st.markdown("---")

    # --- Distribución ---
    col_l, col_r = st.columns(2)
    with col_l:
        fig_pie = px.pie(
            names=[p.ticker for p in positions],
            values=[_price_display(p) for p in positions],
            title="Distribución por activo",
            hole=0.35,
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    with col_r:
        _SECTOR_FALLBACK = {
            "bono": "Renta Fija", "bono_usa": "Renta Fija",
            "etf": "ETF", "cedear": "CEDEAR",
        }

        def _sector_label(pos: EnrichedPosition) -> str:
            if pos.sector and pos.sector not in ("N/D", ""):
                return pos.sector
            return _SECTOR_FALLBACK.get(pos.tipo_activo, "Otros")

        sector_df = (
            pd.DataFrame(
                [{"Sector": _sector_label(p), "Valor": _price_display(p)} for p in positions]
            )
            .groupby("Sector", as_index=False)["Valor"]
            .sum()
        )
        fig_sector = px.bar(
            sector_df,
            x="Sector",
            y="Valor",
            title="Distribución por sector",
            color="Sector",
        )
        st.plotly_chart(fig_sector, use_container_width=True)

    # --- Alertas ---
    if diagnosis.alertas:
        st.markdown("### ⚠️ Alertas")
        for alerta in diagnosis.alertas:
            is_critical = any(w in alerta.lower() for w in ("excede", "alta", "máx", "excesiv"))
            if is_critical:
                st.error(alerta)
            else:
                st.warning(alerta)

    if diagnosis.gaps:
        st.markdown("### 🔍 Gaps detectados")
        for gap in diagnosis.gaps:
            st.info(gap)


# ---------------------------------------------------------------------------
# TAB 2 — Diagnóstico IA
# ---------------------------------------------------------------------------

def _render_tab_diagnostico(profile: InvestorProfile) -> None:
    if not st.session_state.portfolio_analyzed:
        st.warning("Primero analizá tu cartera desde el **Tab 📊 Mi Cartera**.")
        return

    positions: List[EnrichedPosition] = st.session_state.enriched_positions
    tech: Dict[str, Dict] = st.session_state.technical_analyses
    diagnosis: PortfolioDiagnosis = st.session_state.diagnosis
    api_key = _get_api_key()

    if not api_key:
        st.warning(
            "Configurá tu ANTHROPIC_API_KEY en el Tab **⚙️ Configuración** o en el archivo `.env` "
            "para habilitar las funciones de IA."
        )

    # --- Diagnóstico global con IA ---
    if st.button("🤖 Generar diagnóstico completo", disabled=not bool(api_key)):
        with st.spinner("Analizando cartera con IA (puede tardar ~20 segundos)..."):
            try:
                # Merge multitf signals into tech copy for richer LLM context
                _multitf_map = st.session_state.get("multitf_analyses", {})
                tech_enriched = {}
                for _t, _ta in tech.items():
                    _merged = dict(_ta)
                    _mtf = _multitf_map.get(_t, {})
                    if _mtf:
                        for _k in ("señal_cp", "señal_mp", "señal_lp", "señal_combinada",
                                   "retorno_1y", "retorno_2y", "sobre_ma200_semanal"):
                            _merged[_k] = _mtf.get(_k)
                    tech_enriched[_t] = _merged
                agent = ClaudeAgent(api_key=api_key)
                st.session_state.diagnosis_text = agent.generate_recommendation(
                    profile,
                    diagnosis,
                    mode="diagnostico_cartera_global",
                    technical_analyses=tech_enriched,
                )
                st.session_state.diagnosis_web_search = agent.used_web_search
                st.session_state.diagnosis_last_query = agent.last_query
            except Exception as exc:
                st.error(f"Error al generar el diagnóstico: {exc}")

    if st.session_state.diagnosis_text:
        st.markdown("---")
        if st.session_state.get("diagnosis_web_search"):
            q = st.session_state.get("diagnosis_last_query", "")
            st.caption(f"🌐 Análisis enriquecido con noticias en tiempo real · Query: `{q}`")
        st.markdown(st.session_state.diagnosis_text)

    # --- Plan de trading diario ---
    st.markdown("---")
    from datetime import datetime as _dt_plan
    _fecha_plan = _dt_plan.now().strftime("%d/%m/%Y")

    col_plan_btn, col_plan_ts = st.columns([2, 5])
    with col_plan_btn:
        if st.button("📋 Generar plan del día", disabled=not bool(api_key), key="btn_plan_trading"):
            with st.spinner("Generando plan de trading (puede tardar ~20 segundos)..."):
                try:
                    agent = ClaudeAgent(api_key=api_key)
                    plan_text = agent.generate_recommendation(
                        investor_profile=profile,
                        mode="plan_trading_diario",
                        positions=positions,
                        technical_analyses=tech,
                        opportunities=st.session_state.get("opportunities", []),
                    )
                    st.session_state["plan_trading"] = plan_text
                    st.session_state["plan_trading_ts"] = _dt_plan.now().strftime("%d/%m/%Y %H:%M")
                except Exception as exc:
                    st.error(f"Error al generar el plan: {exc}")
    with col_plan_ts:
        if st.session_state.get("plan_trading_ts"):
            st.caption(f"Generado: {st.session_state['plan_trading_ts']}")

    if st.session_state.get("plan_trading"):
        with st.expander(f"📋 Plan de trading — {_fecha_plan}", expanded=True):
            st.markdown(st.session_state["plan_trading"])
            st.markdown("---")
            try:
                pdf_bytes = export_plan_to_pdf(st.session_state["plan_trading"], _fecha_plan)
                st.download_button(
                    label="📥 Exportar plan (PDF)",
                    data=pdf_bytes,
                    file_name=f"plan_trading_{_fecha_plan.replace('/', '-')}.pdf",
                    mime="application/pdf",
                    key="dl_plan_pdf",
                )
            except Exception as exc:
                st.caption(f"⚠️ PDF no disponible: {exc}")

    st.markdown("---")
    st.subheader("Análisis por posición")

    # --- Cards individuales por ticker ---
    cols_per_row = 2
    for i in range(0, len(positions), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for j, col in enumerate(row_cols):
            idx = i + j
            if idx >= len(positions):
                break
            pos = positions[idx]
            ta = tech.get(pos.ticker, {})
            signal = ta.get("señal", "N/D")
            score = ta.get("score_momentum", ta.get("score_tecnico", 0.0))
            resumen = ta.get("resumen_tecnico", "Sin resumen disponible.")
            signal_color = _SIGNAL_COLOR.get(signal, "#888")

            with col:
                st.markdown(
                    render_ticker_card(
                        pos.ticker, signal, signal_color,
                        pos.sector or 'N/D', pos.mercado or 'N/D', score, resumen,
                        precio=_precio_unitario(pos),
                        moneda=str(pos.moneda or 'ARS'),
                        precio_entrada=float(ta.get('precio_entrada_sugerido') or 0),
                        prima_ccl=getattr(pos, 'prima_ccl', None),
                        multitf=st.session_state.get("multitf_analyses", {}).get(pos.ticker),
                    ),
                    unsafe_allow_html=True,
                )

                _ta_entrada = ta.get('precio_entrada_sugerido')
                _ta_stop = ta.get('stop_loss_sugerido')
                _ta_target = ta.get('target_price_sugerido')
                if _ta_entrada or _ta_stop or _ta_target:
                    _ta_metodo = ta.get("metodo_entrada") or ""
                    _ta_metodo_lbl = _METODO_LABEL.get(_ta_metodo, f"📌 {_ta_metodo}" if _ta_metodo else "")
                    _ta_metodo_str = f" ({_ta_metodo_lbl})" if _ta_metodo_lbl else ""
                    _ta_rr = ta.get("rr_ratio")
                    _ta_rr_lbl = f" · R/R: {_ta_rr:.1f}x" if _ta_rr else ""
                    st.caption(
                        f"Entrada: {_fmt(_ta_entrada)}{_ta_metodo_str} · "
                        f"Stop: {_fmt(_ta_stop)} · "
                        f"Target: {_fmt(_ta_target)}{_ta_rr_lbl}"
                    )

                if st.button(
                    "🔬 Análisis detallado",
                    key=f"detail_{pos.ticker}",
                    disabled=not bool(api_key),
                ):
                    with st.spinner(f"Analizando {pos.ticker}..."):
                        try:
                            agent = ClaudeAgent(api_key=api_key)
                            text = agent.generate_recommendation(
                                mode="analisis_ticker_individual",
                                position=pos,
                                technical_analysis=ta,
                            )
                            st.session_state.ticker_analyses[pos.ticker] = text
                            st.session_state.ticker_ws[pos.ticker] = agent.used_web_search
                            st.session_state.ticker_last_queries[pos.ticker] = agent.last_query
                        except Exception as exc:
                            st.error(f"Error: {exc}")

                if pos.ticker in st.session_state.ticker_analyses:
                    with st.expander(f"Análisis IA — {pos.ticker}", expanded=True):
                        if st.session_state.get("ticker_ws", {}).get(pos.ticker):
                            q = st.session_state.get("ticker_last_queries", {}).get(pos.ticker, "")
                            st.caption(f"🌐 Análisis enriquecido con noticias en tiempo real · Query: `{q}`")
                        st.markdown(st.session_state.ticker_analyses[pos.ticker])


# ---------------------------------------------------------------------------
# TAB 3 — Oportunidades de Mercado
# ---------------------------------------------------------------------------

def _render_ticker_analysis_full(
    ticker: str,
    pos: EnrichedPosition,
    technical: Dict[str, Any],
    multitf: Optional[Dict[str, Any]] = None,
) -> None:
    """Muestra análisis completo de un ticker en formato expandido."""
    señal = technical.get("señal", "N/D")
    score = technical.get("score_momentum", technical.get("score_tecnico", 0))

    c1, c2, c3, c4 = st.columns(4)
    moneda_prefix = "U$D" if getattr(pos, "moneda", "ARS") == "USD" else "$"
    c1.metric("Precio actual", f"{moneda_prefix} {(pos.valor_actual or 0):,.2f}")
    c2.metric("Señal", señal)
    c3.metric("Momentum", f"{score:.0f}/100")
    c4.metric("RSI", f"{pos.rsi_14:.1f}" if pos.rsi_14 else "N/D")

    r1, r2, r3 = st.columns(3)
    r1.metric("Retorno 1M", f"{(pos.retorno_1m or 0):+.1f}%")
    r2.metric("Retorno 3M", f"{(pos.retorno_3m or 0):+.1f}%")
    r3.metric("Retorno 6M", f"{(pos.retorno_6m or 0):+.1f}%")

    entrada = technical.get("precio_entrada_sugerido")
    stop    = technical.get("stop_loss_sugerido")
    target  = technical.get("target_price_sugerido")
    metodo  = technical.get("metodo_entrada", "")
    rr      = technical.get("rr_ratio")
    metodo_lbl = _METODO_LABEL.get(metodo, metodo)

    if entrada and stop and target:
        st.info(
            f"📍 **Entrada:** {entrada:.2f} ({metodo_lbl}) · "
            f"🛑 **Stop:** {stop:.2f} · "
            f"🎯 **Target:** {target:.2f}"
            + (f" · **R/R:** {rr:.1f}x" if rr else "")
        )

    with st.expander("📊 Ver indicadores técnicos completos"):
        e1, e2, e3 = st.columns(3)
        with e1:
            st.write(f"**MA20:** {pos.ma_20:.2f}" if pos.ma_20 else "MA20: N/D")
            st.write(f"**MA50:** {pos.ma_50:.2f}" if pos.ma_50 else "MA50: N/D")
            st.write(f"**Sobre MA20:** {'✅' if technical.get('esta_sobre_ma20') else '❌'}")
            st.write(f"**Sobre MA50:** {'✅' if technical.get('esta_sobre_ma50') else '❌'}")
        with e2:
            macd = technical.get("macd_linea")
            st.write(f"**MACD:** {macd:.4f}" if macd is not None else "MACD: N/D")
            bb_pos = technical.get("bb_posicion")
            st.write(f"**BB posición:** {bb_pos:.2f}" if bb_pos is not None else "BB posición: N/D")
            st.write(f"**Cruce dorado:** {'✅' if technical.get('cruce_dorado') else '❌'}")
            st.write(f"**Cruce muerte:** {'✅' if technical.get('cruce_muerte') else '❌'}")
        with e3:
            soportes     = technical.get("soportes_detectados", [])
            resistencias = technical.get("resistencias_detectadas", [])
            if soportes:
                st.write(f"**Soportes:** {', '.join(f'{s:.2f}' for s in soportes[:2])}")
            if resistencias:
                st.write(f"**Resistencias:** {', '.join(f'{r:.2f}' for r in resistencias[:2])}")
            fib = technical.get("nivel_soporte_fib")
            if fib:
                st.write(f"**Soporte Fib:** {fib:.2f}")

    if multitf:
        st.markdown("### 📡 Análisis multi-timeframe")
        col_cp, col_mp, col_lp = st.columns(3)
        for col, label, key_s, key_sc in [
            (col_cp, "Corto Plazo (diario)",    "señal_cp", "score_cp"),
            (col_mp, "Mediano Plazo (semanal)", "señal_mp", "score_mp"),
            (col_lp, "Largo Plazo (anual)",     "señal_lp", "score_lp"),
        ]:
            with col:
                s = multitf.get(key_s, "N/D")
                sc = multitf.get(key_sc, 0)
                st.metric(label, s, f"Score {sc:.0f}/100")
        combined = multitf.get("señal_combinada", "N/D")
        h = multitf.get("horizonte_meses", 12)
        pesos = (
            f"CP {multitf.get('peso_cp', 0):.0%} / "
            f"MP {multitf.get('peso_mp', 0):.0%} / "
            f"LP {multitf.get('peso_lp', 0):.0%}"
        )
        st.info(f"🎯 **Señal combinada ({h} meses):** {combined} — pesos: {pesos}")
        with st.expander("📊 Indicadores semanales"):
            w1, w2, w3 = st.columns(3)
            ma50s = multitf.get("ma_50_semanal")
            ma200s = multitf.get("ma_200_semanal")
            w1.write(f"**MA50 semanal:** {ma50s:.2f}" if ma50s else "MA50 semanal: N/D")
            w1.write(f"**Sobre MA50 sem.:** {'✅' if multitf.get('sobre_ma50_semanal') else '❌'}")
            w2.write(f"**MA200 semanal:** {ma200s:.2f}" if ma200s else "MA200 semanal: N/D")
            w2.write(f"**Sobre MA200 sem.:** {'✅' if multitf.get('sobre_ma200_semanal') else '❌'}")
            r1y = multitf.get("retorno_1y")
            r2y = multitf.get("retorno_2y")
            w3.write(f"**Retorno 1y:** {r1y:+.1f}%" if r1y is not None else "Retorno 1y: N/D")
            w3.write(f"**Retorno 2y:** {r2y:+.1f}%" if r2y is not None else "Retorno 2y: N/D")


def _render_tab_oportunidades(filters: Dict[str, Any], profile: InvestorProfile) -> None:
    from datetime import datetime as _dt, timedelta as _td
    api_key = _get_api_key()

    # ----------------------------------------------------------------
    # Sección: Analizar ticker específico
    # ----------------------------------------------------------------
    st.subheader("🔍 Analizar ticker específico")

    col1, col2 = st.columns([3, 1])
    with col1:
        ticker_input = st.text_input(
            "Ticker",
            placeholder="Ej: AAPL, GGAL.BA, MELI, GD35",
            help="Ingresá cualquier ticker global o local",
            key="opp_ticker_input",
        )
    with col2:
        tipo_activo_input = st.selectbox(
            "Tipo", ["accion", "cedear", "bono", "etf"], key="opp_tipo_activo"
        )

    col_btn1, col_btn2 = st.columns([1, 1])
    with col_btn1:
        analizar_btn = st.button("🔍 Analizar ticker", type="primary", key="opp_analizar_btn")
    with col_btn2:
        backtest_btn = st.button("🔬 + Backtest", key="opp_backtest_btn")

    # --- Lógica: Analizar ticker ---
    if analizar_btn and ticker_input:
        ticker_clean = ticker_input.strip().upper()
        with st.spinner(f"Analizando {ticker_clean}..."):
            enriched = enrich_portfolio([{
                "ticker": ticker_clean,
                "cantidad": 1,
                "precio_promedio": 0,
                "tipo_activo": tipo_activo_input,
            }])
            if not enriched or not enriched[0].valor_actual:
                st.error(
                    f"No se encontraron datos para {ticker_clean}. "
                    "Verificá el ticker e intentá de nuevo."
                )
                st.session_state["ticker_esp_pos"] = None
            else:
                pos = enriched[0]
                technical = analyze_ticker_technical(pos)
                _esp_horizonte = profile.horizonte_plazo or 12
                try:
                    _esp_multitf = analyze_ticker_multitimeframe(pos, _esp_horizonte)
                except Exception:
                    _esp_multitf = None
                st.session_state["ticker_esp_ticker"]  = ticker_clean
                st.session_state["ticker_esp_pos"]     = pos
                st.session_state["ticker_esp_tech"]    = technical
                st.session_state["ticker_esp_multitf"] = _esp_multitf
                st.session_state["ticker_esp_ia"]      = None
                st.session_state["ticker_esp_backtest"] = None

    # --- Lógica: Backtest rápido ---
    if backtest_btn and ticker_input:
        ticker_clean = ticker_input.strip().upper()
        with st.spinner(f"Ejecutando backtest de {ticker_clean}..."):
            end_date_bt   = _dt.now().strftime("%Y-%m-%d")
            start_date_bt = (_dt.now() - _td(days=365)).strftime("%Y-%m-%d")
            bt = Backtester(ticker_clean, start_date_bt, end_date_bt)
            if bt.load_data():
                estrategias_bt = {
                    "MA Crossover": ("ma_crossover",       {"ma_fast": 20, "ma_slow": 50}),
                    "RSI":          ("rsi_divergence",     {"rsi_period": 14}),
                    "Bollinger":    ("bollinger_breakout", {"period": 20}),
                    "MACD":         ("macd_cross",         {"fast": 12, "slow": 26, "signal": 9}),
                }
                resultados_bt: Dict[str, Any] = {}
                for nombre_bt, (strat_bt, params_bt) in estrategias_bt.items():
                    try:
                        r = bt.run_strategy(strat_bt, params_bt)
                        if "error" not in r:
                            resultados_bt[nombre_bt] = r
                    except Exception:
                        pass
                st.session_state["ticker_esp_ticker"]  = ticker_clean
                st.session_state["ticker_esp_backtest"] = resultados_bt or None
                if not resultados_bt:
                    st.warning("No se generaron trades con ninguna estrategia en 1 año.")
            else:
                st.error(f"No se pudieron cargar datos para {ticker_clean}.")

    # --- Mostrar resultados del ticker específico ---
    esp_pos  = st.session_state.get("ticker_esp_pos")
    esp_tech = st.session_state.get("ticker_esp_tech")
    esp_tick = st.session_state.get("ticker_esp_ticker")
    esp_bt   = st.session_state.get("ticker_esp_backtest")

    if esp_pos and esp_tech:
        st.markdown(f"---\n#### 📈 {esp_tick}")
        _render_ticker_analysis_full(
            esp_tick, esp_pos, esp_tech,
            multitf=st.session_state.get("ticker_esp_multitf"),
        )

        # Análisis IA (se genera una vez y persiste)
        if api_key:
            if st.session_state.get("ticker_esp_ia") is None:
                with st.spinner("Generando análisis IA..."):
                    try:
                        agent = ClaudeAgent(api_key=api_key)
                        ia_text = agent.generate_recommendation(
                            mode="analisis_ticker_individual",
                            position=esp_pos,
                            technical_analysis=esp_tech,
                            use_web_search=True,
                        )
                        st.session_state["ticker_esp_ia"] = ia_text
                        st.session_state["ticker_esp_ia_ws"]    = agent.used_web_search
                        st.session_state["ticker_esp_ia_query"] = agent.last_query
                    except Exception as exc:
                        st.session_state["ticker_esp_ia"] = f"Error: {exc}"

            if st.session_state.get("ticker_esp_ia"):
                st.markdown("### 🤖 Análisis IA")
                st.markdown(st.session_state["ticker_esp_ia"])
                if st.session_state.get("ticker_esp_ia_ws"):
                    q = st.session_state.get("ticker_esp_ia_query", "")
                    st.caption(f"🌐 Con contexto de noticias · Query: `{q}`")

    if esp_bt and esp_tick:
        st.markdown(f"### 🔬 Backtest comparativo — {esp_tick} (1 año)")
        df_comp = pd.DataFrame([
            {
                "Estrategia":    nombre,
                "Win Rate":      f"{r['win_rate']}%",
                "Profit Factor": r["profit_factor"],
                "Max DD":        f"{r['max_drawdown']}%",
                "Retorno":       f"{r['retorno_total']:+.1f}%",
                "Trades":        r["total_trades"],
                "Expectancy":    f"{r['expectancy']:.2f}%",
            }
            for nombre, r in esp_bt.items()
        ])
        st.dataframe(df_comp, hide_index=True, use_container_width=True)

        mejor_nombre, mejor_r = max(esp_bt.items(), key=lambda x: x[1]["retorno_total"])
        st.success(
            f"✅ Mejor estrategia para {esp_tick}: **{mejor_nombre}** con retorno "
            f"{mejor_r['retorno_total']:+.1f}% y win rate {mejor_r['win_rate']}%"
        )

        if api_key and st.button("🤖 Analizar backtest con IA", key="opp_bt_ia_btn"):
            with st.spinner("Analizando..."):
                try:
                    agent = ClaudeAgent(api_key=api_key)
                    bt_ia = agent.generate_recommendation(
                        mode="analisis_backtesting",
                        backtest_result={
                            "ticker":           esp_tick,
                            "strategy":         mejor_nombre,
                            "period":           "1 año",
                            **{k: mejor_r.get(k) for k in (
                                "total_trades", "win_rate", "profit_factor",
                                "max_drawdown", "retorno_total", "retorno_buy_hold",
                                "avg_win", "avg_loss", "expectancy",
                            )},
                        },
                    )
                    st.markdown(bt_ia)
                except Exception as exc:
                    st.error(f"Error: {exc}")

    st.markdown("---")

    # ----------------------------------------------------------------
    # Screener general
    # ----------------------------------------------------------------
    st.caption(
        "El screener analiza ~80 tickers globales en paralelo (10 hilos). "
        "La búsqueda puede tardar 20–30 segundos."
    )

    if st.button("🔍 Buscar oportunidades"):
        with st.spinner("Escaneando mercados globales… esto puede tardar hasta 30 segundos."):
            try:
                watchlist = st.session_state.get("custom_watchlist") or None
                opps = screen_opportunities(
                    watchlist=watchlist,
                    sectores=filters.get("sectores"),
                    mercados=filters.get("mercados"),
                    top_n=50,
                )
                score_min = filters.get("score_min", 55)
                opps = [o for o in opps if o.get("score_momentum", o.get("score_tecnico", 0)) >= score_min]
                st.session_state.opportunities = opps
                st.session_state.screening_text = ""
            except Exception as exc:
                st.error(f"Error en el screener: {exc}")

    opps: List[Dict] = st.session_state.get("opportunities", [])
    if not opps:
        st.info("Configurá los filtros en la barra lateral y presioná **Buscar oportunidades**.")
        return

    score_min = filters.get("score_min", 55)
    if filters.get("solo_entradas_favorables"):
        def _distancia_ok(o: Dict) -> bool:
            p = float(o.get("precio_actual") or 0)
            e = float(o.get("precio_entrada_sugerido") or 0)
            if p <= 0 or e <= 0:
                return True  # sin datos → no filtrar
            return (p - e) / e * 100 <= 15
        opps = [o for o in opps if _distancia_ok(o)]
    st.success(f"Se encontraron **{len(opps)}** oportunidades con score ≥ {score_min}.")

    if st.button("🤖 Análisis IA de estas oportunidades", disabled=not bool(api_key)):
        with st.spinner("Analizando oportunidades con IA..."):
            try:
                agent = ClaudeAgent(api_key=api_key)
                st.session_state.screening_text = agent.generate_recommendation(
                    mode="screening_oportunidades",
                    opportunities=opps,
                    perfil_riesgo=profile.perfil_riesgo,
                )
                st.session_state.screening_web_search = agent.used_web_search
                st.session_state.screening_last_query = agent.last_query
            except Exception as exc:
                st.error(f"Error al generar análisis: {exc}")

    if st.session_state.screening_text:
        with st.expander("📝 Análisis IA de oportunidades", expanded=True):
            if st.session_state.get("screening_web_search"):
                q = st.session_state.get("screening_last_query", "")
                st.caption(f"🌐 Análisis enriquecido con noticias en tiempo real · Query: `{q}`")
            st.markdown(st.session_state.screening_text)

    st.markdown("---")

    # --- Cards de oportunidades ---
    cols_per_row = 3
    for i in range(0, len(opps), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for j, col in enumerate(row_cols):
            idx = i + j
            if idx >= len(opps):
                break
            opp = opps[idx]
            signal = opp.get("señal", "N/D")
            score = float(opp.get("score_momentum", opp.get("score_tecnico", 0.0)))
            signal_color = _SIGNAL_COLOR.get(signal, "#888")

            with col:
                st.markdown(
                    render_opportunity_card(
                        opp['ticker'], signal, signal_color,
                        opp.get('nombre', ''), opp.get('sector', 'N/D'),
                        precio=float(opp.get('precio_actual') or 0),
                        moneda=str(opp.get('moneda') or 'USD'),
                        precio_entrada=float(opp.get('precio_entrada_sugerido') or 0),
                    ),
                    unsafe_allow_html=True,
                )
                st.progress(min(int(score), 100), text=f"Momentum: {score:.0f}/100")
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("1M", f"{opp.get('retorno_1m') or 0:.1f}%")
                mc2.metric("3M", f"{opp.get('retorno_3m') or 0:.1f}%")
                mc3.metric("6M", f"{opp.get('retorno_6m') or 0:.1f}%")
                _metodo = opp.get("metodo_entrada") or ""
                _metodo_lbl = _METODO_LABEL.get(_metodo, f"📌 {_metodo}" if _metodo else "")
                _metodo_str = f" ({_metodo_lbl})" if _metodo_lbl else ""
                _rr = opp.get("rr_ratio")
                _rr_lbl = f" · R/R: {_rr:.1f}x" if _rr else ""
                st.caption(
                    f"Entrada: {_fmt(opp.get('precio_entrada_sugerido'))}{_metodo_str} · "
                    f"Stop: {_fmt(opp.get('stop_loss_sugerido'))} · "
                    f"Target: {_fmt(opp.get('target_price_sugerido'))}{_rr_lbl}"
                )
                if opp.get("resumen_tecnico"):
                    st.caption(opp["resumen_tecnico"])


# ---------------------------------------------------------------------------
# TAB 4 — Evolución por Período
# ---------------------------------------------------------------------------

def _render_tab_evolucion() -> None:
    if not st.session_state.portfolio_analyzed:
        st.warning("Primero analizá tu cartera desde el **Tab 📊 Mi Cartera**.")
        return

    positions: List[EnrichedPosition] = st.session_state.enriched_positions

    subtabs = st.tabs(["📅 1 Mes", "📅 3 Meses", "📅 6 Meses"])
    _moneda_map = {p.ticker: (getattr(p, "moneda", None) or "ARS") for p in positions}
    period_cfg = [
        ("1M", [(p.ticker, p.retorno_1m, p.historico_1m) for p in positions]),
        ("3M", [(p.ticker, p.retorno_3m, p.historico_3m) for p in positions]),
        ("6M", [(p.ticker, p.retorno_6m, p.historico_6m) for p in positions]),
    ]

    for subtab, (label, data) in zip(subtabs, period_cfg):
        with subtab:
            valid_data = [(t, r, h) for t, r, h in data if r is not None]
            if not valid_data:
                st.info(f"Sin datos de retorno {label} disponibles.")
                continue

            df_p = pd.DataFrame(
                [(t, _moneda_map.get(t, "ARS"), round(r, 2)) for t, r, _ in valid_data],
                columns=["Ticker", "Moneda", f"Retorno {label} (%)"],
            ).sort_values(f"Retorno {label} (%)", ascending=False)

            col_table, col_chart = st.columns([1, 2])
            with col_table:
                st.dataframe(df_p, hide_index=True, use_container_width=True)
            with col_chart:
                fig_bar = px.bar(
                    df_p,
                    x=f"Retorno {label} (%)",
                    y="Ticker",
                    orientation="h",
                    title=f"Retornos {label}",
                    color=f"Retorno {label} (%)",
                    color_continuous_scale=["#ff1744", "#ffab40", "#00c853"],
                )
                fig_bar.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig_bar, use_container_width=True)

            # Sparklines
            st.markdown("#### Mini-gráficos de precio")
            n_cols = min(len(valid_data), 4)
            spark_cols = st.columns(n_cols)
            for idx, (ticker, ret, historico) in enumerate(valid_data):
                with spark_cols[idx % n_cols]:
                    if historico:
                        line_color = _SIGNAL_COLOR["COMPRAR"] if (ret or 0) > 0 else _SIGNAL_COLOR["VENDER"]
                        fig_spark = go.Figure(
                            go.Scatter(
                                y=historico,
                                mode="lines",
                                line=dict(color=line_color, width=1.5),
                            )
                        )
                        fig_spark.update_layout(
                            title=dict(text=f"{ticker} ({ret:+.1f}%)", font_size=11),
                            margin=dict(l=0, r=0, t=24, b=0),
                            height=110,
                            showlegend=False,
                            xaxis=dict(visible=False),
                            yaxis=dict(visible=False),
                            plot_bgcolor="rgba(0,0,0,0)",
                            paper_bgcolor="rgba(0,0,0,0)",
                        )
                        st.plotly_chart(fig_spark, use_container_width=True)
                    else:
                        st.caption(f"{ticker}: sin histórico {label}")

    # --- Agrupado por sector ---
    st.markdown("---")
    st.subheader("Por sector")
    sector_acc: Dict[str, Dict[str, List[float]]] = {}
    for p in positions:
        sec = p.sector or "N/D"
        if sec not in sector_acc:
            sector_acc[sec] = {"1M": [], "3M": [], "6M": []}
        for attr, key in [("retorno_1m", "1M"), ("retorno_3m", "3M"), ("retorno_6m", "6M")]:
            val = getattr(p, attr, None)
            if val is not None:
                sector_acc[sec][key].append(val)

    sector_rows = []
    for sec, retornos in sector_acc.items():
        sector_rows.append(
            {
                "Sector": sec,
                "Retorno 1M (%)": sum(retornos["1M"]) / len(retornos["1M"]) if retornos["1M"] else None,
                "Retorno 3M (%)": sum(retornos["3M"]) / len(retornos["3M"]) if retornos["3M"] else None,
                "Retorno 6M (%)": sum(retornos["6M"]) / len(retornos["6M"]) if retornos["6M"] else None,
            }
        )

    df_sector = pd.DataFrame(sector_rows).dropna(subset=["Retorno 3M (%)"])
    if not df_sector.empty:
        fig_sec = px.bar(
            df_sector,
            x="Sector",
            y="Retorno 3M (%)",
            title="Retorno promedio 3M por sector",
            color="Retorno 3M (%)",
            color_continuous_scale=["#ff1744", "#ffab40", "#00c853"],
        )
        st.plotly_chart(fig_sec, use_container_width=True)
    else:
        st.info("Sin datos sectoriales suficientes para graficar.")


# ---------------------------------------------------------------------------
# TAB 5 — Configuración
# ---------------------------------------------------------------------------

def _render_tab_configuracion() -> None:
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 💱 Moneda de visualización")
        options = ["ARS", "USD"]
        currency = st.selectbox(
            "Moneda",
            options,
            index=options.index(st.session_state.display_currency),
        )
        if currency != st.session_state.display_currency:
            st.session_state.display_currency = currency
            st.success(f"Moneda cambiada a {currency}. Reanalizar la cartera para ver los valores actualizados.")

        st.markdown("---")
        st.markdown("#### 🔑 API Key de Anthropic")
        api_input = st.text_input(
            "ANTHROPIC_API_KEY",
            value=st.session_state.api_key_input,
            type="password",
            help="Ingresá tu clave si no está en el archivo .env del proyecto.",
        )
        if api_input != st.session_state.api_key_input:
            st.session_state.api_key_input = api_input

        if _get_api_key():
            st.success("✅ API key configurada — funciones de IA habilitadas")
        else:
            st.error("❌ Sin API key — las funciones de IA estarán deshabilitadas")

    with col2:
        st.markdown("#### 📋 Watchlist personalizada")
        st.caption(f"Tickers en watchlist: **{len(st.session_state.custom_watchlist)}**")

        new_ticker = st.text_input("Agregar ticker", placeholder="Ej: TSLA, BMA.BA")
        if st.button("➕ Agregar ticker") and new_ticker.strip():
            t = new_ticker.strip().upper()
            if t not in st.session_state.custom_watchlist:
                st.session_state.custom_watchlist.append(t)
                st.success(f"Se agregó {t} a la watchlist.")
            else:
                st.info(f"{t} ya está en la watchlist.")

        with st.expander(f"Ver watchlist completa ({len(st.session_state.custom_watchlist)} tickers)"):
            to_remove: List[str] = []
            chunk = 4
            for i in range(0, len(st.session_state.custom_watchlist), chunk):
                row_tickers = st.session_state.custom_watchlist[i: i + chunk]
                row_cols = st.columns(len(row_tickers))
                for col, ticker in zip(row_cols, row_tickers):
                    with col:
                        if st.button(f"✕ {ticker}", key=f"del_{ticker}_{i}"):
                            to_remove.append(ticker)
            if to_remove:
                for t in to_remove:
                    if t in st.session_state.custom_watchlist:
                        st.session_state.custom_watchlist.remove(t)
                st.rerun()

        if st.button("🔄 Restaurar watchlist predeterminada"):
            st.session_state.custom_watchlist = list(DEFAULT_WATCHLIST)
            st.success(f"Watchlist restaurada con {len(DEFAULT_WATCHLIST)} tickers.")


# ---------------------------------------------------------------------------
# Exportación de reportes
# ---------------------------------------------------------------------------

def _render_sidebar_exports(profile: InvestorProfile) -> None:
    if not st.session_state.portfolio_analyzed:
        return

    st.sidebar.markdown("---")
    st.sidebar.markdown("#### 📥 Exportar reporte")

    positions: List[EnrichedPosition] = st.session_state.enriched_positions
    tech: Dict[str, Dict] = st.session_state.technical_analyses
    opportunities = st.session_state.get("opportunities") or None
    diagnosis_text = st.session_state.get("diagnosis_text") or None

    if st.sidebar.button("📊 Exportar Excel", use_container_width=True):
        try:
            with st.spinner("Generando Excel..."):
                path = os.path.join(tempfile.gettempdir(), "reporte_cartera.xlsx")
                export_to_excel(positions, tech, opportunities, diagnosis_text, filepath=path)
                with open(path, "rb") as f:
                    st.session_state["_excel_bytes"] = f.read()
        except Exception as exc:
            st.sidebar.error(f"Error generando Excel: {exc}")

    if st.session_state.get("_excel_bytes"):
        st.sidebar.download_button(
            "📥 Descargar Excel",
            st.session_state["_excel_bytes"],
            file_name="reporte_cartera.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
        )

    if st.sidebar.button("📄 Exportar PDF", use_container_width=True):
        try:
            with st.spinner("Generando PDF..."):
                path = os.path.join(tempfile.gettempdir(), "reporte_cartera.pdf")
                export_to_pdf(positions, tech, diagnosis_text, profile, filepath=path)
                with open(path, "rb") as f:
                    st.session_state["_pdf_bytes"] = f.read()
        except Exception as exc:
            st.sidebar.error(f"Error generando PDF: {exc}")

    if st.session_state.get("_pdf_bytes"):
        st.sidebar.download_button(
            "📄 Descargar PDF",
            st.session_state["_pdf_bytes"],
            file_name="reporte_cartera.pdf",
            mime="application/pdf",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# TAB 6 — Backtesting de estrategias
# ---------------------------------------------------------------------------

_STRATEGY_MAP = {
    "MA Crossover":       "ma_crossover",
    "RSI":                "rsi_divergence",
    "Bollinger Breakout": "bollinger_breakout",
    "MACD":               "macd_cross",
}
_PERIOD_DAYS = {
    "6 meses": 182,
    "1 año":   365,
    "2 años":  730,
    "3 años":  1095,
}


def _render_tab_backtesting() -> None:
    from datetime import datetime as _dt, timedelta as _td
    import plotly.graph_objects as go

    st.subheader("📉 Backtesting de estrategias")
    api_key = _get_api_key()

    col_ctrl, col_res = st.columns([1, 2])

    with col_ctrl:
        st.markdown("#### Configuración")
        ticker_bt = st.text_input("Ticker", "AAPL", key="bt_ticker").strip().upper()
        estrategia_label = st.selectbox(
            "Estrategia", list(_STRATEGY_MAP.keys()), key="bt_estrategia"
        )
        estrategia = _STRATEGY_MAP[estrategia_label]

        st.markdown("**Parámetros**")
        params: Dict[str, Any] = {}
        if estrategia == "ma_crossover":
            params["ma_fast"] = st.slider("MA rápida", 5, 50, 20, key="bt_ma_fast")
            params["ma_slow"] = st.slider("MA lenta", 20, 200, 50, key="bt_ma_slow")
        elif estrategia == "rsi_divergence":
            params["rsi_period"]  = st.slider("Período RSI", 7, 21, 14, key="bt_rsi_p")
            params["oversold"]    = st.slider("Sobrevendido", 20, 40, 30, key="bt_rsi_os")
            params["overbought"]  = st.slider("Sobrecomprado", 60, 80, 70, key="bt_rsi_ob")
        elif estrategia == "bollinger_breakout":
            params["period"]  = st.slider("Período", 10, 30, 20, key="bt_bb_p")
            params["std_dev"] = st.slider("Desvíos estándar", 1.5, 3.0, 2.0, step=0.1, key="bt_bb_std")
        elif estrategia == "macd_cross":
            params["fast"]   = st.slider("EMA rápida", 8, 15, 12, key="bt_macd_f")
            params["slow"]   = st.slider("EMA lenta",  20, 30, 26, key="bt_macd_s")
            params["signal"] = st.slider("Señal",       7, 12,  9, key="bt_macd_sig")

        periodo_label = st.selectbox("Período histórico", list(_PERIOD_DAYS.keys()), index=1, key="bt_period")
        dias = _PERIOD_DAYS[periodo_label]
        end_date   = _dt.now().strftime("%Y-%m-%d")
        start_date = (_dt.now() - _td(days=dias)).strftime("%Y-%m-%d")

        ejecutar = st.button("▶️ Ejecutar Backtest", type="primary", key="bt_run")

    # --- Ejecutar ---
    if ejecutar:
        with st.spinner(f"Cargando datos de {ticker_bt}..."):
            bt = Backtester(ticker_bt, start_date, end_date)
            ok = bt.load_data()
        if not ok:
            st.error(f"No se pudieron cargar datos para {ticker_bt}.")
        else:
            with st.spinner("Calculando backtest..."):
                result = bt.run_strategy(estrategia, params)
            if "error" in result:
                st.warning(f"⚠️ {result['error']} — probá un período más largo o parámetros diferentes.")
                st.session_state["backtest_result"] = None
            else:
                result["ticker"]   = ticker_bt
                result["strategy"] = estrategia_label
                result["period"]   = periodo_label
                st.session_state["backtest_result"] = result
                st.session_state["backtest_ai_text"] = None

    with col_res:
        result = st.session_state.get("backtest_result")
        if not result:
            st.info("Configurá los parámetros y ejecutá el backtest.")
            return

        # --- Métricas ---
        st.markdown(f"#### Resultados — {result['ticker']} · {result['strategy']} · {result['period']}")
        m1, m2, m3 = st.columns(3)
        m1.metric("Win Rate",       f"{result['win_rate']}%")
        m2.metric("Profit Factor",  f"{result['profit_factor']:.2f}")
        m3.metric("Max Drawdown",   f"-{result['max_drawdown']}%")
        m4, m5, m6 = st.columns(3)
        m4.metric("Retorno total",  f"{result['retorno_total']:+.1f}%")
        m5.metric("Buy & Hold",     f"{result['retorno_buy_hold']:+.1f}%")
        m6.metric("Total trades",   result["total_trades"])
        m7, m8, m9 = st.columns(3)
        m7.metric("Avg Win",        f"{result['avg_win']:.2f}%")
        m8.metric("Avg Loss",       f"{result['avg_loss']:.2f}%")
        m9.metric("Expectancy",     f"{result['expectancy']:.2f}%")

        # --- Equity curve ---
        equity = result["equity_curve"]
        n = len(equity)
        bh_end = 100 * (1 + result["retorno_buy_hold"] / 100)
        bh_line = [100 + (bh_end - 100) * i / (n - 1) for i in range(n)] if n > 1 else [100, bh_end]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(n)), y=equity,
            name="Estrategia", line=dict(color="#2563eb", width=2),
        ))
        fig.add_trace(go.Scatter(
            x=list(range(n)), y=bh_line,
            name="Buy & Hold", line=dict(color="#9ca3af", width=1, dash="dot"),
        ))
        fig.update_layout(
            title="Equity Curve",
            xaxis_title="Trades",
            yaxis_title="Capital (base 100)",
            height=300,
            margin=dict(l=0, r=0, t=36, b=0),
            legend=dict(orientation="h", y=1.1),
        )
        st.plotly_chart(fig, use_container_width=True)

        # --- Tabla de trades ---
        with st.expander(f"📋 Trades ({result['total_trades']} operaciones)", expanded=False):
            trades_df = pd.DataFrame([
                {
                    "Entrada":        str(t["entry_date"])[:10],
                    "Salida":         str(t["exit_date"])[:10],
                    "Precio entrada": f"{t['entry_price']:.2f}",
                    "Precio salida":  f"{t['exit_price']:.2f}",
                    "P&L %":          f"{t['pl_pct']:+.2f}%",
                    "Resultado":      "✅" if t["ganador"] else "❌",
                }
                for t in result["trades"]
            ])
            st.dataframe(trades_df, use_container_width=True, hide_index=True)

        # --- Análisis IA ---
        st.markdown("---")
        if st.button("🤖 Analizar resultados con IA", disabled=not bool(api_key), key="bt_ai"):
            with st.spinner("Analizando resultados..."):
                try:
                    agent = ClaudeAgent(api_key=api_key)
                    ai_text = agent.generate_recommendation(
                        mode="analisis_backtesting",
                        backtest_result=result,
                    )
                    st.session_state["backtest_ai_text"] = ai_text
                except Exception as exc:
                    st.error(f"Error: {exc}")

        if st.session_state.get("backtest_ai_text"):
            with st.expander("🤖 Análisis IA", expanded=True):
                st.markdown(st.session_state["backtest_ai_text"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Inversor AI",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)
    _init_state()

    st.title("📊 Sistema de Recomendación de Inversiones")

    profile = _build_profile()
    positions_df = _build_positions_editor()
    filters = _build_opportunity_filters()

    st.sidebar.markdown("---")
    if st.sidebar.button("🔍 Analizar Cartera", use_container_width=True, type="primary"):
        _run_portfolio_analysis(positions_df, profile)

    if st.session_state.portfolio_analyzed:
        st.sidebar.success("✅ Cartera analizada")

    _render_sidebar_exports(profile)

    tabs = st.tabs(
        [
            "📊 Mi Cartera",
            "🔬 Diagnóstico IA",
            "🚀 Oportunidades de Mercado",
            "📈 Evolución por Período",
            "⚙️ Configuración",
            "📉 Backtesting",
        ]
    )

    with tabs[0]:
        _render_tab_cartera(profile)
    with tabs[1]:
        _render_tab_diagnostico(profile)
    with tabs[2]:
        _render_tab_oportunidades(filters, profile)
    with tabs[3]:
        _render_tab_evolucion()
    with tabs[4]:
        _render_tab_configuracion()
    with tabs[5]:
        _render_tab_backtesting()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        st.error(f"Error en la aplicación: {exc}")
