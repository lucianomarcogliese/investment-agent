"""Adaptador del agente LLM para la API de Claude."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import anthropic
from dotenv import load_dotenv

from src.analysis.portfolio_analyzer import PortfolioDiagnosis
from src.data.market_data import EnrichedPosition
from src.profile.investor_profile import InvestorProfile
from src.utils.constants import BONOS_ARG


env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=env_path)

_VALID_MODES = {
    "analisis_cartera",
    "cartera_nueva",
    "analisis_ticker_individual",
    "screening_oportunidades",
    "diagnostico_cartera_global",
    "contexto_mercado_diario",
    "plan_trading_diario",
    "analisis_backtesting",
}

_ETF_TICKERS = {"SPY", "QQQ", "IWM", "GLD", "TLT", "EEM", "VWO", "XLF", "XLK", "XLE"}


def _detect_ticker_type(ticker: str) -> str:
    """Retorna: 'arg_equity', 'arg_bond', 'cedear', 'us_equity', 'etf', 'other'"""
    if ticker in BONOS_ARG:
        return "arg_bond"
    if ticker.endswith(".BA"):
        return "arg_equity"
    if ticker in _ETF_TICKERS:
        return "etf"
    if len(ticker) <= 5 and "." not in ticker:
        return "us_equity"
    return "other"


class ClaudeAgent:
    """Cliente para llamadas a la API de Claude."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or self._load_api_key()
        self.used_web_search: bool = False
        self.last_query: str = ""

    def _load_api_key(self) -> str:
        """Carga la clave de la API desde variables de entorno."""
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError(
                "Configurá ANTHROPIC_API_KEY en el archivo .env para activar las recomendaciones del agente."
            )
        return api_key

    def _prompt_file_path(self, filename: str) -> Path:
        """Devuelve la ruta al archivo de prompt dentro del directorio prompts."""
        return Path(__file__).resolve().parent / "prompts" / filename

    def load_prompt_file(self, filename: str) -> str:
        """Lee el contenido de un archivo de prompt."""
        path = self._prompt_file_path(filename)
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read().strip()

    def build_system_prompt(self) -> str:
        """Construye el prompt del sistema para la sesión de análisis."""
        return self.load_prompt_file("system.md")

    def build_template(self, mode: str) -> str:
        """Carga la plantilla adecuada según el modo."""
        if mode == "analisis_cartera":
            return self.load_prompt_file("analisis_cartera.md")
        if mode == "cartera_nueva":
            return self.load_prompt_file("cartera_nueva.md")
        if mode == "analisis_ticker_individual":
            return self.load_prompt_file("analisis_ticker_individual.md")
        if mode == "screening_oportunidades":
            return self.load_prompt_file("screening_oportunidades.md")
        if mode == "diagnostico_cartera_global":
            return self.load_prompt_file("diagnostico_cartera_global.md")
        raise ValueError(f"Modo desconocido: {mode!r}. Modos válidos: {', '.join(sorted(_VALID_MODES))}")

    # ------------------------------------------------------------------
    # Métodos de render — uno por modo
    # ------------------------------------------------------------------

    def _render_analysis_template(
        self, investor_profile: InvestorProfile, diagnosis: PortfolioDiagnosis
    ) -> str:
        tabla_posiciones = "No se proporcionó la tabla de posiciones detallada."
        perfil = investor_profile.perfil_riesgo
        horizonte = (
            f"{investor_profile.horizonte_plazo} meses"
            if investor_profile.horizonte_plazo is not None
            else "No especificado"
        )
        objetivo = ", ".join(investor_profile.objetivos) if investor_profile.objetivos else "No definido"
        capital_total = (
            f"{investor_profile.patrimonio_actual:.2f} ARS"
            if investor_profile.patrimonio_actual is not None
            else "No disponible"
        )
        alertas = "; ".join(diagnosis.alertas) if diagnosis.alertas else "Sin alertas críticas"

        return self.build_template("analisis_cartera").format(
            perfil_riesgo=perfil,
            horizonte=horizonte,
            objetivo=objetivo,
            capital_total=capital_total,
            tabla_posiciones=tabla_posiciones,
            resumen_diagnostico=diagnosis.resumen_diagnostico,
            alertas=alertas,
        )

    def _render_new_portfolio_template(
        self, investor_profile: InvestorProfile, diagnosis: PortfolioDiagnosis
    ) -> str:
        perfil = investor_profile.perfil_riesgo
        horizonte = (
            f"{investor_profile.horizonte_plazo} meses"
            if investor_profile.horizonte_plazo is not None
            else "No especificado"
        )
        objetivo = ", ".join(investor_profile.objetivos) if investor_profile.objetivos else "No definido"
        capital = (
            f"{investor_profile.patrimonio_actual:.2f} ARS"
            if investor_profile.patrimonio_actual is not None
            else "No disponible"
        )
        restricciones = (
            "Sin restricciones adicionales"
            if not getattr(investor_profile, "restricciones", None)
            else investor_profile.restricciones
        )
        activos_disponibles = "Acciones argentinas, ETFs locales, CEDEARs, FCI, bonos soberanos y corporativos"

        return self.build_template("cartera_nueva").format(
            perfil_riesgo=perfil,
            horizonte=horizonte,
            objetivo=objetivo,
            capital=capital,
            restricciones=restricciones,
            activos_disponibles=activos_disponibles,
        )

    def _render_ticker_individual_template(
        self,
        position: EnrichedPosition,
        technical_analysis: Dict[str, Any],
    ) -> str:
        def _fmt(val: Any, decimals: int = 2) -> str:
            if val is None:
                return "N/D"
            try:
                return f"{float(val):.{decimals}f}"
            except (TypeError, ValueError):
                return str(val)

        return self.build_template("analisis_ticker_individual").format(
            ticker=position.ticker,
            tipo_activo=position.tipo_activo,
            sector=position.sector or "N/D",
            mercado=position.mercado or "N/D",
            precio_actual=_fmt(position.valor_actual),
            moneda=position.moneda or "N/D",
            precio_52w_max=_fmt(position.precio_52w_max),
            precio_52w_min=_fmt(position.precio_52w_min),
            rsi_14=_fmt(position.rsi_14, 1),
            rsi_zona=technical_analysis.get("rsi_zona", "N/D"),
            ma_20=_fmt(position.ma_20),
            ma_50=_fmt(position.ma_50),
            cruce_dorado=technical_analysis.get("cruce_dorado", False),
            cruce_muerte=technical_analysis.get("cruce_muerte", False),
            retorno_1m=_fmt(position.retorno_1m, 1),
            retorno_3m=_fmt(position.retorno_3m, 1),
            retorno_6m=_fmt(position.retorno_6m, 1),
            momentum_1m=technical_analysis.get("momentum_1m", "N/D"),
            momentum_3m=technical_analysis.get("momentum_3m", "N/D"),
            señal_tecnica=technical_analysis.get("señal", "N/D"),
            score_tecnico=_fmt(technical_analysis.get("score_tecnico"), 1),
            conviction=technical_analysis.get("conviction", "N/D"),
            tendencia=technical_analysis.get("tendencia", "N/D"),
            stop_loss_sugerido=_fmt(technical_analysis.get("stop_loss_sugerido")),
            target_price_sugerido=_fmt(technical_analysis.get("target_price_sugerido")),
            prima_ccl=(
                f"{position.prima_ccl:+.1f}% — diferencia entre el precio de compra del usuario "
                f"y la paridad teórica actual del CEDEAR (subyacente NYSE / ratio / TC). "
                f"{'Valor negativo: el usuario compró más barato que la paridad actual (el activo subió desde la compra).' if position.prima_ccl < 0 else 'Valor positivo: el usuario compró con prima sobre la paridad actual.'}"
                if getattr(position, "prima_ccl", None) is not None
                else "N/A (no es CEDEAR)"
            ),
        )

    def _render_screening_template(
        self,
        opportunities: List[Dict[str, Any]],
        perfil_riesgo: str,
    ) -> str:
        lines: List[str] = []
        for opp in opportunities:
            lines.append(
                f"**{opp.get('ticker', 'N/D')}** — {opp.get('nombre', '')}\n"
                f"  Score: {opp.get('score_tecnico', 'N/D')} | Señal: {opp.get('señal', 'N/D')} | "
                f"Convicción: {opp.get('conviction', 'N/D')} | Tendencia: {opp.get('tendencia', 'N/D')}\n"
                f"  Sector: {opp.get('sector', 'N/D')} | Mercado: {opp.get('mercado', 'N/D')}\n"
                f"  Retorno 1M: {opp.get('retorno_1m', 'N/D')}% | 3M: {opp.get('retorno_3m', 'N/D')}%\n"
                f"  RSI: {opp.get('rsi_14', 'N/D')} | Stop loss: {opp.get('stop_loss_sugerido', 'N/D')} | "
                f"Target: {opp.get('target_price_sugerido', 'N/D')}\n"
                f"  Resumen técnico: {opp.get('resumen_tecnico', '')}"
            )
        tabla_oportunidades = "\n\n".join(lines) if lines else "Sin oportunidades detectadas."

        return self.build_template("screening_oportunidades").format(
            perfil_riesgo=perfil_riesgo,
            tabla_oportunidades=tabla_oportunidades,
        )

    def _render_global_diagnosis_template(
        self,
        investor_profile: InvestorProfile,
        diagnosis: PortfolioDiagnosis,
        technical_analyses: Dict[str, Dict[str, Any]],
    ) -> str:
        nombre = getattr(investor_profile, "nombre", "Inversor")
        perfil = investor_profile.perfil_riesgo
        horizonte = (
            f"{investor_profile.horizonte_plazo} meses"
            if investor_profile.horizonte_plazo is not None
            else "No especificado"
        )
        objetivo = ", ".join(investor_profile.objetivos) if investor_profile.objetivos else "No definido"
        capital_total = (
            f"{investor_profile.patrimonio_actual:.2f} ARS"
            if investor_profile.patrimonio_actual is not None
            else "No disponible"
        )
        alertas = "; ".join(diagnosis.alertas) if diagnosis.alertas else "Sin alertas críticas"

        filas: List[str] = []
        for ticker, ta in technical_analyses.items():
            multitf_str = ""
            señal_cp = ta.get("señal_cp")
            señal_mp = ta.get("señal_mp")
            señal_lp = ta.get("señal_lp")
            if señal_cp or señal_mp or señal_lp:
                multitf_str = f" | MTF CP/MP/LP={señal_cp or 'N/D'}/{señal_mp or 'N/D'}/{señal_lp or 'N/D'}"
            r1y = ta.get("retorno_1y")
            if r1y is not None:
                multitf_str += f" | ret1y={r1y:.1f}%"
            sobre_ma200s = ta.get("sobre_ma200_semanal")
            if sobre_ma200s is not None:
                multitf_str += f" | sob_MA200sem={'Sí' if sobre_ma200s else 'No'}"
            filas.append(
                f"**{ticker}**: señal={ta.get('señal', 'N/D')} | score={ta.get('score_tecnico', 'N/D')} | "
                f"tendencia={ta.get('tendencia', 'N/D')} | RSI zona={ta.get('rsi_zona', 'N/D')} | "
                f"cruce dorado={ta.get('cruce_dorado', False)} | cruce muerte={ta.get('cruce_muerte', False)} | "
                f"stop loss={ta.get('stop_loss_sugerido', 'N/D')} | target={ta.get('target_price_sugerido', 'N/D')}"
                + multitf_str
            )
        tabla_analisis_tecnico = "\n".join(filas) if filas else "Sin análisis técnico disponible."

        return self.build_template("diagnostico_cartera_global").format(
            nombre=nombre,
            perfil_riesgo=perfil,
            horizonte=horizonte,
            objetivo=objetivo,
            capital_total=capital_total,
            resumen_diagnostico=diagnosis.resumen_diagnostico,
            alertas=alertas,
            tabla_analisis_tecnico=tabla_analisis_tecnico,
        )

    # ------------------------------------------------------------------
    # Web search
    # ------------------------------------------------------------------

    def _fetch_web_context(self, query: str, max_chars: int = 1500) -> str:
        """Realiza una búsqueda web via la herramienta built-in de Anthropic y devuelve el texto."""
        try:
            client = anthropic.Anthropic(api_key=self.api_key)
            response = client.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=1024,
                tools=[{"type": "web_search_20250305", "name": "web_search"}],
                messages=[{"role": "user", "content": query}],
            )
            text_parts = [block.text for block in response.content if block.type == "text"]
            context = "\n".join(text_parts).strip()
            return context[:max_chars] if len(context) > max_chars else context
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Método principal
    # ------------------------------------------------------------------

    def generate_recommendation(
        self,
        investor_profile: Optional[InvestorProfile] = None,
        diagnosis: Optional[PortfolioDiagnosis] = None,
        mode: str = "analisis_cartera",
        *,
        position: Optional[EnrichedPosition] = None,
        technical_analysis: Optional[Dict[str, Any]] = None,
        opportunities: Optional[List[Dict[str, Any]]] = None,
        perfil_riesgo: Optional[str] = None,
        technical_analyses: Optional[Dict[str, Dict[str, Any]]] = None,
        positions: Optional[List[EnrichedPosition]] = None,
        backtest_result: Optional[Dict[str, Any]] = None,
        use_web_search: bool = True,
    ) -> str:
        """Genera la recomendación final usando la API de Claude."""
        self.used_web_search = False
        self.last_query = ""
        system_prompt = self.build_system_prompt()
        month_year = datetime.now().strftime("%B %Y")

        if mode == "analisis_cartera":
            user_prompt = self._render_analysis_template(investor_profile, diagnosis)

        elif mode == "cartera_nueva":
            user_prompt = self._render_new_portfolio_template(investor_profile, diagnosis)

        elif mode == "analisis_ticker_individual":
            user_prompt = self._render_ticker_individual_template(position, technical_analysis)
            if use_web_search:
                ticker = position.ticker
                ticker_type = _detect_ticker_type(ticker)
                company_context = position.sector or ""

                if ticker_type == "arg_bond":
                    query = f"{ticker} bono soberano argentino {month_year} analisis precio"
                elif ticker_type == "arg_equity":
                    clean_ticker = ticker.replace(".BA", "")
                    query = (
                        f"{clean_ticker} {company_context} accion bolsa argentina "
                        f"{month_year} analisis"
                    ).strip()
                else:
                    query = (
                        f"{ticker} {company_context} stock analysis news {month_year}"
                    ).strip()

                ctx = self._fetch_web_context(query)
                if ctx:
                    user_prompt += (
                        f"\n\n## CONTEXTO DE MERCADO RECIENTE (últimas noticias):\n\n{ctx}"
                    )
                    self.used_web_search = True
                    self.last_query = query

        elif mode == "screening_oportunidades":
            user_prompt = self._render_screening_template(opportunities, perfil_riesgo)
            if use_web_search and opportunities:
                top3 = opportunities[:3]
                sectors = list(dict.fromkeys(
                    o.get("sector", "") for o in top3 if o.get("sector")
                ))
                markets = list(dict.fromkeys(
                    o.get("mercado", "") for o in top3 if o.get("mercado")
                ))
                top_sector = sectors[0] if sectors else "equities"
                top_market = markets[0] if markets else "US"

                query1 = f"{top_sector} sector stocks momentum technical analysis {month_year}"
                query2 = f"best performing {top_market} stocks {month_year}"

                ctx1 = self._fetch_web_context(query1)
                ctx2 = self._fetch_web_context(query2)
                parts = [p for p in [ctx1, ctx2] if p]
                if parts:
                    ctx = "\n---\n".join(parts)
                    user_prompt += (
                        f"\n\n## CONTEXTO MACRO RECIENTE (sectores y mercados):\n\n{ctx}"
                    )
                    self.used_web_search = True
                    self.last_query = f"{query1} | {query2}"

        elif mode == "diagnostico_cartera_global":
            user_prompt = self._render_global_diagnosis_template(
                investor_profile, diagnosis, technical_analyses
            )
            if use_web_search:
                query1 = f"global stock market outlook risks opportunities {month_year}"
                query2 = f"emerging markets argentina latin america investment {month_year}"

                ctx1 = self._fetch_web_context(query1)
                ctx2 = self._fetch_web_context(query2)
                parts = [p for p in [ctx1, ctx2] if p]
                if parts:
                    ctx = "\n---\n".join(parts)
                    user_prompt = (
                        f"## CONTEXTO DE MERCADO GLOBAL ACTUAL:\n\n{ctx}\n\n---\n\n"
                        + user_prompt
                    )
                    self.used_web_search = True
                    self.last_query = f"{query1} | {query2}"

        elif mode == "contexto_mercado_diario":
            system_prompt = (
                "Sos un analista de mercados financieros especializado en el mercado argentino "
                "y global. Tu rol es generar un briefing diario conciso y accionable para un "
                "inversor que opera en Balanz."
            )
            now = datetime.now()
            fecha_hoy = now.strftime("%d de %B de %Y")
            hora_actual = now.strftime("%H:%M")
            user_prompt = (
                f"Fecha: {fecha_hoy}\n"
                f"Hora: {hora_actual} (Argentina)\n\n"
                "Generá un briefing de mercado del día con estas secciones:\n\n"
                "## 🌍 Macro Global\n"
                "- 2-3 puntos clave del contexto macro actual\n"
                "- Impacto en mercados emergentes\n\n"
                "## 📊 Mercados Hoy\n"
                "- S&P 500, NASDAQ, Dow Jones: tendencia del día\n"
                "- Dólar index (DXY): fortaleza/debilidad\n"
                "- Commodities relevantes (petróleo, soja, oro)\n\n"
                "## 🇦🇷 Argentina\n"
                "- MERVAL: tendencia y nivel clave\n"
                "- Tipo de cambio: oficial, CCL, MEP\n"
                "- Riesgo país: nivel y tendencia\n"
                "- Noticias económicas relevantes del día\n\n"
                "## 📅 Eventos del día\n"
                "- Earnings reportando hoy (relevantes para CEDEARs)\n"
                "- Datos económicos USA que se publican hoy\n"
                "- Vencimientos o eventos del mercado argentino\n\n"
                "## 💡 Implicancias para tu cartera\n"
                "- 2-3 ideas accionables basadas en el contexto del día\n"
                "- Sectores favorecidos/perjudicados por el contexto actual\n\n"
                "Sé conciso. Máximo 400 palabras. Usá emojis para facilitar la lectura. "
                "Basate en información real y actual."
            )
            if use_web_search:
                query1 = f"argentina mercado hoy merval tipo cambio dolar {fecha_hoy}"
                query2 = f"S&P 500 NASDAQ wall street today {month_year} market"
                ctx1 = self._fetch_web_context(query1, max_chars=1200)
                ctx2 = self._fetch_web_context(query2, max_chars=1200)
                parts = [p for p in [ctx1, ctx2] if p]
                if parts:
                    ctx = "\n---\n".join(parts)
                    user_prompt = (
                        f"## DATOS DE MERCADO ACTUALES (búsqueda en tiempo real):\n\n{ctx}"
                        f"\n\n---\n\n{user_prompt}"
                    )
                    self.used_web_search = True
                    self.last_query = f"{query1} | {query2}"

        elif mode == "plan_trading_diario":
            system_prompt = (
                "Sos un trader profesional que genera planes de trading diarios estructurados "
                "para inversores que operan en Balanz Argentina."
            )
            now = datetime.now()
            fecha_hoy = now.strftime("%d de %B de %Y")

            perfil_str = getattr(investor_profile, "perfil_riesgo", "moderado") if investor_profile else "moderado"
            objetivos_str = (
                ", ".join(investor_profile.objetivos)
                if investor_profile and investor_profile.objetivos
                else "crecimiento de capital"
            )
            patrimonio = getattr(investor_profile, "patrimonio_actual", None) if investor_profile else None
            capital_libre = f"{patrimonio:,.0f} ARS" if patrimonio else "No especificado"

            # Resumen de cartera
            pos_lines: List[str] = []
            for p in (positions or []):
                ta = (technical_analyses or {}).get(p.ticker, {})
                señal = ta.get("señal", "N/D")
                score = ta.get("score_momentum", ta.get("score_tecnico", 0))
                entrada = ta.get("precio_entrada_sugerido")
                stop = ta.get("stop_loss_sugerido")
                target = ta.get("target_price_sugerido")
                metodo = ta.get("metodo_entrada", "")
                rr = ta.get("rr_ratio")
                linea = (
                    f"  • {p.ticker} ({p.tipo_activo}) — {p.valor_actual:.2f} {p.moneda or ''} | "
                    f"señal: {señal} | score: {score:.0f} | "
                    f"entrada: {entrada:.2f} ({metodo}) | stop: {stop:.2f} | target: {target:.2f}"
                    + (f" | R/R: {rr:.1f}x" if rr else "")
                    if entrada and stop and target
                    else f"  • {p.ticker} ({p.tipo_activo}) — {p.valor_actual:.2f} {p.moneda or ''} | señal: {señal} | score: {score:.0f}"
                )
                pos_lines.append(linea)
            resumen_cartera = "\n".join(pos_lines) if pos_lines else "Sin posiciones cargadas."

            # Top 3 oportunidades
            top3 = (opportunities or [])[:3]
            opp_lines: List[str] = []
            for o in top3:
                metodo_o = o.get("metodo_entrada", "")
                rr_o = o.get("rr_ratio")
                opp_lines.append(
                    f"  • {o.get('ticker')} — {o.get('nombre', '')} | "
                    f"señal: {o.get('señal')} | score: {o.get('score_momentum', o.get('score_tecnico', 0)):.0f} | "
                    f"entrada: {o.get('precio_entrada_sugerido', 'N/D')} ({metodo_o}) | "
                    f"stop: {o.get('stop_loss_sugerido', 'N/D')} | target: {o.get('target_price_sugerido', 'N/D')}"
                    + (f" | R/R: {rr_o:.1f}x" if rr_o else "")
                )
            top_3_oportunidades = "\n".join(opp_lines) if opp_lines else "Sin oportunidades disponibles."

            # Señales resumen
            señales_lines: List[str] = []
            for ticker, ta in (technical_analyses or {}).items():
                tendencia = ta.get("tendencia", "N/D")
                rsi = ta.get("rsi_zona", "N/D")
                cruce = "🟢 cruce dorado" if ta.get("cruce_dorado") else ("🔴 cruce muerte" if ta.get("cruce_muerte") else "sin cruce")
                señales_lines.append(f"  {ticker}: {ta.get('señal', 'N/D')} | tendencia {tendencia} | RSI {rsi} | {cruce}")
            señales_cartera = "\n".join(señales_lines) if señales_lines else "Sin análisis técnico."

            user_prompt = (
                f"Fecha: {fecha_hoy}\n"
                f"Perfil: {perfil_str}, objetivo {objetivos_str}\n"
                f"Capital disponible estimado: {capital_libre}\n\n"
                f"CARTERA ACTUAL:\n{resumen_cartera}\n\n"
                f"TOP OPORTUNIDADES TÉCNICAS HOY:\n{top_3_oportunidades}\n\n"
                f"SEÑALES TÉCNICAS DE LA CARTERA:\n{señales_cartera}\n\n"
                "Generá un plan de trading estructurado para hoy:\n\n"
                "## ✅ Checklist Pre-Mercado (antes de las 10:30 AR)\n"
                "- [ ] Revisar contexto macro global\n"
                "- [ ] Verificar apertura de futuros S&P\n"
                "- [ ] Revisar noticias de posiciones en cartera\n"
                "- [ ] Confirmar niveles técnicos clave\n\n"
                "## 🔔 Alertas a configurar hoy\n"
                "Para cada posición con señal relevante:\n"
                "- Ticker | Nivel | Acción sugerida\n\n"
                "## 📋 Operaciones potenciales\n"
                "### Mercado Local (BCBA — 11:00 a 17:00 AR)\n"
                "[Lista de operaciones sugeridas con entrada/stop/target]\n\n"
                "### CEDEARs (11:00 a 17:00 AR, seguimiento de NYSE)\n"
                "[Lista de operaciones sugeridas]\n\n"
                "## ⏰ Seguimiento durante el día\n"
                "- 11:00: Apertura BCBA — verificar [puntos específicos]\n"
                "- 13:00: Mediodía — revisar [niveles clave]\n"
                "- 15:30: Apertura NYSE — impacto en CEDEARs\n"
                "- 16:30: Cierre BCBA — evaluar posiciones abiertas\n\n"
                "## 🔒 Reglas del día\n"
                "1. No operar contra la tendencia semanal\n"
                "2. Respetar stop loss definidos\n"
                "3. No agregar a posiciones perdedoras\n\n"
                "Sé específico con tickers y niveles de precio reales."
            )

        elif mode == "analisis_backtesting":
            system_prompt = (
                "Sos un analista cuantitativo especializado en backtesting y sistemas de trading. "
                "Tu rol es interpretar resultados de backtests y sugerir mejoras concretas."
            )
            bt = backtest_result or {}
            user_prompt = (
                f"Ticker: {bt.get('ticker', 'N/D')}\n"
                f"Estrategia: {bt.get('strategy', 'N/D')}\n"
                f"Período: {bt.get('period', 'N/D')}\n\n"
                "MÉTRICAS:\n"
                f"- Total trades: {bt.get('total_trades')}\n"
                f"- Win rate: {bt.get('win_rate')}%\n"
                f"- Profit factor: {bt.get('profit_factor')}\n"
                f"- Max drawdown: {bt.get('max_drawdown')}%\n"
                f"- Retorno total: {bt.get('retorno_total')}%\n"
                f"- Retorno Buy & Hold: {bt.get('retorno_buy_hold')}%\n"
                f"- Avg win: {bt.get('avg_win')}%\n"
                f"- Avg loss: {bt.get('avg_loss')}%\n"
                f"- Expectancy: {bt.get('expectancy')}%\n\n"
                "Analizá estos resultados:\n"
                "1. ¿Es esta estrategia estadísticamente válida para este ticker?\n"
                "2. ¿Qué sugiere el profit factor y el drawdown sobre el riesgo/reward?\n"
                "3. ¿Qué mejoras concretas de parámetros o filtros adicionales recomendarías?\n"
                "4. ¿En qué condiciones de mercado funciona mejor/peor esta estrategia?"
            )

        else:
            raise ValueError(
                f"Modo desconocido: {mode!r}. Modos válidos: {', '.join(sorted(_VALID_MODES))}"
            )

        return self.request_analysis(system_prompt, user_prompt)

    def request_analysis(self, system_prompt: str, user_prompt: str) -> str:
        """Realiza la llamada usando el SDK oficial de Anthropic."""
        if not self.api_key:
            raise ValueError("La clave de API no está disponible")

        client = anthropic.Anthropic(api_key=self.api_key)
        message = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=2000,
            temperature=0,
            system=system_prompt,
            messages=[
                {"role": "user", "content": user_prompt}
            ],
        )

        return message.content[0].text
