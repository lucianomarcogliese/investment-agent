"""Exportador de reportes en formato Excel y PDF."""

from __future__ import annotations

import os
import tempfile
from datetime import datetime
from typing import Any, Dict, List, Optional

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.data.market_data import EnrichedPosition
from src.profile.investor_profile import InvestorProfile


_PAGE_WIDTH, _PAGE_HEIGHT = A4
_MARGIN = 2.0 * cm


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _v(val: Any, decimals: int = 2, suffix: str = "") -> str:
    """Format a numeric value; returns 'N/D' for None."""
    if val is None:
        return "N/D"
    try:
        return f"{float(val):,.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return str(val)


def _n(val: Any, decimals: int = 2) -> Optional[float]:
    """Return a rounded float or None."""
    if val is None:
        return None
    try:
        return round(float(val), decimals)
    except (TypeError, ValueError):
        return None


def _markdown_to_plain(text: str) -> str:
    """Convierte texto Markdown a texto plano seguro para reportlab."""
    import re

    # Eliminar links Markdown [texto](url) → solo "texto"
    text = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', text)

    # Eliminar headers Markdown ### ## #
    text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)

    # Eliminar bold/italic **texto** → texto
    text = re.sub(r'\*{1,3}([^\*]+)\*{1,3}', r'\1', text)

    # Eliminar bold _texto_ → texto
    text = re.sub(r'_{1,2}([^_]+)_{1,2}', r'\1', text)

    # Eliminar código inline `texto` → texto
    text = re.sub(r'`([^`]+)`', r'\1', text)

    # Eliminar líneas horizontales ---
    text = re.sub(r'^-{3,}$', '', text, flags=re.MULTILINE)

    # Eliminar bullets - item → • item
    text = re.sub(r'^\s*[-\*]\s+', '  • ', text, flags=re.MULTILINE)

    # Limpiar símbolos $ sueltos que confunden XML (escapar)
    text = text.replace('$', 'ARS ')

    # Limpiar caracteres XML problemáticos
    text = text.replace('&', 'y')
    text = text.replace('<', '').replace('>', '')

    # Limpiar líneas vacías múltiples
    text = re.sub(r'\n{3,}', '\n\n', text)

    return text.strip()


# ---------------------------------------------------------------------------
# Excel constants
# ---------------------------------------------------------------------------

_HEADER_FILL = PatternFill(start_color="1F4E79", end_color="1F4E79", fill_type="solid")
_HEADER_FONT = Font(color="FFFFFF", bold=True, size=10)
_THIN_BORDER = Border(
    left=Side(style="thin"), right=Side(style="thin"),
    top=Side(style="thin"), bottom=Side(style="thin"),
)
_SIGNAL_FILLS: Dict[str, PatternFill] = {
    "COMPRAR": PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid"),
    "MANTENER": PatternFill(start_color="FFEB9C", end_color="FFEB9C", fill_type="solid"),
    "REDUCIR":  PatternFill(start_color="FFCC99", end_color="FFCC99", fill_type="solid"),
    "VENDER":   PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid"),
}


# ---------------------------------------------------------------------------
# Excel helpers
# ---------------------------------------------------------------------------

def _xl_header(ws, headers: List[str], row: int = 1) -> None:
    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=row, column=col_idx, value=header)
        cell.fill = _HEADER_FILL
        cell.font = _HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = _THIN_BORDER
    ws.row_dimensions[row].height = 18


def _xl_row(ws, row_idx: int, values: List[Any], fill: Optional[PatternFill] = None) -> None:
    for col_idx, val in enumerate(values, start=1):
        cell = ws.cell(row=row_idx, column=col_idx, value=val)
        cell.border = _THIN_BORDER
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=False)
        if fill:
            cell.fill = fill


def _xl_auto_width(ws) -> None:
    for column in ws.columns:
        max_length = max(
            (len(str(cell.value)) for cell in column if cell.value is not None),
            default=8,
        )
        col_letter = get_column_letter(column[0].column)
        ws.column_dimensions[col_letter].width = min(max_length + 4, 45)


# ---------------------------------------------------------------------------
# Excel sheets
# ---------------------------------------------------------------------------

def _sheet_cartera(wb: Workbook, positions: List[EnrichedPosition], analyses: Dict[str, Dict]) -> None:
    ws = wb.create_sheet("Cartera")
    headers = [
        "Ticker", "Mercado", "Sector", "Tipo", "Moneda",
        "Precio Actual", "Cantidad", "Valor ARS", "Valor USD",
        "Peso %", "P&L", "Rend 1M %", "Rend 3M %",
        "RSI", "Señal", "Score",
    ]
    _xl_header(ws, headers)
    ws.freeze_panes = "A2"

    for i, pos in enumerate(positions, start=2):
        ta = analyses.get(pos.ticker, {})
        signal = ta.get("señal", "N/D")
        _xl_row(ws, i, [
            pos.ticker,
            pos.mercado or "N/D",
            pos.sector or "N/D",
            pos.tipo_activo or "N/D",
            pos.moneda or "N/D",
            _n(pos.valor_actual),
            pos.cantidad,
            _n(pos.valor_en_ars),
            _n(pos.valor_en_usd),
            _n(pos.peso_cartera),
            _n(pos.pl),
            _n(pos.retorno_1m),
            _n(pos.retorno_3m),
            _n(pos.rsi_14, 1),
            signal,
            _n(ta.get("score_tecnico"), 1),
        ], fill=_SIGNAL_FILLS.get(signal))

    _xl_auto_width(ws)


def _sheet_analisis_tecnico(wb: Workbook, analyses: Dict[str, Dict]) -> None:
    ws = wb.create_sheet("Análisis Técnico")
    headers = [
        "Ticker", "Señal", "Score", "Convicción", "Tendencia",
        "RSI Zona", "Cruce Dorado", "Cruce Muerte",
        "Momentum 1M", "Momentum 3M",
        "MACD Señal", "MACD Cruce",
        "BB Posición", "BB Compresión", "ATR %",
        "Soporte 1", "Soporte 2", "Resistencia 1", "Resistencia 2",
        "RS vs SPY", "Stop Loss", "Target", "Resumen Técnico",
    ]
    _xl_header(ws, headers)
    ws.freeze_panes = "A2"

    for i, (ticker, ta) in enumerate(analyses.items(), start=2):
        signal = ta.get("señal", "N/D")
        macd_cruce = ta.get("macd_cruce_alcista", False) or ta.get("macd_cruce_bajista", False)
        _xl_row(ws, i, [
            ticker,
            signal,
            _n(ta.get("score_tecnico"), 1),
            ta.get("conviction", "N/D"),
            ta.get("tendencia", "N/D"),
            ta.get("rsi_zona", "N/D"),
            ta.get("cruce_dorado", False),
            ta.get("cruce_muerte", False),
            ta.get("momentum_1m", "N/D"),
            ta.get("momentum_3m", "N/D"),
            ta.get("macd_señal", "N/D"),
            macd_cruce,
            _n(ta.get("bb_posicion")),
            ta.get("bb_compresion", False),
            _n(ta.get("atr_pct")),
            _n(ta.get("soporte_1")),
            _n(ta.get("soporte_2")),
            _n(ta.get("resistencia_1")),
            _n(ta.get("resistencia_2")),
            _n(ta.get("rs_vs_spy")),
            _n(ta.get("stop_loss_sugerido")),
            _n(ta.get("target_price_sugerido")),
            ta.get("resumen_tecnico", ""),
        ], fill=_SIGNAL_FILLS.get(signal))

    _xl_auto_width(ws)
    ws.column_dimensions[get_column_letter(len(headers))].width = 60


def _sheet_oportunidades(wb: Workbook, opportunities: List[Dict]) -> None:
    if not opportunities:
        return
    ws = wb.create_sheet("Oportunidades")
    headers = [
        "Ticker", "Nombre", "Sector", "Mercado",
        "Score", "Señal", "Convicción", "Tendencia",
        "RSI", "Rend 1M %", "Rend 3M %",
        "Stop Loss", "Target", "Resumen Técnico",
    ]
    _xl_header(ws, headers)
    ws.freeze_panes = "A2"

    for i, opp in enumerate(opportunities, start=2):
        signal = opp.get("señal", "N/D")
        _xl_row(ws, i, [
            opp.get("ticker", "N/D"),
            opp.get("nombre", ""),
            opp.get("sector", "N/D"),
            opp.get("mercado", "N/D"),
            _n(opp.get("score_tecnico"), 1),
            signal,
            opp.get("conviction", "N/D"),
            opp.get("tendencia", "N/D"),
            _n(opp.get("rsi_14"), 1),
            _n(opp.get("retorno_1m")),
            _n(opp.get("retorno_3m")),
            _n(opp.get("stop_loss_sugerido")),
            _n(opp.get("target_price_sugerido")),
            opp.get("resumen_tecnico", ""),
        ], fill=_SIGNAL_FILLS.get(signal))

    _xl_auto_width(ws)


def _sheet_diagnostico(wb: Workbook, diagnosis_text: str) -> None:
    ws = wb.create_sheet("Diagnóstico")
    ws.column_dimensions["A"].width = 120

    title = ws.cell(row=1, column=1, value="Diagnóstico IA de Cartera")
    title.fill = _HEADER_FILL
    title.font = Font(color="FFFFFF", bold=True, size=12)
    title.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 24

    text = ws.cell(row=2, column=1, value=diagnosis_text or "Sin diagnóstico disponible.")
    text.alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[2].height = min(max(60, len(diagnosis_text or "") // 3), 409)


def _sheet_resumen(wb: Workbook, positions: List[EnrichedPosition], analyses: Dict[str, Dict]) -> None:
    ws = wb.create_sheet("Resumen")
    ws.column_dimensions["A"].width = 35
    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 18

    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    total_ars = sum(p.valor_en_ars for p in positions)
    total_usd = sum(p.valor_en_usd for p in positions)
    signals = [analyses.get(p.ticker, {}).get("señal", "N/D") for p in positions]

    kpis = [
        ("Fecha de generación", now),
        ("Posiciones en cartera", len(positions)),
        ("Valor total ARS", f"$ {total_ars:,.2f}"),
        ("Valor total USD", f"U$D {total_usd:,.2f}"),
        ("Señales COMPRAR", signals.count("COMPRAR")),
        ("Señales MANTENER", signals.count("MANTENER")),
        ("Señales REDUCIR",  signals.count("REDUCIR")),
        ("Señales VENDER",   signals.count("VENDER")),
    ]

    _xl_header(ws, ["KPI", "Valor"], row=1)
    for i, (label, value) in enumerate(kpis, start=2):
        ws.cell(row=i, column=1, value=label).border = _THIN_BORDER
        ws.cell(row=i, column=2, value=value).border = _THIN_BORDER

    # Sector distribution
    sector_totals: Dict[str, float] = {}
    for pos in positions:
        sec = pos.sector or "N/D"
        sector_totals[sec] = sector_totals.get(sec, 0.0) + pos.valor_en_usd

    sec_start = len(kpis) + 3
    _xl_header(ws, ["Sector", "Valor USD", "% Cartera"], row=sec_start)
    for j, (sec, val) in enumerate(sorted(sector_totals.items(), key=lambda x: -x[1]), start=sec_start + 1):
        pct = val / total_usd * 100 if total_usd else 0.0
        ws.cell(row=j, column=1, value=sec).border = _THIN_BORDER
        ws.cell(row=j, column=2, value=_n(val)).border = _THIN_BORDER
        ws.cell(row=j, column=3, value=_n(pct)).border = _THIN_BORDER

    # Market distribution
    market_totals: Dict[str, float] = {}
    for pos in positions:
        mkt = pos.mercado or "N/D"
        market_totals[mkt] = market_totals.get(mkt, 0.0) + pos.valor_en_usd

    mkt_start = sec_start + len(sector_totals) + 3
    _xl_header(ws, ["Mercado", "Valor USD", "% Cartera"], row=mkt_start)
    for k, (mkt, val) in enumerate(sorted(market_totals.items(), key=lambda x: -x[1]), start=mkt_start + 1):
        pct = val / total_usd * 100 if total_usd else 0.0
        ws.cell(row=k, column=1, value=mkt).border = _THIN_BORDER
        ws.cell(row=k, column=2, value=_n(val)).border = _THIN_BORDER
        ws.cell(row=k, column=3, value=_n(pct)).border = _THIN_BORDER


# ---------------------------------------------------------------------------
# Public Excel export
# ---------------------------------------------------------------------------

def export_to_excel(
    positions: List[EnrichedPosition],
    analyses: Dict[str, Dict],
    opportunities: Optional[List[Dict]] = None,
    diagnosis_text: Optional[str] = None,
    filepath: str = "reporte_cartera.xlsx",
) -> str:
    """Genera un reporte Excel con hasta 5 hojas y lo guarda en filepath."""
    wb = Workbook()
    wb.remove(wb.active)

    _sheet_cartera(wb, positions, analyses)
    _sheet_analisis_tecnico(wb, analyses)
    if opportunities:
        _sheet_oportunidades(wb, opportunities)
    _sheet_diagnostico(wb, diagnosis_text or "")
    _sheet_resumen(wb, positions, analyses)

    wb.save(filepath)
    return filepath


# ---------------------------------------------------------------------------
# PDF helpers
# ---------------------------------------------------------------------------

_SIGNAL_PDF_COLORS: Dict[str, Any] = {
    "COMPRAR": colors.HexColor("#C6EFCE"),
    "MANTENER": colors.HexColor("#FFEB9C"),
    "REDUCIR":  colors.HexColor("#FFCC99"),
    "VENDER":   colors.HexColor("#FFC7CE"),
}


def _pdf_footer(canvas_obj: Any, doc: Any) -> None:
    canvas_obj.saveState()
    canvas_obj.setStrokeColor(colors.lightgrey)
    canvas_obj.line(_MARGIN, 2.1 * cm, _PAGE_WIDTH - _MARGIN, 2.1 * cm)
    canvas_obj.setFont("Helvetica", 7)
    canvas_obj.setFillColor(colors.grey)
    canvas_obj.drawCentredString(_PAGE_WIDTH / 2, 1.5 * cm, f"Página {doc.page}")
    canvas_obj.setFont("Helvetica", 6)
    canvas_obj.drawCentredString(
        _PAGE_WIDTH / 2, 0.9 * cm,
        "Este reporte es de carácter informativo y no constituye asesoramiento financiero. "
        "Consulte a un asesor certificado antes de tomar decisiones de inversión.",
    )
    canvas_obj.restoreState()


def _pdf_kpi_table(positions: List[EnrichedPosition]) -> Table:
    total_ars = sum(p.valor_en_ars for p in positions)
    total_usd = sum(p.valor_en_usd for p in positions)
    avg_rsi = [p.rsi_14 for p in positions if p.rsi_14 is not None]

    rows = [
        ["Métrica", "Valor"],
        ["Posiciones en cartera", str(len(positions))],
        ["Valor total ARS", f"$ {total_ars:,.0f}"],
        ["Valor total USD", f"U$D {total_usd:,.2f}"],
        ["RSI promedio", _v(sum(avg_rsi) / len(avg_rsi) if avg_rsi else None, 1)],
    ]
    t = Table(rows, colWidths=[7 * cm, 7 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CCCCCC")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("ALIGN", (1, 1), (1, -1), "RIGHT"),
    ]))
    return t


def _pdf_portfolio_table(positions: List[EnrichedPosition], analyses: Dict[str, Dict]) -> Table:
    headers = ["Ticker", "Sector", "Precio", "Peso %", "Rend 1M %", "RSI", "Señal", "Score"]
    col_widths = [2.2*cm, 3.5*cm, 2.2*cm, 1.8*cm, 2.0*cm, 1.5*cm, 2.2*cm, 1.8*cm]

    data = [headers]
    signal_per_row: List[str] = []

    for pos in positions:
        ta = analyses.get(pos.ticker, {})
        signal = ta.get("señal", "N/D")
        signal_per_row.append(signal)
        data.append([
            pos.ticker,
            (pos.sector or "N/D")[:22],
            _v(pos.valor_actual),
            _v(pos.peso_cartera, 1, "%"),
            _v(pos.retorno_1m, 1, "%"),
            _v(pos.rsi_14, 1),
            signal,
            _v(ta.get("score_tecnico"), 1),
        ])

    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E79")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
    ]
    for row_idx, signal in enumerate(signal_per_row, start=1):
        bg = _SIGNAL_PDF_COLORS.get(signal)
        if bg:
            cmds.append(("BACKGROUND", (0, row_idx), (-1, row_idx), bg))

    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle(cmds))
    return t


# ---------------------------------------------------------------------------
# Public PDF export
# ---------------------------------------------------------------------------

def export_to_pdf(
    positions: List[EnrichedPosition],
    analyses: Dict[str, Dict],
    diagnosis_text: Optional[str] = None,
    profile: Optional[InvestorProfile] = None,
    filepath: str = "reporte_cartera.pdf",
) -> str:
    """Genera un reporte PDF con portada, tabla de cartera, diagnóstico y footer."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        textColor=colors.HexColor("#1F4E79"),
        spaceAfter=6,
    )
    h1_style = ParagraphStyle(
        "H1", parent=styles["Heading1"],
        fontSize=13, textColor=colors.HexColor("#1F4E79"),
        spaceBefore=14, spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "Body", parent=styles["Normal"],
        fontSize=9, leading=13, spaceAfter=4,
    )

    doc = SimpleDocTemplate(
        filepath,
        pagesize=A4,
        leftMargin=_MARGIN, rightMargin=_MARGIN,
        topMargin=2.5 * cm, bottomMargin=2.8 * cm,
    )

    investor_name = getattr(profile, "nombre", "Inversor") if profile else "Inversor"
    perfil_riesgo = getattr(profile, "perfil_riesgo", "N/D") if profile else "N/D"
    now_str = datetime.now().strftime("%d/%m/%Y %H:%M")

    elements: List[Any] = []

    # --- Portada / encabezado ---
    elements.append(Paragraph("Investment Intelligence Report", title_style))
    elements.append(Paragraph(
        f"<b>Inversor:</b> {investor_name} &nbsp;·&nbsp; "
        f"<b>Perfil:</b> {perfil_riesgo} &nbsp;·&nbsp; "
        f"<b>Generado:</b> {now_str}",
        body_style,
    ))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1F4E79")))
    elements.append(Spacer(1, 0.4 * cm))

    # --- Sección 1: KPIs ---
    elements.append(Paragraph("1. Resumen Ejecutivo", h1_style))
    elements.append(_pdf_kpi_table(positions))
    elements.append(Spacer(1, 0.5 * cm))

    # --- Sección 2: Tabla de cartera ---
    elements.append(Paragraph("2. Cartera — Señales Técnicas", h1_style))
    elements.append(_pdf_portfolio_table(positions, analyses))
    elements.append(Spacer(1, 0.5 * cm))

    # --- Sección 3: Diagnóstico IA ---
    elements.append(PageBreak())
    elements.append(Paragraph("3. Diagnóstico IA de Cartera", h1_style))
    elements.append(HRFlowable(width="100%", thickness=0.5, color=colors.lightgrey))
    elements.append(Spacer(1, 0.3 * cm))

    clean_diagnosis = _markdown_to_plain(diagnosis_text) if diagnosis_text else ""
    if clean_diagnosis:
        for para in clean_diagnosis.split("\n"):
            para = para.strip()
            if not para:
                elements.append(Spacer(1, 0.2 * cm))
                continue
            elements.append(Paragraph(para, body_style))
    else:
        elements.append(Paragraph("Sin diagnóstico IA disponible.", body_style))

    doc.build(elements, onFirstPage=_pdf_footer, onLaterPages=_pdf_footer)
    return filepath


# ---------------------------------------------------------------------------
# Plan de trading diario — PDF simple
# ---------------------------------------------------------------------------

def export_plan_to_pdf(texto: str, fecha: str) -> bytes:
    """Convierte el texto del plan de trading a un PDF y retorna los bytes."""
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PlanTitle",
        parent=styles["Heading1"],
        fontSize=16,
        textColor=colors.HexColor("#1a3a5c"),
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "PlanH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#2563eb"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "PlanBody",
        parent=styles["Normal"],
        fontSize=9,
        leading=13,
        spaceAfter=3,
    )

    elements: list = []
    elements.append(Paragraph(f"📋 Plan de Trading — {fecha}", title_style))
    elements.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#2563eb")))
    elements.append(Spacer(1, 0.3 * cm))

    for line in texto.split("\n"):
        stripped = line.strip()
        if not stripped:
            elements.append(Spacer(1, 0.15 * cm))
        elif stripped.startswith("## "):
            elements.append(Paragraph(stripped[3:], h2_style))
        elif stripped.startswith("### "):
            elements.append(Paragraph(stripped[4:], body_style))
        else:
            safe = stripped.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            elements.append(Paragraph(safe, body_style))

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = tmp.name

    doc = SimpleDocTemplate(
        tmp_path,
        pagesize=A4,
        leftMargin=_MARGIN,
        rightMargin=_MARGIN,
        topMargin=_MARGIN,
        bottomMargin=_MARGIN,
    )
    doc.build(elements)
    with open(tmp_path, "rb") as f:
        pdf_bytes = f.read()
    os.remove(tmp_path)
    return pdf_bytes
