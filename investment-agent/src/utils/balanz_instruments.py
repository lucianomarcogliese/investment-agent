"""Instrumentos disponibles en Balanz Argentina y ratios de CEDEARs."""

# Ratio = cuántas acciones NYSE representa 1 CEDEAR (denominador de la fracción)
# 1 CEDEAR = 1/ratio de la acción subyacente
# Fuente de referencia: CNV https://www.cnv.gov.ar/SitioWeb/CEDEAR
CEDEAR_RATIOS: dict[str, int] = {
    # Verificados contra precios reales de cartera Balanz o fuentes CNV
    "AAPL":  20,   # AAPL split 4:1 en 2020; ratio ajustado
    "MSFT":  30,   # verificado: MSFT$421/30=$14.04 USD ≈ precio real CEDEAR
    "GOOGL": 54,   # era 80; verificado: GOOGL$394/54=$7.30 USD ≈ precio real (prima ~0%)
    "AMZN":  50,
    "META":   6,
    "NVDA":  10,
    "TSLA":  10,
    "BRKB":  20,   # verificado: BRK-B$470/20=$23.50 USD ≈ $31,660 ARS real (prima ~-3%)
    "MELI": 112,   # verificado: MELI$1860/112=$16.60 USD ≈ $22,980 ARS real (prima ~0%)
    "GLOB":   1,   # era 8; Globant cotiza 1:1 en BCBA
    "JPM":    5,
    "BAC":   10,
    "DIS":    5,
    "NFLX":  40,   # era 10; ratio CNV estándar para NFLX
    "PYPL":   5,
    "XOM":    5,
    "CVX":    5,
    "KO":     5,
    "PEP":    5,
    "WMT":    5,
    "BABA":  10,
    "UBER":  10,
    "AMD":   10,
    "INTC":   5,
    "ORCL":  10,
    "IBM":    5,
    "QCOM":   5,
    "AVGO":  10,
    "SPY":   10,
    "QQQ":   10,
    "NU":     2,   # verificado: NU$14.35/2=$7.18 USD ≈ $10,690 ARS real (prima ~-7%)
}

# Acciones del Panel Líder BCBA disponibles en Balanz
ACCIONES_BCBA: dict[str, str] = {
    "GGAL.BA":  "Grupo Financiero Galicia",
    "PAMP.BA":  "Pampa Energía",
    "YPFD.BA":  "YPF",
    "BMA.BA":   "Banco Macro",
    "LOMA.BA":  "Loma Negra",
    "TECO2.BA": "Telecom Argentina",
    "ALUA.BA":  "Aluar Aluminio",
    "TXAR.BA":  "Ternium Argentina",
    "BYMA.BA":  "Bolsas y Mercados Argentinos",
    "CEPU.BA":  "Central Puerto",
    "COME.BA":  "Sociedad Comercial del Plata",
    "CRES.BA":  "Cresud",
    "EDN.BA":   "Edenor",
    "HARG.BA":  "Holcim Argentina",
    "MIRG.BA":  "Mirgor",
    "SUPV.BA":  "Grupo Supervielle",
    "TRAN.BA":  "Transener",
    "VALO.BA":  "Grupo Financiero Valores",
}

# Bonos soberanos disponibles en Balanz
BONOS_BALANZ: dict[str, str] = {
    "AL29": "Bono AL29 (ley local, USD, 2029)",
    "AL30": "Bono AL30 (ley local, USD, 2030)",
    "AL35": "Bono AL35 (ley local, USD, 2035)",
    "AL41": "Bono AL41 (ley local, USD, 2041)",
    "GD29": "Bono GD29 (ley NY, USD, 2029)",
    "GD30": "Bono GD30 (ley NY, USD, 2030)",
    "GD35": "Bono GD35 (ley NY, USD, 2035)",
    "GD38": "Bono GD38 (ley NY, USD, 2038)",
    "GD41": "Bono GD41 (ley NY, USD, 2041)",
    "GD46": "Bono GD46 (ley NY, USD, 2046)",
    "TX26": "Boncer TX26 (CER, 2026)",
    "TX28": "Boncer TX28 (CER, 2028)",
    "DICP": "Discount Peso (CER)",
    "CUAP": "Cuasipar (CER)",
    "AE38": "AE38 (ley local, USD, 2038)",
}
