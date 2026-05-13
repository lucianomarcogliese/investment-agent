"""Constantes compartidas entre módulos."""

# Mapa ticker CEDEAR (como aparece en el broker) → ticker real en yfinance
CEDEAR_TICKER_MAP: dict = {
    "BRKB": "BRK-B",
    "GOOGL": "GOOGL",
    "MELI": "MELI",
    "NU": "NU",
    "AAPL": "AAPL",
    "MSFT": "MSFT",
    "AMZN": "AMZN",
    "TSLA": "TSLA",
    "NVDA": "NVDA",
    "META": "META",
    "GLOB": "GLOB",
    "JPM": "JPM",
    "BAC": "BAC",
    "DIS": "DIS",
    "NFLX": "NFLX",
    "PYPL": "PYPL",
    "XOM": "XOM",
    "CVX": "CVX",
    "KO": "KO",
    "PEP": "PEP",
    "WMT": "WMT",
    "BABA": "BABA",
    "UBER": "UBER",
    "AMD": "AMD",
    "INTC": "INTC",
    "ORCL": "ORCL",
    "IBM": "IBM",
    "QCOM": "QCOM",
    "AVGO": "AVGO",
    "SPY": "SPY",
    "QQQ": "QQQ",
}

BONOS_ARG = {
    "AL29", "AL30", "AL35", "AL41",
    "GD29", "GD30", "GD35", "GD38", "GD41", "GD46",
    "TX26", "TX28", "DICP", "CUAP", "AE38",
}


EXCHANGE_MAP = {
    "NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ",
    "NYQ": "NYSE",   "NYE": "NYSE",
    "PCX": "NYSE Arca",
    "BUE": "BCBA",   "BCBA": "BCBA",
    "SAO": "B3",
    "LSE": "LSE",
    "XETRA": "XETRA",
    "STO": "OMX",
}
