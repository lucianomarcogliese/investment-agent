# Investment Agent

Sistema inteligente de análisis y recomendación de inversiones con soporte para mercados globales (NYSE, NASDAQ, BCBA, LSE, B3, etc.).

## Características

✅ **Soporte Multi-Mercado**: NYSE, NASDAQ, BCBA, LSE, B3, ASX, TSX y más  
✅ **Análisis Técnico**: RSI 14, Media Móvil 20/50, 52W High/Low  
✅ **Multi-Moneda**: ARS, USD, BRL, GBP, EUR con conversión automática  
✅ **Indicadores**: Retornos 1M/3M/6M, Volatilidad, Correlación  
✅ **LLM Integrado**: Recomendaciones personalizadas vía Anthropic  
✅ **Interfaz Web**: Streamlit para visualización interactiva  

## Estructura

- `src/app.py`: Interfaz Streamlit
- `src/agent/`: Lógica de recomendaciones LLM
- `src/analysis/`: Diagnóstico y métricas de cartera
- `src/data/market_data.py`: Enriquecimiento de datos desde múltiples mercados
- `src/profile/`: Perfil del inversor
- `tests/`: Suite de pruebas unitarias

## Campos Globales Soportados

La clase `EnrichedPosition` incluye:

```python
# Ubicación y clasificación
mercado: str              # NYSE, NASDAQ, BCBA, LSE, B3, etc.
sector: str               # De yfinance
industria: str            # De yfinance  
pais: str                 # De yfinance
moneda: str               # ARS, USD, BRL, GBP, EUR, etc.

# Precios e indicadores técnicos
precio_52w_max: float     # Máximo de 52 semanas
precio_52w_min: float     # Mínimo de 52 semanas
rsi_14: float             # RSI con período 14
ma_20: float              # Media móvil 20 días
ma_50: float              # Media móvil 50 días
volumen_relativo: float   # Vol. hoy / Promedio 30d

# Históricos
historico_1m: List[float] # Precios últimos 30 días
historico_3m: List[float] # Precios últimos 90 días
historico_6m: List[float] # Precios últimos 180 días

# Retornos
retorno_1m: float         # % variación 1 mes
retorno_3m: float         # % variación 3 meses
retorno_6m: float         # % variación 6 meses
```

## Requisitos

- Python 3.9+
- Variables de entorno en `.env`

## Uso

1. **Instalar dependencias**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configurar `.env`**:
   ```bash
   cp .env.example .env
   ```

3. **Ejecutar Streamlit**:
   ```bash
   streamlit run src/app.py
   ```

4. **O usar directamente en código**:
   ```python
   from src.data.market_data import enrich_portfolio
   
   portfolio = [
       {"ticker": "AAPL", "cantidad": 10, "precio_promedio": 150},
       {"ticker": "GGAL.BA", "cantidad": 100, "precio_promedio": 850},
   ]
   enriched = enrich_portfolio(portfolio)
   ```

## Detección de Mercado

Automática según sufijo:
- `.BA` → BCBA (Buenos Aires)
- `.L` → LSE (Londres)  
- `.SA` → B3 (São Paulo)
- `.TO` → TSX (Toronto)
- `.AX` → ASX (Australia)
- Sin sufijo → Detección via yfinance (NYSE/NASDAQ)

## Testing

```bash
pytest tests/ -v
```
