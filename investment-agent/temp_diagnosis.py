from src.profile.investor_profile import InvestorProfile
from src.data.market_data import EnrichedPosition
from src.analysis.portfolio_analyzer import analyze_portfolio

profile = InvestorProfile(
    nombre='Inversor Moderado',
    edad=38,
    perfil_riesgo='moderado',
    objetivos=['crecimiento del capital'],
    horizonte_plazo=24,
    patrimonio_actual=5000000.0,
)

positions = [
    EnrichedPosition(ticker='GGAL.BA', cantidad=100, tipo_activo='accion', precio_promedio=850.0, valor_actual=611500.0, cambio_porcentual=-1.688102893890675, volatilidad_30d=0.3896866770696772, volumen_promedio=2806850.433333333, moneda='ARS'),
    EnrichedPosition(ticker='PAMP.BA', cantidad=200, tipo_activo='accion', precio_promedio=320.0, valor_actual=967500.0, cambio_porcentual=-2.714932126696834, volatilidad_30d=0.4388629019739741, volumen_promedio=1330912.1333333333, moneda='ARS'),
    EnrichedPosition(ticker='AL30', cantidad=1, tipo_activo='bono', precio_promedio=500000.0, valor_actual=500000.0, cambio_porcentual=None, volatilidad_30d=0.08, moneda='ARS'),
]

diagnosis = analyze_portfolio(positions, profile)
print(diagnosis)
