"""
Módulo de Extração de Dados de Mercado
======================================

Coleta dados diários de:
- Commodities (energia, metais, agrícolas)
- Índices de mercado (Brasil e globais)
- Criptomoedas
- Indicadores do setor de tecnologia

Fontes: Yahoo Finance, APIs públicas

Autor: Market Data Extractor
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Union
from enum import Enum
from datetime import datetime, timedelta
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
import time

# ============================================================================
# CONFIGURAÇÃO DE ATIVOS
# ============================================================================

class Categoria(Enum):
    """Categorias de ativos."""
    COMMODITY_ENERGIA = "commodity_energia"
    COMMODITY_METAIS = "commodity_metais"
    COMMODITY_AGRICOLA = "commodity_agricola"
    INDICE_BRASIL = "indice_brasil"
    INDICE_GLOBAL = "indice_global"
    INDICE_EMERGENTES = "indice_emergentes"
    CRIPTO = "cripto"
    TECH_INDICE = "tech_indice"
    TECH_ACAO = "tech_acao"
    MOEDA = "moeda"
    VOLATILIDADE = "volatilidade"
    RENDA_FIXA = "renda_fixa"
    JUROS_BRASIL = "juros_brasil"
    RENDA_FIXA_BRASIL = "renda_fixa_brasil"


@dataclass
class AtivoConfig:
    """Configuração de um ativo."""
    ticker: str
    nome: str
    categoria: Categoria
    descricao: str = ""
    moeda: str = "USD"
    fonte: str = "yahoo"
    multiplicador: float = 1.0  # Para ajustes de escala


# ============================================================================
# CATÁLOGO DE ATIVOS
# ============================================================================

CATALOGO_ATIVOS: Dict[str, AtivoConfig] = {
    
    # =========================================================================
    # COMMODITIES - ENERGIA
    # =========================================================================
    
    "brent": AtivoConfig(
        ticker="BZ=F", nome="Petróleo Brent",
        categoria=Categoria.COMMODITY_ENERGIA,
        descricao="Brent Crude Oil Futures"
    ),
    "wti": AtivoConfig(
        ticker="CL=F", nome="Petróleo WTI",
        categoria=Categoria.COMMODITY_ENERGIA,
        descricao="WTI Crude Oil Futures"
    ),
    "gas_natural": AtivoConfig(
        ticker="NG=F", nome="Gás Natural",
        categoria=Categoria.COMMODITY_ENERGIA,
        descricao="Natural Gas Futures"
    ),
    "gasolina": AtivoConfig(
        ticker="RB=F", nome="Gasolina RBOB",
        categoria=Categoria.COMMODITY_ENERGIA,
        descricao="RBOB Gasoline Futures"
    ),
    "heating_oil": AtivoConfig(
        ticker="HO=F", nome="Heating Oil",
        categoria=Categoria.COMMODITY_ENERGIA,
        descricao="Heating Oil Futures"
    ),
    
    # =========================================================================
    # COMMODITIES - METAIS
    # =========================================================================
    
    "ouro": AtivoConfig(
        ticker="GC=F", nome="Ouro",
        categoria=Categoria.COMMODITY_METAIS,
        descricao="Gold Futures"
    ),
    "prata": AtivoConfig(
        ticker="SI=F", nome="Prata",
        categoria=Categoria.COMMODITY_METAIS,
        descricao="Silver Futures"
    ),
    "cobre": AtivoConfig(
        ticker="HG=F", nome="Cobre",
        categoria=Categoria.COMMODITY_METAIS,
        descricao="Copper Futures"
    ),
    "platina": AtivoConfig(
        ticker="PL=F", nome="Platina",
        categoria=Categoria.COMMODITY_METAIS,
        descricao="Platinum Futures"
    ),
    "paladio": AtivoConfig(
        ticker="PA=F", nome="Paládio",
        categoria=Categoria.COMMODITY_METAIS,
        descricao="Palladium Futures"
    ),
    "minerio_ferro": AtivoConfig(
        ticker="IRON.L", nome="Minério de Ferro",
        categoria=Categoria.COMMODITY_METAIS,
        descricao="Iron Ore 62% Fe CFR China"
    ),
    "aluminio": AtivoConfig(
        ticker="ALI=F", nome="Alumínio",
        categoria=Categoria.COMMODITY_METAIS,
        descricao="Aluminum Futures"
    ),
    
    # =========================================================================
    # COMMODITIES - AGRÍCOLAS
    # =========================================================================
    
    "soja": AtivoConfig(
        ticker="ZS=F", nome="Soja",
        categoria=Categoria.COMMODITY_AGRICOLA,
        descricao="Soybean Futures"
    ),
    "milho": AtivoConfig(
        ticker="ZC=F", nome="Milho",
        categoria=Categoria.COMMODITY_AGRICOLA,
        descricao="Corn Futures"
    ),
    "trigo": AtivoConfig(
        ticker="ZW=F", nome="Trigo",
        categoria=Categoria.COMMODITY_AGRICOLA,
        descricao="Wheat Futures"
    ),
    "cafe": AtivoConfig(
        ticker="KC=F", nome="Café Arábica",
        categoria=Categoria.COMMODITY_AGRICOLA,
        descricao="Coffee C Futures"
    ),
    "acucar": AtivoConfig(
        ticker="SB=F", nome="Açúcar",
        categoria=Categoria.COMMODITY_AGRICOLA,
        descricao="Sugar #11 Futures"
    ),
    "algodao": AtivoConfig(
        ticker="CT=F", nome="Algodão",
        categoria=Categoria.COMMODITY_AGRICOLA,
        descricao="Cotton Futures"
    ),
    "cacau": AtivoConfig(
        ticker="CC=F", nome="Cacau",
        categoria=Categoria.COMMODITY_AGRICOLA,
        descricao="Cocoa Futures"
    ),
    "suco_laranja": AtivoConfig(
        ticker="OJ=F", nome="Suco de Laranja",
        categoria=Categoria.COMMODITY_AGRICOLA,
        descricao="Orange Juice Futures"
    ),
    "boi_gordo": AtivoConfig(
        ticker="LE=F", nome="Boi Gordo (Live Cattle)",
        categoria=Categoria.COMMODITY_AGRICOLA,
        descricao="Live Cattle Futures"
    ),
    "farelo_soja": AtivoConfig(
        ticker="ZM=F", nome="Farelo de Soja",
        categoria=Categoria.COMMODITY_AGRICOLA,
        descricao="Soybean Meal Futures"
    ),
    "oleo_soja": AtivoConfig(
        ticker="ZL=F", nome="Óleo de Soja",
        categoria=Categoria.COMMODITY_AGRICOLA,
        descricao="Soybean Oil Futures"
    ),
    
    # =========================================================================
    # ÍNDICES - BRASIL
    # =========================================================================
    
    "ibovespa": AtivoConfig(
        ticker="^BVSP", nome="Ibovespa",
        categoria=Categoria.INDICE_BRASIL,
        descricao="Índice Bovespa", moeda="BRL"
    ),
    "ibrx100": AtivoConfig(
        ticker="^IBX100", nome="IBrX 100",
        categoria=Categoria.INDICE_BRASIL,
        descricao="Índice Brasil 100", moeda="BRL"
    ),
    "ibrx50": AtivoConfig(
        ticker="^IBX50", nome="IBrX 50",
        categoria=Categoria.INDICE_BRASIL,
        descricao="Índice Brasil 50", moeda="BRL"
    ),
    "small_caps_br": AtivoConfig(
        ticker="SMAL11.SA", nome="Small Caps Brasil",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Small Caps B3", moeda="BRL"
    ),
    "ifix": AtivoConfig(
        ticker="IFIX.SA", nome="IFIX",
        categoria=Categoria.INDICE_BRASIL,
        descricao="Índice de Fundos Imobiliários", moeda="BRL"
    ),
    "idiv": AtivoConfig(
        ticker="DIVO11.SA", nome="IDIV",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Dividendos", moeda="BRL"
    ),
    "bdrx": AtivoConfig(
        ticker="BDRX11.SA", nome="BDRX",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF BDRs", moeda="BRL"
    ),
    "mlcx": AtivoConfig(
        ticker="MLCX11.SA", nome="MLCX Mid-Large Cap",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Mid-Large Cap", moeda="BRL"
    ),
    "ivvb": AtivoConfig(
        ticker="IVVB11.SA", nome="IVVB11",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF S&P500 em BRL", moeda="BRL"
    ),
    "hash11": AtivoConfig(
        ticker="HASH11.SA", nome="HASH11",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Crypto Brasil", moeda="BRL"
    ),
    "bovv11": AtivoConfig(
        ticker="BOVV11.SA", nome="BOVV11",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Ibovespa", moeda="BRL"
    ),
    "gove11": AtivoConfig(
        ticker="GOVE11.SA", nome="GOVE11 Governança",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Governança Corporativa", moeda="BRL"
    ),
    "ecoo11": AtivoConfig(
        ticker="ECOO11.SA", nome="ECOO11 Carbono",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Carbono Eficiente", moeda="BRL"
    ),
    "isus11": AtivoConfig(
        ticker="ISUS11.SA", nome="ISUS11 Sustentabilidade",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Sustentabilidade Empresarial", moeda="BRL"
    ),
    "matb11": AtivoConfig(
        ticker="MATB11.SA", nome="MATB11 Materiais Básicos",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Materiais Básicos", moeda="BRL"
    ),
    "find11": AtivoConfig(
        ticker="FIND11.SA", nome="FIND11 Financeiro",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Setor Financeiro", moeda="BRL"
    ),
    "util11": AtivoConfig(
        ticker="UTIL11.SA", nome="UTIL11 Utilidades",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Utilidade Pública", moeda="BRL"
    ),
    "ewz": AtivoConfig(
        ticker="EWZ", nome="EWZ",
        categoria=Categoria.INDICE_BRASIL,
        descricao="iShares MSCI Brazil ETF"
    ),
    
    # =========================================================================
    # ÍNDICES - GLOBAIS (EUA)
    # =========================================================================
    
    "sp500": AtivoConfig(
        ticker="^GSPC", nome="S&P 500",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="Standard & Poor's 500"
    ),
    "nasdaq": AtivoConfig(
        ticker="^IXIC", nome="Nasdaq Composite",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="Nasdaq Composite Index"
    ),
    "nasdaq100": AtivoConfig(
        ticker="^NDX", nome="Nasdaq 100",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="Nasdaq 100 Index"
    ),
    "dow_jones": AtivoConfig(
        ticker="^DJI", nome="Dow Jones",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="Dow Jones Industrial Average"
    ),
    "russell2000": AtivoConfig(
        ticker="^RUT", nome="Russell 2000",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="Russell 2000 Small Cap"
    ),
    "sp400": AtivoConfig(
        ticker="^MID", nome="S&P 400 MidCap",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="S&P 400 MidCap Index"
    ),
    
    # =========================================================================
    # ÍNDICES - GLOBAIS (Europa e Ásia)
    # =========================================================================
    
    "stoxx600": AtivoConfig(
        ticker="^STOXX", nome="Stoxx 600",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="STOXX Europe 600"
    ),
    "dax": AtivoConfig(
        ticker="^GDAXI", nome="DAX",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="DAX Index (Alemanha)"
    ),
    "ftse100": AtivoConfig(
        ticker="^FTSE", nome="FTSE 100",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="FTSE 100 (Reino Unido)"
    ),
    "cac40": AtivoConfig(
        ticker="^FCHI", nome="CAC 40",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="CAC 40 (França)"
    ),
    "nikkei225": AtivoConfig(
        ticker="^N225", nome="Nikkei 225",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="Nikkei 225 (Japão)"
    ),
    "hang_seng": AtivoConfig(
        ticker="^HSI", nome="Hang Seng",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="Hang Seng Index (Hong Kong)"
    ),
    "shanghai": AtivoConfig(
        ticker="000001.SS", nome="Shanghai Composite",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="SSE Composite Index (China)"
    ),
    "kospi": AtivoConfig(
        ticker="^KS11", nome="KOSPI",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="KOSPI (Coreia do Sul)"
    ),
    "asx200": AtivoConfig(
        ticker="^AXJO", nome="ASX 200",
        categoria=Categoria.INDICE_GLOBAL,
        descricao="S&P/ASX 200 (Austrália)"
    ),
    
    # =========================================================================
    # ÍNDICES - EMERGENTES
    # =========================================================================
    
    "msci_em": AtivoConfig(
        ticker="EEM", nome="MSCI Emerging Markets",
        categoria=Categoria.INDICE_EMERGENTES,
        descricao="iShares MSCI Emerging Markets ETF"
    ),
    "msci_latam": AtivoConfig(
        ticker="ILF", nome="MSCI Latin America",
        categoria=Categoria.INDICE_EMERGENTES,
        descricao="iShares Latin America 40 ETF"
    ),
    "mexico_ipc": AtivoConfig(
        ticker="^MXX", nome="IPC México",
        categoria=Categoria.INDICE_EMERGENTES,
        descricao="S&P/BMV IPC Index"
    ),
    "india_nifty": AtivoConfig(
        ticker="^NSEI", nome="Nifty 50",
        categoria=Categoria.INDICE_EMERGENTES,
        descricao="NIFTY 50 (Índia)"
    ),
    
    # =========================================================================
    # CRIPTOMOEDAS
    # =========================================================================
    
    "bitcoin": AtivoConfig(
        ticker="BTC-USD", nome="Bitcoin",
        categoria=Categoria.CRIPTO,
        descricao="Bitcoin USD"
    ),
    "ethereum": AtivoConfig(
        ticker="ETH-USD", nome="Ethereum",
        categoria=Categoria.CRIPTO,
        descricao="Ethereum USD"
    ),
    "solana": AtivoConfig(
        ticker="SOL-USD", nome="Solana",
        categoria=Categoria.CRIPTO,
        descricao="Solana USD"
    ),
    "bnb": AtivoConfig(
        ticker="BNB-USD", nome="BNB",
        categoria=Categoria.CRIPTO,
        descricao="Binance Coin USD"
    ),
    "xrp": AtivoConfig(
        ticker="XRP-USD", nome="XRP",
        categoria=Categoria.CRIPTO,
        descricao="Ripple USD"
    ),
    "cardano": AtivoConfig(
        ticker="ADA-USD", nome="Cardano",
        categoria=Categoria.CRIPTO,
        descricao="Cardano USD"
    ),
    "avalanche": AtivoConfig(
        ticker="AVAX-USD", nome="Avalanche",
        categoria=Categoria.CRIPTO,
        descricao="Avalanche USD"
    ),
    "polkadot": AtivoConfig(
        ticker="DOT-USD", nome="Polkadot",
        categoria=Categoria.CRIPTO,
        descricao="Polkadot USD"
    ),
    "chainlink": AtivoConfig(
        ticker="LINK-USD", nome="Chainlink",
        categoria=Categoria.CRIPTO,
        descricao="Chainlink USD"
    ),
    "polygon": AtivoConfig(
        ticker="MATIC-USD", nome="Polygon",
        categoria=Categoria.CRIPTO,
        descricao="Polygon USD"
    ),
    "dogecoin": AtivoConfig(
        ticker="DOGE-USD", nome="Dogecoin",
        categoria=Categoria.CRIPTO,
        descricao="Dogecoin USD"
    ),
    "litecoin": AtivoConfig(
        ticker="LTC-USD", nome="Litecoin",
        categoria=Categoria.CRIPTO,
        descricao="Litecoin USD"
    ),
    
    # =========================================================================
    # TECH - ÍNDICES E ETFs
    # =========================================================================
    
    "qqq": AtivoConfig(
        ticker="QQQ", nome="QQQ",
        categoria=Categoria.TECH_INDICE,
        descricao="Invesco QQQ Trust (Nasdaq 100 ETF)"
    ),
    "xlk": AtivoConfig(
        ticker="XLK", nome="XLK",
        categoria=Categoria.TECH_INDICE,
        descricao="Technology Select Sector SPDR"
    ),
    "vgt": AtivoConfig(
        ticker="VGT", nome="VGT",
        categoria=Categoria.TECH_INDICE,
        descricao="Vanguard Information Technology ETF"
    ),
    "arkk": AtivoConfig(
        ticker="ARKK", nome="ARK Innovation",
        categoria=Categoria.TECH_INDICE,
        descricao="ARK Innovation ETF"
    ),
    "soxx": AtivoConfig(
        ticker="SOXX", nome="SOXX",
        categoria=Categoria.TECH_INDICE,
        descricao="iShares Semiconductor ETF"
    ),
    "smh": AtivoConfig(
        ticker="SMH", nome="SMH",
        categoria=Categoria.TECH_INDICE,
        descricao="VanEck Semiconductor ETF"
    ),
    "igv": AtivoConfig(
        ticker="IGV", nome="IGV",
        categoria=Categoria.TECH_INDICE,
        descricao="iShares Expanded Tech-Software ETF"
    ),
    "cibr": AtivoConfig(
        ticker="CIBR", nome="CIBR",
        categoria=Categoria.TECH_INDICE,
        descricao="First Trust Nasdaq Cybersecurity ETF"
    ),
    "botz": AtivoConfig(
        ticker="BOTZ", nome="BOTZ",
        categoria=Categoria.TECH_INDICE,
        descricao="Global X Robotics & AI ETF"
    ),
    "aiq": AtivoConfig(
        ticker="AIQ", nome="AIQ",
        categoria=Categoria.TECH_INDICE,
        descricao="Global X AI & Technology ETF"
    ),
    "clou": AtivoConfig(
        ticker="CLOU", nome="CLOU",
        categoria=Categoria.TECH_INDICE,
        descricao="Global X Cloud Computing ETF"
    ),
    
    # =========================================================================
    # TECH - AÇÕES (Magnificent 7 + Semicondutores + AI)
    # =========================================================================
    
    # Magnificent 7
    "apple": AtivoConfig(
        ticker="AAPL", nome="Apple",
        categoria=Categoria.TECH_ACAO,
        descricao="Apple Inc."
    ),
    "microsoft": AtivoConfig(
        ticker="MSFT", nome="Microsoft",
        categoria=Categoria.TECH_ACAO,
        descricao="Microsoft Corporation"
    ),
    "google": AtivoConfig(
        ticker="GOOGL", nome="Alphabet (Google)",
        categoria=Categoria.TECH_ACAO,
        descricao="Alphabet Inc. Class A"
    ),
    "amazon": AtivoConfig(
        ticker="AMZN", nome="Amazon",
        categoria=Categoria.TECH_ACAO,
        descricao="Amazon.com Inc."
    ),
    "nvidia": AtivoConfig(
        ticker="NVDA", nome="NVIDIA",
        categoria=Categoria.TECH_ACAO,
        descricao="NVIDIA Corporation"
    ),
    "meta": AtivoConfig(
        ticker="META", nome="Meta Platforms",
        categoria=Categoria.TECH_ACAO,
        descricao="Meta Platforms Inc."
    ),
    "tesla": AtivoConfig(
        ticker="TSLA", nome="Tesla",
        categoria=Categoria.TECH_ACAO,
        descricao="Tesla Inc."
    ),
    
    # Semicondutores
    "amd": AtivoConfig(
        ticker="AMD", nome="AMD",
        categoria=Categoria.TECH_ACAO,
        descricao="Advanced Micro Devices"
    ),
    "intel": AtivoConfig(
        ticker="INTC", nome="Intel",
        categoria=Categoria.TECH_ACAO,
        descricao="Intel Corporation"
    ),
    "tsmc": AtivoConfig(
        ticker="TSM", nome="TSMC",
        categoria=Categoria.TECH_ACAO,
        descricao="Taiwan Semiconductor"
    ),
    "asml": AtivoConfig(
        ticker="ASML", nome="ASML",
        categoria=Categoria.TECH_ACAO,
        descricao="ASML Holding NV"
    ),
    "broadcom": AtivoConfig(
        ticker="AVGO", nome="Broadcom",
        categoria=Categoria.TECH_ACAO,
        descricao="Broadcom Inc."
    ),
    "qualcomm": AtivoConfig(
        ticker="QCOM", nome="Qualcomm",
        categoria=Categoria.TECH_ACAO,
        descricao="Qualcomm Inc."
    ),
    "micron": AtivoConfig(
        ticker="MU", nome="Micron",
        categoria=Categoria.TECH_ACAO,
        descricao="Micron Technology"
    ),
    "arm": AtivoConfig(
        ticker="ARM", nome="ARM Holdings",
        categoria=Categoria.TECH_ACAO,
        descricao="ARM Holdings plc"
    ),
    
    # Cloud & Enterprise
    "salesforce": AtivoConfig(
        ticker="CRM", nome="Salesforce",
        categoria=Categoria.TECH_ACAO,
        descricao="Salesforce Inc."
    ),
    "oracle": AtivoConfig(
        ticker="ORCL", nome="Oracle",
        categoria=Categoria.TECH_ACAO,
        descricao="Oracle Corporation"
    ),
    "adobe": AtivoConfig(
        ticker="ADBE", nome="Adobe",
        categoria=Categoria.TECH_ACAO,
        descricao="Adobe Inc."
    ),
    "servicenow": AtivoConfig(
        ticker="NOW", nome="ServiceNow",
        categoria=Categoria.TECH_ACAO,
        descricao="ServiceNow Inc."
    ),
    "snowflake": AtivoConfig(
        ticker="SNOW", nome="Snowflake",
        categoria=Categoria.TECH_ACAO,
        descricao="Snowflake Inc."
    ),
    "palantir": AtivoConfig(
        ticker="PLTR", nome="Palantir",
        categoria=Categoria.TECH_ACAO,
        descricao="Palantir Technologies"
    ),
    "crowdstrike": AtivoConfig(
        ticker="CRWD", nome="CrowdStrike",
        categoria=Categoria.TECH_ACAO,
        descricao="CrowdStrike Holdings"
    ),
    "datadog": AtivoConfig(
        ticker="DDOG", nome="Datadog",
        categoria=Categoria.TECH_ACAO,
        descricao="Datadog Inc."
    ),
    "mongodb": AtivoConfig(
        ticker="MDB", nome="MongoDB",
        categoria=Categoria.TECH_ACAO,
        descricao="MongoDB Inc."
    ),
    
    # =========================================================================
    # MOEDAS (FX)
    # =========================================================================
    
    "dxy": AtivoConfig(
        ticker="DX-Y.NYB", nome="DXY",
        categoria=Categoria.MOEDA,
        descricao="US Dollar Index"
    ),
    "eurusd": AtivoConfig(
        ticker="EURUSD=X", nome="EUR/USD",
        categoria=Categoria.MOEDA,
        descricao="Euro vs US Dollar"
    ),
    "usdjpy": AtivoConfig(
        ticker="JPY=X", nome="USD/JPY",
        categoria=Categoria.MOEDA,
        descricao="US Dollar vs Japanese Yen"
    ),
    "gbpusd": AtivoConfig(
        ticker="GBPUSD=X", nome="GBP/USD",
        categoria=Categoria.MOEDA,
        descricao="British Pound vs US Dollar"
    ),
    "usdbrl": AtivoConfig(
        ticker="BRL=X", nome="USD/BRL",
        categoria=Categoria.MOEDA,
        descricao="US Dollar vs Brazilian Real"
    ),
    "usdcny": AtivoConfig(
        ticker="CNY=X", nome="USD/CNY",
        categoria=Categoria.MOEDA,
        descricao="US Dollar vs Chinese Yuan"
    ),
    
    # =========================================================================
    # VOLATILIDADE E RISCO
    # =========================================================================
    
    "vix": AtivoConfig(
        ticker="^VIX", nome="VIX",
        categoria=Categoria.VOLATILIDADE,
        descricao="CBOE Volatility Index"
    ),
    "vxn": AtivoConfig(
        ticker="^VXN", nome="VXN",
        categoria=Categoria.VOLATILIDADE,
        descricao="CBOE Nasdaq Volatility Index"
    ),
    "move": AtivoConfig(
        ticker="^MOVE", nome="MOVE Index",
        categoria=Categoria.VOLATILIDADE,
        descricao="ICE BofA MOVE Index (Bond Volatility)"
    ),
    
    # =========================================================================
    # RENDA FIXA (Treasuries EUA)
    # =========================================================================
    
    "us10y": AtivoConfig(
        ticker="^TNX", nome="US 10Y Yield",
        categoria=Categoria.RENDA_FIXA,
        descricao="10-Year Treasury Yield"
    ),
    "us2y": AtivoConfig(
        ticker="^IRX", nome="US 2Y Yield",
        categoria=Categoria.RENDA_FIXA,
        descricao="13-Week Treasury Bill"
    ),
    "us30y": AtivoConfig(
        ticker="^TYX", nome="US 30Y Yield",
        categoria=Categoria.RENDA_FIXA,
        descricao="30-Year Treasury Yield"
    ),
    "tlt": AtivoConfig(
        ticker="TLT", nome="TLT",
        categoria=Categoria.RENDA_FIXA,
        descricao="iShares 20+ Year Treasury Bond ETF"
    ),
    "hyg": AtivoConfig(
        ticker="HYG", nome="HYG",
        categoria=Categoria.RENDA_FIXA,
        descricao="iShares High Yield Corporate Bond ETF"
    ),
    "lqd": AtivoConfig(
        ticker="LQD", nome="LQD",
        categoria=Categoria.RENDA_FIXA,
        descricao="iShares Investment Grade Corporate Bond ETF"
    ),
    "shy": AtivoConfig(
        ticker="SHY", nome="SHY",
        categoria=Categoria.RENDA_FIXA,
        descricao="iShares 1-3 Year Treasury Bond ETF"
    ),
    "ief": AtivoConfig(
        ticker="IEF", nome="IEF",
        categoria=Categoria.RENDA_FIXA,
        descricao="iShares 7-10 Year Treasury Bond ETF"
    ),
    "tip": AtivoConfig(
        ticker="TIP", nome="TIP",
        categoria=Categoria.RENDA_FIXA,
        descricao="iShares TIPS Bond ETF (Inflation Protected)"
    ),
    "agg": AtivoConfig(
        ticker="AGG", nome="AGG",
        categoria=Categoria.RENDA_FIXA,
        descricao="iShares Core US Aggregate Bond ETF"
    ),
    "bnd": AtivoConfig(
        ticker="BND", nome="BND",
        categoria=Categoria.RENDA_FIXA,
        descricao="Vanguard Total Bond Market ETF"
    ),
    "emb": AtivoConfig(
        ticker="EMB", nome="EMB",
        categoria=Categoria.RENDA_FIXA,
        descricao="iShares JP Morgan USD Emerging Markets Bond ETF"
    ),
    
    # =========================================================================
    # JUROS BRASIL - Taxas e Indicadores
    # =========================================================================
    
    # ETFs que refletem taxas de juros brasileiras
    "di_futuro_proxy": AtivoConfig(
        ticker="IRFM11.SA", nome="DI Futuro Proxy (IRF-M)",
        categoria=Categoria.JUROS_BRASIL,
        descricao="ETF IRF-M como proxy de taxa prefixada", moeda="BRL"
    ),
    
    # =========================================================================
    # RENDA FIXA BRASIL - ETFs e Índices
    # =========================================================================
    
    # IMA-B (Títulos Indexados à Inflação - NTN-B)
    "imab11": AtivoConfig(
        ticker="IMAB11.SA", nome="IMAB11 IMA-B",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF IMA-B - NTN-Bs todas as durações", moeda="BRL"
    ),
    "b5p211": AtivoConfig(
        ticker="B5P211.SA", nome="B5P211 IMA-B5 P2",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF IMA-B5 P2 - NTN-Bs até 5 anos", moeda="BRL"
    ),
    "ib5m11": AtivoConfig(
        ticker="IB5M11.SA", nome="IB5M11 IMA-B5+",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF IMA-B5+ - NTN-Bs acima 5 anos", moeda="BRL"
    ),
    "ntns11": AtivoConfig(
        ticker="NTNS11.SA", nome="NTNS11 NTN-B Curtas",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF NTN-B Principal curtas", moeda="BRL"
    ),
    
    # IRF-M (Títulos Prefixados - LTN/NTN-F)
    "irfm11": AtivoConfig(
        ticker="IRFM11.SA", nome="IRFM11 IRF-M",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF IRF-M - Prefixados todas durações", moeda="BRL"
    ),
    "pref11": AtivoConfig(
        ticker="PREF11.SA", nome="PREF11 Prefixados",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF Títulos Prefixados", moeda="BRL"
    ),
    
    # CDI / Pós-fixados
    "fixa11": AtivoConfig(
        ticker="FIXA11.SA", nome="FIXA11 CDI",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF referenciado ao CDI", moeda="BRL"
    ),
    "lfts11": AtivoConfig(
        ticker="LFTS11.SA", nome="LFTS11 Tesouro Selic",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF Tesouro Selic (LFT)", moeda="BRL"
    ),
    
    # Crédito Privado
    "cpti11": AtivoConfig(
        ticker="CPTI11.SA", nome="CPTI11 Crédito Privado",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF Crédito Privado Incentivado", moeda="BRL"
    ),
    "cdii11": AtivoConfig(
        ticker="CDII11.SA", nome="CDII11 Crédito DI",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF Crédito Privado DI", moeda="BRL"
    ),
    "juro11": AtivoConfig(
        ticker="JURO11.SA", nome="JURO11 Juros Reais",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF Juros Reais (IPCA+)", moeda="BRL"
    ),
    
    # Debêntures
    "debb11": AtivoConfig(
        ticker="DEBB11.SA", nome="DEBB11 Debêntures",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF Debêntures Incentivadas", moeda="BRL"
    ),
    "idka11": AtivoConfig(
        ticker="IDKA11.SA", nome="IDKA11 IDKA",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF IDKA ANBIMA", moeda="BRL"
    ),
    
    # Renda Fixa Diversificada
    "bova11": AtivoConfig(
        ticker="BOVA11.SA", nome="BOVA11",
        categoria=Categoria.INDICE_BRASIL,
        descricao="ETF Ibovespa", moeda="BRL"
    ),
    "tflo11": AtivoConfig(
        ticker="TFLO11.SA", nome="TFLO11 Tesouro Flutuante",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ETF Tesouro Flutuante", moeda="BRL"
    ),
    
    # Brasil Bonds Offshore
    "bzq": AtivoConfig(
        ticker="BZQ", nome="BZQ Short Brazil",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="ProShares UltraShort MSCI Brazil"
    ),
    "ubl": AtivoConfig(
        ticker="UBL", nome="Brazil Bond ETF",
        categoria=Categoria.RENDA_FIXA_BRASIL,
        descricao="Brazil Sovereign USD Bond ETF"
    ),
}


# ============================================================================
# CLASSE PRINCIPAL DE EXTRAÇÃO
# ============================================================================

class MarketDataExtractor:
    """
    Extrator de dados de mercado para commodities, índices,
    criptomoedas e ativos de tecnologia.
    """
    
    def __init__(self):
        """Inicializa o extrator."""
        self.catalogo = CATALOGO_ATIVOS
        self._cache: Dict[str, pd.DataFrame] = {}
        self._yf = None
        
    def _get_yfinance(self):
        """Lazy loading do yfinance."""
        if self._yf is None:
            try:
                import yfinance as yf
                self._yf = yf
            except ImportError:
                raise ImportError(
                    "Biblioteca 'yfinance' não instalada. "
                    "Execute: pip install yfinance"
                )
        return self._yf
    
    # -------------------------------------------------------------------------
    # Métodos de Listagem
    # -------------------------------------------------------------------------
    
    def listar_categorias(self) -> List[str]:
        """Lista todas as categorias disponíveis."""
        return [cat.value for cat in Categoria]
    
    def listar_ativos_por_categoria(self, categoria: Union[str, Categoria]) -> List[str]:
        """Lista ativos de uma categoria específica."""
        if isinstance(categoria, str):
            categoria = Categoria(categoria)
        return [
            key for key, config in self.catalogo.items()
            if config.categoria == categoria
        ]
    
    def obter_info_ativo(self, ativo_id: str) -> Optional[AtivoConfig]:
        """Retorna configuração de um ativo."""
        return self.catalogo.get(ativo_id)
    
    def buscar_ativos(self, termo: str) -> List[str]:
        """Busca ativos por nome ou ticker."""
        termo = termo.lower()
        return [
            key for key, config in self.catalogo.items()
            if termo in key.lower() 
            or termo in config.nome.lower()
            or termo in config.ticker.lower()
        ]
    
    # -------------------------------------------------------------------------
    # Métodos de Extração
    # -------------------------------------------------------------------------
    
    def extrair_ativo(
        self,
        ativo_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        campos: List[str] = ["Close"],
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Extrai dados históricos de um ativo.
        
        Args:
            ativo_id: Identificador do ativo no catálogo
            start_date: Data inicial (YYYY-MM-DD)
            end_date: Data final (YYYY-MM-DD)
            campos: Campos a extrair ['Open', 'High', 'Low', 'Close', 'Volume']
            use_cache: Usar cache em memória
            
        Returns:
            DataFrame com dados históricos (datas normalizadas, sem timezone)
        """
        if ativo_id not in self.catalogo:
            raise ValueError(f"Ativo '{ativo_id}' não encontrado no catálogo")
        
        config = self.catalogo[ativo_id]
        
        # Cache key
        cache_key = f"{ativo_id}_{start_date}_{end_date}_{'-'.join(campos)}"
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]
        
        # Datas padrão
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        
        # Extração via yfinance
        yf = self._get_yfinance()
        
        try:
            ticker = yf.Ticker(config.ticker)
            df = ticker.history(start=start_date, end=end_date)
            
            if df.empty:
                warnings.warn(f"Nenhum dado retornado para {ativo_id} ({config.ticker})")
                return pd.DataFrame()
            
            # Seleciona campos
            available_fields = [f for f in campos if f in df.columns]
            df = df[available_fields]
            
            # Verifica se é cripto (opera 24/7, inclui finais de semana)
            is_cripto = config.categoria == Categoria.CRIPTO
            
            # Normaliza índice de datas
            df = self._normalizar_datas(df, manter_finais_semana=is_cripto)
            
            # Renomeia colunas
            df.columns = [f"{ativo_id}_{col.lower()}" for col in df.columns]
            
            # Aplica multiplicador se necessário
            if config.multiplicador != 1.0:
                df = df * config.multiplicador
            
            if use_cache:
                self._cache[cache_key] = df
            
            return df
            
        except Exception as e:
            warnings.warn(f"Erro ao extrair {ativo_id}: {e}")
            return pd.DataFrame()
    
    def _normalizar_datas(
        self, 
        df: pd.DataFrame, 
        manter_finais_semana: bool = False
    ) -> pd.DataFrame:
        """
        Normaliza o índice de datas:
        - Remove timezone (converte para naive datetime)
        - Mantém apenas a data (sem horário)
        - Remove duplicatas (mantém último valor do dia)
        - Filtra apenas dias úteis (exceto para cripto)
        - Ordena cronologicamente
        
        Args:
            df: DataFrame com índice DatetimeIndex
            manter_finais_semana: Se True, mantém sábado/domingo (para cripto)
            
        Returns:
            DataFrame com datas normalizadas
        """
        if df.empty:
            return df
        
        # Copia para não modificar original
        df = df.copy()
        
        # Remove timezone se existir
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        
        # Normaliza para data (remove componente de hora)
        df.index = pd.to_datetime(df.index).normalize()
        
        # Remove duplicatas mantendo o último valor de cada dia
        df = df[~df.index.duplicated(keep='last')]
        
        # Filtra apenas dias úteis (segunda=0 a sexta=4)
        if not manter_finais_semana:
            df = df[df.index.dayofweek < 5]
        
        # Ordena por data
        df = df.sort_index()
        
        # Garante nome do índice
        df.index.name = 'date'
        
        return df
    
    def extrair_multiplos(
        self,
        ativos: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        campo: str = "Close",
        paralelo: bool = True,
        verbose: bool = True,
        apenas_dias_uteis: bool = True
    ) -> pd.DataFrame:
        """
        Extrai dados de múltiplos ativos.
        
        Args:
            ativos: Lista de identificadores de ativos
            start_date: Data inicial
            end_date: Data final
            campo: Campo a extrair (padrão: Close)
            paralelo: Se True, usa threading
            verbose: Mostrar progresso
            apenas_dias_uteis: Se True, mantém apenas dias úteis (seg-sex)
            
        Returns:
            DataFrame consolidado com todos os ativos (datas alinhadas)
        """
        if paralelo:
            df = self._extrair_paralelo(ativos, start_date, end_date, campo, verbose)
        else:
            dfs = []
            for i, ativo in enumerate(ativos):
                if verbose:
                    print(f"  [{i+1}/{len(ativos)}] {ativo}...", end=" ")
                try:
                    df_ativo = self.extrair_ativo(ativo, start_date, end_date, [campo])
                    if not df_ativo.empty:
                        df_ativo.columns = [ativo]
                        dfs.append(df_ativo)
                    if verbose:
                        print("OK")
                except Exception as e:
                    if verbose:
                        print(f"ERRO: {e}")
            
            if not dfs:
                return pd.DataFrame()
            
            df = pd.concat(dfs, axis=1)
        
        # Normalização final do DataFrame consolidado
        if not df.empty:
            df = self._normalizar_dataframe_final(df, apenas_dias_uteis=apenas_dias_uteis)
        
        return df
    
    def _normalizar_dataframe_final(
        self, 
        df: pd.DataFrame,
        apenas_dias_uteis: bool = True
    ) -> pd.DataFrame:
        """
        Normalização final do DataFrame consolidado:
        - Garante índice de datas sem timezone
        - Remove duplicatas
        - Filtra apenas dias úteis (padrão)
        - Ordena cronologicamente
        - Alinha todas as séries pelo índice de datas
        
        Args:
            df: DataFrame consolidado
            apenas_dias_uteis: Se True, remove finais de semana
            
        Returns:
            DataFrame normalizado
        """
        if df.empty:
            return df
        
        df = df.copy()
        
        # Remove timezone se existir
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        
        # Normaliza para data
        df.index = pd.to_datetime(df.index).normalize()
        
        # Agrupa por data pegando o último valor (para remover duplicatas)
        df = df.groupby(df.index).last()
        
        # Filtra apenas dias úteis
        if apenas_dias_uteis:
            df = df[df.index.dayofweek < 5]
        
        # Ordena
        df = df.sort_index()
        
        # Nome do índice
        df.index.name = 'date'
        
        return df
    
    def _extrair_paralelo(
        self,
        ativos: List[str],
        start_date: Optional[str],
        end_date: Optional[str],
        campo: str,
        verbose: bool
    ) -> pd.DataFrame:
        """Extração paralela usando ThreadPoolExecutor."""
        resultados = {}
        
        def extrair_um(ativo):
            try:
                df = self.extrair_ativo(ativo, start_date, end_date, [campo])
                if not df.empty:
                    df.columns = [ativo]
                    return ativo, df
            except Exception as e:
                return ativo, None
            return ativo, None
        
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = {executor.submit(extrair_um, ativo): ativo for ativo in ativos}
            
            for i, future in enumerate(as_completed(futures)):
                ativo = futures[future]
                try:
                    ativo_id, df = future.result()
                    if df is not None:
                        resultados[ativo_id] = df
                        if verbose:
                            print(f"  [{i+1}/{len(ativos)}] {ativo_id}: OK")
                    else:
                        if verbose:
                            print(f"  [{i+1}/{len(ativos)}] {ativo_id}: SEM DADOS")
                except Exception as e:
                    if verbose:
                        print(f"  [{i+1}/{len(ativos)}] {ativo}: ERRO - {e}")
        
        if not resultados:
            return pd.DataFrame()
        
        # Ordena pela ordem original e concatena
        dfs = [resultados[a] for a in ativos if a in resultados]
        df = pd.concat(dfs, axis=1)
        
        # Normalização final é feita no método chamador (extrair_multiplos)
        return df
    
    def extrair_por_categoria(
        self,
        categoria: Union[str, Categoria],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        campo: str = "Close",
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Extrai todos os ativos de uma categoria.
        
        Args:
            categoria: Categoria dos ativos
            start_date: Data inicial
            end_date: Data final
            campo: Campo a extrair
            verbose: Mostrar progresso
            
        Returns:
            DataFrame com todos os ativos da categoria
        """
        ativos = self.listar_ativos_por_categoria(categoria)
        
        if verbose:
            cat_name = categoria.value if isinstance(categoria, Categoria) else categoria
            print(f"Extraindo {len(ativos)} ativos da categoria '{cat_name}'...")
        
        return self.extrair_multiplos(ativos, start_date, end_date, campo, verbose=verbose)
    
    def extrair_todos(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        campo: str = "Close",
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Extrai todos os ativos em um único DataFrame consolidado.
        
        Args:
            start_date: Data inicial (YYYY-MM-DD)
            end_date: Data final (YYYY-MM-DD)
            campo: Campo a extrair (padrão: Close)
            verbose: Mostrar progresso
        
        Returns:
            DataFrame consolidado com todos os ativos como colunas
        """
        todos_ativos = list(self.catalogo.keys())
        
        if verbose:
            print(f"Extraindo {len(todos_ativos)} ativos de todas as categorias...")
        
        return self.extrair_multiplos(
            todos_ativos, start_date, end_date, campo, 
            paralelo=True, verbose=verbose
        )
    
    def extrair_todos_por_categoria(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        campo: str = "Close",
        verbose: bool = True
    ) -> Dict[str, pd.DataFrame]:
        """
        Extrai todos os ativos, organizados por categoria.
        
        Args:
            start_date: Data inicial (YYYY-MM-DD)
            end_date: Data final (YYYY-MM-DD)
            campo: Campo a extrair (padrão: Close)
            verbose: Mostrar progresso
        
        Returns:
            Dicionário com DataFrames por categoria
        """
        resultado = {}
        
        for categoria in Categoria:
            if verbose:
                print(f"\n{'='*60}")
                print(f"CATEGORIA: {categoria.value.upper()}")
                print('='*60)
            
            df = self.extrair_por_categoria(
                categoria, start_date, end_date, campo, verbose
            )
            resultado[categoria.value] = df
        
        return resultado
    
    # -------------------------------------------------------------------------
    # Conjuntos Pré-definidos
    # -------------------------------------------------------------------------
    
    def extrair_commodities(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai todas as commodities (energia + metais + agrícolas)."""
        ativos = (
            self.listar_ativos_por_categoria(Categoria.COMMODITY_ENERGIA) +
            self.listar_ativos_por_categoria(Categoria.COMMODITY_METAIS) +
            self.listar_ativos_por_categoria(Categoria.COMMODITY_AGRICOLA)
        )
        if verbose:
            print(f"Extraindo {len(ativos)} commodities...")
        return self.extrair_multiplos(ativos, start_date, end_date, verbose=verbose)
    
    def extrair_indices_globais(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai índices globais + Brasil + emergentes."""
        ativos = (
            self.listar_ativos_por_categoria(Categoria.INDICE_BRASIL) +
            self.listar_ativos_por_categoria(Categoria.INDICE_GLOBAL) +
            self.listar_ativos_por_categoria(Categoria.INDICE_EMERGENTES)
        )
        if verbose:
            print(f"Extraindo {len(ativos)} índices...")
        return self.extrair_multiplos(ativos, start_date, end_date, verbose=verbose)
    
    def extrair_cripto(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True,
        incluir_finais_semana: bool = True
    ) -> pd.DataFrame:
        """
        Extrai criptomoedas.
        
        Args:
            start_date: Data inicial
            end_date: Data final
            verbose: Mostrar progresso
            incluir_finais_semana: Se True, mantém sábado/domingo (padrão para cripto)
        """
        ativos = self.listar_ativos_por_categoria(Categoria.CRIPTO)
        if verbose:
            print(f"Extraindo {len(ativos)} criptomoedas...")
        return self.extrair_multiplos(
            ativos, start_date, end_date, 
            verbose=verbose, 
            apenas_dias_uteis=not incluir_finais_semana
        )
    
    def extrair_tech(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        incluir_acoes: bool = True,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai índices e ações de tecnologia."""
        ativos = self.listar_ativos_por_categoria(Categoria.TECH_INDICE)
        if incluir_acoes:
            ativos += self.listar_ativos_por_categoria(Categoria.TECH_ACAO)
        if verbose:
            print(f"Extraindo {len(ativos)} ativos de tecnologia...")
        return self.extrair_multiplos(ativos, start_date, end_date, verbose=verbose)
    
    def extrair_magnificent7(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai as 'Magnificent 7' (big techs)."""
        mag7 = ["apple", "microsoft", "google", "amazon", "nvidia", "meta", "tesla"]
        if verbose:
            print("Extraindo Magnificent 7...")
        return self.extrair_multiplos(mag7, start_date, end_date, verbose=verbose)
    
    def extrair_semicondutores(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai ações de semicondutores + ETFs."""
        semi = ["nvidia", "amd", "intel", "tsmc", "asml", "broadcom", 
                "qualcomm", "micron", "arm", "soxx", "smh"]
        if verbose:
            print("Extraindo semicondutores...")
        return self.extrair_multiplos(semi, start_date, end_date, verbose=verbose)
    
    def extrair_risco(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai indicadores de volatilidade e risco."""
        risco = (
            self.listar_ativos_por_categoria(Categoria.VOLATILIDADE) +
            self.listar_ativos_por_categoria(Categoria.RENDA_FIXA)
        )
        if verbose:
            print(f"Extraindo {len(risco)} indicadores de risco...")
        return self.extrair_multiplos(risco, start_date, end_date, verbose=verbose)
    
    def extrair_juros_brasil(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai indicadores de juros brasileiros."""
        ativos = self.listar_ativos_por_categoria(Categoria.JUROS_BRASIL)
        if verbose:
            print(f"Extraindo {len(ativos)} indicadores de juros Brasil...")
        return self.extrair_multiplos(ativos, start_date, end_date, verbose=verbose)
    
    def extrair_renda_fixa_brasil(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai ETFs de renda fixa brasileira."""
        ativos = self.listar_ativos_por_categoria(Categoria.RENDA_FIXA_BRASIL)
        if verbose:
            print(f"Extraindo {len(ativos)} ativos de renda fixa Brasil...")
        return self.extrair_multiplos(ativos, start_date, end_date, verbose=verbose)
    
    def extrair_brasil_completo(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Extrai todos os ativos brasileiros:
        - Índices de ações
        - Taxas de juros
        - Renda fixa
        """
        ativos = (
            self.listar_ativos_por_categoria(Categoria.INDICE_BRASIL) +
            self.listar_ativos_por_categoria(Categoria.JUROS_BRASIL) +
            self.listar_ativos_por_categoria(Categoria.RENDA_FIXA_BRASIL)
        )
        if verbose:
            print(f"Extraindo {len(ativos)} ativos Brasil (índices + juros + RF)...")
        return self.extrair_multiplos(ativos, start_date, end_date, verbose=verbose)
    
    def extrair_renda_fixa_global(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai renda fixa global + Brasil."""
        ativos = (
            self.listar_ativos_por_categoria(Categoria.RENDA_FIXA) +
            self.listar_ativos_por_categoria(Categoria.RENDA_FIXA_BRASIL)
        )
        if verbose:
            print(f"Extraindo {len(ativos)} ativos de renda fixa (global + Brasil)...")
        return self.extrair_multiplos(ativos, start_date, end_date, verbose=verbose)
    
    # -------------------------------------------------------------------------
    # Utilitários
    # -------------------------------------------------------------------------
    
    def gerar_resumo_catalogo(self) -> pd.DataFrame:
        """Gera DataFrame resumindo o catálogo de ativos."""
        registros = []
        for ativo_id, config in self.catalogo.items():
            registros.append({
                'ativo_id': ativo_id,
                'nome': config.nome,
                'ticker': config.ticker,
                'categoria': config.categoria.value,
                'moeda': config.moeda,
                'descricao': config.descricao
            })
        
        df = pd.DataFrame(registros)
        df = df.sort_values(['categoria', 'ativo_id'])
        return df.reset_index(drop=True)
    
    def limpar_cache(self):
        """Limpa o cache de dados."""
        self._cache.clear()


# ============================================================================
# FUNÇÕES UTILITÁRIAS
# ============================================================================

def calcular_retornos(
    df: pd.DataFrame,
    tipo: str = "log"
) -> pd.DataFrame:
    """
    Calcula retornos a partir de preços.
    
    Args:
        df: DataFrame de preços
        tipo: 'log' para log-retornos, 'simples' para retornos simples
        
    Returns:
        DataFrame de retornos
    """
    if tipo == "log":
        return np.log(df / df.shift(1))
    else:
        return df.pct_change()


def calcular_correlacao_rolling(
    df: pd.DataFrame,
    janela: int = 60
) -> pd.DataFrame:
    """Calcula matriz de correlação rolling."""
    return df.rolling(janela).corr()


def calcular_volatilidade_rolling(
    df: pd.DataFrame,
    janela: int = 21,
    anualizar: bool = True
) -> pd.DataFrame:
    """
    Calcula volatilidade rolling.
    
    Args:
        df: DataFrame de retornos
        janela: Janela de cálculo (default: 21 dias = 1 mês)
        anualizar: Se True, anualiza (sqrt(252))
    """
    vol = df.rolling(janela).std()
    if anualizar:
        vol = vol * np.sqrt(252)
    return vol


def criar_painel_mercado(
    extractor: MarketDataExtractor,
    start_date: str = "2023-01-01"
) -> pd.DataFrame:
    """
    Cria painel completo de dados de mercado.
    
    Returns:
        DataFrame consolidado com todos os ativos
    """
    return extractor.extrair_todos(start_date=start_date, verbose=True)


def criar_painel_por_tema(
    extractor: MarketDataExtractor,
    start_date: str = "2023-01-01"
) -> Dict[str, pd.DataFrame]:
    """
    Cria painel de dados de mercado organizado por tema.
    
    Returns:
        Dicionário com DataFrames organizados por tema
    """
    return {
        'commodities': extractor.extrair_commodities(start_date, verbose=False),
        'indices': extractor.extrair_indices_globais(start_date, verbose=False),
        'cripto': extractor.extrair_cripto(start_date, verbose=False),
        'tech': extractor.extrair_tech(start_date, verbose=False),
        'risco': extractor.extrair_risco(start_date, verbose=False)
    }


def salvar_dados(df, caminho: str = 'dados_sinteticos_ibre_fgv'):
        """Salva dados"""
        caminho_csv = caminho+".csv"
        df.to_csv(caminho_csv)
        print(f"\n💾 Dados salvos em: {caminho_csv}")
        print(f"   Tamanho do arquivo: {pd.read_csv(caminho_csv).memory_usage(deep=True).sum() / 1024:.1f} KB")
        caminho_parquet = caminho+".parquet"
        df.to_parquet(caminho_parquet)
        print(f"\n💾 Dados salvos em: {caminho_parquet}")
        print(f"   Tamanho do arquivo: {pd.read_parquet(caminho_parquet).memory_usage(deep=True).sum() / 1024:.1f} KB")
        caminho_excel = caminho+".xlsx"
        df.to_excel(caminho_excel)
        print(f"\n💾 Dados salvos em: {caminho_excel}")
        print(f"   Tamanho do arquivo: {pd.read_excel(caminho_excel).memory_usage(deep=True).sum() / 1024:.1f} KB")


# =============================================================================
# EXECUÇÃO
# =============================================================================

if __name__ == "__main__":
    # Instancia o extrator
    initial_date= "2022-01-01"
    path = "/home/lisan/Modelos/neural_macro_model/datasets/"
    extractor = MarketDataExtractor()
    
    # Mostra resumo do catálogo
    print("="*70)
    print("CATÁLOGO DE ATIVOS DE MERCADO")
    print("="*70)
    
    catalogo = extractor.gerar_resumo_catalogo()
    
    # Conta ativos por categoria
    print("\nDistribuição por Categoria:")
    print("-"*40)
    for cat in Categoria:
        n = (catalogo['categoria'] == cat.value).sum()
        print(f"  {cat.value:25} : {n:3} ativos")
    
    print(f"\n  {'TOTAL':25} : {len(catalogo):3} ativos")
    
    # Resumo Brasil Completo 
    df_brasil = extractor.extrair_brasil_completo(start_date=initial_date)
    
    # Calcular retornos e volatilidade
    df_retornos_br = calcular_retornos(df_brasil, tipo='log')
    df_vol_br = calcular_volatilidade_rolling(df_retornos_br, janela=21)
    
    # Salvando dados
    savepathdf=path+"dataset_brasil"
    salvar_dados(df_brasil, savepathdf)
    savepath_retornos=path+"dataset_retornos_brasil"
    salvar_dados(df_retornos_br, savepath_retornos)
    savepath_vol =path+"dataset_vol_brasil"
    salvar_dados(df_vol_br, savepath_vol)
    

    # Renda fixa brasileira
    df_rf_br = extractor.extrair_renda_fixa_brasil(start_date=initial_date)
    
    # Calcular retornos e volatilidade
    df_retornos_rf_br = calcular_retornos(df_rf_br, tipo='log')
    df_vol_rf_br = calcular_volatilidade_rolling(df_retornos_rf_br, janela=21)
    
    # Salvando dados
    savepathdf=path+"dataset_rf_brasil"
    salvar_dados(df_rf_br, savepathdf)
    savepath_retornos=path+"dataset_rf_retornos_brasil"
    salvar_dados(df_retornos_rf_br, savepath_retornos)
    savepath_vol =path+"dataset_rf_vol_brasil"
    salvar_dados(df_vol_rf_br, savepath_vol)

    # Renda fixa global + Brasil
    df_rf = extractor.extrair_renda_fixa_global(start_date=initial_date)
    
    # Calcular retornos e volatilidade
    df_retornos_rf = calcular_retornos(df_rf, tipo='log')
    df_vol_rf = calcular_volatilidade_rolling(df_retornos_rf, janela=21)
    
    # Salvando dados
    savepathdf=path+"dataset_rf"
    salvar_dados(df_rf, savepathdf)
    savepath_retornos=path+"dataset_rf_retornos"
    salvar_dados(df_retornos_rf, savepath_retornos)
    savepath_vol =path+"dataset_rf_vol"
    salvar_dados(df_vol_rf, savepath_vol)

     
    # Resumo de mercado
    df_market = extractor.extrair_todos(start_date=initial_date)

    #df_market = df_market.dropna()

    # Calcular retornos e volatilidade
    df_retornos_market = calcular_retornos(df_market, tipo='log')
    df_vol_market = calcular_volatilidade_rolling(df_retornos_market, janela=21)
    # Salvando dados
    savepathdf=path+"dataset_market"
    salvar_dados(df_market, savepathdf)
    savepath_retornos=path+"dataset_market_retornos"
    salvar_dados(df_retornos_market, savepath_retornos)
    savepath_vol =path+"dataset_market_vol"
    salvar_dados(df_vol_market, savepath_vol)