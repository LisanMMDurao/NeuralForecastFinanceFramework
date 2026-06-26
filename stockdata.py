"""
Módulo de Extração de Ações Globais
===================================

Coleta dados diários das principais ações de:
- Brasil (Ibovespa blue chips)
- Estados Unidos (S&P 500 principais)
- Europa (Stoxx 600, DAX, CAC, FTSE)
- Ásia (Nikkei, Hang Seng, Kospi, SSE)

Fonte: Yahoo Finance

Autor: Global Stocks Extractor
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Union
from enum import Enum
from datetime import datetime, timedelta
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

# ============================================================================
# CONFIGURAÇÃO
# ============================================================================

class Regiao(Enum):
    """Regiões geográficas."""
    BRASIL = "brasil"
    EUA = "eua"
    EUROPA = "europa"
    ASIA = "asia"


class Setor(Enum):
    """Setores econômicos."""
    FINANCEIRO = "financeiro"
    ENERGIA = "energia"
    MATERIAIS = "materiais"
    CONSUMO_CICLICO = "consumo_ciclico"
    CONSUMO_BASICO = "consumo_basico"
    SAUDE = "saude"
    INDUSTRIAL = "industrial"
    TECNOLOGIA = "tecnologia"
    TELECOM = "telecom"
    UTILIDADES = "utilidades"
    IMOBILIARIO = "imobiliario"


@dataclass
class AcaoConfig:
    """Configuração de uma ação."""
    ticker: str
    nome: str
    regiao: Regiao
    setor: Setor
    pais: str
    descricao: str = ""
    moeda: str = "USD"


# ============================================================================
# CATÁLOGO DE AÇÕES - BRASIL
# ============================================================================

ACOES_BRASIL: Dict[str, AcaoConfig] = {
    
    # =========================================================================
    # FINANCEIRO
    # =========================================================================
    
    "itau": AcaoConfig(
        ticker="ITUB4.SA", nome="Itaú Unibanco",
        regiao=Regiao.BRASIL, setor=Setor.FINANCEIRO, pais="Brasil",
        descricao="Maior banco privado do Brasil", moeda="BRL"
    ),
    "bradesco": AcaoConfig(
        ticker="BBDC4.SA", nome="Bradesco",
        regiao=Regiao.BRASIL, setor=Setor.FINANCEIRO, pais="Brasil",
        descricao="Segundo maior banco privado", moeda="BRL"
    ),
    "banco_brasil": AcaoConfig(
        ticker="BBAS3.SA", nome="Banco do Brasil",
        regiao=Regiao.BRASIL, setor=Setor.FINANCEIRO, pais="Brasil",
        descricao="Maior banco público do país", moeda="BRL"
    ),
    "santander_br": AcaoConfig(
        ticker="SANB11.SA", nome="Santander Brasil",
        regiao=Regiao.BRASIL, setor=Setor.FINANCEIRO, pais="Brasil",
        descricao="Subsidiária brasileira do Santander", moeda="BRL"
    ),
    "btg_pactual": AcaoConfig(
        ticker="BPAC11.SA", nome="BTG Pactual",
        regiao=Regiao.BRASIL, setor=Setor.FINANCEIRO, pais="Brasil",
        descricao="Maior banco de investimentos da América Latina", moeda="BRL"
    ),
    "b3": AcaoConfig(
        ticker="B3SA3.SA", nome="B3",
        regiao=Regiao.BRASIL, setor=Setor.FINANCEIRO, pais="Brasil",
        descricao="Bolsa de valores brasileira", moeda="BRL"
    ),
    "itausa": AcaoConfig(
        ticker="ITSA4.SA", nome="Itaúsa",
        regiao=Regiao.BRASIL, setor=Setor.FINANCEIRO, pais="Brasil",
        descricao="Holding do Itaú", moeda="BRL"
    ),
    "bb_seguridade": AcaoConfig(
        ticker="BBSE3.SA", nome="BB Seguridade",
        regiao=Regiao.BRASIL, setor=Setor.FINANCEIRO, pais="Brasil",
        descricao="Braço de seguros do BB", moeda="BRL"
    ),
    "porto_seguro": AcaoConfig(
        ticker="PSSA3.SA", nome="Porto Seguro",
        regiao=Regiao.BRASIL, setor=Setor.FINANCEIRO, pais="Brasil",
        descricao="Seguradora líder em auto", moeda="BRL"
    ),
    "xp": AcaoConfig(
        ticker="XPBR31.SA", nome="XP Inc",
        regiao=Regiao.BRASIL, setor=Setor.FINANCEIRO, pais="Brasil",
        descricao="Maior corretora independente", moeda="BRL"
    ),
    
    # =========================================================================
    # ENERGIA (Petróleo & Gás)
    # =========================================================================
    
    "petrobras": AcaoConfig(
        ticker="PETR4.SA", nome="Petrobras PN",
        regiao=Regiao.BRASIL, setor=Setor.ENERGIA, pais="Brasil",
        descricao="Maior empresa do Brasil, petróleo e gás", moeda="BRL"
    ),
    "petrobras_on": AcaoConfig(
        ticker="PETR3.SA", nome="Petrobras ON",
        regiao=Regiao.BRASIL, setor=Setor.ENERGIA, pais="Brasil",
        descricao="Petrobras ações ordinárias", moeda="BRL"
    ),
    "prio": AcaoConfig(
        ticker="PRIO3.SA", nome="PRIO",
        regiao=Regiao.BRASIL, setor=Setor.ENERGIA, pais="Brasil",
        descricao="Petroleira independente (ex-PetroRio)", moeda="BRL"
    ),
    "3r_petroleum": AcaoConfig(
        ticker="RRRP3.SA", nome="3R Petroleum",
        regiao=Regiao.BRASIL, setor=Setor.ENERGIA, pais="Brasil",
        descricao="Petroleira de campos maduros", moeda="BRL"
    ),
    "cosan": AcaoConfig(
        ticker="CSAN3.SA", nome="Cosan",
        regiao=Regiao.BRASIL, setor=Setor.ENERGIA, pais="Brasil",
        descricao="Holding de energia e infraestrutura", moeda="BRL"
    ),
    "raizen": AcaoConfig(
        ticker="RAIZ4.SA", nome="Raízen",
        regiao=Regiao.BRASIL, setor=Setor.ENERGIA, pais="Brasil",
        descricao="JV Shell-Cosan, etanol e distribuição", moeda="BRL"
    ),
    "ultrapar": AcaoConfig(
        ticker="UGPA3.SA", nome="Ultrapar",
        regiao=Regiao.BRASIL, setor=Setor.ENERGIA, pais="Brasil",
        descricao="Distribuição de combustíveis (Ipiranga)", moeda="BRL"
    ),
    "vibra": AcaoConfig(
        ticker="VBBR3.SA", nome="Vibra Energia",
        regiao=Regiao.BRASIL, setor=Setor.ENERGIA, pais="Brasil",
        descricao="Ex-BR Distribuidora", moeda="BRL"
    ),
    
    # =========================================================================
    # MATERIAIS (Mineração, Siderurgia, Papel)
    # =========================================================================
    
    "vale": AcaoConfig(
        ticker="VALE3.SA", nome="Vale",
        regiao=Regiao.BRASIL, setor=Setor.MATERIAIS, pais="Brasil",
        descricao="Maior produtora de minério de ferro do mundo", moeda="BRL"
    ),
    "csn": AcaoConfig(
        ticker="CSNA3.SA", nome="CSN",
        regiao=Regiao.BRASIL, setor=Setor.MATERIAIS, pais="Brasil",
        descricao="Siderurgia e mineração", moeda="BRL"
    ),
    "aura": AcaoConfig(
        ticker="AURA33.SA", nome="AURA",
        regiao=Regiao.BRASIL, setor=Setor.MATERIAIS, pais="Brasil",
        descricao="Siderurgia e mineração", moeda="BRL"
    ),
    "csn_mineracao": AcaoConfig(
        ticker="CMIN3.SA", nome="CSN Mineração",
        regiao=Regiao.BRASIL, setor=Setor.MATERIAIS, pais="Brasil",
        descricao="Braço de mineração da CSN", moeda="BRL"
    ),
    "gerdau": AcaoConfig(
        ticker="GGBR4.SA", nome="Gerdau",
        regiao=Regiao.BRASIL, setor=Setor.MATERIAIS, pais="Brasil",
        descricao="Maior produtora de aço do Brasil", moeda="BRL"
    ),
    "usiminas": AcaoConfig(
        ticker="USIM5.SA", nome="Usiminas",
        regiao=Regiao.BRASIL, setor=Setor.MATERIAIS, pais="Brasil",
        descricao="Siderúrgica, aços planos", moeda="BRL"
    ),
    "suzano": AcaoConfig(
        ticker="SUZB3.SA", nome="Suzano",
        regiao=Regiao.BRASIL, setor=Setor.MATERIAIS, pais="Brasil",
        descricao="Maior produtora de celulose do mundo", moeda="BRL"
    ),
    "klabin": AcaoConfig(
        ticker="KLBN11.SA", nome="Klabin",
        regiao=Regiao.BRASIL, setor=Setor.MATERIAIS, pais="Brasil",
        descricao="Papel e embalagens", moeda="BRL"
    ),
    "bradespar": AcaoConfig(
        ticker="BRAP4.SA", nome="Bradespar",
        regiao=Regiao.BRASIL, setor=Setor.MATERIAIS, pais="Brasil",
        descricao="Holding com participação na Vale", moeda="BRL"
    ),
    
    # =========================================================================
    # CONSUMO CÍCLICO
    # =========================================================================
    
    "localiza": AcaoConfig(
        ticker="RENT3.SA", nome="Localiza",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_CICLICO, pais="Brasil",
        descricao="Maior locadora de veículos da América Latina", moeda="BRL"
    ),
    "magazine_luiza": AcaoConfig(
        ticker="MGLU3.SA", nome="Magazine Luiza",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_CICLICO, pais="Brasil",
        descricao="Varejo de eletro e e-commerce", moeda="BRL"
    ),
    "lojas_renner": AcaoConfig(
        ticker="LREN3.SA", nome="Lojas Renner",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_CICLICO, pais="Brasil",
        descricao="Maior varejista de moda do Brasil", moeda="BRL"
    ),
    "arezzo": AcaoConfig(
        ticker="ARZZ3.SA", nome="Arezzo",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_CICLICO, pais="Brasil",
        descricao="Calçados e acessórios de moda", moeda="BRL"
    ),
    "vivara": AcaoConfig(
        ticker="VIVA3.SA", nome="Vivara",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_CICLICO, pais="Brasil",
        descricao="Maior joalheria do Brasil", moeda="BRL"
    ),
    "cyrela": AcaoConfig(
        ticker="CYRE3.SA", nome="Cyrela",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_CICLICO, pais="Brasil",
        descricao="Incorporadora imobiliária", moeda="BRL"
    ),
    "mrv": AcaoConfig(
        ticker="MRVE3.SA", nome="MRV",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_CICLICO, pais="Brasil",
        descricao="Construção para baixa renda", moeda="BRL"
    ),
    "eztec": AcaoConfig(
        ticker="EZTC3.SA", nome="EZTec",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_CICLICO, pais="Brasil",
        descricao="Incorporadora de alto padrão", moeda="BRL"
    ),
    "cvc": AcaoConfig(
        ticker="CVCB3.SA", nome="CVC",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_CICLICO, pais="Brasil",
        descricao="Maior operadora de turismo do Brasil", moeda="BRL"
    ),
    "azul": AcaoConfig(
        ticker="AZUL4.SA", nome="Azul",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_CICLICO, pais="Brasil",
        descricao="Companhia aérea", moeda="BRL"
    ),
    "gol": AcaoConfig(
        ticker="GOLL4.SA", nome="Gol",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_CICLICO, pais="Brasil",
        descricao="Companhia aérea low-cost", moeda="BRL"
    ),
    
    # =========================================================================
    # CONSUMO BÁSICO (Alimentos & Bebidas)
    # =========================================================================
    
    "ambev": AcaoConfig(
        ticker="ABEV3.SA", nome="Ambev",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_BASICO, pais="Brasil",
        descricao="Maior cervejaria da América Latina", moeda="BRL"
    ),
    "jbs": AcaoConfig(
        ticker="JBSS3.SA", nome="JBS",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_BASICO, pais="Brasil",
        descricao="Maior produtora de proteína do mundo", moeda="BRL"
    ),
    "marfrig": AcaoConfig(
        ticker="MRFG3.SA", nome="Marfrig",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_BASICO, pais="Brasil",
        descricao="Segunda maior de carne bovina", moeda="BRL"
    ),
    "brf": AcaoConfig(
        ticker="BRFS3.SA", nome="BRF",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_BASICO, pais="Brasil",
        descricao="Alimentos processados (Sadia, Perdigão)", moeda="BRL"
    ),
    "minerva": AcaoConfig(
        ticker="BEEF3.SA", nome="Minerva",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_BASICO, pais="Brasil",
        descricao="Exportadora de carne bovina", moeda="BRL"
    ),
    "assai": AcaoConfig(
        ticker="ASAI3.SA", nome="Assaí",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_BASICO, pais="Brasil",
        descricao="Atacarejo", moeda="BRL"
    ),
    "carrefour_br": AcaoConfig(
        ticker="CRFB3.SA", nome="Carrefour Brasil",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_BASICO, pais="Brasil",
        descricao="Varejo alimentar e atacarejo", moeda="BRL"
    ),
    "raia_drogasil": AcaoConfig(
        ticker="RADL3.SA", nome="Raia Drogasil",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_BASICO, pais="Brasil",
        descricao="Maior rede de farmácias", moeda="BRL"
    ),
    "natura": AcaoConfig(
        ticker="NTCO3.SA", nome="Natura &Co",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_BASICO, pais="Brasil",
        descricao="Cosméticos (Natura, Avon, TBS)", moeda="BRL"
    ),
    "hypera": AcaoConfig(
        ticker="HYPE3.SA", nome="Hypera",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_BASICO, pais="Brasil",
        descricao="Farmacêutica de OTC", moeda="BRL"
    ),
    "m_dias_branco": AcaoConfig(
        ticker="MDIA3.SA", nome="M. Dias Branco",
        regiao=Regiao.BRASIL, setor=Setor.CONSUMO_BASICO, pais="Brasil",
        descricao="Massas e biscoitos", moeda="BRL"
    ),
    
    # =========================================================================
    # SAÚDE
    # =========================================================================
    
    "rede_dor": AcaoConfig(
        ticker="RDOR3.SA", nome="Rede D'Or",
        regiao=Regiao.BRASIL, setor=Setor.SAUDE, pais="Brasil",
        descricao="Maior rede de hospitais privados", moeda="BRL"
    ),
    "hapvida": AcaoConfig(
        ticker="HAPV3.SA", nome="Hapvida",
        regiao=Regiao.BRASIL, setor=Setor.SAUDE, pais="Brasil",
        descricao="Planos de saúde verticalizados", moeda="BRL"
    ),
    "fleury": AcaoConfig(
        ticker="FLRY3.SA", nome="Fleury",
        regiao=Regiao.BRASIL, setor=Setor.SAUDE, pais="Brasil",
        descricao="Medicina diagnóstica", moeda="BRL"
    ),
    "dasa": AcaoConfig(
        ticker="DASA3.SA", nome="Dasa",
        regiao=Regiao.BRASIL, setor=Setor.SAUDE, pais="Brasil",
        descricao="Diagnósticos e hospitais", moeda="BRL"
    ),
    
    # =========================================================================
    # INDUSTRIAL
    # =========================================================================
    
    "weg": AcaoConfig(
        ticker="WEGE3.SA", nome="WEG",
        regiao=Regiao.BRASIL, setor=Setor.INDUSTRIAL, pais="Brasil",
        descricao="Motores elétricos, referência industrial", moeda="BRL"
    ),
    "embraer": AcaoConfig(
        ticker="EMBR3.SA", nome="Embraer",
        regiao=Regiao.BRASIL, setor=Setor.INDUSTRIAL, pais="Brasil",
        descricao="Terceira maior fabricante de jatos", moeda="BRL"
    ),
    "rumo": AcaoConfig(
        ticker="RAIL3.SA", nome="Rumo",
        regiao=Regiao.BRASIL, setor=Setor.INDUSTRIAL, pais="Brasil",
        descricao="Maior operadora ferroviária", moeda="BRL"
    ),
    "ccr": AcaoConfig(
        ticker="CCRO3.SA", nome="CCR",
        regiao=Regiao.BRASIL, setor=Setor.INDUSTRIAL, pais="Brasil",
        descricao="Concessões de rodovias e mobilidade", moeda="BRL"
    ),
    "ecorodovias": AcaoConfig(
        ticker="ECOR3.SA", nome="Ecorodovias",
        regiao=Regiao.BRASIL, setor=Setor.INDUSTRIAL, pais="Brasil",
        descricao="Concessões de rodovias", moeda="BRL"
    ),
    "santos_brasil": AcaoConfig(
        ticker="STBP3.SA", nome="Santos Brasil",
        regiao=Regiao.BRASIL, setor=Setor.INDUSTRIAL, pais="Brasil",
        descricao="Operação portuária", moeda="BRL"
    ),
    "randon": AcaoConfig(
        ticker="RAPT4.SA", nome="Randon",
        regiao=Regiao.BRASIL, setor=Setor.INDUSTRIAL, pais="Brasil",
        descricao="Implementos rodoviários e autopeças", moeda="BRL"
    ),
    "marcopolo": AcaoConfig(
        ticker="POMO4.SA", nome="Marcopolo",
        regiao=Regiao.BRASIL, setor=Setor.INDUSTRIAL, pais="Brasil",
        descricao="Carrocerias de ônibus", moeda="BRL"
    ),
    
    # =========================================================================
    # TECNOLOGIA
    # =========================================================================
    
    "totvs": AcaoConfig(
        ticker="TOTS3.SA", nome="Totvs",
        regiao=Regiao.BRASIL, setor=Setor.TECNOLOGIA, pais="Brasil",
        descricao="Maior empresa de software do Brasil", moeda="BRL"
    ),
    "locaweb": AcaoConfig(
        ticker="LWSA3.SA", nome="Locaweb",
        regiao=Regiao.BRASIL, setor=Setor.TECNOLOGIA, pais="Brasil",
        descricao="Hosting e soluções digitais", moeda="BRL"
    ),
    "positivo": AcaoConfig(
        ticker="POSI3.SA", nome="Positivo",
        regiao=Regiao.BRASIL, setor=Setor.TECNOLOGIA, pais="Brasil",
        descricao="Hardware e tecnologia educacional", moeda="BRL"
    ),
    
    # =========================================================================
    # TELECOM
    # =========================================================================
    
    "telefonica_br": AcaoConfig(
        ticker="VIVT3.SA", nome="Telefônica Brasil (Vivo)",
        regiao=Regiao.BRASIL, setor=Setor.TELECOM, pais="Brasil",
        descricao="Maior operadora de telecom", moeda="BRL"
    ),
    "tim": AcaoConfig(
        ticker="TIMS3.SA", nome="TIM",
        regiao=Regiao.BRASIL, setor=Setor.TELECOM, pais="Brasil",
        descricao="Segunda maior operadora móvel", moeda="BRL"
    ),
    
    # =========================================================================
    # UTILIDADES (Energia Elétrica, Saneamento)
    # =========================================================================
    
    "eletrobras": AcaoConfig(
        ticker="ELET3.SA", nome="Eletrobras ON",
        regiao=Regiao.BRASIL, setor=Setor.UTILIDADES, pais="Brasil",
        descricao="Maior elétrica da América Latina", moeda="BRL"
    ),
    "eletrobras_pn": AcaoConfig(
        ticker="ELET6.SA", nome="Eletrobras PNB",
        regiao=Regiao.BRASIL, setor=Setor.UTILIDADES, pais="Brasil",
        descricao="Eletrobras preferenciais", moeda="BRL"
    ),
    "engie_brasil": AcaoConfig(
        ticker="EGIE3.SA", nome="Engie Brasil",
        regiao=Regiao.BRASIL, setor=Setor.UTILIDADES, pais="Brasil",
        descricao="Geração de energia renovável", moeda="BRL"
    ),
    "equatorial": AcaoConfig(
        ticker="EQTL3.SA", nome="Equatorial",
        regiao=Regiao.BRASIL, setor=Setor.UTILIDADES, pais="Brasil",
        descricao="Distribuição de energia", moeda="BRL"
    ),
    "cpfl": AcaoConfig(
        ticker="CPFE3.SA", nome="CPFL Energia",
        regiao=Regiao.BRASIL, setor=Setor.UTILIDADES, pais="Brasil",
        descricao="Geração e distribuição SP", moeda="BRL"
    ),
    "cemig": AcaoConfig(
        ticker="CMIG4.SA", nome="Cemig",
        regiao=Regiao.BRASIL, setor=Setor.UTILIDADES, pais="Brasil",
        descricao="Elétrica de Minas Gerais", moeda="BRL"
    ),
    "energisa": AcaoConfig(
        ticker="ENGI11.SA", nome="Energisa",
        regiao=Regiao.BRASIL, setor=Setor.UTILIDADES, pais="Brasil",
        descricao="Distribuição de energia", moeda="BRL"
    ),
    "taesa": AcaoConfig(
        ticker="TAEE11.SA", nome="Taesa",
        regiao=Regiao.BRASIL, setor=Setor.UTILIDADES, pais="Brasil",
        descricao="Transmissão de energia", moeda="BRL"
    ),
    "copel": AcaoConfig(
        ticker="CPLE6.SA", nome="Copel",
        regiao=Regiao.BRASIL, setor=Setor.UTILIDADES, pais="Brasil",
        descricao="Elétrica do Paraná", moeda="BRL"
    ),
    "sabesp": AcaoConfig(
        ticker="SBSP3.SA", nome="Sabesp",
        regiao=Regiao.BRASIL, setor=Setor.UTILIDADES, pais="Brasil",
        descricao="Saneamento de São Paulo", moeda="BRL"
    ),
    "alupar": AcaoConfig(
        ticker="ALUP11.SA", nome="Alupar",
        regiao=Regiao.BRASIL, setor=Setor.UTILIDADES, pais="Brasil",
        descricao="Transmissão de energia", moeda="BRL"
    ),
}


# ============================================================================
# CATÁLOGO DE AÇÕES - ESTADOS UNIDOS
# ============================================================================

ACOES_EUA: Dict[str, AcaoConfig] = {
    
    # =========================================================================
    # TECNOLOGIA (Magnificent 7 + Semicondutores + Cloud)
    # =========================================================================
    
    "apple": AcaoConfig(
        ticker="AAPL", nome="Apple",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Maior empresa do mundo, iPhone e serviços"
    ),
    "microsoft": AcaoConfig(
        ticker="MSFT", nome="Microsoft",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Cloud (Azure), Office, gaming, IA"
    ),
    "google": AcaoConfig(
        ticker="GOOGL", nome="Alphabet (Google)",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Busca, YouTube, Cloud, Waymo"
    ),
    "amazon": AcaoConfig(
        ticker="AMZN", nome="Amazon",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="E-commerce e AWS"
    ),
    "nvidia": AcaoConfig(
        ticker="NVDA", nome="NVIDIA",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Líder em GPUs para IA"
    ),
    "meta": AcaoConfig(
        ticker="META", nome="Meta Platforms",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Facebook, Instagram, WhatsApp"
    ),
    "tesla": AcaoConfig(
        ticker="TSLA", nome="Tesla",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Veículos elétricos e energia"
    ),
    "amd": AcaoConfig(
        ticker="AMD", nome="AMD",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="CPUs e GPUs"
    ),
    "intel": AcaoConfig(
        ticker="INTC", nome="Intel",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Processadores tradicionais"
    ),
    "broadcom": AcaoConfig(
        ticker="AVGO", nome="Broadcom",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Semicondutores para data centers"
    ),
    "qualcomm": AcaoConfig(
        ticker="QCOM", nome="Qualcomm",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Chips para smartphones"
    ),
    "micron": AcaoConfig(
        ticker="MU", nome="Micron",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Memória DRAM e NAND"
    ),
    "salesforce": AcaoConfig(
        ticker="CRM", nome="Salesforce",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Líder em CRM"
    ),
    "oracle": AcaoConfig(
        ticker="ORCL", nome="Oracle",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Banco de dados e cloud"
    ),
    "adobe": AcaoConfig(
        ticker="ADBE", nome="Adobe",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Creative Cloud, PDF"
    ),
    "cisco": AcaoConfig(
        ticker="CSCO", nome="Cisco",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Equipamentos de rede"
    ),
    "ibm": AcaoConfig(
        ticker="IBM", nome="IBM",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Serviços de TI e cloud híbrida"
    ),
    "servicenow": AcaoConfig(
        ticker="NOW", nome="ServiceNow",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Automação de workflows"
    ),
    "palantir": AcaoConfig(
        ticker="PLTR", nome="Palantir",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Analytics e IA para empresas e governo"
    ),
    "snowflake": AcaoConfig(
        ticker="SNOW", nome="Snowflake",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Data warehouse na nuvem"
    ),
    "crowdstrike": AcaoConfig(
        ticker="CRWD", nome="CrowdStrike",
        regiao=Regiao.EUA, setor=Setor.TECNOLOGIA, pais="EUA",
        descricao="Cybersecurity"
    ),
    
    # =========================================================================
    # FINANCEIRO
    # =========================================================================
    
    "jpmorgan": AcaoConfig(
        ticker="JPM", nome="JPMorgan Chase",
        regiao=Regiao.EUA, setor=Setor.FINANCEIRO, pais="EUA",
        descricao="Maior banco dos EUA"
    ),
    "bank_of_america": AcaoConfig(
        ticker="BAC", nome="Bank of America",
        regiao=Regiao.EUA, setor=Setor.FINANCEIRO, pais="EUA",
        descricao="Segundo maior banco"
    ),
    "wells_fargo": AcaoConfig(
        ticker="WFC", nome="Wells Fargo",
        regiao=Regiao.EUA, setor=Setor.FINANCEIRO, pais="EUA",
        descricao="Grande banco comercial"
    ),
    "goldman_sachs": AcaoConfig(
        ticker="GS", nome="Goldman Sachs",
        regiao=Regiao.EUA, setor=Setor.FINANCEIRO, pais="EUA",
        descricao="Banco de investimentos"
    ),
    "morgan_stanley": AcaoConfig(
        ticker="MS", nome="Morgan Stanley",
        regiao=Regiao.EUA, setor=Setor.FINANCEIRO, pais="EUA",
        descricao="Banco de investimentos e wealth"
    ),
    "citigroup": AcaoConfig(
        ticker="C", nome="Citigroup",
        regiao=Regiao.EUA, setor=Setor.FINANCEIRO, pais="EUA",
        descricao="Banco global"
    ),
    "blackrock": AcaoConfig(
        ticker="BLK", nome="BlackRock",
        regiao=Regiao.EUA, setor=Setor.FINANCEIRO, pais="EUA",
        descricao="Maior gestora do mundo"
    ),
    "visa": AcaoConfig(
        ticker="V", nome="Visa",
        regiao=Regiao.EUA, setor=Setor.FINANCEIRO, pais="EUA",
        descricao="Maior rede de pagamentos"
    ),
    "mastercard": AcaoConfig(
        ticker="MA", nome="Mastercard",
        regiao=Regiao.EUA, setor=Setor.FINANCEIRO, pais="EUA",
        descricao="Segunda maior rede de pagamentos"
    ),
    "american_express": AcaoConfig(
        ticker="AXP", nome="American Express",
        regiao=Regiao.EUA, setor=Setor.FINANCEIRO, pais="EUA",
        descricao="Cartões premium"
    ),
    "berkshire": AcaoConfig(
        ticker="BRK-B", nome="Berkshire Hathaway",
        regiao=Regiao.EUA, setor=Setor.FINANCEIRO, pais="EUA",
        descricao="Conglomerado de Warren Buffett"
    ),
    
    # =========================================================================
    # SAÚDE
    # =========================================================================
    
    "unitedhealth": AcaoConfig(
        ticker="UNH", nome="UnitedHealth",
        regiao=Regiao.EUA, setor=Setor.SAUDE, pais="EUA",
        descricao="Maior seguradora de saúde"
    ),
    "johnson_johnson": AcaoConfig(
        ticker="JNJ", nome="Johnson & Johnson",
        regiao=Regiao.EUA, setor=Setor.SAUDE, pais="EUA",
        descricao="Farmacêutica e dispositivos médicos"
    ),
    "eli_lilly": AcaoConfig(
        ticker="LLY", nome="Eli Lilly",
        regiao=Regiao.EUA, setor=Setor.SAUDE, pais="EUA",
        descricao="Farmacêutica (Ozempic competitor)"
    ),
    "pfizer": AcaoConfig(
        ticker="PFE", nome="Pfizer",
        regiao=Regiao.EUA, setor=Setor.SAUDE, pais="EUA",
        descricao="Farmacêutica global"
    ),
    "merck": AcaoConfig(
        ticker="MRK", nome="Merck",
        regiao=Regiao.EUA, setor=Setor.SAUDE, pais="EUA",
        descricao="Farmacêutica (Keytruda)"
    ),
    "abbvie": AcaoConfig(
        ticker="ABBV", nome="AbbVie",
        regiao=Regiao.EUA, setor=Setor.SAUDE, pais="EUA",
        descricao="Biofarmacêutica (Humira)"
    ),
    "thermo_fisher": AcaoConfig(
        ticker="TMO", nome="Thermo Fisher",
        regiao=Regiao.EUA, setor=Setor.SAUDE, pais="EUA",
        descricao="Equipamentos científicos"
    ),
    "amgen": AcaoConfig(
        ticker="AMGN", nome="Amgen",
        regiao=Regiao.EUA, setor=Setor.SAUDE, pais="EUA",
        descricao="Biotecnologia"
    ),
    
    # =========================================================================
    # CONSUMO CÍCLICO
    # =========================================================================
    
    "home_depot": AcaoConfig(
        ticker="HD", nome="Home Depot",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_CICLICO, pais="EUA",
        descricao="Maior varejista de materiais de construção"
    ),
    "mcdonalds": AcaoConfig(
        ticker="MCD", nome="McDonald's",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_CICLICO, pais="EUA",
        descricao="Maior rede de fast food"
    ),
    "nike": AcaoConfig(
        ticker="NKE", nome="Nike",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_CICLICO, pais="EUA",
        descricao="Líder em artigos esportivos"
    ),
    "starbucks": AcaoConfig(
        ticker="SBUX", nome="Starbucks",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_CICLICO, pais="EUA",
        descricao="Maior rede de cafeterias"
    ),
    "booking": AcaoConfig(
        ticker="BKNG", nome="Booking Holdings",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_CICLICO, pais="EUA",
        descricao="Viagens online"
    ),
    "lowes": AcaoConfig(
        ticker="LOW", nome="Lowe's",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_CICLICO, pais="EUA",
        descricao="Varejo de construção"
    ),
    "target": AcaoConfig(
        ticker="TGT", nome="Target",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_CICLICO, pais="EUA",
        descricao="Varejo de departamentos"
    ),
    
    # =========================================================================
    # CONSUMO BÁSICO
    # =========================================================================
    
    "walmart": AcaoConfig(
        ticker="WMT", nome="Walmart",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_BASICO, pais="EUA",
        descricao="Maior varejista do mundo"
    ),
    "costco": AcaoConfig(
        ticker="COST", nome="Costco",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_BASICO, pais="EUA",
        descricao="Clube de compras atacadista"
    ),
    "procter_gamble": AcaoConfig(
        ticker="PG", nome="Procter & Gamble",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_BASICO, pais="EUA",
        descricao="Bens de consumo (Gillette, Tide)"
    ),
    "coca_cola": AcaoConfig(
        ticker="KO", nome="Coca-Cola",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_BASICO, pais="EUA",
        descricao="Maior empresa de bebidas"
    ),
    "pepsico": AcaoConfig(
        ticker="PEP", nome="PepsiCo",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_BASICO, pais="EUA",
        descricao="Bebidas e snacks (Frito-Lay)"
    ),
    "philip_morris": AcaoConfig(
        ticker="PM", nome="Philip Morris",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_BASICO, pais="EUA",
        descricao="Tabaco internacional (IQOS)"
    ),
    "colgate": AcaoConfig(
        ticker="CL", nome="Colgate-Palmolive",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_BASICO, pais="EUA",
        descricao="Higiene pessoal e oral"
    ),
    "mondelez": AcaoConfig(
        ticker="MDLZ", nome="Mondelez",
        regiao=Regiao.EUA, setor=Setor.CONSUMO_BASICO, pais="EUA",
        descricao="Snacks globais (Oreo, Cadbury)"
    ),
    
    # =========================================================================
    # ENERGIA
    # =========================================================================
    
    "exxon": AcaoConfig(
        ticker="XOM", nome="ExxonMobil",
        regiao=Regiao.EUA, setor=Setor.ENERGIA, pais="EUA",
        descricao="Maior petroleira americana"
    ),
    "chevron": AcaoConfig(
        ticker="CVX", nome="Chevron",
        regiao=Regiao.EUA, setor=Setor.ENERGIA, pais="EUA",
        descricao="Segunda maior petroleira"
    ),
    "conocophillips": AcaoConfig(
        ticker="COP", nome="ConocoPhillips",
        regiao=Regiao.EUA, setor=Setor.ENERGIA, pais="EUA",
        descricao="Exploração e produção"
    ),
    "schlumberger": AcaoConfig(
        ticker="SLB", nome="Schlumberger",
        regiao=Regiao.EUA, setor=Setor.ENERGIA, pais="EUA",
        descricao="Serviços para petróleo"
    ),
    
    # =========================================================================
    # INDUSTRIAL
    # =========================================================================
    
    "caterpillar": AcaoConfig(
        ticker="CAT", nome="Caterpillar",
        regiao=Regiao.EUA, setor=Setor.INDUSTRIAL, pais="EUA",
        descricao="Equipamentos de construção e mineração"
    ),
    "boeing": AcaoConfig(
        ticker="BA", nome="Boeing",
        regiao=Regiao.EUA, setor=Setor.INDUSTRIAL, pais="EUA",
        descricao="Aeronaves comerciais e defesa"
    ),
    "honeywell": AcaoConfig(
        ticker="HON", nome="Honeywell",
        regiao=Regiao.EUA, setor=Setor.INDUSTRIAL, pais="EUA",
        descricao="Conglomerado industrial"
    ),
    "union_pacific": AcaoConfig(
        ticker="UNP", nome="Union Pacific",
        regiao=Regiao.EUA, setor=Setor.INDUSTRIAL, pais="EUA",
        descricao="Maior ferrovia dos EUA"
    ),
    "ups": AcaoConfig(
        ticker="UPS", nome="UPS",
        regiao=Regiao.EUA, setor=Setor.INDUSTRIAL, pais="EUA",
        descricao="Logística e entregas"
    ),
    "ge_aerospace": AcaoConfig(
        ticker="GE", nome="GE Aerospace",
        regiao=Regiao.EUA, setor=Setor.INDUSTRIAL, pais="EUA",
        descricao="Motores aeronáuticos"
    ),
    "3m": AcaoConfig(
        ticker="MMM", nome="3M",
        regiao=Regiao.EUA, setor=Setor.INDUSTRIAL, pais="EUA",
        descricao="Conglomerado industrial diversificado"
    ),
    "deere": AcaoConfig(
        ticker="DE", nome="John Deere",
        regiao=Regiao.EUA, setor=Setor.INDUSTRIAL, pais="EUA",
        descricao="Equipamentos agrícolas"
    ),
    
    # =========================================================================
    # TELECOM
    # =========================================================================
    
    "att": AcaoConfig(
        ticker="T", nome="AT&T",
        regiao=Regiao.EUA, setor=Setor.TELECOM, pais="EUA",
        descricao="Telecom tradicional"
    ),
    "verizon": AcaoConfig(
        ticker="VZ", nome="Verizon",
        regiao=Regiao.EUA, setor=Setor.TELECOM, pais="EUA",
        descricao="Maior operadora móvel"
    ),
    "t_mobile": AcaoConfig(
        ticker="TMUS", nome="T-Mobile",
        regiao=Regiao.EUA, setor=Setor.TELECOM, pais="EUA",
        descricao="Operadora móvel em crescimento"
    ),
    "comcast": AcaoConfig(
        ticker="CMCSA", nome="Comcast",
        regiao=Regiao.EUA, setor=Setor.TELECOM, pais="EUA",
        descricao="Cabo e mídia (NBC, Peacock)"
    ),
    "netflix": AcaoConfig(
        ticker="NFLX", nome="Netflix",
        regiao=Regiao.EUA, setor=Setor.TELECOM, pais="EUA",
        descricao="Líder em streaming"
    ),
    "disney": AcaoConfig(
        ticker="DIS", nome="Walt Disney",
        regiao=Regiao.EUA, setor=Setor.TELECOM, pais="EUA",
        descricao="Entretenimento e streaming"
    ),
    
    # =========================================================================
    # UTILIDADES
    # =========================================================================
    
    "nextera": AcaoConfig(
        ticker="NEE", nome="NextEra Energy",
        regiao=Regiao.EUA, setor=Setor.UTILIDADES, pais="EUA",
        descricao="Maior utility de renováveis"
    ),
    "duke_energy": AcaoConfig(
        ticker="DUK", nome="Duke Energy",
        regiao=Regiao.EUA, setor=Setor.UTILIDADES, pais="EUA",
        descricao="Utility tradicional"
    ),
    "southern_company": AcaoConfig(
        ticker="SO", nome="Southern Company",
        regiao=Regiao.EUA, setor=Setor.UTILIDADES, pais="EUA",
        descricao="Utility do sudeste"
    ),
}


# ============================================================================
# CATÁLOGO DE AÇÕES - EUROPA
# ============================================================================

ACOES_EUROPA: Dict[str, AcaoConfig] = {
    
    # =========================================================================
    # TECNOLOGIA
    # =========================================================================
    
    "asml": AcaoConfig(
        ticker="ASML", nome="ASML",
        regiao=Regiao.EUROPA, setor=Setor.TECNOLOGIA, pais="Holanda",
        descricao="Monopólio em litografia EUV para chips"
    ),
    "sap": AcaoConfig(
        ticker="SAP", nome="SAP",
        regiao=Regiao.EUROPA, setor=Setor.TECNOLOGIA, pais="Alemanha",
        descricao="Maior empresa de software da Europa"
    ),
    "infineon": AcaoConfig(
        ticker="IFX.DE", nome="Infineon",
        regiao=Regiao.EUROPA, setor=Setor.TECNOLOGIA, pais="Alemanha",
        descricao="Semicondutores automotivos", moeda="EUR"
    ),
    "stmicro": AcaoConfig(
        ticker="STMPA.PA", nome="STMicroelectronics",
        regiao=Regiao.EUROPA, setor=Setor.TECNOLOGIA, pais="Suíça/França",
        descricao="Semicondutores", moeda="EUR"
    ),
    "ericsson": AcaoConfig(
        ticker="ERIC", nome="Ericsson",
        regiao=Regiao.EUROPA, setor=Setor.TECNOLOGIA, pais="Suécia",
        descricao="Equipamentos de telecom 5G"
    ),
    "nokia": AcaoConfig(
        ticker="NOK", nome="Nokia",
        regiao=Regiao.EUROPA, setor=Setor.TECNOLOGIA, pais="Finlândia",
        descricao="Equipamentos de rede"
    ),
    "spotify": AcaoConfig(
        ticker="SPOT", nome="Spotify",
        regiao=Regiao.EUROPA, setor=Setor.TECNOLOGIA, pais="Suécia",
        descricao="Líder em streaming de música"
    ),
    
    # =========================================================================
    # FINANCEIRO
    # =========================================================================
    
    "hsbc": AcaoConfig(
        ticker="HSBC", nome="HSBC",
        regiao=Regiao.EUROPA, setor=Setor.FINANCEIRO, pais="Reino Unido",
        descricao="Maior banco da Europa"
    ),
    "ubs": AcaoConfig(
        ticker="UBS", nome="UBS",
        regiao=Regiao.EUROPA, setor=Setor.FINANCEIRO, pais="Suíça",
        descricao="Maior wealth manager global"
    ),
    "bnp_paribas": AcaoConfig(
        ticker="BNP.PA", nome="BNP Paribas",
        regiao=Regiao.EUROPA, setor=Setor.FINANCEIRO, pais="França",
        descricao="Maior banco francês", moeda="EUR"
    ),
    "deutsche_bank": AcaoConfig(
        ticker="DB", nome="Deutsche Bank",
        regiao=Regiao.EUROPA, setor=Setor.FINANCEIRO, pais="Alemanha",
        descricao="Maior banco alemão"
    ),
    "santander": AcaoConfig(
        ticker="SAN", nome="Banco Santander",
        regiao=Regiao.EUROPA, setor=Setor.FINANCEIRO, pais="Espanha",
        descricao="Maior banco espanhol"
    ),
    "ing": AcaoConfig(
        ticker="ING", nome="ING Group",
        regiao=Regiao.EUROPA, setor=Setor.FINANCEIRO, pais="Holanda",
        descricao="Banco holandês digital"
    ),
    "barclays": AcaoConfig(
        ticker="BCS", nome="Barclays",
        regiao=Regiao.EUROPA, setor=Setor.FINANCEIRO, pais="Reino Unido",
        descricao="Banco britânico"
    ),
    "allianz": AcaoConfig(
        ticker="ALV.DE", nome="Allianz",
        regiao=Regiao.EUROPA, setor=Setor.FINANCEIRO, pais="Alemanha",
        descricao="Maior seguradora da Europa", moeda="EUR"
    ),
    "axa": AcaoConfig(
        ticker="CS.PA", nome="AXA",
        regiao=Regiao.EUROPA, setor=Setor.FINANCEIRO, pais="França",
        descricao="Seguradora global", moeda="EUR"
    ),
    
    # =========================================================================
    # ENERGIA
    # =========================================================================
    
    "shell": AcaoConfig(
        ticker="SHEL", nome="Shell",
        regiao=Regiao.EUROPA, setor=Setor.ENERGIA, pais="Reino Unido",
        descricao="Maior petroleira europeia"
    ),
    "bp": AcaoConfig(
        ticker="BP", nome="BP",
        regiao=Regiao.EUROPA, setor=Setor.ENERGIA, pais="Reino Unido",
        descricao="Petroleira britânica"
    ),
    "totalenergies": AcaoConfig(
        ticker="TTE", nome="TotalEnergies",
        regiao=Regiao.EUROPA, setor=Setor.ENERGIA, pais="França",
        descricao="Petroleira francesa, transição energética"
    ),
    "equinor": AcaoConfig(
        ticker="EQNR", nome="Equinor",
        regiao=Regiao.EUROPA, setor=Setor.ENERGIA, pais="Noruega",
        descricao="Petroleira estatal norueguesa"
    ),
    "eni": AcaoConfig(
        ticker="E", nome="Eni",
        regiao=Regiao.EUROPA, setor=Setor.ENERGIA, pais="Itália",
        descricao="Petroleira italiana"
    ),
    
    # =========================================================================
    # MATERIAIS / MINERAÇÃO
    # =========================================================================
    
    "rio_tinto": AcaoConfig(
        ticker="RIO", nome="Rio Tinto",
        regiao=Regiao.EUROPA, setor=Setor.MATERIAIS, pais="Reino Unido/Austrália",
        descricao="Mineração global"
    ),
    "bhp": AcaoConfig(
        ticker="BHP", nome="BHP Group",
        regiao=Regiao.EUROPA, setor=Setor.MATERIAIS, pais="Austrália/Reino Unido",
        descricao="Maior mineradora do mundo"
    ),
    "glencore": AcaoConfig(
        ticker="GLEN.L", nome="Glencore",
        regiao=Regiao.EUROPA, setor=Setor.MATERIAIS, pais="Suíça",
        descricao="Mineração e trading de commodities", moeda="GBP"
    ),
    "anglo_american": AcaoConfig(
        ticker="AAL.L", nome="Anglo American",
        regiao=Regiao.EUROPA, setor=Setor.MATERIAIS, pais="Reino Unido",
        descricao="Mineração diversificada", moeda="GBP"
    ),
    "arcelormittal": AcaoConfig(
        ticker="MT", nome="ArcelorMittal",
        regiao=Regiao.EUROPA, setor=Setor.MATERIAIS, pais="Luxemburgo",
        descricao="Maior siderúrgica do mundo"
    ),
    "basf": AcaoConfig(
        ticker="BAS.DE", nome="BASF",
        regiao=Regiao.EUROPA, setor=Setor.MATERIAIS, pais="Alemanha",
        descricao="Maior química do mundo", moeda="EUR"
    ),
    "linde": AcaoConfig(
        ticker="LIN", nome="Linde",
        regiao=Regiao.EUROPA, setor=Setor.MATERIAIS, pais="Irlanda/Alemanha",
        descricao="Gases industriais"
    ),
    "air_liquide": AcaoConfig(
        ticker="AI.PA", nome="Air Liquide",
        regiao=Regiao.EUROPA, setor=Setor.MATERIAIS, pais="França",
        descricao="Gases industriais", moeda="EUR"
    ),
    
    # =========================================================================
    # CONSUMO / LUXO
    # =========================================================================
    
    "lvmh": AcaoConfig(
        ticker="MC.PA", nome="LVMH",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_CICLICO, pais="França",
        descricao="Maior conglomerado de luxo do mundo", moeda="EUR"
    ),
    "hermes": AcaoConfig(
        ticker="RMS.PA", nome="Hermès",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_CICLICO, pais="França",
        descricao="Luxo ultra-premium (Birkin)", moeda="EUR"
    ),
    "kering": AcaoConfig(
        ticker="KER.PA", nome="Kering",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_CICLICO, pais="França",
        descricao="Luxo (Gucci, YSL)", moeda="EUR"
    ),
    "richemont": AcaoConfig(
        ticker="CFR.SW", nome="Richemont",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_CICLICO, pais="Suíça",
        descricao="Luxo (Cartier, Van Cleef)", moeda="CHF"
    ),
    "ferrari": AcaoConfig(
        ticker="RACE", nome="Ferrari",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_CICLICO, pais="Itália",
        descricao="Carros de luxo e esportivos"
    ),
    "adidas": AcaoConfig(
        ticker="ADS.DE", nome="Adidas",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_CICLICO, pais="Alemanha",
        descricao="Artigos esportivos", moeda="EUR"
    ),
    "inditex": AcaoConfig(
        ticker="ITX.MC", nome="Inditex (Zara)",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_CICLICO, pais="Espanha",
        descricao="Maior varejista de moda do mundo", moeda="EUR"
    ),
    
    # =========================================================================
    # CONSUMO BÁSICO
    # =========================================================================
    
    "nestle": AcaoConfig(
        ticker="NSRGY", nome="Nestlé",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_BASICO, pais="Suíça",
        descricao="Maior empresa de alimentos do mundo"
    ),
    "unilever": AcaoConfig(
        ticker="UL", nome="Unilever",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_BASICO, pais="Reino Unido/Holanda",
        descricao="Bens de consumo globais"
    ),
    "danone": AcaoConfig(
        ticker="BN.PA", nome="Danone",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_BASICO, pais="França",
        descricao="Laticínios e água", moeda="EUR"
    ),
    "diageo": AcaoConfig(
        ticker="DEO", nome="Diageo",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_BASICO, pais="Reino Unido",
        descricao="Bebidas alcoólicas premium"
    ),
    "pernod_ricard": AcaoConfig(
        ticker="RI.PA", nome="Pernod Ricard",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_BASICO, pais="França",
        descricao="Bebidas premium", moeda="EUR"
    ),
    "ab_inbev": AcaoConfig(
        ticker="BUD", nome="AB InBev",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_BASICO, pais="Bélgica",
        descricao="Maior cervejaria do mundo"
    ),
    "loreal": AcaoConfig(
        ticker="OR.PA", nome="L'Oréal",
        regiao=Regiao.EUROPA, setor=Setor.CONSUMO_BASICO, pais="França",
        descricao="Maior empresa de cosméticos", moeda="EUR"
    ),
    
    # =========================================================================
    # SAÚDE
    # =========================================================================
    
    "novartis": AcaoConfig(
        ticker="NVS", nome="Novartis",
        regiao=Regiao.EUROPA, setor=Setor.SAUDE, pais="Suíça",
        descricao="Farmacêutica global"
    ),
    "roche": AcaoConfig(
        ticker="RHHBY", nome="Roche",
        regiao=Regiao.EUROPA, setor=Setor.SAUDE, pais="Suíça",
        descricao="Farmacêutica e diagnósticos"
    ),
    "novo_nordisk": AcaoConfig(
        ticker="NVO", nome="Novo Nordisk",
        regiao=Regiao.EUROPA, setor=Setor.SAUDE, pais="Dinamarca",
        descricao="Líder em diabetes e obesidade (Ozempic)"
    ),
    "astrazeneca": AcaoConfig(
        ticker="AZN", nome="AstraZeneca",
        regiao=Regiao.EUROPA, setor=Setor.SAUDE, pais="Reino Unido",
        descricao="Farmacêutica britânica"
    ),
    "gsk": AcaoConfig(
        ticker="GSK", nome="GSK",
        regiao=Regiao.EUROPA, setor=Setor.SAUDE, pais="Reino Unido",
        descricao="Farmacêutica (ex-GlaxoSmithKline)"
    ),
    "sanofi": AcaoConfig(
        ticker="SNY", nome="Sanofi",
        regiao=Regiao.EUROPA, setor=Setor.SAUDE, pais="França",
        descricao="Farmacêutica francesa"
    ),
    
    # =========================================================================
    # INDUSTRIAL / AUTOMOTIVO
    # =========================================================================
    
    "siemens": AcaoConfig(
        ticker="SIEGY", nome="Siemens",
        regiao=Regiao.EUROPA, setor=Setor.INDUSTRIAL, pais="Alemanha",
        descricao="Conglomerado industrial"
    ),
    "airbus": AcaoConfig(
        ticker="EADSY", nome="Airbus",
        regiao=Regiao.EUROPA, setor=Setor.INDUSTRIAL, pais="França/Alemanha",
        descricao="Maior fabricante de aviões"
    ),
    "volkswagen": AcaoConfig(
        ticker="VWAGY", nome="Volkswagen",
        regiao=Regiao.EUROPA, setor=Setor.INDUSTRIAL, pais="Alemanha",
        descricao="Maior montadora da Europa"
    ),
    "mercedes": AcaoConfig(
        ticker="MBGYY", nome="Mercedes-Benz",
        regiao=Regiao.EUROPA, setor=Setor.INDUSTRIAL, pais="Alemanha",
        descricao="Carros de luxo"
    ),
    "bmw": AcaoConfig(
        ticker="BMWYY", nome="BMW",
        regiao=Regiao.EUROPA, setor=Setor.INDUSTRIAL, pais="Alemanha",
        descricao="Carros de luxo"
    ),
    "porsche": AcaoConfig(
        ticker="P911.DE", nome="Porsche AG",
        regiao=Regiao.EUROPA, setor=Setor.INDUSTRIAL, pais="Alemanha",
        descricao="Carros esportivos de luxo", moeda="EUR"
    ),
    "stellantis": AcaoConfig(
        ticker="STLA", nome="Stellantis",
        regiao=Regiao.EUROPA, setor=Setor.INDUSTRIAL, pais="Holanda",
        descricao="Fusão Fiat-PSA"
    ),
    "schneider": AcaoConfig(
        ticker="SU.PA", nome="Schneider Electric",
        regiao=Regiao.EUROPA, setor=Setor.INDUSTRIAL, pais="França",
        descricao="Automação e gestão de energia", moeda="EUR"
    ),
    "safran": AcaoConfig(
        ticker="SAFRY", nome="Safran",
        regiao=Regiao.EUROPA, setor=Setor.INDUSTRIAL, pais="França",
        descricao="Motores aeronáuticos"
    ),
    
    # =========================================================================
    # TELECOM / UTILIDADES
    # =========================================================================
    
    "vodafone": AcaoConfig(
        ticker="VOD", nome="Vodafone",
        regiao=Regiao.EUROPA, setor=Setor.TELECOM, pais="Reino Unido",
        descricao="Telecom global"
    ),
    "deutsche_telekom": AcaoConfig(
        ticker="DTE.DE", nome="Deutsche Telekom",
        regiao=Regiao.EUROPA, setor=Setor.TELECOM, pais="Alemanha",
        descricao="Telecom alemã, dona da T-Mobile", moeda="EUR"
    ),
    "telefonica": AcaoConfig(
        ticker="TEF", nome="Telefónica",
        regiao=Regiao.EUROPA, setor=Setor.TELECOM, pais="Espanha",
        descricao="Telecom espanhola"
    ),
    "enel": AcaoConfig(
        ticker="ENEL.MI", nome="Enel",
        regiao=Regiao.EUROPA, setor=Setor.UTILIDADES, pais="Itália",
        descricao="Maior utility da Europa", moeda="EUR"
    ),
    "iberdrola": AcaoConfig(
        ticker="IBE.MC", nome="Iberdrola",
        regiao=Regiao.EUROPA, setor=Setor.UTILIDADES, pais="Espanha",
        descricao="Líder em renováveis", moeda="EUR"
    ),
}


# ============================================================================
# CATÁLOGO DE AÇÕES - ÁSIA
# ============================================================================

ACOES_ASIA: Dict[str, AcaoConfig] = {
    
    # =========================================================================
    # JAPÃO
    # =========================================================================
    
    "toyota": AcaoConfig(
        ticker="TM", nome="Toyota",
        regiao=Regiao.ASIA, setor=Setor.INDUSTRIAL, pais="Japão",
        descricao="Maior montadora do mundo"
    ),
    "sony": AcaoConfig(
        ticker="SONY", nome="Sony",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Japão",
        descricao="Eletrônicos, gaming, entretenimento"
    ),
    "mitsubishi_ufj": AcaoConfig(
        ticker="MUFG", nome="Mitsubishi UFJ",
        regiao=Regiao.ASIA, setor=Setor.FINANCEIRO, pais="Japão",
        descricao="Maior banco do Japão"
    ),
    "softbank": AcaoConfig(
        ticker="SFTBY", nome="SoftBank",
        regiao=Regiao.ASIA, setor=Setor.FINANCEIRO, pais="Japão",
        descricao="Telecom e investimentos em tech"
    ),
    "keyence": AcaoConfig(
        ticker="KYCCF", nome="Keyence",
        regiao=Regiao.ASIA, setor=Setor.INDUSTRIAL, pais="Japão",
        descricao="Sensores e automação"
    ),
    "hitachi": AcaoConfig(
        ticker="HTHIY", nome="Hitachi",
        regiao=Regiao.ASIA, setor=Setor.INDUSTRIAL, pais="Japão",
        descricao="Conglomerado industrial"
    ),
    "honda": AcaoConfig(
        ticker="HMC", nome="Honda",
        regiao=Regiao.ASIA, setor=Setor.INDUSTRIAL, pais="Japão",
        descricao="Motos e carros"
    ),
    "nintendo": AcaoConfig(
        ticker="NTDOY", nome="Nintendo",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Japão",
        descricao="Videogames (Switch, Mario, Zelda)"
    ),
    "fast_retailing": AcaoConfig(
        ticker="FRCOY", nome="Fast Retailing (Uniqlo)",
        regiao=Regiao.ASIA, setor=Setor.CONSUMO_CICLICO, pais="Japão",
        descricao="Varejo de moda"
    ),
    "takeda": AcaoConfig(
        ticker="TAK", nome="Takeda",
        regiao=Regiao.ASIA, setor=Setor.SAUDE, pais="Japão",
        descricao="Maior farmacêutica japonesa"
    ),
    "shin_etsu": AcaoConfig(
        ticker="SHECY", nome="Shin-Etsu Chemical",
        regiao=Regiao.ASIA, setor=Setor.MATERIAIS, pais="Japão",
        descricao="Maior produtora de wafers de silício"
    ),
    
    # =========================================================================
    # CHINA / HONG KONG
    # =========================================================================
    
    "tencent": AcaoConfig(
        ticker="TCEHY", nome="Tencent",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="China",
        descricao="WeChat, gaming, cloud"
    ),
    "alibaba": AcaoConfig(
        ticker="BABA", nome="Alibaba",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="China",
        descricao="E-commerce e cloud"
    ),
    "byd": AcaoConfig(
        ticker="BYDDY", nome="BYD",
        regiao=Regiao.ASIA, setor=Setor.INDUSTRIAL, pais="China",
        descricao="EVs e baterias, rival da Tesla"
    ),
    "meituan": AcaoConfig(
        ticker="MPNGY", nome="Meituan",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="China",
        descricao="Delivery e serviços locais"
    ),
    "jd_com": AcaoConfig(
        ticker="JD", nome="JD.com",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="China",
        descricao="E-commerce, logística própria"
    ),
    "pinduoduo": AcaoConfig(
        ticker="PDD", nome="Pinduoduo",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="China",
        descricao="E-commerce social (Temu)"
    ),
    "baidu": AcaoConfig(
        ticker="BIDU", nome="Baidu",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="China",
        descricao="Busca e IA chinesa"
    ),
    "netease": AcaoConfig(
        ticker="NTES", nome="NetEase",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="China",
        descricao="Gaming e música"
    ),
    "xiaomi": AcaoConfig(
        ticker="XIACF", nome="Xiaomi",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="China",
        descricao="Smartphones e IoT"
    ),
    "nio": AcaoConfig(
        ticker="NIO", nome="NIO",
        regiao=Regiao.ASIA, setor=Setor.INDUSTRIAL, pais="China",
        descricao="EVs premium chineses"
    ),
    "icbc": AcaoConfig(
        ticker="IDCBY", nome="ICBC",
        regiao=Regiao.ASIA, setor=Setor.FINANCEIRO, pais="China",
        descricao="Maior banco do mundo por ativos"
    ),
    "china_construction_bank": AcaoConfig(
        ticker="CICHY", nome="China Construction Bank",
        regiao=Regiao.ASIA, setor=Setor.FINANCEIRO, pais="China",
        descricao="Big Four chinês"
    ),
    "aia": AcaoConfig(
        ticker="AAGIY", nome="AIA Group",
        regiao=Regiao.ASIA, setor=Setor.FINANCEIRO, pais="Hong Kong",
        descricao="Maior seguradora da Ásia"
    ),
    "hong_kong_exchanges": AcaoConfig(
        ticker="HKXCY", nome="Hong Kong Exchanges",
        regiao=Regiao.ASIA, setor=Setor.FINANCEIRO, pais="Hong Kong",
        descricao="Bolsa de Hong Kong"
    ),
    "kweichow_moutai": AcaoConfig(
        ticker="MOUTF", nome="Kweichow Moutai",
        regiao=Regiao.ASIA, setor=Setor.CONSUMO_BASICO, pais="China",
        descricao="Bebida alcoólica premium chinesa"
    ),
    "petrochina": AcaoConfig(
        ticker="PTR", nome="PetroChina",
        regiao=Regiao.ASIA, setor=Setor.ENERGIA, pais="China",
        descricao="Maior petroleira chinesa"
    ),
    
    # =========================================================================
    # COREIA DO SUL
    # =========================================================================
    
    "samsung": AcaoConfig(
        ticker="SSNLF", nome="Samsung Electronics",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Coreia do Sul",
        descricao="Maior fabricante de memória e smartphones"
    ),
    "sk_hynix": AcaoConfig(
        ticker="HXSCF", nome="SK Hynix",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Coreia do Sul",
        descricao="Segunda maior em memória DRAM"
    ),
    "hyundai": AcaoConfig(
        ticker="HYMTF", nome="Hyundai Motor",
        regiao=Regiao.ASIA, setor=Setor.INDUSTRIAL, pais="Coreia do Sul",
        descricao="Terceira maior montadora global"
    ),
    "lg_chem": AcaoConfig(
        ticker="LGCLF", nome="LG Chem",
        regiao=Regiao.ASIA, setor=Setor.MATERIAIS, pais="Coreia do Sul",
        descricao="Baterias para EVs"
    ),
    "posco": AcaoConfig(
        ticker="PKX", nome="POSCO",
        regiao=Regiao.ASIA, setor=Setor.MATERIAIS, pais="Coreia do Sul",
        descricao="Siderúrgica sul-coreana"
    ),
    "kakao": AcaoConfig(
        ticker="KKPCF", nome="Kakao",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Coreia do Sul",
        descricao="Internet e messaging"
    ),
    
    # =========================================================================
    # TAIWAN
    # =========================================================================
    
    "tsmc": AcaoConfig(
        ticker="TSM", nome="TSMC",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Taiwan",
        descricao="Maior foundry de chips do mundo"
    ),
    "hon_hai": AcaoConfig(
        ticker="HNHPF", nome="Hon Hai (Foxconn)",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Taiwan",
        descricao="Maior fabricante de eletrônicos"
    ),
    "mediatek": AcaoConfig(
        ticker="MDTKF", nome="MediaTek",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Taiwan",
        descricao="Chips para smartphones"
    ),
    
    # =========================================================================
    # ÍNDIA
    # =========================================================================
    
    "reliance": AcaoConfig(
        ticker="RELIANCE.NS", nome="Reliance Industries",
        regiao=Regiao.ASIA, setor=Setor.ENERGIA, pais="Índia",
        descricao="Maior empresa indiana, petróleo e telecom", moeda="INR"
    ),
    "tcs": AcaoConfig(
        ticker="TCS.NS", nome="Tata Consultancy",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Índia",
        descricao="Maior empresa de TI da Índia", moeda="INR"
    ),
    "infosys": AcaoConfig(
        ticker="INFY", nome="Infosys",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Índia",
        descricao="Serviços de TI"
    ),
    "hdfc_bank": AcaoConfig(
        ticker="HDB", nome="HDFC Bank",
        regiao=Regiao.ASIA, setor=Setor.FINANCEIRO, pais="Índia",
        descricao="Maior banco privado indiano"
    ),
    "icici_bank": AcaoConfig(
        ticker="IBN", nome="ICICI Bank",
        regiao=Regiao.ASIA, setor=Setor.FINANCEIRO, pais="Índia",
        descricao="Segundo maior banco privado"
    ),
    
    # =========================================================================
    # AUSTRÁLIA / SINGAPURA
    # =========================================================================
    
    "csl": AcaoConfig(
        ticker="CSLLY", nome="CSL Limited",
        regiao=Regiao.ASIA, setor=Setor.SAUDE, pais="Austrália",
        descricao="Biotecnologia, plasma sanguíneo"
    ),
    "commonwealth_bank": AcaoConfig(
        ticker="CMWAY", nome="Commonwealth Bank",
        regiao=Regiao.ASIA, setor=Setor.FINANCEIRO, pais="Austrália",
        descricao="Maior banco australiano"
    ),
    "dbs": AcaoConfig(
        ticker="DBSDY", nome="DBS Group",
        regiao=Regiao.ASIA, setor=Setor.FINANCEIRO, pais="Singapura",
        descricao="Maior banco de Singapura"
    ),
    "sea_limited": AcaoConfig(
        ticker="SE", nome="Sea Limited",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Singapura",
        descricao="E-commerce (Shopee) e gaming (Garena)"
    ),
    "grab": AcaoConfig(
        ticker="GRAB", nome="Grab Holdings",
        regiao=Regiao.ASIA, setor=Setor.TECNOLOGIA, pais="Singapura",
        descricao="Super app do sudeste asiático"
    ),
}


# ============================================================================
# CONSOLIDAÇÃO DO CATÁLOGO
# ============================================================================

CATALOGO_ACOES: Dict[str, AcaoConfig] = {
    **ACOES_BRASIL,
    **ACOES_EUA,
    **ACOES_EUROPA,
    **ACOES_ASIA,
}


# ============================================================================
# CLASSE PRINCIPAL DE EXTRAÇÃO
# ============================================================================

class GlobalStocksExtractor:
    """
    Extrator de dados de ações globais.
    
    Cobertura:
    - Brasil: ~75 ações (Ibovespa blue chips)
    - EUA: ~70 ações (S&P 500 principais)
    - Europa: ~60 ações (Stoxx 600, DAX, CAC, FTSE)
    - Ásia: ~50 ações (Japão, China, Coreia, Taiwan, Índia)
    """
    
    def __init__(self):
        """Inicializa o extrator."""
        self.catalogo = CATALOGO_ACOES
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
    
    def listar_regioes(self) -> List[str]:
        """Lista regiões disponíveis."""
        return [r.value for r in Regiao]
    
    def listar_setores(self) -> List[str]:
        """Lista setores disponíveis."""
        return [s.value for s in Setor]
    
    def listar_por_regiao(self, regiao: Union[str, Regiao]) -> List[str]:
        """Lista ações de uma região."""
        if isinstance(regiao, str):
            regiao = Regiao(regiao)
        return [k for k, v in self.catalogo.items() if v.regiao == regiao]
    
    def listar_por_setor(self, setor: Union[str, Setor]) -> List[str]:
        """Lista ações de um setor."""
        if isinstance(setor, str):
            setor = Setor(setor)
        return [k for k, v in self.catalogo.items() if v.setor == setor]
    
    def listar_por_pais(self, pais: str) -> List[str]:
        """Lista ações de um país."""
        return [k for k, v in self.catalogo.items() if v.pais.lower() == pais.lower()]
    
    def obter_info(self, acao_id: str) -> Optional[AcaoConfig]:
        """Retorna configuração de uma ação."""
        return self.catalogo.get(acao_id)
    
    def buscar(self, termo: str) -> List[str]:
        """Busca ações por nome ou ticker."""
        termo = termo.lower()
        return [
            k for k, v in self.catalogo.items()
            if termo in k.lower() 
            or termo in v.nome.lower()
            or termo in v.ticker.lower()
        ]
    
    # -------------------------------------------------------------------------
    # Métodos de Extração
    # -------------------------------------------------------------------------
    
    def extrair_acao(
        self,
        acao_id: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Extrai dados históricos de uma ação.
        
        Args:
            acao_id: Identificador da ação
            start_date: Data inicial (YYYY-MM-DD)
            end_date: Data final (YYYY-MM-DD)
            use_cache: Usar cache em memória
            
        Returns:
            DataFrame com preços de fechamento
        """
        if acao_id not in self.catalogo:
            raise ValueError(f"Ação '{acao_id}' não encontrada")
        
        config = self.catalogo[acao_id]
        
        cache_key = f"{acao_id}_{start_date}_{end_date}"
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]
        
        if end_date is None:
            end_date = datetime.now().strftime("%Y-%m-%d")
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
        
        yf = self._get_yfinance()
        
        try:
            ticker = yf.Ticker(config.ticker)
            df = ticker.history(start=start_date, end=end_date)
            
            if df.empty:
                warnings.warn(f"Sem dados para {acao_id} ({config.ticker})")
                return pd.DataFrame()
            
            df = df[['Close']]
            df = self._normalizar_datas(df)
            #df.columns = [acao_id]
            df.columns = [config.ticker]
            
            if use_cache:
                self._cache[cache_key] = df
            
            return df
            
        except Exception as e:
            warnings.warn(f"Erro ao extrair {acao_id}: {e}")
            return pd.DataFrame()
    
    def _normalizar_datas(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normaliza datas: remove timezone, duplicatas, filtra dias úteis."""
        if df.empty:
            return df
        
        df = df.copy()
        
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        
        df.index = pd.to_datetime(df.index).normalize()
        df = df[~df.index.duplicated(keep='last')]
        df = df[df.index.dayofweek < 5]  # Apenas dias úteis
        df = df.sort_index()
        df.index.name = 'date'
        
        return df
    
    def extrair_multiplas(
        self,
        acoes: List[str],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai múltiplas ações em paralelo."""
        resultados = {}
        
        def extrair_uma(acao):
            try:
                df = self.extrair_acao(acao, start_date, end_date)
                if not df.empty:
                    return acao, df
            except:
                pass
            return acao, None
        
        with ThreadPoolExecutor(max_workers=10) as executor:
            futures = {executor.submit(extrair_uma, a): a for a in acoes}
            
            for i, future in enumerate(as_completed(futures)):
                acao = futures[future]
                try:
                    acao_id, df = future.result()
                    if df is not None:
                        resultados[acao_id] = df
                        if verbose:
                            print(f"  [{i+1}/{len(acoes)}] {acao_id}: OK")
                    else:
                        if verbose:
                            print(f"  [{i+1}/{len(acoes)}] {acao_id}: SEM DADOS")
                except Exception as e:
                    if verbose:
                        print(f"  [{i+1}/{len(acoes)}] {acao}: ERRO")
        
        if not resultados:
            return pd.DataFrame()
        
        dfs = [resultados[a] for a in acoes if a in resultados]
        df = pd.concat(dfs, axis=1)
        
        # Normalização final
        df = df.groupby(df.index).last()
        df = df[df.index.dayofweek < 5]
        df = df.sort_index()
        df.index.name = 'date'
        
        return df
    
    # -------------------------------------------------------------------------
    # Métodos por Região
    # -------------------------------------------------------------------------
    
    def extrair_brasil(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai todas as ações brasileiras."""
        acoes = self.listar_por_regiao(Regiao.BRASIL)
        if verbose:
            print(f"Extraindo {len(acoes)} ações do Brasil...")
        return self.extrair_multiplas(acoes, start_date, end_date, verbose)
    
    def extrair_eua(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai todas as ações americanas."""
        acoes = self.listar_por_regiao(Regiao.EUA)
        if verbose:
            print(f"Extraindo {len(acoes)} ações dos EUA...")
        return self.extrair_multiplas(acoes, start_date, end_date, verbose)
    
    def extrair_europa(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai todas as ações europeias."""
        acoes = self.listar_por_regiao(Regiao.EUROPA)
        if verbose:
            print(f"Extraindo {len(acoes)} ações da Europa...")
        return self.extrair_multiplas(acoes, start_date, end_date, verbose)
    
    def extrair_asia(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai todas as ações asiáticas."""
        acoes = self.listar_por_regiao(Regiao.ASIA)
        if verbose:
            print(f"Extraindo {len(acoes)} ações da Ásia...")
        return self.extrair_multiplas(acoes, start_date, end_date, verbose)
    
    def extrair_todas(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai todas as ações do catálogo."""
        acoes = list(self.catalogo.keys())
        if verbose:
            print(f"Extraindo {len(acoes)} ações globais...")
        return self.extrair_multiplas(acoes, start_date, end_date, verbose)
    
    # -------------------------------------------------------------------------
    # Métodos por Setor
    # -------------------------------------------------------------------------
    
    def extrair_por_setor(
        self,
        setor: Union[str, Setor],
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai ações de um setor específico."""
        acoes = self.listar_por_setor(setor)
        if verbose:
            s = setor.value if isinstance(setor, Setor) else setor
            print(f"Extraindo {len(acoes)} ações do setor {s}...")
        return self.extrair_multiplas(acoes, start_date, end_date, verbose)
    
    def extrair_financeiro_global(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai setor financeiro global."""
        return self.extrair_por_setor(Setor.FINANCEIRO, start_date, end_date, verbose)
    
    def extrair_tech_global(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai setor de tecnologia global."""
        return self.extrair_por_setor(Setor.TECNOLOGIA, start_date, end_date, verbose)
    
    def extrair_energia_global(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """Extrai setor de energia global."""
        return self.extrair_por_setor(Setor.ENERGIA, start_date, end_date, verbose)
    
    # -------------------------------------------------------------------------
    # Utilitários
    # -------------------------------------------------------------------------
    
    def gerar_resumo(self) -> pd.DataFrame:
        """Gera DataFrame resumindo o catálogo."""
        registros = []
        for acao_id, config in self.catalogo.items():
            registros.append({
                'acao_id': acao_id,
                'nome': config.nome,
                'ticker': config.ticker,
                'regiao': config.regiao.value,
                'pais': config.pais,
                'setor': config.setor.value,
                'moeda': config.moeda,
                'descricao': config.descricao
            })
        
        df = pd.DataFrame(registros)
        df = df.sort_values(['regiao', 'setor', 'acao_id'])
        return df.reset_index(drop=True)
    
    def limpar_cache(self):
        """Limpa cache de dados."""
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
    initial_date= "2022-01-01"
    path = "/home/lisan/Modelos/neural_macro_model/datasets/"
    extractor = GlobalStocksExtractor()
    
    print("="*70)
    print("CATÁLOGO DE AÇÕES GLOBAIS")
    print("="*70)
    
    catalogo = extractor.gerar_resumo()
    
    print("\nDistribuição por Região:")
    print("-"*40)
    for regiao in Regiao:
        n = (catalogo['regiao'] == regiao.value).sum()
        print(f"  {regiao.value.upper():10} : {n:3} ações")
    
    print(f"\n  {'TOTAL':10} : {len(catalogo):3} ações")
    
    print("\nDistribuição por Setor:")
    print("-"*40)
    for setor in Setor:
        n = (catalogo['setor'] == setor.value).sum()
        if n > 0:
            print(f"  {setor.value:20} : {n:3} ações")
    
    print("\n" + "="*70)
    print("EXEMPLOS DE USO")
    print("="*70)
    print("""
    # Instalar:
    pip install yfinance
    
    # Criar extrator:
    extractor = GlobalStocksExtractor()
    
    # Por região:
    df_brasil = extractor.extrair_brasil(start_date='2024-01-01')
    df_eua = extractor.extrair_eua(start_date='2024-01-01')
    df_europa = extractor.extrair_europa(start_date='2024-01-01')
    df_asia = extractor.extrair_asia(start_date='2024-01-01')
    
    # Por setor (global):
    df_financeiro = extractor.extrair_financeiro_global(start_date='2024-01-01')
    df_tech = extractor.extrair_tech_global(start_date='2024-01-01')
    df_energia = extractor.extrair_energia_global(start_date='2024-01-01')
    
    # Todas as ações:
    df_todas = extractor.extrair_todas(start_date='2024-01-01')
    """)

df_portfolio = extractor.extrair_todas(start_date=initial_date)
# Calcular retornos e volatilidade
df_retornos_portfolio = calcular_retornos(df_portfolio, tipo='log')
df_vol_portfolio = calcular_volatilidade_rolling(df_portfolio, janela=21)

# Salvando dados
savepathdf=path+"dataset_portfolio"
salvar_dados(df_portfolio, savepathdf)
savepath_retornos=path+"dataset_retornos_portfolio"
salvar_dados(df_retornos_portfolio, savepath_retornos)
savepath_vol =path+"dataset_vol_portfolio"
salvar_dados(df_vol_portfolio, savepath_vol)