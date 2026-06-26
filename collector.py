"""
Módulo de Carregamento de Variáveis Macroeconômicas Brasileiras
================================================================

Organiza e carrega séries temporais macroeconômicas agrupadas por latência
de publicação (tempo entre o período de referência e a disponibilização do dado).

Fontes:
- BCB/SGS: Sistema Gerenciador de Séries Temporais do Banco Central
- IBGE/SIDRA: Sistema IBGE de Recuperação Automática
- FOCUS: Expectativas de mercado coletadas pelo BCB

Autor: Modelo de Conjuntura Macroeconômica
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum
from datetime import datetime, timedelta
import warnings

# ============================================================================
# CONFIGURAÇÃO DAS SÉRIES POR LATÊNCIA
# ============================================================================

class Latencia(Enum):
    """Classificação por tempo de defasagem na publicação."""
    TEMPO_REAL = "tempo_real"      # D+0 a D+1 (diário)
    MUITO_BAIXA = "muito_baixa"    # D+1 a D+7 (semanal)
    BAIXA = "baixa"                # D+15 a D+30 (quinzenal/mensal rápido)
    MEDIA = "media"                # D+30 a D+45 (mensal padrão)
    ALTA = "alta"                  # D+45 a D+60 (mensal tardio)
    MUITO_ALTA = "muito_alta"      # D+60+ (trimestral)


@dataclass
class SerieConfig:
    """Configuração de uma série temporal."""
    codigo: str
    nome: str
    fonte: str
    frequencia: str
    latencia: Latencia
    unidade: str
    categoria: str
    descricao: str = ""
    transformacao: Optional[str] = None  # 'yoy', 'mom', 'diff', 'log'


# ============================================================================
# CATÁLOGO DE SÉRIES MACROECONÔMICAS
# ============================================================================

CATALOGO_SERIES: Dict[str, SerieConfig] = {
    
    # -------------------------------------------------------------------------
    # TEMPO REAL (D+0 a D+1) - Dados de mercado e alta frequência
    # -------------------------------------------------------------------------
    
    # Taxa de Câmbio
    "ptax_venda": SerieConfig(
        codigo="1", fonte="bcb", nome="PTAX Venda",
        frequencia="D", latencia=Latencia.TEMPO_REAL,
        unidade="BRL/USD", categoria="setor_externo",
        descricao="Taxa de câmbio - Livre - Dólar americano (venda)"
    ),
    "ptax_compra": SerieConfig(
        codigo="10813", fonte="bcb", nome="PTAX Compra",
        frequencia="D", latencia=Latencia.TEMPO_REAL,
        unidade="BRL/USD", categoria="setor_externo"
    ),
    
    # Taxas de Juros de Mercado
    "selic_diaria": SerieConfig(
        codigo="11", fonte="bcb", nome="Selic Diária",
        frequencia="D", latencia=Latencia.TEMPO_REAL,
        unidade="% a.a.", categoria="politica_monetaria",
        descricao="Taxa de juros - Selic acumulada no mês anualizada"
    ),
    "cdi_diario": SerieConfig(
        codigo="12", fonte="bcb", nome="CDI Diário",
        frequencia="D", latencia=Latencia.TEMPO_REAL,
        unidade="% a.a.", categoria="politica_monetaria"
    ),
    "di_pre_360": SerieConfig(
        codigo="7811", fonte="bcb", nome="Swap DI x Pré 360",
        frequencia="D", latencia=Latencia.TEMPO_REAL,
        unidade="% a.a.", categoria="politica_monetaria",
        descricao="Taxa referencial - swaps - DI pré-fixada - 360 dias"
    ),
    
    # Reservas Internacionais
    "reservas_internacionais": SerieConfig(
        codigo="13621", fonte="bcb", nome="Reservas Internacionais",
        frequencia="D", latencia=Latencia.TEMPO_REAL,
        unidade="USD milhões", categoria="setor_externo",
        descricao="Reservas internacionais - Conceito liquidez"
    ),
    
    # -------------------------------------------------------------------------
    # MUITO BAIXA (D+1 a D+7) - Expectativas FOCUS e dados semanais
    # -------------------------------------------------------------------------
    
    # FOCUS - Expectativas de Mercado (publicação semanal às segundas)
    "focus_ipca_12m": SerieConfig(
        codigo="13522", fonte="bcb", nome="FOCUS IPCA 12 meses",
        frequencia="W", latencia=Latencia.MUITO_BAIXA,
        unidade="% a.a.", categoria="expectativas",
        descricao="Expectativa IPCA - próximos 12 meses"
    ),
    "focus_ipca_ano": SerieConfig(
        codigo="13521", fonte="bcb", nome="FOCUS IPCA Ano",
        frequencia="W", latencia=Latencia.MUITO_BAIXA,
        unidade="% a.a.", categoria="expectativas"
    ),
    "focus_selic_ano": SerieConfig(
        codigo="13523", fonte="bcb", nome="FOCUS Selic Fim Ano",
        frequencia="W", latencia=Latencia.MUITO_BAIXA,
        unidade="% a.a.", categoria="expectativas"
    ),
    "focus_pib_ano": SerieConfig(
        codigo="13524", fonte="bcb", nome="FOCUS PIB Ano",
        frequencia="W", latencia=Latencia.MUITO_BAIXA,
        unidade="% a.a.", categoria="expectativas"
    ),
    "focus_cambio_ano": SerieConfig(
        codigo="13525", fonte="bcb", nome="FOCUS Câmbio Fim Ano",
        frequencia="W", latencia=Latencia.MUITO_BAIXA,
        unidade="BRL/USD", categoria="expectativas"
    ),
    
    # -------------------------------------------------------------------------
    # BAIXA (D+15 a D+30) - Indicadores mensais rápidos
    # -------------------------------------------------------------------------
    
    # Inflação - Prévia
    "ipca15": SerieConfig(
        codigo="7478", fonte="bcb", nome="IPCA-15",
        frequencia="M", latencia=Latencia.BAIXA,
        unidade="% m/m", categoria="inflacao",
        descricao="IPCA-15 - Variação mensal"
    ),
    "ipca15_acum12m": SerieConfig(
        codigo="7479", fonte="bcb", nome="IPCA-15 Acum 12m",
        frequencia="M", latencia=Latencia.BAIXA,
        unidade="% a.a.", categoria="inflacao"
    ),
    
    # IGP
    "igpm_mensal": SerieConfig(
        codigo="189", fonte="bcb", nome="IGP-M Mensal",
        frequencia="M", latencia=Latencia.BAIXA,
        unidade="% m/m", categoria="inflacao"
    ),
    "igpdi_mensal": SerieConfig(
        codigo="190", fonte="bcb", nome="IGP-DI Mensal",
        frequencia="M", latencia=Latencia.BAIXA,
        unidade="% m/m", categoria="inflacao"
    ),
    
    # Balança Comercial (divulgação na primeira semana)
    "balanca_comercial": SerieConfig(
        codigo="22707", fonte="bcb", nome="Balança Comercial",
        frequencia="M", latencia=Latencia.BAIXA,
        unidade="USD milhões", categoria="setor_externo"
    ),
    "exportacoes": SerieConfig(
        codigo="22706", fonte="bcb", nome="Exportações FOB",
        frequencia="M", latencia=Latencia.BAIXA,
        unidade="USD milhões", categoria="setor_externo"
    ),
    "importacoes": SerieConfig(
        codigo="22705", fonte="bcb", nome="Importações FOB",
        frequencia="M", latencia=Latencia.BAIXA,
        unidade="USD milhões", categoria="setor_externo"
    ),
    
    # CAGED (novo)
    "caged_saldo": SerieConfig(
        codigo="28763", fonte="bcb", nome="CAGED Saldo",
        frequencia="M", latencia=Latencia.BAIXA,
        unidade="empregos", categoria="mercado_trabalho",
        descricao="Saldo de empregos formais - Novo CAGED"
    ),
    
    # -------------------------------------------------------------------------
    # MÉDIA (D+30 a D+45) - Indicadores mensais padrão
    # -------------------------------------------------------------------------
    
    # IPCA Cheio
    "ipca_mensal": SerieConfig(
        codigo="433", fonte="bcb", nome="IPCA Mensal",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="% m/m", categoria="inflacao"
    ),
    "ipca_acum12m": SerieConfig(
        codigo="13522", fonte="bcb", nome="IPCA Acum 12m",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="% a.a.", categoria="inflacao"
    ),
    
    # Núcleos de Inflação
    "ipca_nucleo_ex0": SerieConfig(
        codigo="11427", fonte="bcb", nome="IPCA Núcleo EX0",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="% m/m", categoria="inflacao",
        descricao="IPCA - Núcleo por exclusão - EX0"
    ),
    "ipca_nucleo_ex3": SerieConfig(
        codigo="27839", fonte="bcb", nome="IPCA Núcleo EX3",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="% m/m", categoria="inflacao"
    ),
    "ipca_nucleo_ms": SerieConfig(
        codigo="4466", fonte="bcb", nome="IPCA Núcleo Médias Aparadas",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="% m/m", categoria="inflacao"
    ),
    "ipca_nucleo_dp": SerieConfig(
        codigo="16122", fonte="bcb", nome="IPCA Núcleo Dupla Ponderação",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="% m/m", categoria="inflacao"
    ),
    
    # IPCA por Grupos
    "ipca_livres": SerieConfig(
        codigo="11428", fonte="bcb", nome="IPCA Preços Livres",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="% m/m", categoria="inflacao"
    ),
    "ipca_administrados": SerieConfig(
        codigo="4449", fonte="bcb", nome="IPCA Administrados",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="% m/m", categoria="inflacao"
    ),
    "ipca_servicos": SerieConfig(
        codigo="10844", fonte="bcb", nome="IPCA Serviços",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="% m/m", categoria="inflacao"
    ),
    "ipca_bens_industriais": SerieConfig(
        codigo="27864", fonte="bcb", nome="IPCA Bens Industriais",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="% m/m", categoria="inflacao"
    ),
    "ipca_alimentacao": SerieConfig(
        codigo="27863", fonte="bcb", nome="IPCA Alimentação no Domicílio",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="% m/m", categoria="inflacao"
    ),
    
    # Difusão Inflacionária
    "ipca_difusao": SerieConfig(
        codigo="21379", fonte="bcb", nome="IPCA Difusão",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="%", categoria="inflacao",
        descricao="Índice de difusão do IPCA"
    ),
    
    # IBC-Br (Proxy mensal do PIB)
    "ibc_br": SerieConfig(
        codigo="24364", fonte="bcb", nome="IBC-Br",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="índice", categoria="atividade",
        descricao="Índice de Atividade Econômica do Banco Central"
    ),
    "ibc_br_sa": SerieConfig(
        codigo="24363", fonte="bcb", nome="IBC-Br Dessazonalizado",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="índice", categoria="atividade"
    ),
    
    # Produção Industrial
    "producao_industrial": SerieConfig(
        codigo="21859", fonte="bcb", nome="Produção Industrial",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="índice", categoria="atividade",
        descricao="Produção industrial - indústria geral"
    ),
    "producao_industrial_sa": SerieConfig(
        codigo="28503", fonte="bcb", nome="Produção Industrial SA",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="índice", categoria="atividade"
    ),
    
    # Vendas no Varejo
    "vendas_varejo": SerieConfig(
        codigo="1455", fonte="bcb", nome="Vendas Varejo",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="índice", categoria="atividade"
    ),
    "vendas_varejo_ampliado": SerieConfig(
        codigo="1474", fonte="bcb", nome="Vendas Varejo Ampliado",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="índice", categoria="atividade"
    ),
    
    # Setor de Serviços
    "pms_volume": SerieConfig(
        codigo="23982", fonte="bcb", nome="PMS Volume de Serviços",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="índice", categoria="atividade"
    ),
    
    # Crédito
    "credito_total": SerieConfig(
        codigo="20539", fonte="bcb", nome="Crédito Total",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="BRL milhões", categoria="credito"
    ),
    "credito_pf": SerieConfig(
        codigo="20540", fonte="bcb", nome="Crédito Pessoa Física",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="BRL milhões", categoria="credito"
    ),
    "credito_pj": SerieConfig(
        codigo="20541", fonte="bcb", nome="Crédito Pessoa Jurídica",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="BRL milhões", categoria="credito"
    ),
    "spread_bancario_total": SerieConfig(
        codigo="20783", fonte="bcb", nome="Spread Bancário Total",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="p.p.", categoria="credito"
    ),
    "inadimplencia_total": SerieConfig(
        codigo="21082", fonte="bcb", nome="Inadimplência Total",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="%", categoria="credito"
    ),
    
    # Agregados Monetários
    "m1": SerieConfig(
        codigo="27788", fonte="bcb", nome="M1",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="BRL milhões", categoria="politica_monetaria"
    ),
    "m2": SerieConfig(
        codigo="27810", fonte="bcb", nome="M2",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="BRL milhões", categoria="politica_monetaria"
    ),
    "m3": SerieConfig(
        codigo="27813", fonte="bcb", nome="M3",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="BRL milhões", categoria="politica_monetaria"
    ),
    "m4": SerieConfig(
        codigo="27815", fonte="bcb", nome="M4",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="BRL milhões", categoria="politica_monetaria"
    ),
    
    # Confiança e Expectativas
    "icc_fecomercio": SerieConfig(
        codigo="4393", fonte="bcb", nome="ICC Fecomércio",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="índice", categoria="confianca",
        descricao="Índice de Confiança do Consumidor"
    ),
    
    # Utilização da Capacidade
    "nuci": SerieConfig(
        codigo="24352", fonte="bcb", nome="NUCI",
        frequencia="M", latencia=Latencia.MEDIA,
        unidade="%", categoria="atividade",
        descricao="Nível de Utilização da Capacidade Instalada"
    ),
    
    # -------------------------------------------------------------------------
    # ALTA (D+45 a D+60) - Indicadores mensais com maior defasagem
    # -------------------------------------------------------------------------
    
    # Setor Externo
    "transacoes_correntes": SerieConfig(
        codigo="22701", fonte="bcb", nome="Transações Correntes",
        frequencia="M", latencia=Latencia.ALTA,
        unidade="USD milhões", categoria="setor_externo"
    ),
    "ide": SerieConfig(
        codigo="22704", fonte="bcb", nome="Investimento Direto no País",
        frequencia="M", latencia=Latencia.ALTA,
        unidade="USD milhões", categoria="setor_externo"
    ),
    "termos_troca": SerieConfig(
        codigo="11752", fonte="bcb", nome="Termos de Troca",
        frequencia="M", latencia=Latencia.ALTA,
        unidade="índice", categoria="setor_externo"
    ),
    "taxa_cambio_real": SerieConfig(
        codigo="11752", fonte="bcb", nome="Taxa de Câmbio Real Efetiva",
        frequencia="M", latencia=Latencia.ALTA,
        unidade="índice", categoria="setor_externo"
    ),
    
    # Fiscal
    "resultado_primario": SerieConfig(
        codigo="5793", fonte="bcb", nome="Resultado Primário",
        frequencia="M", latencia=Latencia.ALTA,
        unidade="BRL milhões", categoria="fiscal",
        descricao="Resultado primário do setor público consolidado"
    ),
    "divida_liquida_pib": SerieConfig(
        codigo="4513", fonte="bcb", nome="Dívida Líquida/PIB",
        frequencia="M", latencia=Latencia.ALTA,
        unidade="% PIB", categoria="fiscal"
    ),
    "divida_bruta_pib": SerieConfig(
        codigo="13762", fonte="bcb", nome="Dívida Bruta/PIB",
        frequencia="M", latencia=Latencia.ALTA,
        unidade="% PIB", categoria="fiscal"
    ),
    
    # Arrecadação
    "arrecadacao_federal": SerieConfig(
        codigo="7620", fonte="bcb", nome="Arrecadação Federal",
        frequencia="M", latencia=Latencia.ALTA,
        unidade="BRL milhões", categoria="fiscal"
    ),
    "populacao_ocupada": SerieConfig(
        codigo="24379", fonte="bcb", nome="População Ocupada",
        frequencia="M", latencia=Latencia.MUITO_ALTA,
        unidade="milhares", categoria="mercado_trabalho"
    ),
    "rendimento_medio": SerieConfig(
        codigo="24382", fonte="bcb", nome="Rendimento Medio",
        frequencia="M", latencia=Latencia.MUITO_ALTA,
        unidade="BRL", categoria="mercado_trabalho"
    ),
    "rendimento_formal": SerieConfig(
        codigo="24383", fonte="bcb", nome="Rendimento Com Carteira",
        frequencia="M", latencia=Latencia.MUITO_ALTA,
        unidade="BRL", categoria="mercado_trabalho"
    ),
    "rendimento_informal": SerieConfig(
        codigo="24384", fonte="bcb", nome="Rendimento Sem Carteira",
        frequencia="M", latencia=Latencia.MUITO_ALTA,
        unidade="BRL", categoria="mercado_trabalho"
    ),
    "rendimento_privado": SerieConfig(
        codigo="24385", fonte="bcb", nome="Rendimento Setor Privado",
        frequencia="M", latencia=Latencia.MUITO_ALTA,
        unidade="BRL", categoria="mercado_trabalho"
    ),
    "rendimento_publico": SerieConfig(
        codigo="24386", fonte="bcb", nome="Rendimento Setor Publico",
        frequencia="M", latencia=Latencia.MUITO_ALTA,
        unidade="BRL", categoria="mercado_trabalho"
    ),
    "rendimento_conta_propria": SerieConfig(
        codigo="24387", fonte="bcb", nome="Rendimento Empregados Conta Propria",
        frequencia="M", latencia=Latencia.MUITO_ALTA,
        unidade="BRL", categoria="mercado_trabalho"
    ),
    "rendimento_empregadores": SerieConfig(
        codigo="24388", fonte="bcb", nome="Rendimento Empregadores",
        frequencia="M", latencia=Latencia.MUITO_ALTA,
        unidade="BRL", categoria="mercado_trabalho"
    ),
    #------------------------------------------------------------------------
    # MUITO ALTA (D+60+) - Indicadores trimestrais
    # -------------------------------------------------------------------------
    
    # PIB e Componentes
    "pib_real": SerieConfig(
        codigo="22099", fonte="bcb", nome="PIB Real",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="índice", categoria="atividade",
        descricao="PIB real - índice encadeado dessazonalizado"
    ),
    "pib_yoy": SerieConfig(
        codigo="22109", fonte="bcb", nome="PIB Var. Anual",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="% a.a.", categoria="atividade"
    ),
    "consumo_familias": SerieConfig(
        codigo="22100", fonte="bcb", nome="Consumo das Famílias",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="índice", categoria="atividade"
    ),
    "fbcf": SerieConfig(
        codigo="22102", fonte="bcb", nome="FBCF",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="índice", categoria="atividade",
        descricao="Formação Bruta de Capital Fixo"
    ),
    "consumo_governo": SerieConfig(
        codigo="22101", fonte="bcb", nome="Consumo do Governo",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="índice", categoria="atividade"
    ),
    "exportacoes_pib": SerieConfig(
        codigo="22103", fonte="bcb", nome="Exportações (PIB)",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="índice", categoria="atividade"
    ),
    "importacoes_pib": SerieConfig(
        codigo="22104", fonte="bcb", nome="Importações (PIB)",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="índice", categoria="atividade"
    ),
    
    # PIB Setorial
    "pib_agropecuaria": SerieConfig(
        codigo="22105", fonte="bcb", nome="PIB Agropecuária",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="índice", categoria="atividade"
    ),
    "pib_industria": SerieConfig(
        codigo="22106", fonte="bcb", nome="PIB Indústria",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="índice", categoria="atividade"
    ),
    "pib_servicos": SerieConfig(
        codigo="22107", fonte="bcb", nome="PIB Serviços",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="índice", categoria="atividade"
    ),
    
    # Mercado de Trabalho - PNAD
    "taxa_desemprego": SerieConfig(
        codigo="24369", fonte="bcb", nome="Taxa de Desemprego",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="%", categoria="mercado_trabalho",
        descricao="Taxa de desocupação - PNAD Contínua"
    ),
    "rendimento_medio": SerieConfig(
        codigo="24382", fonte="bcb", nome="Rendimento Médio Real",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="BRL", categoria="mercado_trabalho"
    ),
    "massa_salarial": SerieConfig(
        codigo="28544", fonte="bcb", nome="Massa Salarial Real",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="BRL milhões", categoria="mercado_trabalho"
    ),
    "taxa_participacao": SerieConfig(
        codigo="28543", fonte="bcb", nome="Taxa de Participação",
        frequencia="Q", latencia=Latencia.MUITO_ALTA,
        unidade="%", categoria="mercado_trabalho"
    ),
}

# ============================================================================
# SÉRIES EXTERNAS (para contexto global)
# ============================================================================

SERIES_EXTERNAS: Dict[str, SerieConfig] = {
    # Fed Funds (via BCB)
    "fed_funds": SerieConfig(
        codigo="3865", fonte="bcb", nome="Fed Funds Rate",
        frequencia="D", latencia=Latencia.TEMPO_REAL,
        unidade="% a.a.", categoria="global"
    ),
    # Petróleo (Brent via BCB quando disponível)
    "petroleo_brent": SerieConfig(
        codigo="21272", fonte="bcb", nome="Petróleo Brent",
        frequencia="M", latencia=Latencia.BAIXA,
        unidade="USD/barril", categoria="commodities"
    ),
}


# ============================================================================
# CLASSE PRINCIPAL DE CARREGAMENTO
# ============================================================================

class MacroDataLoader:
    """
    Carregador de dados macroeconômicos brasileiros.
    
    Agrupa séries por latência de publicação para facilitar
    análises de nowcasting e conjuntura.
    """
    
    def __init__(self, start_date: str = "2017-01-02"):
        """
        Inicializa o loader.
        
        Args:
            start_date: Data inicial para carregamento (formato YYYY-MM-DD)
        """
        self.start_date = start_date
        self.catalogo = CATALOGO_SERIES
        self.series_externas = SERIES_EXTERNAS
        self._cache: Dict[str, pd.DataFrame] = {}
        self._bcb_api = None
        
    def _get_bcb_api(self):
        """Lazy loading da API do BCB."""
        if self._bcb_api is None:
            try:
                from bcb import sgs
                self._bcb_api = sgs
            except ImportError:
                raise ImportError(
                    "Biblioteca 'python-bcb' não instalada. "
                    "Execute: pip install python-bcb"
                )
        return self._bcb_api
    
    def listar_series_por_latencia(self, latencia: Latencia) -> List[str]:
        """
        Lista todas as séries de uma determinada latência.
        
        Args:
            latencia: Nível de latência desejado
            
        Returns:
            Lista de identificadores das séries
        """
        return [
            key for key, config in self.catalogo.items()
            if config.latencia == latencia
        ]
    
    def listar_series_por_categoria(self, categoria: str) -> List[str]:
        """
        Lista todas as séries de uma determinada categoria.
        
        Args:
            categoria: Nome da categoria (atividade, inflacao, etc.)
            
        Returns:
            Lista de identificadores das séries
        """
        return [
            key for key, config in self.catalogo.items()
            if config.categoria == categoria
        ]
    
    def obter_info_serie(self, serie_id: str) -> Optional[SerieConfig]:
        """Retorna configuração de uma série específica."""
        return self.catalogo.get(serie_id)
    
    def carregar_serie(
        self, 
        serie_id: str, 
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        use_cache: bool = True
    ) -> pd.DataFrame:
        """
        Carrega uma série temporal específica.
        
        Args:
            serie_id: Identificador da série no catálogo
            start_date: Data inicial (opcional)
            end_date: Data final (opcional)
            use_cache: Se True, usa cache em memória
            
        Returns:
            DataFrame com a série temporal
        """
        if serie_id not in self.catalogo:
            raise ValueError(f"Série '{serie_id}' não encontrada no catálogo")
        
        cache_key = f"{serie_id}_{start_date}_{end_date}"
        if use_cache and cache_key in self._cache:
            return self._cache[cache_key]
        
        config = self.catalogo[serie_id]
        start = start_date or self.start_date
        
        if config.fonte == "bcb":
            df = self._carregar_bcb(config.codigo, start, end_date)
            df.columns = [serie_id]
        else:
            raise NotImplementedError(f"Fonte '{config.fonte}' não implementada")
        
        if use_cache:
            self._cache[cache_key] = df
            
        return df
    
    def _carregar_bcb(
        self, 
        codigo: str, 
        start_date: str, 
        end_date: Optional[str]
    ) -> pd.DataFrame:
        """Carrega série do SGS/BCB."""
        sgs = self._get_bcb_api()
        
        try:
            df = sgs.get(
                codes={codigo: codigo},
                start=start_date,
                end=end_date
            )
            return df
        except Exception as e:
            warnings.warn(f"Erro ao carregar série BCB {codigo}: {e}")
            return pd.DataFrame()
    
    def carregar_por_latencia(
        self, 
        latencia: Latencia,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Carrega todas as séries de uma determinada latência.
        
        Args:
            latencia: Nível de latência
            start_date: Data inicial
            end_date: Data final
            verbose: Se True, mostra progresso
            
        Returns:
            DataFrame com todas as séries concatenadas
        """
        series_ids = self.listar_series_por_latencia(latencia)
        
        if verbose:
            print(f"Carregando {len(series_ids)} séries de latência {latencia.value}...")
        
        dfs = []
        for i, serie_id in enumerate(series_ids):
            try:
                df = self.carregar_serie(serie_id, start_date, end_date)
                dfs.append(df)
                if verbose:
                    print(f"  [{i+1}/{len(series_ids)}] {serie_id}: OK")
            except Exception as e:
                if verbose:
                    print(f"  [{i+1}/{len(series_ids)}] {serie_id}: ERRO - {e}")
        
        if not dfs:
            return pd.DataFrame()
        
        return pd.concat(dfs, axis=1)
    
    def carregar_por_categoria(
        self,
        categoria: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        verbose: bool = True
    ) -> pd.DataFrame:
        """
        Carrega todas as séries de uma determinada categoria.
        
        Args:
            categoria: Nome da categoria
            start_date: Data inicial
            end_date: Data final
            verbose: Se True, mostra progresso
            
        Returns:
            DataFrame com todas as séries da categoria
        """
        series_ids = self.listar_series_por_categoria(categoria)
        
        if verbose:
            print(f"Carregando {len(series_ids)} séries da categoria '{categoria}'...")
        
        dfs = []
        for serie_id in series_ids:
            try:
                df = self.carregar_serie(serie_id, start_date, end_date)
                dfs.append(df)
            except Exception as e:
                if verbose:
                    print(f"  Erro em {serie_id}: {e}")
        
        if not dfs:
            return pd.DataFrame()
        
        return pd.concat(dfs, axis=1)
    
    def carregar_todas(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        incluir_externas: bool = True,
        verbose: bool = True
    ) -> Dict[Latencia, pd.DataFrame]:
        """
        Carrega todas as séries do catálogo, organizadas por latência.
        
        Args:
            start_date: Data inicial
            end_date: Data final
            incluir_externas: Se True, inclui séries externas
            verbose: Se True, mostra progresso
            
        Returns:
            Dicionário com DataFrames por nível de latência
        """
        resultado = {}
        
        for latencia in Latencia:
            if verbose:
                print(f"\n{'='*60}")
                print(f"LATÊNCIA: {latencia.value.upper()}")
                print('='*60)
            
            df = self.carregar_por_latencia(
                latencia, start_date, end_date, verbose
            )
            resultado[latencia] = df
        
        return resultado
    
    def gerar_resumo_catalogo(self) -> pd.DataFrame:
        """
        Gera DataFrame resumindo o catálogo de séries.
        
        Returns:
            DataFrame com metadados de todas as séries
        """
        registros = []
        for serie_id, config in self.catalogo.items():
            registros.append({
                'serie_id': serie_id,
                'nome': config.nome,
                'codigo_fonte': config.codigo,
                'fonte': config.fonte,
                'frequencia': config.frequencia,
                'latencia': config.latencia.value,
                'categoria': config.categoria,
                'unidade': config.unidade,
                'descricao': config.descricao
            })
        
        df = pd.DataFrame(registros)
        df = df.sort_values(['latencia', 'categoria', 'serie_id'])
        return df.reset_index(drop=True)
    
    def obter_calendario_publicacao(self) -> Dict[Latencia, str]:
        """
        Retorna descrição do calendário típico de publicação.
        
        Returns:
            Dicionário com descrições por latência
        """
        return {
            Latencia.TEMPO_REAL: "D+0 a D+1: Dados de mercado (câmbio, juros, reservas)",
            Latencia.MUITO_BAIXA: "D+1 a D+7: FOCUS (segunda-feira), dados semanais",
            Latencia.BAIXA: "D+15 a D+30: IPCA-15, IGP, balança comercial, CAGED",
            Latencia.MEDIA: "D+30 a D+45: IPCA, IBC-Br, produção industrial, crédito",
            Latencia.ALTA: "D+45 a D+60: Setor externo (BP), fiscal",
            Latencia.MUITO_ALTA: "D+60+: PIB trimestral, PNAD Contínua"
        }


# ============================================================================
# FUNÇÕES UTILITÁRIAS
# ============================================================================

def criar_painel_latencia(
    loader: MacroDataLoader,
    start_date: str = "2017-01-03"
) -> Dict[str, pd.DataFrame]:
    """
    Cria painel de dados organizado por latência.
    
    Args:
        loader: Instância do MacroDataLoader
        start_date: Data inicial
        
    Returns:
        Dicionário com DataFrames por grupo de latência
    """
    dados = loader.carregar_todas(start_date=start_date)
    
    # Converte enum para string para facilitar uso
    return {
        lat.value: df for lat, df in dados.items()
    }


def listar_disponibilidade(loader: MacroDataLoader) -> pd.DataFrame:
    """
    Lista disponibilidade de todas as séries.
    
    Tenta carregar os últimos pontos de cada série para
    verificar disponibilidade e última data.
    """
    registros = []
    
    for serie_id, config in loader.catalogo.items():
        try:
            df = loader.carregar_serie(serie_id, start_date="2020-01-01")
            if not df.empty:
                ultima_data = df.dropna().index.max()
                n_obs = df.dropna().shape[0]
                status = "OK"
            else:
                ultima_data = None
                n_obs = 0
                status = "VAZIO"
        except Exception as e:
            ultima_data = None
            n_obs = 0
            status = f"ERRO: {str(e)[:30]}"
        
        registros.append({
            'serie_id': serie_id,
            'nome': config.nome,
            'latencia': config.latencia.value,
            'categoria': config.categoria,
            'ultima_data': ultima_data,
            'n_obs': n_obs,
            'status': status
        })
    
    return pd.DataFrame(registros)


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
    # Instancia o loader
    initial_date= "2017-01-05"
    path = "/home/lisan/Modelos/neural_macro_model/datasets/"
    loader = MacroDataLoader(start_date=initial_date)
    
    # Mostra resumo do catálogo
    print("="*70)
    print("CATÁLOGO DE VARIÁVEIS MACROECONÔMICAS - ORGANIZADO POR LATÊNCIA")
    print("="*70)
    
    catalogo = loader.gerar_resumo_catalogo()
    
    # Conta séries por latência
    print("\nDistribuição por Latência:")
    print("-"*40)
    for lat in Latencia:
        n = (catalogo['latencia'] == lat.value).sum()
        print(f"  {lat.value:15} : {n:3} séries")
    
    # Conta séries por categoria
    print("\nDistribuição por Categoria:")
    print("-"*40)
    for cat in catalogo['categoria'].unique():
        n = (catalogo['categoria'] == cat).sum()
        print(f"  {cat:20} : {n:3} séries")
    
    # Mostra calendário de publicação
    print("\nCalendário Típico de Publicação:")
    print("-"*70)
    for lat, desc in loader.obter_calendario_publicacao().items():
        print(f"  {desc}")
    ## Dados Latencia.TEMPO_REAL
    ## Carregamento    
    df_tempo_real = loader.carregar_por_latencia(Latencia.TEMPO_REAL)
    # Salvando dados
    savepathdf=path+"dataset_tempo_real"
    salvar_dados(df_tempo_real, savepathdf)
    ## Dados Latencia.MUITO_BAIXA
    ## Carregamento  
    df_muito_baixa = loader.carregar_por_latencia(Latencia.MUITO_BAIXA)
    # Salvando dados
    savepathdf=path+"dataset_muito_baixa"
    salvar_dados(df_muito_baixa, savepathdf)
    ## Dados Latencia.BAIXA
    ## Carregamento  
    df_baixa = loader.carregar_por_latencia(Latencia.BAIXA)
    # Salvando dados
    savepathdf=path+"dataset_baixa"
    salvar_dados(df_baixa, savepathdf)
    ## Dados Latencia.MEDIA
    ## Carregamento  
    df_media = loader.carregar_por_latencia(Latencia.MEDIA)
    # Salvando dados
    savepathdf=path+"dataset_media"
    salvar_dados(df_media, savepathdf)
    ## Dados Latencia.ALTA
    ## Carregamento  
    df_alta = loader.carregar_por_latencia(Latencia.ALTA)
    # Salvando dados
    savepathdf=path+"dataset_alta"
    salvar_dados(df_alta, savepathdf)
    ## Dados Latencia.MUITO_ALTA
    ## Carregamento  
    df_muito_alta = loader.carregar_por_latencia(Latencia.MUITO_ALTA)
    savepathdf=path+"dataset_muito_alta"
    salvar_dados(df_muito_alta, savepathdf)
    
    

