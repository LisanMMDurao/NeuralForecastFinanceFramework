"""
Transformador de Dados para Formato Nixtla
==========================================

Este módulo converte bases de dados em formato "wide" (uma coluna por série)
para o formato "long" utilizado pelas bibliotecas Nixtla (statsforecast, 
mlforecast, neuralforecast).

Funcionalidades:
- Carrega dados de arquivos Parquet
- Detecta automaticamente a coluna de datas
- Identifica a latência/frequência da base (diária, semanal, mensal, etc.)
- Trata valores ausentes (NaN) com média, mediana ou forward fill
- Converte para formato Nixtla (unique_id, ds, y)

Formato Nixtla:
---------------
O formato Nixtla é um DataFrame "long" com três colunas obrigatórias:
- unique_id: identificador único de cada série temporal
- ds: coluna de datas (datetime)
- y: valores da série

Exemplo:
    | unique_id | ds         | y      |
    |-----------|------------|--------|
    | PETR4     | 2024-01-02 | 38.50  |
    | PETR4     | 2024-01-03 | 39.10  |
    | VALE3     | 2024-01-02 | 68.20  |
    | VALE3     | 2024-01-03 | 67.80  |

Autor: Nixtla Data Transformer
"""

import pandas as pd
import numpy as np
import re
from pathlib import Path
from typing import Optional, Union, Tuple, List, Dict
from enum import Enum
from dataclasses import dataclass
import warnings


# ============================================================================
# ENUMERAÇÕES E CONFIGURAÇÕES
# ============================================================================

class Latencia(Enum):
    """
    Latência (frequência) temporal dos dados.
    
    A latência indica o intervalo entre observações consecutivas na série.
    É fundamental para modelagem de séries temporais, pois define a
    granularidade dos dados e influencia a escolha de modelos e horizontes
    de previsão.
    """
    INTRADAY = "intraday"      # Menos de 1 dia (minutos, horas)
    DIARIA = "diaria"          # 1 dia (D)
    SEMANAL = "semanal"        # 7 dias (W)
    QUINZENAL = "quinzenal"    # ~15 dias
    MENSAL = "mensal"          # ~30 dias (M)
    TRIMESTRAL = "trimestral"  # ~90 dias (Q)
    SEMESTRAL = "semestral"    # ~180 dias
    ANUAL = "anual"            # ~365 dias (Y)
    IRREGULAR = "irregular"    # Sem padrão definido


class MetodoImputacao(Enum):
    """
    Métodos para tratamento de valores ausentes (NaN).
    
    A escolha do método depende da natureza dos dados:
    - MEDIA: bom para dados estacionários sem tendência forte
    - MEDIANA: robusto a outliers
    - FORWARD_FILL: preserva a última observação válida (comum em finanças)
    - BACKWARD_FILL: usa próxima observação válida
    - INTERPOLACAO: estima valores intermediários linearmente
    """
    MEDIA = "media"
    MEDIANA = "mediana"
    FORWARD_FILL = "ffill"
    BACKWARD_FILL = "bfill"
    INTERPOLACAO = "interpolacao"
    ZERO = "zero"


@dataclass
class InfoBase:
    """
    Metadados sobre a base de dados carregada.
    
    Attributes:
        n_linhas: Número de observações (linhas)
        n_colunas: Número de colunas de dados (excluindo data)
        coluna_data: Nome da coluna identificada como data
        colunas_dados: Lista com nomes das colunas de dados
        data_inicio: Primeira data da série
        data_fim: Última data da série
        latencia: Frequência identificada
        latencia_dias: Número de dias entre observações
        n_nan_original: Quantidade de NaN antes do tratamento
        pct_nan_original: Percentual de NaN antes do tratamento
    """
    n_linhas: int
    n_colunas: int
    coluna_data: str
    colunas_dados: List[str]
    data_inicio: pd.Timestamp
    data_fim: pd.Timestamp
    latencia: Latencia
    latencia_dias: float
    n_nan_original: int
    pct_nan_original: float


# ============================================================================
# FUNÇÕES DE VALIDAÇÃO E CONVERSÃO DE DATAS
# ============================================================================

def validar_e_converter_data(
    serie: pd.Series,
    formatos_tentativa: Optional[List[str]] = None
) -> Tuple[pd.Series, str, bool]:
    """
    Valida se uma série contém datas e converte para datetime se necessário.
    
    Esta função é crucial porque dados de datas podem vir em diversos formatos:
    - Já como datetime64 do pandas (ideal)
    - Como strings em formato ISO: '2024-01-15'
    - Como strings em formato brasileiro: '15/01/2024'
    - Como strings em formato americano: '01/15/2024'
    - Como inteiros representando timestamps Unix
    - Como strings com hora: '2024-01-15 14:30:00'
    
    O algoritmo tenta múltiplas estratégias de conversão:
    1. Verifica se já é datetime (retorna imediatamente)
    2. Tenta pd.to_datetime com inferência automática
    3. Tenta formatos específicos comuns
    4. Tenta interpretar como timestamp numérico
    
    Args:
        serie: Série pandas a ser validada/convertida
        formatos_tentativa: Lista opcional de formatos strftime para tentar
                           Ex: ['%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y']
        
    Returns:
        Tupla com:
        - Serie convertida para datetime
        - String descrevendo o formato detectado
        - Bool indicando se houve conversão (True) ou já era datetime (False)
        
    Raises:
        ValueError: Se não conseguir converter para datetime
        
    Example:
        >>> s = pd.Series(['2024-01-01', '2024-01-02', '2024-01-03'])
        >>> s_convertida, formato, converteu = validar_e_converter_data(s)
        >>> print(formato)
        'ISO format (YYYY-MM-DD)'
        >>> print(converteu)
        True
    """
    # Lista de formatos comuns para tentar, em ordem de prioridade
    # O formato mais provável primeiro para eficiência
    if formatos_tentativa is None:
        formatos_tentativa = [
            '%Y-%m-%d',           # ISO: 2024-01-15
            '%d/%m/%Y',           # BR: 15/01/2024
            '%Y/%m/%d',           # Alt: 2024/01/15
            '%m/%d/%Y',           # US: 01/15/2024
            '%d-%m-%Y',           # BR alt: 15-01-2024
            '%Y-%m-%d %H:%M:%S',  # ISO com hora
            '%d/%m/%Y %H:%M:%S',  # BR com hora
            '%Y%m%d',             # Compacto: 20240115
            '%d.%m.%Y',           # Europeu: 15.01.2024
            '%Y.%m.%d',           # Alt ponto: 2024.01.15
        ]
    
    # -------------------------------------------------------------------------
    # Caso 1: Já é datetime - não precisa converter
    # -------------------------------------------------------------------------
    if pd.api.types.is_datetime64_any_dtype(serie):
        return serie, "datetime64 (já convertido)", False
    
    # -------------------------------------------------------------------------
    # Caso 2: É numérico - pode ser timestamp Unix ou Excel
    # -------------------------------------------------------------------------
    if pd.api.types.is_numeric_dtype(serie):
        # Tenta interpretar como timestamp Unix (segundos desde 1970)
        try:
            # Valores típicos de timestamp Unix estão na faixa de 10^9 a 10^10
            amostra = serie.dropna().head(10)
            if amostra.min() > 1e8 and amostra.max() < 2e10:
                # Provavelmente timestamp em segundos
                convertido = pd.to_datetime(serie, unit='s', errors='coerce')
                if convertido.notna().sum() > len(serie) * 0.9:
                    return convertido, "Unix timestamp (segundos)", True
            
            # Tenta milissegundos
            if amostra.min() > 1e11:
                convertido = pd.to_datetime(serie, unit='ms', errors='coerce')
                if convertido.notna().sum() > len(serie) * 0.9:
                    return convertido, "Unix timestamp (milissegundos)", True
            
            # Tenta número serial Excel (dias desde 1899-12-30)
            if amostra.min() > 30000 and amostra.max() < 60000:
                convertido = pd.to_datetime(serie, unit='D', origin='1899-12-30', errors='coerce')
                if convertido.notna().sum() > len(serie) * 0.9:
                    return convertido, "Excel serial date", True
                    
        except Exception:
            pass
    
    # -------------------------------------------------------------------------
    # Caso 3: É string/object - precisa parsear
    # -------------------------------------------------------------------------
    if serie.dtype == 'object' or serie.dtype == 'string':
        # Remove espaços extras das strings
        serie_limpa = serie.astype(str).str.strip()
        
        # Primeiro, tenta inferência automática SEM dayfirst (funciona bem para ISO)
        try:
            convertido = pd.to_datetime(serie_limpa, errors='coerce')
            
            taxa_sucesso = convertido.notna().sum() / len(serie)
            if taxa_sucesso > 0.9:
                formato_detectado = _identificar_formato_string(serie_limpa.dropna().iloc[0])
                return convertido, formato_detectado, True
        except Exception:
            pass
        
        # Segundo, tenta COM dayfirst=True (para formatos brasileiros DD/MM/YYYY)
        try:
            convertido = pd.to_datetime(serie_limpa, dayfirst=True, errors='coerce')
            
            taxa_sucesso = convertido.notna().sum() / len(serie)
            if taxa_sucesso > 0.9:
                formato_detectado = _identificar_formato_string(serie_limpa.dropna().iloc[0])
                return convertido, formato_detectado, True
        except Exception:
            pass
        
        # Se inferência automática falhou, tenta formatos específicos
        for formato in formatos_tentativa:
            try:
                convertido = pd.to_datetime(serie_limpa, format=formato, errors='coerce')
                taxa_sucesso = convertido.notna().sum() / len(serie)
                if taxa_sucesso > 0.9:
                    return convertido, f"Formato explícito: {formato}", True
            except Exception:
                continue
    
    # -------------------------------------------------------------------------
    # Caso 4: Falha - não conseguiu converter
    # -------------------------------------------------------------------------
    raise ValueError(
        f"Não foi possível converter a série para datetime. "
        f"Tipo atual: {serie.dtype}. "
        f"Amostra de valores: {serie.dropna().head(3).tolist()}"
    )


def _identificar_formato_string(valor: str) -> str:
    """
    Identifica o formato provável de uma string de data.
    
    Função auxiliar que analisa uma string de exemplo para determinar
    qual padrão de formato ela segue. Útil para logging e debugging.
    
    Args:
        valor: String contendo uma data
        
    Returns:
        Descrição do formato identificado
    """
    valor = str(valor).strip()
    
    # Padrões comuns e suas descrições
    padroes = [
        (r'^\d{4}-\d{2}-\d{2}$', 'ISO format (YYYY-MM-DD)'),
        (r'^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}', 'ISO com hora (YYYY-MM-DD HH:MM:SS)'),
        (r'^\d{2}/\d{2}/\d{4}$', 'Formato DD/MM/YYYY ou MM/DD/YYYY'),
        (r'^\d{2}-\d{2}-\d{4}$', 'Formato DD-MM-YYYY'),
        (r'^\d{4}/\d{2}/\d{2}$', 'Formato YYYY/MM/DD'),
        (r'^\d{8}$', 'Formato compacto (YYYYMMDD)'),
        (r'^\d{2}\.\d{2}\.\d{4}$', 'Formato europeu (DD.MM.YYYY)'),
    ]
    
    for padrao, descricao in padroes:
        if re.match(padrao, valor):
            return descricao
    
    return f"Formato inferido automaticamente (exemplo: {valor})"


def garantir_datetime(
    df: pd.DataFrame,
    coluna: str,
    formatos: Optional[List[str]] = None,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Garante que uma coluna específica do DataFrame esteja em formato datetime.
    
    Esta é a função principal de validação que deve ser chamada antes de
    qualquer processamento de séries temporais. Ela modifica o DataFrame
    in-place (retornando uma cópia) para garantir que a coluna de datas
    esteja no formato correto.
    
    Fluxo de decisão:
    1. Se já é datetime → mantém como está
    2. Se é string → detecta formato e converte
    3. Se é numérico → tenta timestamp Unix ou Excel
    4. Se falha → levanta exceção com diagnóstico
    
    Args:
        df: DataFrame a ser processado
        coluna: Nome da coluna de datas
        formatos: Lista opcional de formatos a tentar
        verbose: Se True, imprime informações sobre a conversão
        
    Returns:
        DataFrame com coluna convertida para datetime
        
    Raises:
        ValueError: Se a coluna não existir ou não puder ser convertida
        
    Example:
        >>> df = pd.DataFrame({'data': ['01/01/2024', '02/01/2024']})
        >>> df = garantir_datetime(df, 'data')
        ✓ Coluna 'data' convertida: Formato DD/MM/YYYY ou MM/DD/YYYY
        >>> df['data'].dtype
        dtype('<M8[ns]')
    """
    if coluna not in df.columns:
        raise ValueError(f"Coluna '{coluna}' não encontrada no DataFrame")
    
    df = df.copy()
    
    # Tenta converter
    serie_convertida, formato_detectado, houve_conversao = validar_e_converter_data(
        df[coluna], formatos
    )
    
    # Atualiza a coluna
    df[coluna] = serie_convertida
    
    # Log informativo
    if verbose:
        if houve_conversao:
            print(f"✓ Coluna '{coluna}' convertida: {formato_detectado}")
        else:
            print(f"✓ Coluna '{coluna}' já estava em formato datetime")
    
    # Verifica se há valores nulos após conversão
    n_nulos = df[coluna].isna().sum()
    if n_nulos > 0 and verbose:
        print(f"  ⚠ {n_nulos} valores não puderam ser convertidos (serão NaT)")
    
    return df


# ============================================================================
# FUNÇÕES DE DETECÇÃO
# ============================================================================

def detectar_coluna_data(df: pd.DataFrame) -> str:
    """
    Detecta automaticamente qual coluna contém as datas.
    
    A função usa uma hierarquia de critérios para identificar a coluna de datas:
    1. Colunas já em formato datetime
    2. Colunas com nomes típicos de data ('date', 'data', 'ds', 'timestamp', etc.)
    3. Colunas que podem ser convertidas para datetime
    
    Args:
        df: DataFrame a ser analisado
        
    Returns:
        Nome da coluna identificada como data (exatamente como está no DataFrame)
        
    Raises:
        ValueError: Se nenhuma coluna de data for encontrada
        
    Example:
        >>> df = pd.DataFrame({'data': ['2024-01-01'], 'valor': [100]})
        >>> detectar_coluna_data(df)
        'data'
    """
    # Nomes comuns para colunas de data (em português e inglês)
    # Todos em minúsculo para comparação case-insensitive
    nomes_data = [
        'date', 'data', 'ds', 'timestamp', 'datetime', 'time', 'tempo',
        'dt', 'periodo', 'period', 'index', 'dia', 'day', 'mes', 'month',
        'ano', 'year', 'data_ref', 'ref_date', 'observation_date'
    ]
    
    # NOTA: Não verificamos o índice aqui. A conversão do índice para coluna
    # deve ser feita ANTES de chamar esta função (ver método carregar).
    
    # Busca colunas que já são datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col  # Retorna nome exato da coluna
    
    # Busca por nomes típicos de data (comparação case-insensitive)
    for col in df.columns:
        col_lower = str(col).lower().strip()
        if col_lower in nomes_data:
            # Tenta converter para confirmar que é realmente uma data
            amostra = df[col].dropna().head(20)
            if len(amostra) > 0:
                # Tenta primeiro sem dayfirst (detecta ISO YYYY-MM-DD)
                try:
                    pd.to_datetime(amostra, errors='raise')
                    return col  # Retorna nome EXATO da coluna (não o lowercase)
                except Exception:
                    pass
                
                # Tenta com dayfirst=True (detecta DD/MM/YYYY brasileiro)
                try:
                    pd.to_datetime(amostra, dayfirst=True, errors='raise')
                    return col  # Retorna nome EXATO da coluna
                except Exception:
                    pass
                
                # Tenta com formato misto
                try:
                    pd.to_datetime(amostra, format='mixed', dayfirst=True, errors='raise')
                    return col  # Retorna nome EXATO da coluna
                except Exception:
                    continue
    
    # Última tentativa: tenta converter cada coluna object/string
    for col in df.columns:
        dtype = df[col].dtype
        if dtype == 'object' or str(dtype) == 'string' or dtype.name == 'object':
            try:
                # Testa conversão em uma amostra
                amostra = df[col].dropna().head(50)
                if len(amostra) > 0:
                    amostra_str = amostra.astype(str)
                    
                    # Verifica se parece com data usando múltiplos padrões
                    # Padrão 1: Tem separadores típicos (-, /, .)
                    tem_separadores = amostra_str.str.contains(r'[-/.]').any()
                    
                    # Padrão 2: Formato numérico YYYYMMDD (8 dígitos)
                    formato_compacto = amostra_str.str.match(r'^\d{8}$').any()
                    
                    # Padrão 3: Formato ISO ou similar (YYYY-MM-DD, DD/MM/YYYY, etc)
                    parece_data = amostra_str.str.match(r'^\d{2,4}[-/\.]\d{1,2}[-/\.]\d{2,4}').any()
                    
                    if tem_separadores or formato_compacto or parece_data:
                        # Tenta conversão
                        convertido = pd.to_datetime(amostra, dayfirst=True, errors='coerce')
                        # Se mais de 80% converteram, é provavelmente data
                        taxa_sucesso = convertido.notna().sum() / len(amostra)
                        if taxa_sucesso > 0.8:
                            return col  # Retorna nome EXATO da coluna
            except Exception:
                continue
    
    raise ValueError(
        f"Não foi possível identificar automaticamente a coluna de datas. "
        f"Colunas disponíveis: {df.columns.tolist()}. "
        f"Verifique se há uma coluna com datas válidas ou especifique manualmente."
    )


def calcular_latencia(df: pd.DataFrame, coluna_data: str) -> Tuple[Latencia, float]:
    """
    Calcula a latência (frequência) dos dados com base nos intervalos entre datas.
    
    O algoritmo funciona assim:
    1. Calcula a diferença entre datas consecutivas
    2. Usa a mediana dessas diferenças (robusta a gaps ocasionais)
    3. Classifica em categorias baseadas no número de dias
    
    A mediana é preferida à média porque bases de dados financeiras frequentemente
    têm gaps (feriados, fins de semana) que distorceriam a média.
    
    Args:
        df: DataFrame com os dados
        coluna_data: Nome da coluna de datas
        
    Returns:
        Tupla com (Latencia, dias_medianos)
        
    Example:
        >>> df = pd.DataFrame({
        ...     'data': pd.date_range('2024-01-01', periods=30, freq='D'),
        ...     'valor': range(30)
        ... })
        >>> latencia, dias = calcular_latencia(df, 'data')
        >>> print(latencia)
        Latencia.DIARIA
    """
    # Garante que a coluna é datetime
    datas = pd.to_datetime(df[coluna_data])
    
    # Ordena por data para garantir cálculo correto
    datas = datas.sort_values()
    
    # Calcula diferenças entre datas consecutivas
    diferencas = datas.diff().dropna()
    
    if len(diferencas) == 0:
        return Latencia.IRREGULAR, 0.0
    
    # Usa mediana para robustez contra outliers (feriados, gaps)
    mediana_diff = diferencas.median()
    dias_medianos = mediana_diff.days + mediana_diff.seconds / 86400
    
    # Classifica a latência baseado no intervalo mediano
    # Os limiares são pontos médios entre frequências típicas
    if dias_medianos < 1:
        # Menos de 1 dia = intraday
        latencia = Latencia.INTRADAY
    elif dias_medianos < 3:
        # 1-3 dias = diário (considera que fins de semana criam gaps de ~3 dias)
        latencia = Latencia.DIARIA
    elif dias_medianos < 10:
        # 3-10 dias = semanal
        latencia = Latencia.SEMANAL
    elif dias_medianos < 20:
        # 10-20 dias = quinzenal
        latencia = Latencia.QUINZENAL
    elif dias_medianos < 45:
        # 20-45 dias = mensal
        latencia = Latencia.MENSAL
    elif dias_medianos < 120:
        # 45-120 dias = trimestral
        latencia = Latencia.TRIMESTRAL
    elif dias_medianos < 270:
        # 120-270 dias = semestral
        latencia = Latencia.SEMESTRAL
    elif dias_medianos < 500:
        # 270-500 dias = anual
        latencia = Latencia.ANUAL
    else:
        # Intervalo muito grande ou irregular
        latencia = Latencia.IRREGULAR
    
    return latencia, dias_medianos


# ============================================================================
# FUNÇÕES DE TRATAMENTO
# ============================================================================

def tratar_nan(
    df: pd.DataFrame,
    colunas_dados: List[str],
    metodo: MetodoImputacao = MetodoImputacao.MEDIA
) -> pd.DataFrame:
    """
    Trata valores ausentes (NaN) nas colunas de dados.
    
    Diferentes métodos são apropriados para diferentes contextos:
    
    - MEDIA: Substitui NaN pela média da coluna. Simples e eficaz para dados
      estacionários, mas pode introduzir viés se houver tendência.
      
    - MEDIANA: Mais robusto que a média quando há outliers. Bom para dados
      com distribuição assimétrica.
      
    - FORWARD_FILL (ffill): Propaga o último valor válido. Muito usado em
      finanças onde assumimos que o preço não muda até nova observação.
      
    - BACKWARD_FILL (bfill): Propaga o próximo valor válido para trás.
      Útil quando NaN no início da série.
      
    - INTERPOLACAO: Estima valores por interpolação linear entre pontos
      válidos. Bom para dados contínuos com gaps pontuais.
      
    - ZERO: Substitui NaN por zero. Use com cuidado, pois pode distorcer
      estatísticas.
    
    Args:
        df: DataFrame com os dados
        colunas_dados: Lista de colunas numéricas a tratar
        metodo: Método de imputação a usar
        
    Returns:
        DataFrame com NaN tratados
        
    Example:
        >>> df = pd.DataFrame({'A': [1, np.nan, 3], 'B': [4, 5, np.nan]})
        >>> df_tratado = tratar_nan(df, ['A', 'B'], MetodoImputacao.MEDIA)
        >>> df_tratado['A'].tolist()
        [1.0, 2.0, 3.0]
    """
    df = df.copy()
    
    for col in colunas_dados:
        if col not in df.columns:
            continue
            
        if metodo == MetodoImputacao.MEDIA:
            # Calcula média ignorando NaN
            media = df[col].mean()
            df[col] = df[col].fillna(media)
            
        elif metodo == MetodoImputacao.MEDIANA:
            mediana = df[col].median()
            df[col] = df[col].fillna(mediana)
            
        elif metodo == MetodoImputacao.FORWARD_FILL:
            df[col] = df[col].ffill()
            # Se ainda houver NaN no início, usa backward fill
            df[col] = df[col].bfill()
            
        elif metodo == MetodoImputacao.BACKWARD_FILL:
            df[col] = df[col].bfill()
            df[col] = df[col].ffill()
            
        elif metodo == MetodoImputacao.INTERPOLACAO:
            df[col] = df[col].interpolate(method='linear')
            # Trata extremidades que interpolate não preenche
            df[col] = df[col].ffill().bfill()
            
        elif metodo == MetodoImputacao.ZERO:
            df[col] = df[col].fillna(0)
    
    return df


# ============================================================================
# FUNÇÃO PRINCIPAL DE CONVERSÃO
# ============================================================================

def converter_para_nixtla(
    df: pd.DataFrame,
    coluna_data: str,
    colunas_dados: Optional[List[str]] = None,
    nome_unique_id: str = "unique_id",
    nome_ds: str = "ds",
    nome_y: str = "y"
) -> pd.DataFrame:
    """
    Converte DataFrame de formato wide para formato Nixtla (long).
    
    O formato Nixtla é o padrão usado pelas bibliotecas de forecasting da Nixtla:
    - statsforecast: modelos estatísticos clássicos
    - mlforecast: modelos de machine learning
    - neuralforecast: redes neurais para séries temporais
    
    A conversão transforma:
    
    WIDE (entrada):
    | data       | PETR4 | VALE3 | ITUB4 |
    |------------|-------|-------|-------|
    | 2024-01-02 | 38.50 | 68.20 | 32.10 |
    | 2024-01-03 | 39.10 | 67.80 | 32.50 |
    
    LONG/NIXTLA (saída):
    | unique_id | ds         | y     |
    |-----------|------------|-------|
    | PETR4     | 2024-01-02 | 38.50 |
    | PETR4     | 2024-01-03 | 39.10 |
    | VALE3     | 2024-01-02 | 68.20 |
    | VALE3     | 2024-01-03 | 67.80 |
    | ITUB4     | 2024-01-02 | 32.10 |
    | ITUB4     | 2024-01-03 | 32.50 |
    
    Args:
        df: DataFrame em formato wide
        coluna_data: Nome da coluna de datas
        colunas_dados: Lista de colunas a converter (None = todas exceto data)
        nome_unique_id: Nome da coluna de ID na saída (padrão: "unique_id")
        nome_ds: Nome da coluna de data na saída (padrão: "ds")
        nome_y: Nome da coluna de valores na saída (padrão: "y")
        
    Returns:
        DataFrame em formato Nixtla
        
    Example:
        >>> df_wide = pd.DataFrame({
        ...     'data': pd.date_range('2024-01-01', periods=3),
        ...     'serie_A': [1, 2, 3],
        ...     'serie_B': [4, 5, 6]
        ... })
        >>> df_nixtla = converter_para_nixtla(df_wide, 'data')
        >>> df_nixtla.columns.tolist()
        ['unique_id', 'ds', 'y']
    """
    # Se não especificou colunas, usa todas exceto a de data
    if colunas_dados is None:
        colunas_dados = [c for c in df.columns if c != coluna_data]
    
    # Usa pd.melt para transformar de wide para long
    # melt "derrete" o DataFrame, transformando colunas em linhas
    df_long = pd.melt(
        df,
        id_vars=[coluna_data],      # Coluna que identifica cada linha (data)
        value_vars=colunas_dados,    # Colunas a serem "derretidas"
        var_name=nome_unique_id,     # Nome da nova coluna com os antigos nomes
        value_name=nome_y            # Nome da nova coluna com os valores
    )
    
    # Renomeia coluna de data para o padrão Nixtla
    df_long = df_long.rename(columns={coluna_data: nome_ds})
    
    # Garante que ds é datetime
    df_long[nome_ds] = pd.to_datetime(df_long[nome_ds])
    
    # Ordena por unique_id e data (padrão esperado pelas bibliotecas Nixtla)
    df_long = df_long.sort_values([nome_unique_id, nome_ds]).reset_index(drop=True)
    
    # Reordena colunas no padrão Nixtla
    df_long = df_long[[nome_unique_id, nome_ds, nome_y]]
    
    return df_long


# ============================================================================
# CLASSE PRINCIPAL
# ============================================================================

class NixtlaTransformer:
    """
    Transformador completo de dados para formato Nixtla.
    
    Esta classe encapsula todo o pipeline de transformação:
    1. Carregamento de dados Parquet
    2. Detecção automática da coluna de datas
    3. Identificação da latência temporal
    4. Tratamento de valores ausentes
    5. Conversão para formato Nixtla
    
    Attributes:
        df_original: DataFrame original carregado
        df_wide: DataFrame após tratamento de NaN
        df_nixtla: DataFrame em formato Nixtla
        info: Metadados sobre a base
        
    Example:
        >>> transformer = NixtlaTransformer()
        >>> df_nixtla = transformer.processar('dados.parquet')
        >>> print(transformer.info)
        >>> transformer.salvar('dados_nixtla.parquet')
    """
    
    def __init__(self):
        """Inicializa o transformador."""
        self.df_original: Optional[pd.DataFrame] = None
        self.df_wide: Optional[pd.DataFrame] = None
        self.df_nixtla: Optional[pd.DataFrame] = None
        self.info: Optional[InfoBase] = None
        self._coluna_data: Optional[str] = None
        self._colunas_dados: Optional[List[str]] = None
    
    def carregar(
        self,
        caminho: Union[str, Path],
        coluna_data: Optional[str] = None,
        formatos_data: Optional[List[str]] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Carrega dados de um arquivo Parquet.
        
        O formato Parquet é preferido para dados tabulares por ser:
        - Compacto (compressão eficiente)
        - Rápido (leitura colunar)
        - Tipado (preserva tipos de dados)
        
        A função detecta automaticamente a coluna de datas e verifica se está
        em formato adequado. Se estiver em formato texto (string), converte
        automaticamente para datetime tentando múltiplos formatos.
        
        Formatos de data suportados para conversão automática:
        - ISO: 2024-01-15, 2024-01-15 14:30:00
        - Brasileiro: 15/01/2024, 15-01-2024
        - Americano: 01/15/2024
        - Europeu: 15.01.2024
        - Compacto: 20240115
        - Timestamp Unix (segundos ou milissegundos)
        - Excel serial date
        
        Args:
            caminho: Caminho para o arquivo .parquet
            coluna_data: Nome da coluna de datas (None = detecta automaticamente)
            formatos_data: Lista opcional de formatos strftime para tentar
                          Ex: ['%Y-%m-%d', '%d/%m/%Y']
            **kwargs: Argumentos adicionais para pd.read_parquet
            
        Returns:
            DataFrame carregado
            
        Raises:
            FileNotFoundError: Se o arquivo não existir
            ValueError: Se não conseguir identificar ou converter coluna de data
        """
        caminho = Path(caminho)
        
        if not caminho.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")
        
        # Carrega o arquivo Parquet
        self.df_original = pd.read_parquet(caminho, **kwargs)
        
        # =====================================================================
        # TRATAMENTO DE DATAS NO ÍNDICE
        # =====================================================================
        # Muitos arquivos parquet têm as datas como índice, não como coluna.
        # Precisamos detectar isso e converter o índice para coluna.
        
        indice_convertido = False
        nome_indice_original = self.df_original.index.name
        
        # Caso 1: Índice é DatetimeIndex
        if isinstance(self.df_original.index, pd.DatetimeIndex):
            nome_indice = nome_indice_original or 'Date'
            print(f"  Detectado DatetimeIndex como índice (nome: '{nome_indice}')")
            print(f"  Convertendo índice para coluna...")
            self.df_original = self.df_original.reset_index()
            indice_convertido = True
            print(f"  ✓ Índice convertido para coluna '{nome_indice}'")
        
        # Caso 2: Índice tem nome típico de data (mesmo não sendo DatetimeIndex)
        elif nome_indice_original is not None:
            nome_lower = str(nome_indice_original).lower().strip()
            nomes_data = ['date', 'data', 'ds', 'timestamp', 'datetime', 'time', 
                         'periodo', 'period', 'dia', 'day', 'data_ref', 'ref_date']
            
            if nome_lower in nomes_data:
                print(f"  Detectado índice com nome de data: '{nome_indice_original}'")
                print(f"  Convertendo índice para coluna...")
                self.df_original = self.df_original.reset_index()
                indice_convertido = True
                print(f"  ✓ Índice convertido para coluna '{nome_indice_original}'")
        
        # Caso 3: Índice sem nome mas que parece conter datas
        if not indice_convertido and len(self.df_original) > 0:
            # Tenta verificar se os valores do índice parecem datas
            try:
                amostra_indice = self.df_original.index[:min(20, len(self.df_original))]
                # Tenta converter para datetime
                convertido = pd.to_datetime(amostra_indice, errors='coerce')
                taxa_sucesso = convertido.notna().sum() / len(amostra_indice)
                
                if taxa_sucesso > 0.8:
                    print(f"  Detectado índice com valores de data (sem nome)")
                    print(f"  Convertendo índice para coluna 'Date'...")
                    self.df_original = self.df_original.reset_index()
                    # Renomeia a coluna do índice se necessário
                    if 'index' in self.df_original.columns:
                        self.df_original = self.df_original.rename(columns={'index': 'Date'})
                    indice_convertido = True
                    print(f"  ✓ Índice convertido para coluna 'Date'")
            except Exception:
                pass  # Se falhar, ignora e continua
        
        # =====================================================================
        # NORMALIZAÇÃO DE NOMES DE COLUNAS
        # =====================================================================
        # Força conversão para string e remove espaços
        colunas_novas = []
        for c in self.df_original.columns:
            # Trata bytes (pode ocorrer em alguns parquets)
            if isinstance(c, bytes):
                c = c.decode('utf-8')
            # Converte para string e limpa
            c_str = str(c).strip()
            colunas_novas.append(c_str)
        
        self.df_original.columns = colunas_novas
        
        # =====================================================================
        # DETECÇÃO DA COLUNA DE DATA
        # =====================================================================
        if coluna_data is None:
            # Detecta automaticamente
            self._coluna_data = detectar_coluna_data(self.df_original)
            print(f"✓ Coluna de data detectada: '{self._coluna_data}'")
        else:
            # Busca a coluna especificada (case-insensitive)
            coluna_data_str = str(coluna_data).strip()
            coluna_encontrada = None
            
            for col in self.df_original.columns:
                if str(col).lower() == coluna_data_str.lower():
                    coluna_encontrada = col
                    break
            
            if coluna_encontrada is None:
                raise ValueError(
                    f"Coluna '{coluna_data}' não encontrada no DataFrame. "
                    f"Colunas disponíveis: {list(self.df_original.columns)}"
                )
            self._coluna_data = coluna_encontrada
        
        # =====================================================================
        # VERIFICAÇÃO FINAL - ACESSO DIRETO À COLUNA
        # =====================================================================
        # Tenta acessar a coluna diretamente para garantir que funciona
        try:
            _ = self.df_original[self._coluna_data]
        except KeyError:
            # Se falhou, tenta encontrar por busca
            print(f"\n⚠ Coluna '{self._coluna_data}' não acessível diretamente. Tentando busca...")
            
            coluna_encontrada = None
            for col in self.df_original.columns:
                col_str = str(col)
                if col_str == str(self._coluna_data) or col_str.lower() == str(self._coluna_data).lower():
                    coluna_encontrada = col
                    break
            
            if coluna_encontrada is not None:
                self._coluna_data = coluna_encontrada
                print(f"  ✓ Encontrada como: '{self._coluna_data}'")
            else:
                # Mostra diagnóstico completo
                print(f"\n⚠ DIAGNÓSTICO DE ERRO:")
                print(f"  Coluna detectada: '{self._coluna_data}'")
                print(f"  Tipo: {type(self._coluna_data)}")
                print(f"  Repr: {repr(self._coluna_data)}")
                print(f"  Colunas no DataFrame:")
                for i, col in enumerate(self.df_original.columns):
                    print(f"    [{i}] '{col}' (tipo: {type(col)}, repr: {repr(col)})")
                print(f"\n  Comparação direta:")
                for col in self.df_original.columns:
                    iguais = col == self._coluna_data
                    iguais_str = str(col) == str(self._coluna_data)
                    print(f"    '{col}' == '{self._coluna_data}': {iguais} (como str: {iguais_str})")
                
                raise ValueError(
                    f"Coluna '{self._coluna_data}' não encontrada após detecção. "
                    f"Colunas disponíveis: {list(self.df_original.columns)}"
                )
        
        # =====================================================================
        # VALIDAÇÃO E CONVERSÃO DA COLUNA DE DATA
        # =====================================================================
        # Verifica o tipo atual e converte se necessário
        tipo_atual = self.df_original[self._coluna_data].dtype
        
        if pd.api.types.is_datetime64_any_dtype(tipo_atual):
            print(f"✓ Coluna '{self._coluna_data}' já está em formato datetime")
        else:
            print(f"  Coluna '{self._coluna_data}' está em formato {tipo_atual}, convertendo...")
            
            # Usa a função de validação e conversão
            self.df_original = garantir_datetime(
                self.df_original,
                self._coluna_data,
                formatos=formatos_data,
                verbose=True
            )
        
        # Identifica colunas de dados (numéricas, exceto data)
        self._colunas_dados = [
            c for c in self.df_original.columns 
            if c != self._coluna_data 
            and pd.api.types.is_numeric_dtype(self.df_original[c])
        ]
        
        print(f"✓ {len(self._colunas_dados)} colunas de dados identificadas")
        print(f"✓ {len(self.df_original)} linhas carregadas")
        
        return self.df_original
    
    def identificar_latencia(self) -> Tuple[Latencia, float]:
        """
        Identifica a latência (frequência) dos dados.
        
        Deve ser chamado após carregar().
        
        Returns:
            Tupla com (Latencia, dias_medianos)
        """
        if self.df_original is None:
            raise ValueError("Carregue os dados primeiro com carregar()")
        
        latencia, dias = calcular_latencia(self.df_original, self._coluna_data)
        
        print(f"✓ Latência identificada: {latencia.value} (~{dias:.1f} dias)")
        
        return latencia, dias
    
    def tratar_nan(
        self,
        metodo: Union[str, MetodoImputacao] = MetodoImputacao.MEDIA
    ) -> pd.DataFrame:
        """
        Trata valores ausentes nas colunas de dados.
        
        Args:
            metodo: Método de imputação ('media', 'mediana', 'ffill', etc.)
            
        Returns:
            DataFrame com NaN tratados
        """
        if self.df_original is None:
            raise ValueError("Carregue os dados primeiro com carregar()")
        
        # Converte string para enum se necessário
        if isinstance(metodo, str):
            metodo = MetodoImputacao(metodo)
        
        # Conta NaN antes do tratamento
        n_nan_antes = self.df_original[self._colunas_dados].isna().sum().sum()
        total_valores = self.df_original[self._colunas_dados].size
        pct_nan = (n_nan_antes / total_valores * 100) if total_valores > 0 else 0
        
        print(f"✓ NaN encontrados: {n_nan_antes} ({pct_nan:.2f}%)")
        
        # Aplica tratamento
        self.df_wide = tratar_nan(
            self.df_original, 
            self._colunas_dados, 
            metodo
        )
        
        # Verifica se ainda há NaN
        n_nan_depois = self.df_wide[self._colunas_dados].isna().sum().sum()
        
        if n_nan_depois > 0:
            warnings.warn(f"Ainda restam {n_nan_depois} valores NaN após tratamento")
        else:
            print(f"✓ NaN tratados com método: {metodo.value}")
        
        return self.df_wide
    
    def converter_nixtla(
        self,
        nome_unique_id: str = "unique_id",
        nome_ds: str = "ds",
        nome_y: str = "y"
    ) -> pd.DataFrame:
        """
        Converte para formato Nixtla.
        
        Deve ser chamado após tratar_nan() ou carregar().
        
        Args:
            nome_unique_id: Nome da coluna de ID
            nome_ds: Nome da coluna de datas
            nome_y: Nome da coluna de valores
            
        Returns:
            DataFrame em formato Nixtla
        """
        # Usa df_wide se disponível, senão df_original
        df_fonte = self.df_wide if self.df_wide is not None else self.df_original
        
        if df_fonte is None:
            raise ValueError("Carregue os dados primeiro com carregar()")
        
        self.df_nixtla = converter_para_nixtla(
            df_fonte,
            self._coluna_data,
            self._colunas_dados,
            nome_unique_id,
            nome_ds,
            nome_y
        )
        
        n_series = self.df_nixtla[nome_unique_id].nunique()
        n_obs = len(self.df_nixtla)
        
        print(f"✓ Convertido para formato Nixtla")
        print(f"  - {n_series} séries (unique_ids)")
        print(f"  - {n_obs} observações totais")
        
        return self.df_nixtla
    
    def processar(
        self,
        caminho: Union[str, Path],
        coluna_data: Optional[str] = None,
        metodo_nan: Union[str, MetodoImputacao] = MetodoImputacao.MEDIA,
        **kwargs
    ) -> pd.DataFrame:
        """
        Pipeline completo: carrega, identifica latência, trata NaN e converte.
        
        Este método encadeia todas as etapas do processamento em uma única chamada.
        
        Args:
            caminho: Caminho para o arquivo .parquet
            coluna_data: Nome da coluna de datas (None = detecta)
            metodo_nan: Método para tratamento de NaN
            **kwargs: Argumentos adicionais para read_parquet
            
        Returns:
            DataFrame em formato Nixtla
            
        Example:
            >>> transformer = NixtlaTransformer()
            >>> df = transformer.processar('dados.parquet', metodo_nan='media')
        """
        print("="*60)
        print("PROCESSAMENTO DE DADOS PARA FORMATO NIXTLA")
        print("="*60)
        
        # 1. Carregar dados
        print("\n[1/4] Carregando dados...")
        self.carregar(caminho, coluna_data, **kwargs)
        
        # 2. Identificar latência
        print("\n[2/4] Identificando latência...")
        latencia, dias = self.identificar_latencia()
        
        # 3. Tratar NaN
        print("\n[3/4] Tratando valores ausentes...")
        self.tratar_nan(metodo_nan)
        
        # 4. Converter para Nixtla
        print("\n[4/4] Convertendo para formato Nixtla...")
        self.converter_nixtla()
        
        # Gerar informações da base
        self._gerar_info(latencia, dias)
        
        print("\n" + "="*60)
        print("PROCESSAMENTO CONCLUÍDO")
        print("="*60)
        
        return self.df_nixtla
    
    def _gerar_info(self, latencia: Latencia, dias: float):
        """Gera metadados sobre a base processada."""
        df = self.df_original
        
        n_nan = df[self._colunas_dados].isna().sum().sum()
        total = df[self._colunas_dados].size
        
        self.info = InfoBase(
            n_linhas=len(df),
            n_colunas=len(self._colunas_dados),
            coluna_data=self._coluna_data,
            colunas_dados=self._colunas_dados,
            data_inicio=df[self._coluna_data].min(),
            data_fim=df[self._coluna_data].max(),
            latencia=latencia,
            latencia_dias=dias,
            n_nan_original=n_nan,
            pct_nan_original=(n_nan / total * 100) if total > 0 else 0
        )
    
    def salvar(
        self,
        caminho: Union[str, Path],
        formato: str = "parquet"
    ):
        """
        Salva o DataFrame Nixtla em arquivo.
        
        Args:
            caminho: Caminho para o arquivo de saída
            formato: 'parquet' ou 'csv'
        """
        if self.df_nixtla is None:
            raise ValueError("Execute processar() ou converter_nixtla() primeiro")
        
        caminho = Path(caminho)
        
        if formato == "parquet":
            self.df_nixtla.to_parquet(caminho, index=False)
        elif formato == "csv":
            self.df_nixtla.to_csv(caminho, index=False)
        else:
            raise ValueError(f"Formato '{formato}' não suportado. Use 'parquet' ou 'csv'")
        
        print(f"✓ Salvo em: {caminho}")
    
    def resumo(self) -> Dict:
        """
        Retorna resumo do processamento.
        
        Returns:
            Dicionário com estatísticas
        """
        if self.info is None:
            return {"status": "Dados não processados"}
        
        return {
            "linhas_original": self.info.n_linhas,
            "colunas_dados": self.info.n_colunas,
            "series_nixtla": len(self._colunas_dados),
            "observacoes_nixtla": len(self.df_nixtla) if self.df_nixtla is not None else 0,
            "periodo": f"{self.info.data_inicio.date()} a {self.info.data_fim.date()}",
            "latencia": self.info.latencia.value,
            "latencia_dias": round(self.info.latencia_dias, 1),
            "nan_original": self.info.n_nan_original,
            "nan_percentual": round(self.info.pct_nan_original, 2)
        }


# ============================================================================
# FUNÇÃO DE CONVENIÊNCIA
# ============================================================================

def parquet_para_nixtla(
    caminho_entrada: Union[str, Path],
    caminho_saida: Optional[Union[str, Path]] = None,
    coluna_data: Optional[str] = None,
    metodo_nan: str = "media"
) -> pd.DataFrame:
    """
    Função de conveniência para converter Parquet para formato Nixtla.
    
    Esta é a forma mais simples de usar o módulo - uma única função
    que faz todo o trabalho.
    
    Args:
        caminho_entrada: Caminho do arquivo .parquet de entrada
        caminho_saida: Caminho para salvar (None = não salva)
        coluna_data: Nome da coluna de datas (None = detecta)
        metodo_nan: Método para tratar NaN ('media', 'mediana', 'ffill', etc.)
        
    Returns:
        DataFrame em formato Nixtla
        
    Example:
        >>> df = parquet_para_nixtla('dados.parquet', 'dados_nixtla.parquet')
    """
    transformer = NixtlaTransformer()
    df = transformer.processar(caminho_entrada, coluna_data, metodo_nan)
    
    if caminho_saida is not None:
        transformer.salvar(caminho_saida)
    
    return df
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
# ============================================================================
# EXEMPLO DE USO
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("NIXTLA DATA TRANSFORMER")
    print("="*70)
    
  
    # Processa usando a classe
    print("\n" + "="*70)
    transformer = NixtlaTransformer()
    path = "/home/lisan/Modelos/neural_macro_model/datasets/"
    # =========================================================================
    # VARIÁVEIS MACRO
    # =========================================================================
    df_nixtla_muito_baixa = transformer.processar('/home/lisan/Modelos/neural_macro_model/datasets/dataset_muito_baixa.parquet')
    print("\nDataFrame Nixtla (long):")
    print(df_nixtla_muito_baixa.head(15))
    
    print("\nResumo do processamento:")
    for k, v in transformer.resumo().items():
        print(f"  {k}: {v}")
        
    savepathdf=path+"Y_df_macro_muito_baixa"
    salvar_dados(df_nixtla_muito_baixa, savepathdf)
        
    df_nixtla_baixa = transformer.processar('/home/lisan/Modelos/neural_macro_model/datasets/dataset_baixa.parquet')
    
    print("\nDataFrame Nixtla (long):")
    print(df_nixtla_baixa.head(15))
    
    print("\nResumo do processamento:")
    for k, v in transformer.resumo().items():
        print(f"  {k}: {v}")
        
    savepathdf=path+"Y_df_macro_baixa"
    salvar_dados(df_nixtla_baixa, savepathdf)
    
    df_nixtla_media = transformer.processar('/home/lisan/Modelos/neural_macro_model/datasets/dataset_media.parquet')
    
    print("\nDataFrame Nixtla (long):")
    print(df_nixtla_media.head(15))
    
    print("\nResumo do processamento:")
    for k, v in transformer.resumo().items():
        print(f"  {k}: {v}")
        
    savepathdf=path+"Y_df_macro_media"
    salvar_dados(df_nixtla_media, savepathdf)
    
    df_nixtla_alta = transformer.processar('/home/lisan/Modelos/neural_macro_model/datasets/dataset_alta.parquet')
    
    print("\nDataFrame Nixtla (long):")
    print(df_nixtla_alta.head(15))
    
    print("\nResumo do processamento:")
    for k, v in transformer.resumo().items():
        print(f"  {k}: {v}")
        
    savepathdf=path+"Y_df_macro_alta"
    salvar_dados(df_nixtla_alta, savepathdf)
    
    
    df_nixtla_muito_alta = transformer.processar('/home/lisan/Modelos/neural_macro_model/datasets/dataset_muito_alta.parquet')
    
    print("\nDataFrame Nixtla (long):")
    print(df_nixtla_muito_alta.head(15))
    
    print("\nResumo do processamento:")
    for k, v in transformer.resumo().items():
        print(f"  {k}: {v}")
        
    savepathdf=path+"Y_df_macro_muito_alta"
    salvar_dados(df_nixtla_muito_alta, savepathdf)
    
    
    df_nixtla_tempo_real = transformer.processar('/home/lisan/Modelos/neural_macro_model/datasets/dataset_tempo_real.parquet')
    
    print("\nDataFrame Nixtla (long):")
    print(df_nixtla_tempo_real.head(15))
    
    print("\nResumo do processamento:")
    for k, v in transformer.resumo().items():
        print(f"  {k}: {v}")
        
    savepathdf=path+"Y_df_macro_tempo_real"
    salvar_dados(df_nixtla_tempo_real, savepathdf)
    
    # =========================================================================
    # VARIÁVEIS FINANCEIRAS
    # =========================================================================
    df_nixtla_market = transformer.processar('/home/lisan/Modelos/neural_macro_model/datasets/dataset_market_retornos.parquet')
    print("\nDataFrame Nixtla (long):")
    print(df_nixtla_market.head(15))
   
    print("\nResumo do processamento:")
    for k, v in transformer.resumo().items():
        print(f"  {k}: {v}")
       
    savepathdf=path+"Y_df_market"
    salvar_dados(df_nixtla_market, savepathdf)
    
    df_nixtla_rf = transformer.processar('/home/lisan/Modelos/neural_macro_model/datasets/dataset_rf_retornos.parquet')
    print("\nDataFrame Nixtla (long):")
    print(df_nixtla_rf.head(15))
   
    print("\nResumo do processamento:")
    for k, v in transformer.resumo().items():
        print(f"  {k}: {v}")
       
    savepathdf=path+"Y_df_rf"
    salvar_dados(df_nixtla_rf, savepathdf)
    
    df_nixtla_rf_brasil = transformer.processar('/home/lisan/Modelos/neural_macro_model/datasets/dataset_rf_retornos_brasil.parquet')
    print("\nDataFrame Nixtla (long):")
    print(df_nixtla_rf_brasil.head(15))
   
    print("\nResumo do processamento:")
    for k, v in transformer.resumo().items():
        print(f"  {k}: {v}")
       
    savepathdf=path+"Y_df_rf_brasil"
    salvar_dados(df_nixtla_rf_brasil, savepathdf)
    
    # =========================================================================
    # VARIÁVEIS PORTFOLIO
    # =========================================================================
    df_nixtla_portfolio = transformer.processar('/home/lisan/Modelos/neural_macro_model/datasets/dataset_retornos_portfolio.parquet')
    print("\nDataFrame Nixtla (long):")
    print(df_nixtla_portfolio.head(15))
   
    print("\nResumo do processamento:")
    for k, v in transformer.resumo().items():
        print(f"  {k}: {v}")
       
    savepathdf=path+"Y_df_portfolio"
    salvar_dados(df_nixtla_portfolio, savepathdf)
    
    df_nixtla_portfolio = transformer.processar('/home/lisan/Modelos/neural_macro_model/datasets/dataset_vol_portfolio.parquet')
    print("\nDataFrame Nixtla (long):")
    print(df_nixtla_portfolio.head(15))
   
    print("\nResumo do processamento:")
    for k, v in transformer.resumo().items():
        print(f"  {k}: {v}")
       
    savepathdf=path+"Y_df_vol_portfolio"
    salvar_dados(df_nixtla_portfolio, savepathdf)
    