#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Feb 11 13:45:54 2026

@author: lisan
"""

"""
=============================================================================
ETF Portfolio Universe — Captura, Classificação e Análise Quantitativa
=============================================================================
Universo de ETFs e indicadores macro para construção de portfólio data-driven.
Captura dados via Yahoo Finance e classifica por múltiplos critérios.
=============================================================================
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

# ===========================================================================
# 1. DEFINIÇÃO DO UNIVERSO DE ATIVOS
# ===========================================================================

ETF_UNIVERSE = {
    # --- Renda Variável Desenvolvidos ---
    "SPY":  {"name": "S&P 500",                   "class": "Equity",       "sub_class": "US Large Cap",        "region": "US"},
    "QQQ":  {"name": "Nasdaq 100",                 "class": "Equity",       "sub_class": "US Tech/Growth",      "region": "US"},
    "IWM":  {"name": "Russell 2000",               "class": "Equity",       "sub_class": "US Small Cap",        "region": "US"},
    "VTV":  {"name": "Vanguard Value",             "class": "Equity",       "sub_class": "US Value",            "region": "US"},
    "VEA":  {"name": "FTSE Developed ex-US",       "class": "Equity",       "sub_class": "Developed ex-US",     "region": "International"},
    "EFA":  {"name": "MSCI EAFE",                  "class": "Equity",       "sub_class": "Developed ex-US",     "region": "International"},

    # --- Renda Variável Emergentes ---
    "VWO":  {"name": "FTSE Emerging Markets",      "class": "Equity",       "sub_class": "Emerging Markets",    "region": "EM"},
    "EWZ":  {"name": "MSCI Brazil",                "class": "Equity",       "sub_class": "Brazil",              "region": "EM"},
    "EEM":  {"name": "MSCI Emerging Markets",      "class": "Equity",       "sub_class": "Emerging Markets",    "region": "EM"},
    "FXI":  {"name": "FTSE China 50",              "class": "Equity",       "sub_class": "China",               "region": "EM"},
    "INDA": {"name": "MSCI India",                 "class": "Equity",       "sub_class": "India",               "region": "EM"},

    # --- Renda Variável Setorial ---
    "XLF":  {"name": "Financial Select",           "class": "Equity",       "sub_class": "Sector - Financials", "region": "US"},
    "XLE":  {"name": "Energy Select",              "class": "Equity",       "sub_class": "Sector - Energy",     "region": "US"},
    "XLK":  {"name": "Technology Select",          "class": "Equity",       "sub_class": "Sector - Tech",       "region": "US"},
    "XLV":  {"name": "Health Care Select",         "class": "Equity",       "sub_class": "Sector - Healthcare", "region": "US"},
    "XLU":  {"name": "Utilities Select",           "class": "Equity",       "sub_class": "Sector - Utilities",  "region": "US"},

    # --- Renda Fixa Soberana US ---
    "SHY":  {"name": "1-3 Year Treasury",          "class": "Fixed Income", "sub_class": "US Treasury Short",   "region": "US"},
    "IEF":  {"name": "7-10 Year Treasury",         "class": "Fixed Income", "sub_class": "US Treasury Mid",     "region": "US"},
    "TLT":  {"name": "20+ Year Treasury",          "class": "Fixed Income", "sub_class": "US Treasury Long",    "region": "US"},
    "TIP":  {"name": "TIPS (Inflation-Protected)", "class": "Fixed Income", "sub_class": "US TIPS",             "region": "US"},

    # --- Renda Fixa Corporativa ---
    "LQD":  {"name": "Investment Grade Corporate", "class": "Fixed Income", "sub_class": "IG Corporate",        "region": "US"},
    "HYG":  {"name": "High Yield Corporate",       "class": "Fixed Income", "sub_class": "High Yield",          "region": "US"},
    "EMB":  {"name": "EM USD Bonds",               "class": "Fixed Income", "sub_class": "EM Sovereign",        "region": "EM"},

    # --- Commodities ---
    "GLD":  {"name": "Gold",                       "class": "Commodity",    "sub_class": "Precious Metals",     "region": "Global"},
    "SLV":  {"name": "Silver",                     "class": "Commodity",    "sub_class": "Precious Metals",     "region": "Global"},
    "DBC":  {"name": "Commodity Index",            "class": "Commodity",    "sub_class": "Broad Commodity",     "region": "Global"},
    "USO":  {"name": "Crude Oil",                  "class": "Commodity",    "sub_class": "Energy Commodity",    "region": "Global"},

    # --- REITs ---
    "VNQ":  {"name": "Vanguard Real Estate",       "class": "Real Estate",  "sub_class": "US REITs",            "region": "US"},
    "VNQI": {"name": "Vanguard Intl Real Estate",  "class": "Real Estate",  "sub_class": "Intl REITs",          "region": "International"},

    # --- Volatilidade / Hedge ---
    "VIXY": {"name": "VIX Short-Term Futures",     "class": "Volatility",   "sub_class": "VIX Futures",         "region": "US"},
}

# --- Indicadores Macro / Benchmarks (proxies via Yahoo) ---
MACRO_INDICATORS = {
    "^VIX":    {"name": "CBOE Volatility Index",    "type": "Volatility",   "description": "Medo do mercado — regime detection"},
    "^TNX":    {"name": "US 10Y Treasury Yield",     "type": "Rates",        "description": "Benchmark de juros longos"},
    "^TYX":    {"name": "US 30Y Treasury Yield",     "type": "Rates",        "description": "Juros ultra-longos — term premium"},
    "^IRX":    {"name": "US 13-Week T-Bill",         "type": "Rates",        "description": "Proxy da risk-free rate"},
    "DX-Y.NYB":{"name": "US Dollar Index (DXY)",     "type": "Currency",     "description": "Força do dólar — impacto em EM e commodities"},
    "BRL=X":   {"name": "USD/BRL",                   "type": "Currency",     "description": "Câmbio Brasil — hedge e exposição"},
    "CL=F":    {"name": "Crude Oil Futures",          "type": "Commodity",    "description": "Proxy de inflação e ciclo econômico"},
    "GC=F":    {"name": "Gold Futures",               "type": "Commodity",    "description": "Safe haven — correlação inversa com real rates"},
    "^GSPC":   {"name": "S&P 500 Index",              "type": "Benchmark",    "description": "Benchmark principal equity"},
    "^IXIC":   {"name": "Nasdaq Composite",           "type": "Benchmark",    "description": "Benchmark growth/tech"},
    "^BVSP":   {"name": "Ibovespa",                   "type": "Benchmark",    "description": "Benchmark Brasil"},
}


# ===========================================================================
# 2. CAPTURA DE DADOS
# ===========================================================================

def fetch_data(tickers: dict, period: str = "5y", interval: str = "1d") -> pd.DataFrame:
    """
    Captura preços ajustados de fechamento via Yahoo Finance.
    Tenta download em lote primeiro; se falhar, baixa individualmente.
    """
    symbols = list(tickers.keys())
    print(f"\n📡 Baixando dados de {len(symbols)} ativos ({period}, {interval})...")

    try:
        # Tentativa em lote
        data = yf.download(symbols, period=period, interval=interval,
                           auto_adjust=True, progress=True, threads=True)

        if isinstance(data.columns, pd.MultiIndex):
            prices = data["Close"]
        else:
            prices = data[["Close"]]
            prices.columns = symbols

        prices = prices.dropna(axis=1, how="all")
    except Exception as e:
        print(f"  ⚠️  Download em lote falhou ({e}). Tentando individualmente...")
        prices = pd.DataFrame()

    # Fallback: download individual para tickers que falharam
    missing = set(symbols) - set(prices.columns) if not prices.empty else set(symbols)
    if missing:
        print(f"  🔄 Baixando {len(missing)} ativos individualmente...")
        for ticker in missing:
            try:
                t = yf.Ticker(ticker)
                hist = t.history(period=period, interval=interval, auto_adjust=True)
                if not hist.empty and "Close" in hist.columns:
                    prices[ticker] = hist["Close"]
                    print(f"    ✅ {ticker}")
                else:
                    print(f"    ❌ {ticker} — sem dados")
            except Exception as e:
                print(f"    ❌ {ticker} — {e}")

    prices = prices.dropna(axis=1, how="all")

    if prices.empty:
        raise RuntimeError("❌ Nenhum dado capturado. Verifique sua conexão com a internet.")

    final_missing = set(symbols) - set(prices.columns)
    if final_missing:
        print(f"\n  ⚠️  Ativos não disponíveis: {final_missing}")

    print(f"\n  ✅ {len(prices.columns)} ativos capturados | {prices.index[0].date()} → {prices.index[-1].date()}")
    return prices


# ===========================================================================
# 3. CÁLCULO DE MÉTRICAS QUANTITATIVAS
# ===========================================================================

def compute_metrics(prices: pd.DataFrame, rf_annual: float = 0.05) -> pd.DataFrame:
    """
    Calcula métricas de retorno, risco, momentum e eficiência para cada ativo.
    rf_annual: taxa livre de risco anualizada (default 5% — proxy da T-Bill atual).
    """
    returns = prices.pct_change().dropna()
    rf_daily = (1 + rf_annual) ** (1/252) - 1

    metrics = {}

    for col in returns.columns:
        r = returns[col].dropna()
        if len(r) < 60:  # mínimo ~3 meses
            continue

        p = prices[col].dropna()

        # --- Retornos acumulados ---
        ret_1m  = p.iloc[-1] / p.iloc[-min(21, len(p))]  - 1 if len(p) >= 21  else np.nan
        ret_3m  = p.iloc[-1] / p.iloc[-min(63, len(p))]  - 1 if len(p) >= 63  else np.nan
        ret_6m  = p.iloc[-1] / p.iloc[-min(126, len(p))] - 1 if len(p) >= 126 else np.nan
        ret_12m = p.iloc[-1] / p.iloc[-min(252, len(p))] - 1 if len(p) >= 252 else np.nan
        ret_ytd = p.iloc[-1] / p.loc[p.index >= f"{p.index[-1].year}-01-01"].iloc[0] - 1

        # --- Volatilidade ---
        vol_annual = r.std() * np.sqrt(252)
        vol_3m = r.iloc[-min(63, len(r)):].std() * np.sqrt(252) if len(r) >= 63 else np.nan

        # --- Sharpe Ratio ---
        excess = r - rf_daily
        sharpe = (excess.mean() / r.std()) * np.sqrt(252) if r.std() > 0 else np.nan

        # --- Sortino Ratio ---
        downside = r[r < 0]
        sortino = (excess.mean() / downside.std()) * np.sqrt(252) if len(downside) > 0 and downside.std() > 0 else np.nan

        # --- Maximum Drawdown ---
        cumulative = (1 + r).cumprod()
        rolling_max = cumulative.cummax()
        drawdowns = cumulative / rolling_max - 1
        max_dd = drawdowns.min()

        # --- Calmar Ratio ---
        ret_annual = (1 + r.mean()) ** 252 - 1
        calmar = ret_annual / abs(max_dd) if max_dd != 0 else np.nan

        # --- Skewness & Kurtosis (distribuição de retornos) ---
        skew = r.skew()
        kurt = r.kurtosis()  # excess kurtosis

        # --- Momentum Score (composite) ---
        # Média ponderada dos retornos de 1, 3, 6, 12 meses
        mom_components = [ret_1m, ret_3m, ret_6m, ret_12m]
        mom_weights = [0.4, 0.3, 0.2, 0.1]  # mais peso no recente
        valid_mom = [(c, w) for c, w in zip(mom_components, mom_weights) if not np.isnan(c)]
        if valid_mom:
            momentum_score = sum(c * w for c, w in valid_mom) / sum(w for _, w in valid_mom)
        else:
            momentum_score = np.nan

        # --- Trend Signal (SMA crossover) ---
        sma_50  = p.rolling(50).mean().iloc[-1]  if len(p) >= 50  else np.nan
        sma_200 = p.rolling(200).mean().iloc[-1] if len(p) >= 200 else np.nan
        price_last = p.iloc[-1]
        trend_signal = (
            "Strong Bull" if price_last > sma_50 and price_last > sma_200 and sma_50 > sma_200
            else "Bull" if price_last > sma_200
            else "Bear" if price_last < sma_50 and price_last < sma_200 and sma_50 < sma_200
            else "Weak Bear"
        )

        # --- Volatility Regime ---
        vol_ratio = vol_3m / vol_annual if vol_annual > 0 and not np.isnan(vol_3m) else np.nan
        vol_regime = (
            "Low Vol" if vol_ratio and vol_ratio < 0.8
            else "Normal" if vol_ratio and vol_ratio < 1.2
            else "High Vol" if vol_ratio
            else "N/A"
        )

        metrics[col] = {
            "Ret_1M_%":       round(ret_1m  * 100, 2) if not np.isnan(ret_1m)  else np.nan,
            "Ret_3M_%":       round(ret_3m  * 100, 2) if not np.isnan(ret_3m)  else np.nan,
            "Ret_6M_%":       round(ret_6m  * 100, 2) if not np.isnan(ret_6m)  else np.nan,
            "Ret_12M_%":      round(ret_12m * 100, 2) if not np.isnan(ret_12m) else np.nan,
            "Ret_YTD_%":      round(ret_ytd * 100, 2),
            "Vol_Annual_%":   round(vol_annual * 100, 2),
            "Vol_3M_%":       round(vol_3m * 100, 2) if not np.isnan(vol_3m) else np.nan,
            "Sharpe":         round(sharpe, 3) if not np.isnan(sharpe) else np.nan,
            "Sortino":        round(sortino, 3) if not np.isnan(sortino) else np.nan,
            "Max_Drawdown_%": round(max_dd * 100, 2),
            "Calmar":         round(calmar, 3) if not np.isnan(calmar) else np.nan,
            "Skewness":       round(skew, 3),
            "Kurtosis":       round(kurt, 3),
            "Momentum_Score": round(momentum_score, 4) if not np.isnan(momentum_score) else np.nan,
            "Trend":          trend_signal,
            "Vol_Regime":     vol_regime,
        }

    return pd.DataFrame(metrics).T


# ===========================================================================
# 4. CLASSIFICAÇÃO E RANKING
# ===========================================================================

def classify_and_rank(metrics_df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """
    Adiciona metadados e cria rankings compostos.
    """
    df = metrics_df.copy()

    # Adicionar metadados
    df["Asset_Name"]  = df.index.map(lambda x: metadata.get(x, {}).get("name", ""))
    df["Asset_Class"] = df.index.map(lambda x: metadata.get(x, {}).get("class", metadata.get(x, {}).get("type", "")))
    df["Sub_Class"]   = df.index.map(lambda x: metadata.get(x, {}).get("sub_class", metadata.get(x, {}).get("description", "")))
    df["Region"]      = df.index.map(lambda x: metadata.get(x, {}).get("region", ""))

    # --- Composite Score (rank-based) ---
    # Combina Sharpe, Momentum, Sortino e penaliza por drawdown
    rank_cols = {
        "Sharpe":          {"ascending": False, "weight": 0.30},
        "Momentum_Score":  {"ascending": False, "weight": 0.25},
        "Sortino":         {"ascending": False, "weight": 0.20},
        "Max_Drawdown_%":  {"ascending": False, "weight": 0.15},  # mais negativo = pior, rank desc
        "Vol_Annual_%":    {"ascending": True,  "weight": 0.10},  # menor vol = melhor
    }

    composite = pd.Series(0.0, index=df.index)
    n = len(df)

    for col, params in rank_cols.items():
        if col in df.columns:
            ranked = df[col].rank(ascending=params["ascending"], na_option="bottom")
            # Normalizar rank para [0, 1]
            composite += (ranked / n) * params["weight"]

    df["Composite_Score"] = round(composite, 4)
    df["Rank"] = df["Composite_Score"].rank(ascending=False).astype(int)

    # --- Classificação Qualitativa ---
    def quality_tier(score):
        if score >= 0.75: return "⭐ Top Tier"
        elif score >= 0.55: return "✅ Above Average"
        elif score >= 0.35: return "➖ Average"
        else: return "⚠️ Below Average"

    df["Tier"] = df["Composite_Score"].apply(quality_tier)

    # Reordenar colunas
    front_cols = ["Rank", "Asset_Name", "Asset_Class", "Sub_Class", "Region", "Tier",
                  "Composite_Score", "Trend", "Vol_Regime"]
    metric_cols = [c for c in df.columns if c not in front_cols]
    df = df[front_cols + metric_cols]
    df = df.sort_values("Rank")

    return df


# ===========================================================================
# 5. CORRELAÇÃO ENTRE CLASSES
# ===========================================================================

def compute_correlation_matrix(prices: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Matriz de correlação rolling (últimos `window` dias)."""
    returns = prices.pct_change().dropna()
    recent = returns.iloc[-window:]
    corr = recent.corr()
    return corr.round(3)


# ===========================================================================
# 6. TERM SPREAD & REGIME MACRO
# ===========================================================================

def compute_macro_signals(macro_prices: pd.DataFrame) -> dict:
    """Calcula sinais macro derivados dos indicadores."""
    signals = {}

    # Term Spread (10Y - 3M) — proxy do yield curve
    if "^TNX" in macro_prices.columns and "^IRX" in macro_prices.columns:
        tnx = macro_prices["^TNX"].dropna()
        irx = macro_prices["^IRX"].dropna()
        if len(tnx) > 0 and len(irx) > 0:
            spread = tnx.iloc[-1] - irx.iloc[-1]
            signals["Term_Spread"] = round(spread, 3)
            signals["Yield_Curve"] = "Normal" if spread > 0.5 else "Flat" if spread > -0.1 else "Inverted"

    # VIX Regime
    if "^VIX" in macro_prices.columns:
        vix = macro_prices["^VIX"].dropna()
        if len(vix) > 0:
            vix_current = vix.iloc[-1]
            vix_avg = vix.rolling(252).mean().iloc[-1] if len(vix) >= 252 else vix.mean()
            signals["VIX_Current"] = round(vix_current, 2)
            signals["VIX_Avg_1Y"] = round(vix_avg, 2)
            signals["VIX_Regime"] = (
                "Low Fear" if vix_current < 15
                else "Normal" if vix_current < 25
                else "Elevated" if vix_current < 35
                else "Panic"
            )

    # DXY Trend
    if "DX-Y.NYB" in macro_prices.columns:
        dxy = macro_prices["DX-Y.NYB"].dropna()
        if len(dxy) >= 200:
            sma200 = dxy.rolling(200).mean().iloc[-1]
            signals["DXY_Current"] = round(dxy.iloc[-1], 2)
            signals["DXY_Trend"] = "Strong Dollar" if dxy.iloc[-1] > sma200 else "Weak Dollar"

    # USD/BRL
    if "BRL=X" in macro_prices.columns:
        brl = macro_prices["BRL=X"].dropna()
        if len(brl) > 0:
            signals["USDBRL_Current"] = round(brl.iloc[-1], 4)
            if len(brl) >= 252:
                brl_1y = brl.iloc[-1] / brl.iloc[-252] - 1
                signals["USDBRL_Chg_1Y_%"] = round(brl_1y * 100, 2)

    return signals


# ===========================================================================
# 7. EXECUÇÃO PRINCIPAL
# ===========================================================================

def main():
    print("=" * 80)
    print("  ETF PORTFOLIO UNIVERSE — Captura, Classificação e Análise Quantitativa")
    print("=" * 80)

    # --- Capturar ETFs ---
    etf_prices = fetch_data(ETF_UNIVERSE, period="5y")

    # --- Capturar Indicadores Macro ---
    macro_prices = fetch_data(MACRO_INDICATORS, period="5y")

    # --- Calcular Métricas dos ETFs ---
    print("\n📊 Calculando métricas quantitativas...")
    etf_metrics = compute_metrics(etf_prices)

    # --- Classificar e Ranquear ---
    all_metadata = {**ETF_UNIVERSE, **MACRO_INDICATORS}
    etf_classified = classify_and_rank(etf_metrics, all_metadata)

    # --- Sinais Macro ---
    print("\n🌍 Analisando sinais macro...")
    macro_signals = compute_macro_signals(macro_prices)

    # --- Métricas dos indicadores macro (para referência) ---
    macro_metrics = compute_metrics(macro_prices)

    # --- Matriz de Correlação (ETFs) ---
    print("\n🔗 Calculando matriz de correlação (últimos 252 dias)...")
    corr_matrix = compute_correlation_matrix(etf_prices, window=252)

    # ===========================================================
    # OUTPUTS
    # ===========================================================

    # 1. Ranking Geral
    print("\n" + "=" * 80)
    print("  📋 RANKING GERAL DE ETFs")
    print("=" * 80)
    display_cols = ["Rank", "Asset_Name", "Asset_Class", "Tier", "Composite_Score",
                    "Sharpe", "Ret_12M_%", "Vol_Annual_%", "Max_Drawdown_%",
                    "Momentum_Score", "Trend", "Vol_Regime"]
    print(etf_classified[display_cols].to_string())

    # 2. Ranking por Classe
    print("\n" + "=" * 80)
    print("  📊 TOP ETFs POR CLASSE DE ATIVO")
    print("=" * 80)
    for asset_class in etf_classified["Asset_Class"].unique():
        subset = etf_classified[etf_classified["Asset_Class"] == asset_class]
        print(f"\n--- {asset_class} ---")
        print(subset[["Rank", "Asset_Name", "Composite_Score", "Sharpe",
                       "Ret_12M_%", "Vol_Annual_%", "Trend"]].to_string())

    # 3. Sinais Macro
    print("\n" + "=" * 80)
    print("  🌍 SINAIS MACRO ATUAIS")
    print("=" * 80)
    for k, v in macro_signals.items():
        print(f"  {k:.<30} {v}")

    # 4. Pares de Alta Correlação (>0.8) e Baixa Correlação (<0.1)
    print("\n" + "=" * 80)
    print("  🔗 CORRELAÇÕES NOTÁVEIS (últimos 252 dias)")
    print("=" * 80)
    print("\n  Alta correlação (>0.80) — cuidado com redundância:")
    for i in range(len(corr_matrix)):
        for j in range(i+1, len(corr_matrix)):
            val = corr_matrix.iloc[i, j]
            if abs(val) > 0.80:
                print(f"    {corr_matrix.index[i]:>6} ↔ {corr_matrix.columns[j]:<6}  ρ = {val:.3f}")

    print("\n  Baixa/negativa correlação (<0.10) — diversificação:")
    for i in range(len(corr_matrix)):
        for j in range(i+1, len(corr_matrix)):
            val = corr_matrix.iloc[i, j]
            if abs(val) < 0.10:
                print(f"    {corr_matrix.index[i]:>6} ↔ {corr_matrix.columns[j]:<6}  ρ = {val:.3f}")

    # ===========================================================
    # SALVAR RESULTADOS
    # ===========================================================
    output_dir = "/home/lisan/Modelos/"

    # CSV com ranking completo
    etf_classified.to_csv(f"{output_dir}/etf_ranking_completo.csv")

    # CSV com correlações
    corr_matrix.to_csv(f"{output_dir}/etf_correlation_matrix.csv")

    # CSV com métricas macro
    macro_metrics.to_csv(f"{output_dir}/macro_indicators_metrics.csv")

    # Resumo executivo em texto
    with open(f"{output_dir}/resumo_executivo.txt", "w") as f:
        f.write("=" * 80 + "\n")
        f.write("  RESUMO EXECUTIVO — ETF Portfolio Universe\n")
        f.write(f"  Data: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n")
        f.write("=" * 80 + "\n\n")

        f.write("SINAIS MACRO\n")
        f.write("-" * 40 + "\n")
        for k, v in macro_signals.items():
            f.write(f"  {k:.<30} {v}\n")

        f.write(f"\n\nTOP 10 ETFs (Composite Score)\n")
        f.write("-" * 40 + "\n")
        top10 = etf_classified.head(10)
        for _, row in top10.iterrows():
            f.write(f"  #{int(row['Rank']):>2}  {row.name:<6} {row['Asset_Name']:<30} "
                    f"Score={row['Composite_Score']:.4f}  Sharpe={row['Sharpe']}  "
                    f"Trend={row['Trend']}\n")

        f.write(f"\n\nBOTTOM 5 ETFs (Composite Score)\n")
        f.write("-" * 40 + "\n")
        bottom5 = etf_classified.tail(5)
        for _, row in bottom5.iterrows():
            f.write(f"  #{int(row['Rank']):>2}  {row.name:<6} {row['Asset_Name']:<30} "
                    f"Score={row['Composite_Score']:.4f}  Sharpe={row['Sharpe']}  "
                    f"Trend={row['Trend']}\n")

        f.write(f"\n\nPARES DE ALTA CORRELAÇÃO (>0.80)\n")
        f.write("-" * 40 + "\n")
        for i in range(len(corr_matrix)):
            for j in range(i+1, len(corr_matrix)):
                val = corr_matrix.iloc[i, j]
                if abs(val) > 0.80:
                    f.write(f"    {corr_matrix.index[i]:>6} ↔ {corr_matrix.columns[j]:<6}  ρ = {val:.3f}\n")

    print(f"\n\n💾 Arquivos salvos em {output_dir}/:")
    print(f"   • etf_ranking_completo.csv")
    print(f"   • etf_correlation_matrix.csv")
    print(f"   • macro_indicators_metrics.csv")
    print(f"   • resumo_executivo.txt")
    print("\n✅ Análise concluída.")

    return etf_classified, corr_matrix, macro_signals


if __name__ == "__main__":
    results, corr, macro = main()