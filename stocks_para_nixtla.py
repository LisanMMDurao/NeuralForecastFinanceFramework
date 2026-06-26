"""
Pipeline: dados brutos de ações → retornos + fatores técnicos + factor zoo
+ fatores macro → DataFrame no formato Nixtla com exógenas históricas.

Reaproveita:
- stockdata.py  : catálogo `CATALOGO_ACOES` (chave snake_case -> ticker yfinance)
- transformadados.py : conceito de formato Nixtla (unique_id, ds, y, ...)
- data_06_factor_models.ipynb : famílias de fatores e funções macro

Entrega:
    DataFrame Nixtla LONG, uma linha por (unique_id, ds), colunas:
    unique_id, ds, y, <fatores técnicos>, <factor zoo>, <macro>, <betas macro>

`y` é o log-retorno diário. Todas as exógenas são past-only (não vazam o futuro).
São, portanto, **variáveis exógenas históricas** (hist_exog_list) — não futuras.
"""

from __future__ import annotations

import json
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# yfinance só é importado quando necessário (lazy)
warnings.filterwarnings("ignore")


# ============================================================================
# 1. CATÁLOGO  (importado do stockdata.py — fonte única da verdade)
# ============================================================================
# Em produção, faça:  from stockdata import CATALOGO_ACOES
# Aqui, importamos via path para o script rodar standalone.

def _carregar_catalogo(stockdata_path: str | Path) -> Dict[str, object]:
    """Carrega CATALOGO_ACOES de stockdata.py SEM disparar código de exemplo.

    Lê o arquivo como texto e executa apenas até o primeiro `if __name__ == "__main__":`
    (e até qualquer código de execução residual abaixo dele). Assim, se o script
    tiver linhas órfãs que usam variáveis do bloco __main__, elas são ignoradas.
    """
    src = Path(stockdata_path).read_text(encoding="utf-8")
    # Trunca no primeiro `if __name__` (qualquer forma)
    import re
    m = re.search(r'^\s*if\s+__name__\s*==\s*["\']__main__["\']\s*:', src, re.M)
    if m:
        src = src[: m.start()]
    ns: Dict[str, object] = {"__name__": "stockdata_loader", "__file__": str(stockdata_path)}
    exec(compile(src, str(stockdata_path), "exec"), ns)
    if "CATALOGO_ACOES" not in ns:
        raise RuntimeError(
            f"CATALOGO_ACOES não encontrado em {stockdata_path}. "
            f"Variáveis disponíveis: {[k for k in ns if not k.startswith('_')][:20]}"
        )
    return ns["CATALOGO_ACOES"]


# ============================================================================
# 2. DOWNLOAD DE OHLCV  (precisamos de volume p/ fatores de liquidez)
# ============================================================================

@dataclass
class DownloadConfig:
    start_date: str = "2020-01-01"
    end_date: Optional[str] = None         # None -> hoje
    max_workers: int = 10
    cache_dir: str = "./cache_stocks"
    auto_adjust: bool = True               # ajusta preços por splits/dividends


def _normalizar_ohlcv(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Normaliza índice de datas (sem tz, dias úteis, dedup) e renomeia colunas."""
    if df.empty:
        return df
    df = df.copy()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index = pd.to_datetime(df.index).normalize()
    df = df[~df.index.duplicated(keep="last")]
    df = df[df.index.dayofweek < 5]
    df = df.sort_index()
    df.index.name = "date"
    # yfinance retorna colunas multi-level às vezes — achata
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    # Mantém só OHLCV; em alguns mercados Volume pode vir 0/NaN
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep]
    df["ticker"] = ticker
    return df


def baixar_ohlcv(catalogo: Dict, cfg: DownloadConfig) -> pd.DataFrame:
    """Baixa OHLCV diário para todas as ações do catálogo, em paralelo, com cache.

    Retorna DataFrame LONG com índice = date e coluna 'ticker'.
    """
    import yfinance as yf
    Path(cfg.cache_dir).mkdir(parents=True, exist_ok=True)
    cache_file = Path(cfg.cache_dir) / (
        f"ohlcv_{cfg.start_date}_{cfg.end_date or 'today'}.parquet"
    )
    if cache_file.exists():
        print(f"  [cache] {cache_file}")
        return pd.read_parquet(cache_file)

    end_date = cfg.end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
    print(f"  baixando OHLCV: {len(catalogo)} ações | {cfg.start_date} → {end_date}")

    # nome_curto (snake_case) -> ticker yfinance
    items: List[tuple[str, str]] = [(k, v.ticker) for k, v in catalogo.items()]

    def _baixar_uma(nome_ticker):
        nome, ticker = nome_ticker
        try:
            df = yf.download(ticker, start=cfg.start_date, end=end_date,
                             auto_adjust=cfg.auto_adjust, progress=False, timeout=20)
            df = _normalizar_ohlcv(df, ticker)
            if len(df) < 30:
                return nome, None
            df["unique_id"] = nome     # << identificador Nixtla
            return nome, df
        except Exception as e:
            warnings.warn(f"falha {nome} ({ticker}): {e}")
            return nome, None

    resultados: Dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=cfg.max_workers) as ex:
        futs = {ex.submit(_baixar_uma, it): it for it in items}
        for i, f in enumerate(as_completed(futs), 1):
            nome, df = f.result()
            if df is not None:
                resultados[nome] = df
            print(f"    [{i:3}/{len(items)}] {nome}: {'OK' if df is not None else 'SEM_DADOS'}")

    if not resultados:
        raise RuntimeError("nenhuma ação baixada com sucesso")

    panel = pd.concat(resultados.values()).sort_index()
    panel.to_parquet(cache_file)
    print(f"  salvo: {cache_file}  ({len(panel):,} linhas, {panel['unique_id'].nunique()} ativos)")
    return panel


def _pivot(panel: pd.DataFrame, field: str) -> pd.DataFrame:
    """Long -> wide:  index=date, columns=unique_id, values=<field>."""
    return panel.reset_index().pivot_table(
        index="date", columns="unique_id", values=field, aggfunc="last"
    )


# ============================================================================
# 3. RETORNOS  (alvo `y`)
# ============================================================================

def calcular_retorno_log(close_wide: pd.DataFrame) -> pd.DataFrame:
    """Retorno log diário; primeira linha vira NaN."""
    return np.log(close_wide / close_wide.shift(1))


# ============================================================================
# 4. FATORES TÉCNICOS  (OHLCV-based, em frequência diária)
# ============================================================================

def fatores_tecnicos(open_w, high_w, low_w, close_w, volume_w) -> Dict[str, pd.DataFrame]:
    """RSI(14), MACD-hist, Bollinger %B, ATR/Close, OBV, VWAP-relative."""
    # RSI(14) — Wilder simplificado
    delta = close_w.diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = (-delta.clip(upper=0)).rolling(14).mean()
    rs = up / down.replace(0, np.nan)
    rsi_14 = 100 - 100 / (1 + rs)

    # MACD histograma (12/26/9)
    ema12 = close_w.ewm(span=12, adjust=False).mean()
    ema26 = close_w.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal

    # Bollinger %B (20, 2σ)
    ma20 = close_w.rolling(20).mean()
    sd20 = close_w.rolling(20).std()
    bb_pct = (close_w - (ma20 - 2 * sd20)) / (4 * sd20 + 1e-10)

    # ATR(14) normalizado
    tr = pd.concat([
        (high_w - low_w),
        (high_w - close_w.shift(1)).abs(),
        (low_w - close_w.shift(1)).abs(),
    ]).groupby(level=0).max()
    atr_14 = tr.rolling(14).mean()
    atr_norm = atr_14 / close_w

    # OBV (cum volume sinalizado pelo retorno)
    sign = np.sign(close_w.diff()).fillna(0)
    obv = (sign * volume_w.fillna(0)).cumsum()
    obv_z = (obv - obv.rolling(63).mean()) / (obv.rolling(63).std() + 1e-10)

    # VWAP-relative (proxy: ((H+L+C)/3 * V) cumulativo / V cumulativo, janela 21)
    typical = (high_w + low_w + close_w) / 3
    vwap_21 = (typical * volume_w).rolling(21).sum() / volume_w.rolling(21).sum()
    vwap_rel = close_w / vwap_21 - 1

    return {
        "rsi_14":     rsi_14,
        "macd_hist":  macd_hist,
        "bb_pct":     bb_pct,
        "atr_norm":   atr_norm,
        "obv_z63":    obv_z,
        "vwap_rel21": vwap_rel,
    }


# ============================================================================
# 5. FACTOR ZOO  (momentum, volatility, liquidity)
# ============================================================================

def fatores_momentum(close_w: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Momentum clássico (escala diária; 252 ~ 1 ano útil, 21 ~ 1 mês)."""
    ret = close_w.pct_change()
    return {
        "mom_252_21":  ret.rolling(252).sum() - ret.rolling(21).sum(),
        "mom_126_21":  ret.rolling(126).sum() - ret.rolling(21).sum(),
        "mom_63_21":   ret.rolling(63).sum()  - ret.rolling(21).sum(),
        "reversal_21": -ret.rolling(21).sum(),
        "high_252w":   close_w / close_w.rolling(252).max(),
    }


def fatores_volatilidade(close_w: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    ret = close_w.pct_change()
    return {
        "rvol_63":     ret.rolling(63).std() * np.sqrt(252),
        "rvol_21":     ret.rolling(21).std() * np.sqrt(252),
        "skew_63":     ret.rolling(63).skew(),
        "kurt_63":     ret.rolling(63).kurt(),
        "max_ret_21":  ret.rolling(21).max(),
        "min_ret_21":  ret.rolling(21).min(),
    }


def fatores_liquidez(close_w: pd.DataFrame, volume_w: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    ret_abs = close_w.pct_change().abs()
    dollar_vol = (close_w * volume_w).replace(0, np.nan)
    amihud = (ret_abs / dollar_vol * 1e9).rolling(21).mean()    # escalado
    turnover = np.log1p(volume_w.rolling(21).sum())
    return {
        "amihud_21":   amihud,
        "turnover_21": turnover,
    }


# ============================================================================
# 6. FATORES MACRO  (mesmos para todas as ações, broadcast por data)
# ============================================================================

def macro_selic_diaria(start: str, end: str) -> pd.Series:
    """Selic CDI diária do BCB (série 12), em fração ao dia."""
    url = (f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados"
           f"?formato=json&dataInicial={pd.Timestamp(start).strftime('%d/%m/%Y')}"
           f"&dataFinal={pd.Timestamp(end).strftime('%d/%m/%Y')}")
    try:
        with urllib.request.urlopen(url, timeout=15) as r:
            data = json.loads(r.read())
        df = pd.DataFrame(data)
        df["data"] = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["valor"] = pd.to_numeric(df["valor"], errors="coerce") / 100
        return df.set_index("data")["valor"].rename("rf_br")
    except Exception as e:
        warnings.warn(f"BCB API falhou ({e}) — usando proxy constante.")
        idx = pd.bdate_range(start, end)
        return pd.Series(0.1375 / 252, index=idx, name="rf_br")


def macro_fama_french_diario(start: str, end: str) -> pd.DataFrame:
    """Fama-French 5 fatores DIÁRIOS via pandas_datareader."""
    try:
        import pandas_datareader.data as web
        ff = web.DataReader("F-F_Research_Data_5_Factors_2x3_daily",
                            "famafrench", start=start, end=end)[0]
        ff = ff / 100
        ff.index = pd.to_datetime(ff.index)
        ff.index.name = "date"
        return ff.rename(columns={"Mkt-RF": "mkt_rf", "SMB": "smb",
                                  "HML": "hml", "RMW": "rmw",
                                  "CMA": "cma", "RF": "rf_us"})
    except Exception as e:
        warnings.warn(f"Fama-French falhou ({e}) — usando proxy zero.")
        idx = pd.bdate_range(start, end)
        return pd.DataFrame({c: 0.0 for c in
                             ["mkt_rf", "smb", "hml", "rmw", "cma", "rf_us"]},
                            index=idx)


def macro_via_yfinance(start: str, end: str) -> pd.DataFrame:
    """VIX (nível), BRL/USD (retorno), DXY (retorno) — diários."""
    import yfinance as yf
    def _dl(tk, col_name, as_return):
        try:
            df = yf.download(tk, start=start, end=end,
                             auto_adjust=True, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
            s = df["Close"]
            if s.index.tz is not None:
                s.index = s.index.tz_localize(None)
            s.index = s.index.normalize()
            s = s[s.index.dayofweek < 5]
            return (s.pct_change() if as_return else s).rename(col_name)
        except Exception as e:
            warnings.warn(f"yf {tk} falhou ({e})")
            return pd.Series(dtype=float, name=col_name)

    vix     = _dl("^VIX",  "vix",     as_return=False)
    brl_ret = _dl("BRL=X", "brl_ret", as_return=True)
    dxy_ret = _dl("DX-Y.NYB", "dxy_ret", as_return=True)
    df = pd.concat([vix, brl_ret, dxy_ret], axis=1).sort_index()
    df.index.name = "date"
    return df


def juntar_macro(start: str, end: str) -> pd.DataFrame:
    """Concatena todas as fontes macro num único frame diário (index=date)."""
    parts = [
        macro_selic_diaria(start, end).to_frame(),
        macro_fama_french_diario(start, end),
        macro_via_yfinance(start, end),
    ]
    macro = pd.concat(parts, axis=1).sort_index()
    macro.index = pd.to_datetime(macro.index).normalize()
    macro = macro[~macro.index.duplicated(keep="last")]
    return macro.ffill()        # carry forward para feriados específicos


# ============================================================================
# 7. EXPOSIÇÕES (BETAS ROLLING) A FATORES MACRO
# ============================================================================

def rolling_beta(ret_w: pd.DataFrame, factor: pd.Series, window: int = 63) -> pd.DataFrame:
    """Beta rolling: cov(asset, factor)/var(factor)."""
    f = factor.reindex(ret_w.index)
    cov = ret_w.rolling(window).cov(f)
    var = f.rolling(window).var()
    return cov.divide(var.replace(0, np.nan), axis=0)


def exposicoes_macro(ret_w: pd.DataFrame, macro: pd.DataFrame,
                     fatores: List[str] = ("mkt_rf", "vix", "brl_ret"),
                     window: int = 63) -> Dict[str, pd.DataFrame]:
    out = {}
    for f in fatores:
        if f in macro.columns:
            out[f"beta_{f}"] = rolling_beta(ret_w, macro[f], window)
    return out


# ============================================================================
# 8. EMPILHAMENTO PARA FORMATO NIXTLA
# ============================================================================

def _stack(df_wide: pd.DataFrame, value_name: str) -> pd.DataFrame:
    """wide (date × unique_id) -> long (unique_id, ds, <value_name>)."""
    out = df_wide.stack(future_stack=True).rename(value_name).reset_index()
    out = out.rename(columns={"date": "ds"})
    return out


def montar_nixtla(retornos_w: pd.DataFrame,
                  fatores_dict: Dict[str, pd.DataFrame],
                  macro_df: pd.DataFrame,
                  min_features_validas: float = 0.6) -> pd.DataFrame:
    """Junta tudo num único DataFrame Nixtla long.

    Args:
        retornos_w: log-retorno wide (index=date, columns=unique_id) -> vira `y`.
        fatores_dict: nome_fator -> DataFrame wide igual ao retornos_w.
        macro_df: macro diário (index=date) — broadcast para todas as ações.
        min_features_validas: dropa linhas com fração de NaN > (1 - este valor).

    Returns:
        DataFrame Nixtla long: unique_id, ds, y, <features...>.
    """
    # 1) target
    nx = _stack(retornos_w, "y")

    # 2) fatores por ação (técnicos + zoo + betas) — todos com mesma malha
    for nome, df_w in fatores_dict.items():
        nx = nx.merge(_stack(df_w, nome), on=["unique_id", "ds"], how="left")

    # 3) macro: broadcast por data
    macro = macro_df.copy()
    macro.index = pd.to_datetime(macro.index).normalize()
    macro = macro.reset_index().rename(columns={"date": "ds"})
    nx = nx.merge(macro, on="ds", how="left")

    # 4) limpeza final
    nx = nx.replace([np.inf, -np.inf], np.nan)
    nx = nx.dropna(subset=["y"])                    # alvo precisa existir
    n_cols = nx.shape[1] - 3                        # ignora unique_id, ds, y
    thresh = int(n_cols * min_features_validas) + 3
    nx = nx.dropna(thresh=thresh)

    # ordem padrão Nixtla
    cols = ["unique_id", "ds", "y"] + [c for c in nx.columns if c not in ("unique_id", "ds", "y")]
    return nx[cols].sort_values(["unique_id", "ds"]).reset_index(drop=True)


# ============================================================================
# 9. PIPELINE COMPLETO
# ============================================================================

def pipeline_completo(stockdata_path: str | Path,
                      start_date: str = "2020-01-01",
                      end_date: Optional[str] = None,
                      cache_dir: str = "./cache_stocks",
                      save_path: Optional[str | Path] = None) -> pd.DataFrame:
    """End-to-end: catálogo -> OHLCV -> retornos -> fatores -> macro -> Nixtla."""

    print("[1/6] Carregando catálogo...")
    catalogo = _carregar_catalogo(stockdata_path)
    print(f"      {len(catalogo)} ações no catálogo")

    print("[2/6] Baixando OHLCV...")
    panel = baixar_ohlcv(
        catalogo,
        DownloadConfig(start_date=start_date, end_date=end_date, cache_dir=cache_dir),
    )

    open_w   = _pivot(panel, "Open")
    high_w   = _pivot(panel, "High")
    low_w    = _pivot(panel, "Low")
    close_w  = _pivot(panel, "Close")
    volume_w = _pivot(panel, "Volume").fillna(0.0)

    print("[3/6] Calculando retornos (log) — alvo `y`...")
    ret_log = calcular_retorno_log(close_w)

    print("[4/6] Calculando fatores técnicos + factor zoo...")
    feats: Dict[str, pd.DataFrame] = {}
    feats.update(fatores_tecnicos(open_w, high_w, low_w, close_w, volume_w))
    feats.update(fatores_momentum(close_w))
    feats.update(fatores_volatilidade(close_w))
    feats.update(fatores_liquidez(close_w, volume_w))
    print(f"      {len(feats)} fatores por ação calculados")

    print("[5/6] Coletando fatores macro + betas rolling...")
    end_eff = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
    macro = juntar_macro(start_date, end_eff)
    ret_simples = close_w.pct_change()                      # p/ betas
    betas = exposicoes_macro(ret_simples, macro,
                             fatores=("mkt_rf", "vix", "brl_ret"), window=63)
    feats.update(betas)
    print(f"      macro: {macro.shape[1]} séries | betas: {len(betas)}")

    print("[6/6] Empilhando no formato Nixtla long...")
    nx = montar_nixtla(ret_log, feats, macro)
    print(f"      Nixtla shape = {nx.shape} | unique_ids = {nx['unique_id'].nunique()}")
    print(f"      período       = {nx['ds'].min().date()} → {nx['ds'].max().date()}")
    print(f"      colunas       = {list(nx.columns)}")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        nx.to_parquet(save_path, index=False)
        print(f"  -> salvo: {save_path}")

    return nx


# ============================================================================
# EXEMPLO DE USO
# ============================================================================


if __name__ == "__main__":
    # Ajuste estes caminhos para o seu ambiente:
    STOCKDATA_PATH = "/home/lisan/Modelos/neural_macro_model/stockdata.py"        # arquivo do catálogo
    OUTPUT = "/home/lisan/Modelos/neural_macro_model/datasets/Y_df_stocks_nixtla.parquet"

    df_nixtla = pipeline_completo(
        stockdata_path=STOCKDATA_PATH,
        start_date="2020-01-01",
        end_date=None,                     # até hoje
        cache_dir="./cache_stocks",
        save_path=OUTPUT,
    )

    print("\n=== AMOSTRA ===")
    print(df_nixtla.head(8))
    print("\n=== TIPOS ===")
    print(df_nixtla.dtypes)
    print("\n=== POR unique_id ===")
    print(df_nixtla.groupby("unique_id")["ds"].agg(["min", "max", "count"]).head())
