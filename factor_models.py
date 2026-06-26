import sys, time, warnings, os, json, urllib.request
from pathlib import Path
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path("").resolve()))

import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import psutil
import shap
from pathlib import Path

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams.update({"figure.dpi": 110, "figure.facecolor": "white"})

import torch
import dataclasses, time as _t

def get_device():
    if torch.cuda.is_available():
        d = torch.device("cuda")
        torch.set_float32_matmul_precision("high")
        print(f"✓ CUDA  {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
    elif torch.backends.mps.is_available():
        d = torch.device("mps")
        print("✓ MPS  (Apple Silicon)")
    else:
        d = torch.device("cpu")
        print(f"✓ CPU  {psutil.cpu_count(logical=False)} cores físicos")
    print(f"  RAM disponível: {psutil.virtual_memory().available/1e9:.1f} GB")
    return d

DEVICE = get_device()

@dataclasses.dataclass
class Snap:
    label: str; wall: float; cpu: float; ram_gb: float; gpu_gb: float = 0.

class Timer:
    def __init__(self): self._r = []; self._t0 = None; self._l = None
    def start(self, l): self._l = l; self._t0 = _t.perf_counter()
    def stop(self):
        w = _t.perf_counter() - self._t0
        c = psutil.cpu_percent(.05); r = psutil.virtual_memory().used/1e9
        g = torch.cuda.max_memory_allocated()/1e9 if torch.cuda.is_available() else 0.
        s = Snap(self._l, w, c, r, g); self._r.append(s)
        print(f"  [{s.label}] {s.wall:.1f}s | CPU {s.cpu:.0f}% | RAM {s.ram_gb:.1f}GB")
        return s
    def df(self): return pd.DataFrame(dataclasses.asdict(r) for r in self._r)

T = Timer()
# ── Risk-free rates e fatores macro ─────────────────────────────────────────

def get_selic_weekly(start: str, end: str) -> pd.Series:
    """CDI/Selic diário do BCB (série 12) → acumulado semanal."""
    url = (f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.12/dados"
           f"?formato=json&dataInicial={pd.Timestamp(start).strftime('%d/%m/%Y')}"
           f"&dataFinal={pd.Timestamp(end).strftime('%d/%m/%Y')}")
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            data = json.loads(r.read())
        df = pd.DataFrame(data)
        df["data"]  = pd.to_datetime(df["data"], format="%d/%m/%Y")
        df["valor"] = pd.to_numeric(df["valor"], errors="coerce") / 100
        df = df.set_index("data")["valor"]
        # Acumular para retorno semanal
        weekly = (1 + df).resample("W-FRI").prod() - 1
        return weekly.rename("rf_br")
    except Exception as e:
        print(f"  BCB API falhou ({e}) → proxy: Selic 13.75% a.a.")
        idx = pd.date_range(start, end, freq="W-FRI")
        return pd.Series(0.1375 / 52, index=idx, name="rf_br")

def get_ff_factors_us(start: str, end: str) -> pd.DataFrame:
    """Fama-French 5 fatores diários (EUA) → semanalizados."""
    try:
        import pandas_datareader.data as web
        ff = web.DataReader("F-F_Research_Data_5_Factors_2x3_daily",
                            "famafrench", start=start, end=end)[0]
        ff = ff / 100
        ff.index = pd.to_datetime(ff.index, format="%Y%m%d")
        ff.index.name = "Date"
        # Acumular para semanal
        ff_w = (1 + ff).resample("W-FRI").prod() - 1
        return ff_w.rename(columns={"Mkt-RF": "mkt_rf", "SMB": "smb",
                                     "HML": "hml", "RMW": "rmw",
                                     "CMA": "cma", "RF": "rf_us"})
    except Exception as e:
        print(f"  Fama-French download falhou ({e}) → proxy sintético.")
        idx = pd.date_range(start, end, freq="W-FRI")
        rng = np.random.default_rng(42)
        return pd.DataFrame({
            "mkt_rf": rng.normal(0.002, 0.025, len(idx)),
            "smb": rng.normal(0, 0.01, len(idx)),
            "hml": rng.normal(0, 0.01, len(idx)),
            "rmw": rng.normal(0, 0.008, len(idx)),
            "cma": rng.normal(0, 0.008, len(idx)),
            "rf_us": np.full(len(idx), 0.05/52),
        }, index=idx)

def get_vix_weekly(start: str, end: str) -> pd.Series:
    try:
        vix = yf.download("^VIX", start=start, end=end,
                          auto_adjust=True, progress=False)
        vix.columns = [c if isinstance(c, str) else c[0] for c in vix.columns]
        return vix["Close"].rename("vix")
    except Exception:
        idx = pd.date_range(start, end, freq="W-FRI")
        return pd.Series(20.0, index=idx, name="vix")

def get_brl_usd_weekly(start: str, end: str) -> pd.Series:
    try:
        fx = yf.download("BRL=X", start=start, end=end,
                         auto_adjust=True, progress=False)
        fx.columns = [c if isinstance(c, str) else c[0] for c in fx.columns]
        return fx["Close"].rename("brl_ret")
    except Exception:
        idx = pd.date_range(start, end, freq="W-FRI")
        return pd.Series(0.0, index=idx, name="brl_ret")

# ── Factor computation functions ─────────────────────────────────────────────

def compute_momentum_factors(weekly_close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ret = weekly_close.pct_change()
    return {
        "mom_52_4":  ret.rolling(52).sum() - ret.rolling(4).sum(),  # 12-1m
        "mom_26_4":  ret.rolling(26).sum() - ret.rolling(4).sum(),  # 6-1m
        "mom_13_4":  ret.rolling(13).sum() - ret.rolling(4).sum(),  # 3-1m
        "reversal_4": -ret.rolling(4).sum(),                         # 1m reversal
        "high_52w":  weekly_close / weekly_close.rolling(52).max(),  # 52w-high ratio
    }

def compute_volatility_factors(weekly_close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ret = weekly_close.pct_change()
    return {
        "ivol_13":     ret.rolling(13).std(),
        "ivol_4":      ret.rolling(4).std(),
        "rvol_ann":    ret.rolling(13).std() * np.sqrt(52),
        "skew_13":     ret.rolling(13).skew(),
        "kurt_13":     ret.rolling(13).kurt(),
        "max_ret_4":   ret.rolling(4).max(),
        "min_ret_4":   ret.rolling(4).min(),
    }

def compute_technical_factors(daily_close: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """RSI, MACD, Bollinger — calculados em diário, resamplados para semanal."""
    # RSI(14)
    delta = daily_close.diff()
    up    = delta.clip(lower=0).rolling(14).mean()
    down  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = up / down.replace(0, np.nan)
    rsi   = 100 - 100 / (1 + rs)

    # MACD signal line (12/26/9 EMA)
    ema12  = daily_close.ewm(span=12, adjust=False).mean()
    ema26  = daily_close.ewm(span=26, adjust=False).mean()
    macd   = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - signal

    # Bollinger %B
    ma20  = daily_close.rolling(20).mean()
    std20 = daily_close.rolling(20).std()
    bollinger_pct = (daily_close - (ma20 - 2*std20)) / (4*std20 + 1e-10)

    # ATR normalizado
    hi = daily_close * 1.005; lo = daily_close * 0.995  # proxy sem high/low
    atr = (hi - lo).rolling(14).mean() / daily_close

    return {
        "rsi_14":        rsi.resample("W-FRI").last(),
        "macd_hist":     macd_hist.resample("W-FRI").last(),
        "bollinger_pct": bollinger_pct.resample("W-FRI").last(),
        "atr_norm":      atr.resample("W-FRI").last(),
    }

def compute_liquidity_factors(daily_close: pd.DataFrame,
                               daily_volume: pd.DataFrame) -> dict[str, pd.DataFrame]:
    daily_ret_abs = daily_close.pct_change().abs()
    amihud = (daily_ret_abs / daily_volume.replace(0, np.nan) * 1e6
             ).resample("W-FRI").mean()
    turnover = daily_volume.resample("W-FRI").sum()

    hl_spread = (daily_close * 0.01).resample("W-FRI").mean() / (daily_close.resample("W-FRI").last() + 1e-8)

    return {
        "amihud":   amihud,
        "turnover": np.log1p(turnover),
        "hl_spread": hl_spread,
    }

def compute_rolling_betas(weekly_ret: pd.DataFrame,
                          factor_series: pd.Series,
                          window: int = 52) -> pd.DataFrame:
    """Vectorised rolling beta: corr(asset, factor) × std(asset) / std(factor)."""
    corr = weekly_ret.rolling(window).corr(factor_series)
    std_asset  = weekly_ret.rolling(window).std()
    std_factor = factor_series.rolling(window).std()
    return (corr * std_asset).divide(std_factor, axis=0)

def compute_macro_exposures(weekly_ret: pd.DataFrame,
                             macro_df: pd.DataFrame,
                             window: int = 26) -> dict[str, pd.DataFrame]:
    out = {}
    for col in macro_df.columns:
        aligned = macro_df[col].reindex(weekly_ret.index)
        out[f"beta_{col}"] = compute_rolling_betas(weekly_ret, aligned, window)
    return out
# ============================================================================
# EXEMPLO DE USO
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("FACTOR ZOO CALCULATOR")
    print("="*70)
    
  
# =========================================================================
# VARIÁVEIS PORTFOLIO
# =========================================================================
Y_df_port = pd.read_parquet('/home/lisan/Modelos/neural_macro_model/datasets/dataset_retornos_portfolio.parquet')

# 3a. Momentum
mom_f = compute_momentum_factors(Y_df_port)

# 3b. Volatilidade
vol_f = compute_volatility_factors(Y_df_port)

# 3c. Técnicos (base diária)
tech_f = compute_technical_factors(Y_df_port)

# 3d. Liquidez (base diária)
liq_f = compute_liquidity_factors(prices_close, prices_volume)

# 3e. Betas rolling contra fatores macro
macro_betas = compute_macro_exposures(wk_ret, macro_df.reindex(wk_ret.index), window=26)

# 3f. Beta ao mercado (26s)
if MARKET in ("BR","both"):
    ibov = bench_ret["^BVSP"] if "^BVSP" in bench_ret.columns else bench_ret.iloc[:,0]
    beta_ibov = {"beta_ibov": compute_rolling_betas(wk_ret, ibov.reindex(wk_ret.index), 26)}
else:
    beta_ibov = {}

if MARKET in ("US","both"):
    spy = bench_ret["SPY"] if "SPY" in bench_ret.columns else bench_ret.iloc[:,0]
    beta_spy = {"beta_spy": compute_rolling_betas(wk_ret, spy.reindex(wk_ret.index), 26)}
else:
    beta_spy = {}
