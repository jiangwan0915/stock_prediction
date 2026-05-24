"""技术指标计算（兼容中文列名，参数可调）。"""

import numpy as np
import pandas as pd
import pandas_ta as ta  # noqa: F401

# pandas_ta 只认英文 OHLCV 列名
_TA_ALIAS = {"开盘": "open", "最高": "high", "最低": "low", "收盘": "close", "成交量": "volume"}
_TA_REVERSE = {v: k for k, v in _TA_ALIAS.items()}


def _to_ta_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = {k: v for k, v in _TA_ALIAS.items() if k in df.columns}
    return df.rename(columns=cols)


def _from_ta_frame(df: pd.DataFrame) -> pd.DataFrame:
    cols = {k: v for k, v in _TA_REVERSE.items() if k in df.columns}
    return df.rename(columns=cols)


def calc_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """Wilder RSI，不依赖 pandas_ta 列名。"""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def rsi_status(value: float) -> tuple[str, str]:
    if pd.isna(value):
        return "无数据", "off"
    if value >= 70:
        return "超买区 (≥70)", "inverse"
    if value <= 30:
        return "超卖区 (≤30)", "normal"
    return "正常区间", "off"


def add_moving_averages(df: pd.DataFrame, windows: list[int]) -> pd.DataFrame:
    out = df.copy()
    for w in windows:
        out[f"MA{w}"] = out["收盘"].rolling(w, min_periods=1).mean()
    return out


def add_rsi(df: pd.DataFrame, length: int = 14) -> pd.DataFrame:
    out = df.copy()
    out["RSI"] = calc_rsi(out["收盘"], length)
    return out


def add_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    tmp = _to_ta_frame(df.copy())
    tmp.ta.macd(fast=fast, slow=slow, signal=signal, append=True)
    out = _from_ta_frame(tmp)
    rename = {}
    for c in out.columns:
        if c.startswith("MACDh"):
            rename[c] = "MACD_hist"
        elif c.startswith("MACDs"):
            rename[c] = "MACD_dea"
        elif c.startswith("MACD_"):
            rename[c] = "MACD_dif"
    return out.rename(columns=rename)


def add_boll(df: pd.DataFrame, length: int = 20, std: float = 2.0) -> pd.DataFrame:
    tmp = _to_ta_frame(df.copy())
    tmp.ta.bbands(length=length, std=std, append=True)
    out = _from_ta_frame(tmp)
    rename = {}
    for c in out.columns:
        cu = c.upper()
        if "BBL" in cu:
            rename[c] = "BOLL_lower"
        elif "BBM" in cu:
            rename[c] = "BOLL_mid"
        elif "BBU" in cu:
            rename[c] = "BOLL_upper"
    return out.rename(columns=rename)


def add_kdj(df: pd.DataFrame, length: int = 9, signal: int = 3) -> pd.DataFrame:
    tmp = _to_ta_frame(df.copy())
    tmp.ta.kdj(length=length, signal=signal, append=True)
    out = _from_ta_frame(tmp)
    rename = {}
    for c in out.columns:
        cu = c.upper()
        if cu.endswith("_K") or cu.endswith("K_9_3"):
            rename[c] = "KDJ_K"
        elif cu.endswith("_D"):
            rename[c] = "KDJ_D"
        elif cu.endswith("_J"):
            rename[c] = "KDJ_J"
    # 更稳健：按后缀匹配
    for c in list(out.columns):
        if c in rename:
            continue
        cu = c.upper()
        if "KDJ" in cu or cu.startswith("K_"):
            if cu.endswith("K") or "_K" in cu:
                rename[c] = "KDJ_K"
            elif cu.endswith("D") or "_D" in cu:
                rename[c] = "KDJ_D"
            elif cu.endswith("J") or "_J" in cu:
                rename[c] = "KDJ_J"
    return out.rename(columns=rename)


def compute_all_indicators(
    df: pd.DataFrame,
    ma_windows: list[int],
    rsi_len: int,
    macd_fast: int,
    macd_slow: int,
    macd_signal: int,
    boll_len: int,
    boll_std: float,
    kdj_len: int,
) -> pd.DataFrame:
    out = add_moving_averages(df, ma_windows)
    out = add_rsi(out, rsi_len)
    out = add_macd(out, macd_fast, macd_slow, macd_signal)
    out = add_boll(out, boll_len, boll_std)
    out = add_kdj(out, kdj_len)
    return out
