"""交易策略回测函数。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BacktestResult:
    name: str
    equity: pd.Series
    trades: pd.DataFrame
    total_return: float
    annual_return: float
    max_drawdown: float


def _max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = (equity - peak) / peak.replace(0, np.nan)
    return float(dd.min()) if len(dd) else 0.0


def _annual_return(equity: pd.Series) -> float:
    if len(equity) < 2:
        return 0.0
    total = equity.iloc[-1] / equity.iloc[0] - 1
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    return float((1 + total) ** (1 / years) - 1)


def _run_strategy(
    df: pd.DataFrame,
    signal: pd.Series,
    name: str,
) -> BacktestResult:
    data = df.copy()
    data["signal"] = signal.fillna(0).astype(int)
    data["ret"] = data["收盘"].pct_change().fillna(0)
    data["position"] = data["signal"].shift(1).fillna(0)
    data["strategy_ret"] = data["position"] * data["ret"]
    equity = (1 + data["strategy_ret"]).cumprod()

    # 交易明细：仓位变化点
    pos_change = data["position"].diff().fillna(data["position"])
    entries = data[pos_change != 0].copy()
    trades = []
    for dt, row in entries.iterrows():
        side = "买入" if row["position"] > 0 else "卖出"
        trades.append({
            "时间": dt,
            "方向": side,
            "价格": row["收盘"],
            "仓位": row["position"],
        })
    trade_df = pd.DataFrame(trades)

    total_ret = float(equity.iloc[-1] - 1) if len(equity) else 0.0
    return BacktestResult(
        name=name,
        equity=equity,
        trades=trade_df,
        total_return=total_ret,
        annual_return=_annual_return(equity),
        max_drawdown=_max_drawdown(equity),
    )


def backtest_ma_cross(df: pd.DataFrame, short: int = 5, long: int = 20) -> BacktestResult:
    """短线：均线金叉做多，死叉空仓。"""
    s = df["收盘"].rolling(short).mean()
    l = df["收盘"].rolling(long).mean()
    signal = (s > l).astype(int)
    return _run_strategy(df, signal, f"短线 MA{short}/{long} 交叉")


def backtest_macd(df: pd.DataFrame) -> BacktestResult:
    """中线：MACD DIF 上穿 DEA 做多。"""
    if "MACD_dif" not in df.columns or "MACD_dea" not in df.columns:
        raise ValueError("缺少 MACD 指标，请先计算技术指标。")
    signal = (df["MACD_dif"] > df["MACD_dea"]).astype(int)
    return _run_strategy(df, signal, "中线 MACD 金叉死叉")


def backtest_boll_breakout(df: pd.DataFrame) -> BacktestResult:
    """长线：收盘价突破上轨做多，跌破下轨空仓。"""
    if "BOLL_upper" not in df.columns or "BOLL_lower" not in df.columns:
        raise ValueError("缺少布林带指标。")
    signal = pd.Series(0, index=df.index, dtype=int)
    signal[df["收盘"] > df["BOLL_upper"]] = 1
    signal[df["收盘"] < df["BOLL_lower"]] = 0
    signal = signal.ffill().fillna(0)
    return _run_strategy(df, signal, "长线 布林带突破")


def run_all_backtests(df: pd.DataFrame) -> tuple[list[BacktestResult], pd.DataFrame]:
    results = [
        backtest_ma_cross(df),
        backtest_macd(df),
        backtest_boll_breakout(df),
    ]
    summary = pd.DataFrame([
        {
            "策略": r.name,
            "累计收益率": f"{r.total_return:.2%}",
            "年化收益率": f"{r.annual_return:.2%}",
            "最大回撤": f"{r.max_drawdown:.2%}",
            "交易次数": len(r.trades),
        }
        for r in results
    ])
    return results, summary
