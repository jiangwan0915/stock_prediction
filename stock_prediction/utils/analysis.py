"""选股组合与验证分析函数。"""

from __future__ import annotations

from datetime import date

import pandas as pd

from utils.config import STOCK_POOL, TRAIN_RATIO
from utils.data_loader import load_local_stock, match_csv_for_code
from utils.indicators import compute_all_indicators
from utils.model import score_stock_up_probability


def rank_candidate_stocks(
    codes: list[str],
    start: date,
    end: date,
    indicator_kwargs: dict,
    top_n: int = 5,
) -> pd.DataFrame:
    rows = []
    for code in codes:
        name = STOCK_POOL.get(code, code)
        try:
            df = load_local_stock(code, start, end, match_csv_for_code(code))
            df = compute_all_indicators(df, **indicator_kwargs)
            score = score_stock_up_probability(df)
            if score is not None:
                rows.append({
                    "代码": code,
                    "名称": name,
                    "预测上涨概率": score,
                    "入选依据": f"样本外模型预测次日上涨概率 {score:.2%}",
                })
        except Exception as exc:
            rows.append({
                "代码": code,
                "名称": name,
                "预测上涨概率": None,
                "入选依据": f"本地数据不可用: {exc}",
            })

    table = pd.DataFrame(rows).dropna(subset=["预测上涨概率"])
    table = table.sort_values("预测上涨概率", ascending=False).reset_index(drop=True)
    table["排名"] = range(1, len(table) + 1)
    return table.head(top_n) if top_n else table


def build_equal_weight_portfolio(
    selected_codes: list[str],
    start: date,
    end: date,
    indicator_kwargs: dict,
) -> tuple[pd.Series, pd.DataFrame]:
    rets = []
    meta = []
    for code in selected_codes:
        name = STOCK_POOL.get(code, code)
        df = load_local_stock(code, start, end, match_csv_for_code(code))
        df = compute_all_indicators(df, **indicator_kwargs)
        split = int(len(df) * TRAIN_RATIO)
        test = df.iloc[split:]
        if test.empty:
            continue
        daily_ret = test["收盘"].pct_change().fillna(0)
        rets.append(daily_ret.rename(code))
        meta.append({
            "代码": code,
            "名称": name,
            "测试期起始": test.index.min().date(),
            "测试期结束": test.index.max().date(),
        })

    if not rets:
        raise ValueError("无法构建组合，请确认 data/ 目录下有对应股票 CSV。")

    ret_df = pd.concat(rets, axis=1).dropna(how="all")
    port_ret = ret_df.mean(axis=1)
    equity = (1 + port_ret).cumprod()
    return equity, pd.DataFrame(meta)


def build_local_benchmark(
    codes: list[str],
    start: date,
    end: date,
) -> pd.Series:
    """用候选池等权收益作为离线基准（无需指数 API）。"""
    rets = []
    for code in codes:
        try:
            df = load_local_stock(code, start, end, match_csv_for_code(code))
            split = int(len(df) * TRAIN_RATIO)
            test = df.iloc[split:]
            if not test.empty:
                rets.append(test["收盘"].pct_change().fillna(0).rename(code))
        except Exception:
            continue
    if not rets:
        return pd.Series(dtype=float)
    bench_ret = pd.concat(rets, axis=1).mean(axis=1)
    return (1 + bench_ret).cumprod()


def align_benchmark(port_equity: pd.Series, benchmark: pd.Series) -> pd.Series:
    bench = benchmark.reindex(port_equity.index).ffill().dropna()
    if bench.empty:
        return pd.Series(dtype=float)
    return bench / bench.iloc[0]
