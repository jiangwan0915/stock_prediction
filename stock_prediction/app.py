"""
A 股量化分析系统— Streamlit 主程序
运行: streamlit run app.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import streamlit as st

from utils.analysis import (
    align_benchmark,
    build_equal_weight_portfolio,
    build_local_benchmark,
    rank_candidate_stocks,
)
from utils.charts import (
    fig_boll,
    fig_candlestick,
    fig_close_ma,
    fig_corr_heatmap,
    fig_equity_curves,
    fig_kdj,
    fig_macd,
    fig_pred_vs_actual,
    fig_return_hist,
    fig_rsi,
    fig_up_down_count,
    fig_volume_bar,
)
from utils.config import DATA_DIR, DEFAULT_END, DEFAULT_START, DISCLAIMER, PAGE_SIZE, STOCK_POOL
from utils.data_loader import list_available_stocks, load_local_stock
from utils.indicators import compute_all_indicators, rsi_status
from utils.model import run_classification, run_regression
from utils.strategy import run_all_backtests
from utils.ui_theme import inject_theme, render_disclaimer, render_hero, render_metric_row, section_hint

st.set_page_config(
    page_title="股票数据分析与价格预测系统",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_theme()
render_hero("股票数据分析与价格预测系统", "数据来自本地 data/ 目录")
render_disclaimer(DISCLAIMER.replace("**", ""))

DATA_DIR.mkdir(parents=True, exist_ok=True)
available = list_available_stocks()
if not available:
    st.error(f"未找到本地数据。请将 CSV 放入：`{DATA_DIR}`")
    st.stop()

with st.sidebar:
    st.markdown("### ✉️ 股票与区间")
    stock_labels = {f"{name}  ({code})": (code, name, path) for code, name, path in available}
    label = st.selectbox("选择股票", list(stock_labels.keys()))
    stock_code, stock_name, csv_path = stock_labels[label]

    start_date = st.date_input("起始日期", value=DEFAULT_START)
    end_date = st.date_input("结束日期", value=DEFAULT_END)
    if start_date > end_date:
        st.error("起始日期不能晚于结束日期")
        st.stop()

    st.markdown("---")
    st.markdown("### ⚙️ 指标参数")
    rsi_len = st.slider("RSI 周期", 5, 30, 14)
    macd_fast = st.slider("MACD 快线", 5, 20, 12)
    macd_slow = st.slider("MACD 慢线", 15, 40, 26)
    macd_sig = st.slider("MACD 信号线", 5, 15, 9)
    boll_len = st.slider("布林带周期", 10, 60, 20)
    boll_std = st.slider("布林带倍数", 1.0, 3.0, 2.0, 0.1)
    kdj_len = st.slider("KDJ 周期", 5, 20, 9)
    ma_short = st.slider("短均线", 3, 15, 5)
    ma_long = st.slider("长均线", 10, 60, 20)

    indicator_kw = dict(
        ma_windows=[ma_short, ma_long],
        rsi_len=rsi_len,
        macd_fast=macd_fast,
        macd_slow=macd_slow,
        macd_signal=macd_sig,
        boll_len=boll_len,
        boll_std=boll_std,
        kdj_len=kdj_len,
    )

    st.markdown("---")
    st.markdown("### 🎛️ 显示选项")
    show_ma = st.checkbox("叠加均线", True)
    tight_y_axis = st.checkbox("Y轴紧贴价格（波动更清晰）", value=True)
    chart_pick = st.multiselect(
        "展示图表",
        ["收盘价+均线", "成交量", "收益分布", "K线", "涨跌统计", "相关性热力图"],
        default=["收盘价+均线", "成交量", "收益分布", "K线"],
    )
    ind_pick = st.multiselect("技术指标", ["RSI", "MACD", "BOLL", "KDJ"], default=["RSI", "MACD"])

    st.markdown("---")
    st.markdown("### 🧠 分析任务")
    ml_task = st.selectbox("机器学习", ["分类：预测涨跌", "回归：预测收盘价"])
    local_codes = [c for c, _, _ in available]
    portfolio_codes = st.multiselect(
        "选股候选",
        local_codes,
        default=local_codes,
        format_func=lambda c: f"{c} {STOCK_POOL.get(c, '')}",
    )
    top_k = st.slider("组合入选数", 2, min(10, len(local_codes)), min(5, len(local_codes)))

    if st.button("🔄 清除缓存", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.caption(f"本地共 {len(available)} 个数据文件")
    view_days = st.slider("图表最近 N 日", 30, 500, 245)


@st.cache_data(show_spinner="加载本地数据…")
def get_market_data(code: str, start: date, end: date, csv_path_str: str, _kw: dict):
    df = load_local_stock(code, start, end, Path(csv_path_str))
    return compute_all_indicators(df, **_kw)


try:
    raw_df = get_market_data(stock_code, start_date, end_date, str(csv_path), indicator_kw)
except Exception as exc:
    st.error(f"加载失败: {exc}")
    st.stop()

if len(raw_df) < 2:
    st.warning("数据量过少，请扩大日期范围。")
    st.stop()

days = min(max(view_days, 30), len(raw_df))
view_df = raw_df.iloc[-days:].copy()

close = raw_df["收盘"]
daily_pct = (close.iloc[-1] / close.iloc[-2] - 1) * 100 if len(close) >= 2 else 0
rsi_val = float(raw_df["RSI"].iloc[-1]) if "RSI" in raw_df.columns else None
rsi_label, _ = rsi_status(rsi_val) if rsi_val is not None else ("—", "off")

render_metric_row([
    ("最新收盘", f"{close.iloc[-1]:.2f}", None),
    ("日涨跌幅", f"{daily_pct:+.2f}%", None),
    ("RSI", f"{rsi_val:.1f}" if rsi_val else "—", rsi_label if rsi_val else None),
    ("样本", f"{len(raw_df)} 条", f"{raw_df.index.min().date()}"),
])

tab_data, tab_chart, tab_ind, tab_ml, tab_bt, tab_port = st.tabs([
    "📋 数据与统计", "📈 可视化", "📐 技术指标",
    "🤖 机器学习", "💹 策略回测", "🎯 选股组合",
])

with tab_data:
    section_hint("基础统计、表格筛选、翻页、下载 CSV。")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("收盘均值", f"{close.mean():.2f}")
    c2.metric("波动率", f"{close.std():.2f}")
    c3.metric("区间最高", f"{close.max():.2f}")
    c4.metric("累计涨跌", f"{(close.iloc[-1]/close.iloc[0]-1)*100:.2f}%")

    show = raw_df.reset_index()
    if show.columns[0] != "日期":
        show = show.rename(columns={show.columns[0]: "日期"})
    pick_cols = st.multiselect(
        "表格列", list(show.columns),
        default=[c for c in ["日期", "开盘", "最高", "最低", "收盘", "成交量", "RSI", "MA5", "MA20"] if c in show.columns],
    )
    table = show[pick_cols].sort_values("日期", ascending=not st.toggle("最新在前", True))
    total_pages = max(1, (len(table) + PAGE_SIZE - 1) // PAGE_SIZE)
    p1, _, p3 = st.columns([1, 1, 2])
    with p1:
        page = st.number_input("页码", 1, total_pages, 1)
    with p3:
        st.download_button("下载 CSV", table.to_csv(index=False).encode("utf-8-sig"), f"{stock_code}.csv")
    st.dataframe(table.iloc[(page - 1) * PAGE_SIZE : page * PAGE_SIZE], use_container_width=True, height=380)

with tab_chart:
    section_hint(f"最近 {days} 个交易日 · 可缩放时间范围。")
    ma_cols = [c for c in view_df.columns if c.startswith("MA")] if show_ma else []
    charts = {
        "收盘价+均线": fig_close_ma(view_df, ma_cols, tight_y=tight_y_axis),
        "成交量": fig_volume_bar(view_df),
        "收益分布": fig_return_hist(view_df),
        "K线": fig_candlestick(view_df, tight_y=tight_y_axis),
        "涨跌统计": fig_up_down_count(view_df),
        "相关性热力图": fig_corr_heatmap(view_df, ["收盘", "成交量", "RSI", "MACD_dif", "MACD_dea", "BOLL_mid", "KDJ_K"]),
    }
    for name in chart_pick:
        st.plotly_chart(charts[name], use_container_width=True)

with tab_ind:
    if "RSI" in ind_pick and "RSI" in view_df.columns:
        st.plotly_chart(fig_rsi(view_df), use_container_width=True)
    if "MACD" in ind_pick and "MACD_dif" in view_df.columns:
        st.plotly_chart(fig_macd(view_df), use_container_width=True)
    if "BOLL" in ind_pick and "BOLL_mid" in view_df.columns:
        st.plotly_chart(fig_boll(view_df), use_container_width=True)
    if "KDJ" in ind_pick and "KDJ_K" in view_df.columns:
        st.plotly_chart(fig_kdj(view_df), use_container_width=True)

with tab_ml:
    if st.button("▶️ 开始训练与评估", type="primary", use_container_width=True):
        try:
            if ml_task.startswith("分类"):
                result = run_classification(raw_df)
                st.dataframe(result.metrics_table.style.format(
                    {k: "{:.2%}" for k in ["准确率", "精确率", "召回率", "F1"]}), use_container_width=True)
                for m in result.pred_df["模型"].unique():
                    sub = result.pred_df[result.pred_df["模型"] == m]
                    st.plotly_chart(fig_pred_vs_actual(sub["日期"], sub["真实涨跌"], sub["预测涨跌"], m), use_container_width=True)
            else:
                result = run_regression(raw_df)
                st.dataframe(result.metrics_table, use_container_width=True)
                for m in result.pred_df["模型"].unique():
                    sub = result.pred_df[result.pred_df["模型"] == m]
                    st.plotly_chart(fig_pred_vs_actual(sub["日期"], sub["真实收盘价"], sub["预测收盘价"], m), use_container_width=True)
            st.success(result.model_notes)
        except Exception as exc:
            st.error(str(exc))
    else:
        section_hint("逻辑回归 + 随机森林，按时间划分训练/测试集。")

with tab_bt:
    if st.button("▶️ 运行三策略回测", type="primary", use_container_width=True):
        try:
            results, summary = run_all_backtests(raw_df)
            st.dataframe(summary, use_container_width=True)
            st.plotly_chart(fig_equity_curves({r.name: r.equity for r in results}, "策略累计收益对比"), use_container_width=True)
            for r in results:
                with st.expander(f"📋 {r.name}"):
                    st.dataframe(r.trades, use_container_width=True)
        except Exception as exc:
            st.error(str(exc))

with tab_port:
    if st.button("▶️ 运行选股验证", type="primary", use_container_width=True):
        if not portfolio_codes:
            st.warning("请选择候选股。")
        else:
            try:
                ranked = rank_candidate_stocks(portfolio_codes, start_date, end_date, indicator_kw, top_k)
                st.dataframe(ranked.style.format({"预测上涨概率": "{:.2%}"}), use_container_width=True)
                selected = ranked["代码"].tolist()
                if selected:
                    port_eq, meta = build_equal_weight_portfolio(selected, start_date, end_date, indicator_kw)
                    st.dataframe(meta, use_container_width=True)
                    bench_eq = align_benchmark(port_eq, build_local_benchmark(portfolio_codes, start_date, end_date))
                    curves = {"选股组合": port_eq}
                    if not bench_eq.empty:
                        curves["候选池等权基准"] = bench_eq
                    st.plotly_chart(fig_equity_curves(curves, "组合 vs 基准"), use_container_width=True)
            except Exception as exc:
                st.error(str(exc))
