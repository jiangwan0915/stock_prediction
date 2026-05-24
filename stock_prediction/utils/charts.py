"""Plotly 可视化图表。"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _period_menu_buttons(index: pd.Index) -> list[dict]:
    """生成时间范围切换按钮（relayout 方式，样式可自定义）。"""
    if len(index) == 0:
        return []
    idx = pd.to_datetime(index).sort_values()
    start_all, end = idx.min(), idx.max()

    def btn(label: str, range_start: pd.Timestamp) -> dict:
        return dict(
            label=label,
            method="relayout",
            args=[{"xaxis.range": [range_start, end]}],
        )

    buttons = []
    for label, months in [("近1月", 1), ("近3月", 3), ("近6月", 6)]:
        rs = end - pd.DateOffset(months=months)
        buttons.append(btn(label, max(rs, start_all)))
    ytd = pd.Timestamp(end.year, 1, 1)
    buttons.append(btn("今年初", max(ytd, start_all)))
    buttons.append(btn("全部", start_all))
    return buttons


def _tight_price_range(df: pd.DataFrame, cols: list[str], padding: float = 0.06) -> list[float] | None:
    """按可见数据收紧 Y 轴，避免「贴地」导致折线看起来过于平缓。"""
    use = [c for c in cols if c in df.columns]
    if not use:
        return None
    block = df[use].dropna()
    if block.empty:
        return None
    y_min, y_max = float(block.min().min()), float(block.max().max())
    span = y_max - y_min
    if span <= 0:
        pad = max(abs(y_min) * padding, 0.01)
    else:
        pad = span * padding
    return [y_min - pad, y_max + pad]


def _interactive_layout(
    fig: go.Figure,
    title: str,
    height: int = 420,
    dates: pd.Index | None = None,
) -> go.Figure:
    """时间按钮用新版；图表样式保持上一版 Plotly 默认白底。"""
    period_buttons = _period_menu_buttons(dates) if dates is not None else []

    layout_kw: dict = dict(
        title=dict(text=title, x=0.02, xanchor="left", y=0.98),
        height=height,
        template="plotly_white",
        hovermode="x unified",
        margin=dict(t=100 if period_buttons else 80, r=130, b=70, l=55),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="left",
            x=1.02,
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="rgba(0,0,0,0.12)",
            borderwidth=1,
            font=dict(size=11),
        ),
        xaxis=dict(rangeslider=dict(visible=True, thickness=0.06)),
    )

    if period_buttons:
        layout_kw["updatemenus"] = [
            dict(
                type="buttons",
                direction="right",
                x=0.5,
                xanchor="center",
                y=1.16,
                yanchor="top",
                buttons=period_buttons,
                showactive=True,
                active=4,
                bgcolor="rgba(30,41,59,0.06)",
                bordercolor="rgba(59,130,246,0.35)",
                borderwidth=1,
                font=dict(size=12, color="#334155", family="Arial, sans-serif"),
                pad=dict(t=8, b=8, l=10, r=10),
            )
        ]

    fig.update_layout(**layout_kw)
    return fig


def fig_close_ma(df: pd.DataFrame, ma_cols: list[str], tight_y: bool = True) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["收盘"],
            name="收盘价",
            line=dict(color="#2563eb", width=2),
            connectgaps=True,
        )
    )
    ma_use = [c for c in ma_cols if c in df.columns]
    ma_colors = ["#16a34a", "#d97706", "#7c3aed", "#dc2626"]
    for i, col in enumerate(ma_use):
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col],
                name=col,
                line=dict(width=1.3, color=ma_colors[i % len(ma_colors)]),
                opacity=0.9,
            )
        )
    fig = _interactive_layout(fig, "收盘价与移动平均线（可拖拽缩放）", dates=df.index)
    if tight_y:
        yrange = _tight_price_range(df, ["收盘"] + ma_use)
        if yrange:
            fig.update_yaxes(range=yrange, tickformat=".2f", separatethousands=True)
    return fig


def fig_volume_bar(df: pd.DataFrame) -> go.Figure:
    colors = np.where(df["收盘"] >= df["开盘"], "#ef5350", "#26a69a")
    fig = go.Figure(
        go.Bar(x=df.index, y=df["成交量"], marker_color=colors, name="成交量")
    )
    fig.update_layout(title="成交量（红涨绿跌）", height=320, template="plotly_white")
    return fig


def fig_return_hist(df: pd.DataFrame) -> go.Figure:
    ret = df["收盘"].pct_change().dropna() * 100
    fig = go.Figure(go.Histogram(x=ret, nbinsx=40, name="日收益率"))
    fig.update_layout(
        title="日收益率分布直方图",
        xaxis_title="日收益率 (%)",
        yaxis_title="频数",
        height=320,
        template="plotly_white",
    )
    return fig


def fig_candlestick(df: pd.DataFrame, tight_y: bool = True) -> go.Figure:
    fig = go.Figure(
        go.Candlestick(
            x=df.index,
            open=df["开盘"],
            high=df["最高"],
            low=df["最低"],
            close=df["收盘"],
            name="K线",
        )
    )
    fig.update_layout(
        title="K 线图",
        height=450,
        template="plotly_white",
        xaxis_rangeslider_visible=False,
    )
    if tight_y:
        yrange = _tight_price_range(df, ["最高", "最低", "收盘", "开盘"])
        if yrange:
            fig.update_yaxes(range=yrange, tickformat=".2f")
    return fig


def fig_up_down_count(df: pd.DataFrame) -> go.Figure:
    ret = df["收盘"].pct_change()
    up = int((ret > 0).sum())
    down = int((ret < 0).sum())
    flat = int((ret == 0).sum())
    fig = go.Figure(go.Bar(x=["上涨", "下跌", "平盘"], y=[up, down, flat], marker_color=["#ef5350", "#26a69a", "#9e9e9e"]))
    fig.update_layout(title="涨跌日次数统计", height=320, template="plotly_white")
    return fig


def fig_corr_heatmap(df: pd.DataFrame, cols: list[str]) -> go.Figure:
    use = [c for c in cols if c in df.columns]
    corr = df[use].corr()
    fig = go.Figure(
        go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.index,
            colorscale="RdBu",
            zmid=0,
        )
    )
    fig.update_layout(title="指标相关性热力图", height=480, template="plotly_white")
    return fig


def fig_rsi(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(x=df.index, y=df["RSI"], name="RSI", line=dict(color="#ab47bc")))
    fig.add_hrect(y0=70, y1=100, fillcolor="red", opacity=0.08, line_width=0)
    fig.add_hrect(y0=0, y1=30, fillcolor="green", opacity=0.08, line_width=0)
    fig.add_hline(y=70, line_dash="dash", line_color="red", annotation_text="超买 70")
    fig.add_hline(y=30, line_dash="dash", line_color="green", annotation_text="超卖 30")
    return _interactive_layout(fig, "RSI 相对强弱指标", height=360, dates=df.index)


def fig_macd(df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(rows=2, row_heights=[0.65, 0.35], shared_xaxes=True, vertical_spacing=0.05)
    if "MACD_dif" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD_dif"], name="DIF"), row=1, col=1)
    if "MACD_dea" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD_dea"], name="DEA"), row=1, col=1)
    if "MACD_hist" in df.columns:
        colors = np.where(df["MACD_hist"] >= 0, "#ef5350", "#26a69a")
        fig.add_trace(go.Bar(x=df.index, y=df["MACD_hist"], name="MACD柱", marker_color=colors), row=2, col=1)
    fig.update_layout(
        title="MACD",
        height=380,
        template="plotly_white",
        margin=dict(t=60, r=100),
        legend=dict(orientation="v", x=1.02, y=1, xanchor="left", yanchor="top"),
    )
    return fig


def fig_boll(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df["收盘"], name="收盘"))
    for col, name in [("BOLL_upper", "上轨"), ("BOLL_mid", "中轨"), ("BOLL_lower", "下轨")]:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=name))
    fig.update_layout(
        title="布林带 BOLL",
        height=380,
        template="plotly_white",
        margin=dict(t=60, r=100),
        legend=dict(orientation="v", x=1.02, y=1, xanchor="left", yanchor="top"),
    )
    return fig


def fig_kdj(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for col, name in [("KDJ_K", "K"), ("KDJ_D", "D"), ("KDJ_J", "J")]:
        if col in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df[col], name=name))
    fig.update_layout(
        title="KDJ",
        height=300,
        template="plotly_white",
        margin=dict(t=60, r=100),
        legend=dict(orientation="v", x=1.02, y=1, xanchor="left", yanchor="top"),
    )
    return fig


def fig_pred_vs_actual(dates, y_true, y_pred, title: str) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=y_true, name="真实值"))
    fig.add_trace(go.Scatter(x=dates, y=y_pred, name="预测值", line=dict(dash="dash")))
    fig.update_layout(title=title, height=380, template="plotly_white")
    return fig


def fig_equity_curves(series_map: dict[str, pd.Series], title: str) -> go.Figure:
    fig = go.Figure()
    for name, s in series_map.items():
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=name))
    fig.update_layout(
        title=title,
        height=400,
        template="plotly_white",
        margin=dict(t=60, r=130),
        legend=dict(orientation="v", x=1.02, y=1, xanchor="left", yanchor="top"),
    )
    return fig
