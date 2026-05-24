"""模型训练与预测函数。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

from utils.config import MIN_ROWS_ML, TRAIN_RATIO


@dataclass
class MLResult:
    task: str
    metrics_table: pd.DataFrame
    pred_df: pd.DataFrame
    model_notes: str


def build_features(df: pd.DataFrame, lags: int = 5) -> tuple[pd.DataFrame, list[str]]:
    """构建滞后收益、均线差、量价与技术指标特征。"""
    work = df.copy()
    work["日收益率"] = work["收盘"].pct_change()
    for i in range(1, lags + 1):
        work[f"ret_lag{i}"] = work["日收益率"].shift(i)

    if "MA5" in work.columns and "MA20" in work.columns:
        work["ma_diff"] = work["MA5"] - work["MA20"]
    if "RSI" in work.columns:
        work["rsi"] = work["RSI"]
    for col in ("MACD_dif", "MACD_dea", "MACD_hist", "BOLL_mid", "KDJ_K"):
        if col in work.columns:
            work[col.lower()] = work[col]

    work["vol_chg"] = work["成交量"].pct_change()
    feature_cols = [c for c in work.columns if c.startswith("ret_lag") or c in (
        "ma_diff", "rsi", "macd_dif", "macd_dea", "macd_hist", "boll_mid", "kdj_k", "vol_chg"
    )]
    return work, feature_cols


def _time_split(df: pd.DataFrame, feature_cols: list[str], target_col: str):
    data = df.dropna(subset=feature_cols + [target_col]).copy()
    if len(data) < MIN_ROWS_ML:
        raise ValueError(f"有效样本不足 {MIN_ROWS_ML} 条。")

    split = int(len(data) * TRAIN_RATIO)
    split = max(split, MIN_ROWS_ML // 2)
    split = min(split, len(data) - 20)
    train = data.iloc[:split]
    test = data.iloc[split:]
    return train, test, data


def run_classification(df: pd.DataFrame) -> MLResult:
    work, features = build_features(df)
    work["Target"] = (work["收盘"].shift(-1) > work["收盘"]).astype(int)
    train, test, _ = _time_split(work, features, "Target")

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[features])
    x_test = scaler.transform(test[features])
    y_train, y_test = train["Target"], test["Target"]

    models = {
        "逻辑回归": LogisticRegression(max_iter=1000, random_state=42),
        "随机森林": RandomForestClassifier(
            n_estimators=120, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
    }

    rows = []
    pred_frames = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        proba = model.predict_proba(x_test)[:, 1] if hasattr(model, "predict_proba") else pred
        rows.append({
            "模型": name,
            "准确率": accuracy_score(y_test, pred),
            "精确率": precision_score(y_test, pred, zero_division=0),
            "召回率": recall_score(y_test, pred, zero_division=0),
            "F1": f1_score(y_test, pred, zero_division=0),
        })
        pred_frames.append(
            pd.DataFrame({
                "日期": test.index,
                "模型": name,
                "真实涨跌": y_test.values,
                "预测涨跌": pred,
                "上涨概率": proba,
            })
        )

    metrics = pd.DataFrame(rows)
    pred_long = pd.concat(pred_frames, ignore_index=True)
    notes = (
        "**逻辑回归**：线性可解释，适合基线对比；**随机森林**：非线性集成，可捕捉指标交互。"
        " 均按时间顺序划分训练/测试集。"
    )
    return MLResult("classification", metrics, pred_long, notes)


def run_regression(df: pd.DataFrame) -> MLResult:
    work, features = build_features(df)
    work["Target"] = work["收盘"].shift(-1)
    train, test, _ = _time_split(work, features, "Target")

    scaler = StandardScaler()
    x_train = scaler.fit_transform(train[features])
    x_test = scaler.transform(test[features])
    y_train, y_test = train["Target"], test["Target"]

    models = {
        "线性回归": LinearRegression(),
        "随机森林回归": RandomForestRegressor(
            n_estimators=120, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
        ),
    }

    rows = []
    pred_frames = []
    for name, model in models.items():
        model.fit(x_train, y_train)
        pred = model.predict(x_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        rows.append({
            "模型": name,
            "RMSE": rmse,
            "MAE": mean_absolute_error(y_test, pred),
            "R²": r2_score(y_test, pred),
        })
        pred_frames.append(
            pd.DataFrame({
                "日期": test.index,
                "模型": name,
                "真实收盘价": y_test.values,
                "预测收盘价": pred,
            })
        )

    metrics = pd.DataFrame(rows)
    pred_long = pd.concat(pred_frames, ignore_index=True)
    notes = (
        "**线性回归**：假设特征与价格线性相关；**随机森林回归**：非线性、对异常值更稳健。"
        " 目标为预测次日收盘价。"
    )
    return MLResult("regression", metrics, pred_long, notes)


def score_stock_up_probability(df: pd.DataFrame) -> float | None:
    """用于选股：返回测试集最后一日的上涨概率。"""
    try:
        work, features = build_features(df)
        work["Target"] = (work["收盘"].shift(-1) > work["收盘"]).astype(int)
        data = work.dropna(subset=features + ["Target"])
        if len(data) < MIN_ROWS_ML:
            return None
        split = int(len(data) * TRAIN_RATIO)
        train, test = data.iloc[:split], data.iloc[split:]
        if test.empty:
            return None
        scaler = StandardScaler()
        model = RandomForestClassifier(n_estimators=80, max_depth=6, random_state=42, n_jobs=-1)
        model.fit(scaler.fit_transform(train[features]), train["Target"])
        return float(model.predict_proba(scaler.transform(test[features]))[-1, 1])
    except Exception:
        return None
