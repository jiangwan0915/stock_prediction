"""本地 CSV 数据加载与预处理。"""

from __future__ import annotations

from datetime import date
from io import BytesIO
from pathlib import Path

import pandas as pd

import re

from utils.config import CSV_CODE_HINTS, DATA_DIR, STOCK_POOL

COLUMN_ALIASES = {
    "open": "开盘",
    "high": "最高",
    "low": "最低",
    "close": "收盘",
    "volume": "成交量",
    "vol": "成交量",
    "amount": "成交量",
    "date": "日期",
    "datetime": "日期",
    "tradingdate": "日期",
    "time": "日期",
    "开盘": "开盘",
    "最高": "最高",
    "最低": "最低",
    "收盘": "收盘",
    "成交量": "成交量",
    "日期": "日期",
}


def _normalize_key(name: str) -> str:
    return str(name).strip().lower().replace(" ", "").replace("_", "")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rename = {}
    for col in out.columns:
        key = _normalize_key(col)
        if key in COLUMN_ALIASES:
            rename[col] = COLUMN_ALIASES[key]
        elif "日期" in str(col) or key in ("date", "datetime", "tradingdate"):
            rename[col] = "日期"
    out = out.rename(columns=rename)
    if out.columns.duplicated().any():
        out = out.loc[:, ~out.columns.duplicated()]
    return out


def _looks_like_date(series: pd.Series) -> bool:
    sample = series.dropna().head(20)
    if sample.empty:
        return False
    parsed = pd.to_datetime(sample, errors="coerce")
    return parsed.notna().mean() >= 0.8


def resolve_date_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    date_cols = [c for c in out.columns if c == "日期" or "日期" in str(c)]
    if not date_cols:
        first = out.columns[0]
        if pd.api.types.is_datetime64_any_dtype(out[first]) or _looks_like_date(out[first]):
            date_cols = [first]
    if not date_cols:
        raise ValueError("未找到日期列。")

    date_col = date_cols[0]
    if date_col != "日期":
        out = out.rename(columns={date_col: "日期"})

    out["日期"] = pd.to_datetime(out["日期"], errors="coerce")
    out = out.dropna(subset=["日期"]).sort_values("日期")
    out = out.set_index("日期")
    return out[~out.index.duplicated(keep="last")]


def validate_ohlc(df: pd.DataFrame) -> pd.DataFrame:
    required = ("开盘", "最高", "最低", "收盘", "成交量")
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"缺少必要列: {', '.join(missing)}")
    out = df.copy()
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=list(required))


def filter_date_range(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    mask = (df.index >= start_ts) & (df.index <= end_ts)
    return df.loc[mask].copy()


def read_csv_file(path: Path) -> pd.DataFrame:
    try:
        raw = pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        raw = pd.read_csv(path, encoding="gbk")
    df = normalize_columns(raw)
    df = resolve_date_index(df)
    return validate_ohlc(df)


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    try:
        raw = pd.read_csv(BytesIO(content), encoding="utf-8")
    except UnicodeDecodeError:
        raw = pd.read_csv(BytesIO(content), encoding="gbk")
    df = normalize_columns(raw)
    df = resolve_date_index(df)
    return validate_ohlc(df)


def list_local_csv_files() -> list[Path]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return sorted(DATA_DIR.glob("*.csv"))


def match_csv_for_code(code: str) -> Path | None:
    """按代码文件名或名称关键词匹配本地 CSV。"""
    direct = DATA_DIR / f"{code}.csv"
    if direct.is_file():
        return direct
    index_file = DATA_DIR / f"index_{code}.csv"
    if index_file.is_file():
        return index_file

    name = STOCK_POOL.get(code, "")
    for path in list_local_csv_files():
        stem = path.stem
        if code in stem or (name and name in stem):
            return path
    return None


def load_local_stock(
    code: str,
    start: date,
    end: date,
    csv_path: Path | None = None,
) -> pd.DataFrame:
    """从 data/ 目录加载本地 CSV 日线数据。"""
    path = csv_path or match_csv_for_code(code)
    if path is None:
        raise FileNotFoundError(
            f"未找到代码 {code} 的本地数据，请将 CSV 放入 {DATA_DIR} 目录。"
        )
    df = read_csv_file(path)
    df = filter_date_range(df, start, end)
    if df.empty:
        raise ValueError("筛选日期范围内无数据，请调整起止日期。")
    return df


def list_available_stocks() -> list[tuple[str, str, Path]]:
    """返回 (代码, 名称, 文件路径) 列表。"""
    result = []
    seen: set[str] = set()
    for path in list_local_csv_files():
        code = guess_code_from_filename(path.name)
        if not code or code in seen:
            continue
        seen.add(code)
        name = STOCK_POOL.get(code, path.stem)
        result.append((code, name, path))
    return sorted(result, key=lambda x: x[0])


def guess_code_from_filename(filename: str) -> str | None:
    """支持 600519.csv、贵州茅台（600519）.csv 等命名。"""
    m = re.search(r"(\d{6})", filename)
    if m:
        return m.group(1)
    for keyword, code in CSV_CODE_HINTS.items():
        if keyword in filename:
            return code
    return None
