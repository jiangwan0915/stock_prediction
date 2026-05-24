"""全局配置（项目根目录在 utils 上一级）。"""

from datetime import date
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

DISCLAIMER = "⚠️ **免责声明**：预测结果仅用于课程学习，不构成投资建议。"

DEFAULT_START = date(2020, 1, 1)
DEFAULT_END = date.today()

STOCK_POOL: dict[str, str] = {
    "300750": "宁德时代",
    "600519": "贵州茅台",
    "000001": "平安银行",
    "600000": "浦发银行",
    "600036": "招商银行",
    "601318": "中国平安",
    "000858": "五粮液",
    "002594": "比亚迪",
    "601012": "隆基绿能",
    "300059": "东方财富",
    "000300": "沪深300指数",
}

CSV_CODE_HINTS: dict[str, str] = {
    "宁德时代": "300750",
    "贵州茅台": "600519",
    "平安银行": "000001",
    "浦发银行": "600000",
    "中国平安": "601318",
    "比亚迪": "002594",
    "沪深300": "000300",
    "上证指数": "000001",
}

MIN_ROWS_ML = 80
TRAIN_RATIO = 0.8
PAGE_SIZE = 20
