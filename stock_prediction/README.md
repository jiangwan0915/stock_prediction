# A 股量化分析与决策系统（离线版）

## 项目结构

```
stockpredict/
├── app.py                 # Streamlit 主程序
├── data/                  # 本地 CSV 数据
│   ├── 600519.csv         # 推荐命名：股票代码.csv
│   ├── 000001.csv
│   └── index_000001.csv   # 指数：index_代码.csv
├── utils/
│   ├── config.py          # 全局配置
│   ├── data_loader.py     # 数据加载与处理
│   ├── indicators.py      # 技术指标计算
│   ├── charts.py          # Plotly 图表
│   ├── model.py           # 模型训练与预测
│   ├── strategy.py        # 策略回测
│   ├── analysis.py        # 选股与组合分析
│   └── ui_theme.py        # 界面样式
├── requirements.txt
└── README.md
```

## 运行

```bash
cd stockpredict
pip install -r requirements.txt
streamlit run app.py
```

## 数据说明

- 将日线 CSV 放入 `data/` 目录
- 支持列名：`date, open, high, low, close, volume` 或中文列名
- 文件名可为 `600519.csv` 或 `贵州茅台（600519）.csv`（含 6 位代码即可识别）

## 免责声明

预测结果仅用于课程学习，不构成投资建议。
