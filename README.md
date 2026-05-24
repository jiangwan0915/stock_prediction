# A 股量化分析与决策系统（离线版）

## 项目结构

```
stockpredict/
├── app.py                 # Streamlit 主程序
├── data/                  # 本地 CSV 数据
│   ├── 600519.csv         # 推荐命名：股票代码.csv
│   ├── 000001.csv
│   └── ...   # 指数：index_代码.csv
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

## 云平台部署（Python 3.10 / 2核8G / PaddlePaddle 预装）

### 上传哪些文件

只上传项目源码与数据，**不要上传** `.venv/`、`.idea/`、`__pycache__/`。

```
app.py
run.sh
requirements.txt
.streamlit/config.toml
utils/
data/*.csv
```

### 启动命令

平台若要求填写启动命令，使用：

```bash
bash run.sh
```

或：

```bash
export DEPLOY_MODE=1 && pip install -r requirements.txt && streamlit run app.py --server.port=8501 --server.address=0.0.0.0 --server.headless=true
```

### 与 PaddlePaddle 的关系

- 平台**预装** PaddlePaddle 3.3.0，本项目界面为 **Streamlit**，模型为 **scikit-learn**（课程要求的双模型）。
- **无需**在 `requirements.txt` 里再装 Paddle，也**不必**把 sklearn 改成 Paddle，两者可共存。
- 若课程答辩强制展示 Paddle，可说明：深度学习扩展预留，当前以 sklearn 完成分类/回归对比。

### 资源优化（已内置）

| 配置 | 说明 |
|------|------|
| `DEPLOY_MODE=1` | 限制并行线程、缓存条目、默认选股数量 |
| `N_JOBS=2` | 适配 2 核 CPU |
| 随机森林树数 60 | 降低内存与训练时间 |

## 免责声明

预测结果仅用于课程学习，不构成投资建议。
