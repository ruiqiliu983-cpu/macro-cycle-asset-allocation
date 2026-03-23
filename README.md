# 宏观周期驱动的大类资产配置量化策略

## Macro-Cycle Driven Tactical Asset Allocation Strategy

基于中国宏观经济周期（PMI、CPI、社融、利率），构建动态战术资产配置模型，优化股/债/商品/现金四类资产的风险收益比。

### 研究框架

```
宏观数据采集 → 经济周期识别(MSM) → 资产配置优化(MVO/BL) → 回测评估 → 策略报告
```

### 核心方法

1. **周期识别**：马尔可夫状态切换模型（Markov Switching Model），基于6项宏观指标划分复苏/过热/滞胀/衰退四阶段
2. **资产配置**：均值-方差优化（MVO）+ Black-Litterman模型，在不同周期下动态调整资产权重
3. **回测引擎**：2015-2025年回测，评估夏普比率、最大回撤、年化收益等核心指标

### 资产标的

| 资产类别 | 代理标的 | 数据代码 |
|---------|---------|---------|
| 权益 | 沪深300指数 | 000300.SH |
| 债券 | 中证国债指数 | H11006.CSI |
| 商品 | 南华商品指数 | NH0100.NHF |
| 现金 | 货币基金收益率 | 7日年化 |

### 项目结构

```
macro-cycle-asset-allocation/
├── README.md                  # 项目说明
├── requirements.txt           # 依赖包
├── data/
│   ├── raw/                   # 原始数据
│   └── processed/             # 处理后数据
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # 数据获取与清洗
│   ├── macro_cycle.py         # 宏观周期识别（MSM）
│   ├── portfolio_optimizer.py # 资产配置优化（MVO/BL）
│   ├── backtest_engine.py     # 回测引擎
│   └── visualization.py       # 可视化模块
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_cycle_identification.ipynb
│   ├── 03_portfolio_optimization.ipynb
│   └── 04_backtest_analysis.ipynb
├── docs/
│   └── report_outline.md      # 报告大纲
├── tests/
│   └── test_portfolio.py
└── output/
    ├── figures/               # 图表输出
    └── reports/               # 报告输出
```

### 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 运行完整策略
python -m src.backtest_engine

# 或使用Jupyter Notebook逐步探索
jupyter notebook notebooks/
```

### 核心输出

- 经济周期划分时间线图
- 不同周期下各资产表现热力图
- 策略净值曲线 vs 基准对比图
- 资产权重动态变化面积图
- 风险收益散点图
- 《中国宏观周期下资产配置策略报告》

### 技术栈

Python 3.9+ | Pandas | NumPy | Statsmodels | Scipy | Plotly | Matplotlib
