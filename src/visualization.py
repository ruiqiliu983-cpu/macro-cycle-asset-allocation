"""
可视化模块
生成策略分析所需的全部图表
"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path

OUTPUT_DIR = Path(__file__).parent.parent / "output" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CYCLE_COLORS = {
    "复苏": "#4CAF50",
    "过热": "#FF9800",
    "滞胀": "#F44336",
    "衰退": "#2196F3",
}

ASSET_NAMES_CN = {
    "equity": "沪深300",
    "bond": "国债指数",
    "commodity": "商品指数",
    "cash": "货币基金",
}


def plot_cycle_timeline(cycle_df: pd.DataFrame, save: bool = True) -> go.Figure:
    """绘制经济周期划分时间线"""
    fig = go.Figure()

    for cycle_name, color in CYCLE_COLORS.items():
        mask = cycle_df["cycle_name"] == cycle_name
        dates = cycle_df.index[mask]
        if len(dates) == 0:
            continue

        fig.add_trace(go.Scatter(
            x=dates,
            y=cycle_df.loc[dates, "macro_index"],
            mode="markers",
            marker=dict(color=color, size=6),
            name=cycle_name,
        ))

    fig.update_layout(
        title="中国宏观经济周期识别 (Markov Switching Model)",
        xaxis_title="时间",
        yaxis_title="综合宏观景气指数",
        template="plotly_white",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )

    if save:
        fig.write_html(str(OUTPUT_DIR / "cycle_timeline.html"))
        fig.write_image(str(OUTPUT_DIR / "cycle_timeline.png"), scale=2)

    return fig


def plot_cycle_asset_heatmap(perf_df: pd.DataFrame, save: bool = True) -> go.Figure:
    """绘制各周期下资产表现热力图"""
    pivot = perf_df.pivot(index="cycle", columns="asset", values="ann_return")
    pivot = pivot.rename(columns=ASSET_NAMES_CN)

    # 按美林时钟顺序排列
    order = ["复苏", "过热", "滞胀", "衰退"]
    pivot = pivot.reindex([c for c in order if c in pivot.index])

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values * 100,
        x=pivot.columns.tolist(),
        y=pivot.index.tolist(),
        colorscale="RdYlGn",
        text=[[f"{v:.1f}%" for v in row] for row in pivot.values * 100],
        texttemplate="%{text}",
        textfont={"size": 14},
        colorbar=dict(title="年化收益率(%)"),
    ))

    fig.update_layout(
        title="各经济周期下大类资产年化收益率",
        xaxis_title="资产类别",
        yaxis_title="经济周期",
        template="plotly_white",
        height=400,
    )

    if save:
        fig.write_html(str(OUTPUT_DIR / "cycle_asset_heatmap.html"))
        fig.write_image(str(OUTPUT_DIR / "cycle_asset_heatmap.png"), scale=2)

    return fig


def plot_nav_comparison(nav_df: pd.DataFrame, save: bool = True) -> go.Figure:
    """绘制策略净值曲线对比图"""
    fig = go.Figure()

    colors = ["#E91E63", "#2196F3", "#FF9800", "#4CAF50"]
    for i, col in enumerate(nav_df.columns):
        fig.add_trace(go.Scatter(
            x=nav_df.index,
            y=nav_df[col],
            mode="lines",
            name=col,
            line=dict(color=colors[i % len(colors)], width=2),
        ))

    fig.update_layout(
        title="策略净值曲线对比",
        xaxis_title="时间",
        yaxis_title="净值",
        template="plotly_white",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )

    if save:
        fig.write_html(str(OUTPUT_DIR / "nav_comparison.html"))
        fig.write_image(str(OUTPUT_DIR / "nav_comparison.png"), scale=2)

    return fig


def plot_drawdown(dd_df: pd.DataFrame, save: bool = True) -> go.Figure:
    """绘制回撤曲线"""
    fig = go.Figure()

    for col in dd_df.columns:
        fig.add_trace(go.Scatter(
            x=dd_df.index,
            y=dd_df[col] * 100,
            mode="lines",
            name=col,
            fill="tozeroy",
            opacity=0.6,
        ))

    fig.update_layout(
        title="策略回撤对比",
        xaxis_title="时间",
        yaxis_title="回撤 (%)",
        template="plotly_white",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )

    if save:
        fig.write_html(str(OUTPUT_DIR / "drawdown.html"))
        fig.write_image(str(OUTPUT_DIR / "drawdown.png"), scale=2)

    return fig


def plot_allocation_area(weights_df: pd.DataFrame, save: bool = True) -> go.Figure:
    """绘制资产权重动态变化面积图"""
    fig = go.Figure()

    colors = {"equity": "#E91E63", "bond": "#2196F3", "commodity": "#FF9800", "cash": "#4CAF50"}

    for asset in ["cash", "commodity", "bond", "equity"]:
        if asset in weights_df.columns:
            fig.add_trace(go.Scatter(
                x=weights_df.index,
                y=weights_df[asset] * 100,
                mode="lines",
                name=ASSET_NAMES_CN.get(asset, asset),
                stackgroup="one",
                line=dict(width=0.5, color=colors.get(asset)),
                fillcolor=colors.get(asset),
            ))

    fig.update_layout(
        title="资产配置权重动态变化",
        xaxis_title="时间",
        yaxis_title="权重 (%)",
        yaxis=dict(range=[0, 100]),
        template="plotly_white",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )

    if save:
        fig.write_html(str(OUTPUT_DIR / "allocation_area.html"))
        fig.write_image(str(OUTPUT_DIR / "allocation_area.png"), scale=2)

    return fig


def plot_rolling_sharpe(rolling_sharpe_df: pd.DataFrame, save: bool = True) -> go.Figure:
    """绘制滚动夏普比率"""
    fig = go.Figure()

    for col in rolling_sharpe_df.columns:
        fig.add_trace(go.Scatter(
            x=rolling_sharpe_df.index,
            y=rolling_sharpe_df[col],
            mode="lines",
            name=col,
        ))

    fig.add_hline(y=0, line_dash="dash", line_color="gray")

    fig.update_layout(
        title="12个月滚动夏普比率",
        xaxis_title="时间",
        yaxis_title="夏普比率",
        template="plotly_white",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )

    if save:
        fig.write_html(str(OUTPUT_DIR / "rolling_sharpe.html"))
        fig.write_image(str(OUTPUT_DIR / "rolling_sharpe.png"), scale=2)

    return fig


def plot_cycle_weights_bar(allocator, save: bool = True) -> go.Figure:
    """绘制各周期下的目标配置权重柱状图"""
    from portfolio_optimizer import CycleDrivenAllocator

    cycles = ["复苏", "过热", "滞胀", "衰退"]
    assets = ["equity", "bond", "commodity", "cash"]

    # 使用示例协方差矩阵
    cov = np.array([
        [0.04, 0.005, 0.01, 0.001],
        [0.005, 0.01, 0.002, 0.0005],
        [0.01, 0.002, 0.06, 0.001],
        [0.001, 0.0005, 0.001, 0.0001],
    ])

    alloc = CycleDrivenAllocator()
    data = []
    for cycle in cycles:
        weights = alloc.allocate(cycle, cov)
        for asset in assets:
            data.append({
                "周期": cycle,
                "资产": ASSET_NAMES_CN[asset],
                "权重": weights[asset] * 100,
            })

    df = pd.DataFrame(data)
    fig = px.bar(
        df, x="周期", y="权重", color="资产",
        barmode="stack",
        title="各经济周期下的目标资产配置",
        color_discrete_map={
            "沪深300": "#E91E63",
            "国债指数": "#2196F3",
            "商品指数": "#FF9800",
            "货币基金": "#4CAF50",
        },
    )

    fig.update_layout(
        template="plotly_white",
        height=450,
        yaxis_title="权重 (%)",
    )

    if save:
        fig.write_html(str(OUTPUT_DIR / "cycle_weights_bar.html"))
        fig.write_image(str(OUTPUT_DIR / "cycle_weights_bar.png"), scale=2)

    return fig


def generate_all_charts(engine, identifier, allocator):
    """生成所有图表"""
    print("正在生成可视化图表...")

    # 1. 周期时间线
    plot_cycle_timeline(identifier.cycle_df)
    print("  ✓ 经济周期时间线")

    # 2. 周期-资产热力图
    from data_loader import load_processed_data
    _, _, returns = load_processed_data()
    perf = identifier.get_cycle_asset_performance(returns)
    plot_cycle_asset_heatmap(perf)
    print("  ✓ 周期-资产收益热力图")

    # 3. 净值曲线
    nav_df = engine.get_nav_df()
    plot_nav_comparison(nav_df)
    print("  ✓ 净值曲线对比")

    # 4. 回撤曲线
    dd_df = engine.get_drawdown_df()
    plot_drawdown(dd_df)
    print("  ✓ 回撤曲线")

    # 5. 权重面积图
    if hasattr(allocator, "allocation_history") and allocator.allocation_history is not None:
        plot_allocation_area(allocator.allocation_history)
        print("  ✓ 资产配置权重变化")

    # 6. 滚动夏普
    rolling = engine.get_rolling_sharpe()
    plot_rolling_sharpe(rolling)
    print("  ✓ 滚动夏普比率")

    # 7. 周期配置柱状图
    plot_cycle_weights_bar(allocator)
    print("  ✓ 周期目标配置")

    print(f"\n所有图表已保存至 {OUTPUT_DIR}/")
