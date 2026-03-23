"""
回测引擎模块
评估资产配置策略的历史表现
"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Optional

OUTPUT_DIR = Path(__file__).parent.parent / "output"


class BacktestEngine:
    """
    策略回测引擎

    支持：
    - 动态权重回测
    - 基准对比（等权、60/40）
    - 交易成本计算
    - 风险收益指标计算
    """

    def __init__(
        self,
        transaction_cost: float = 0.001,  # 单边交易成本0.1%
        risk_free_rate: float = 0.025,
    ):
        self.tc = transaction_cost
        self.rf = risk_free_rate
        self.results = {}

    def run(
        self,
        returns_df: pd.DataFrame,
        weights_df: pd.DataFrame,
        strategy_name: str = "Macro-Cycle TAA",
    ) -> pd.DataFrame:
        """
        运行策略回测

        Args:
            returns_df: 月度资产收益率
            weights_df: 动态权重序列
            strategy_name: 策略名称

        Returns:
            策略净值序列
        """
        assets = [c for c in weights_df.columns if c in returns_df.columns]
        dates = weights_df.index.intersection(returns_df.index).sort_values()

        portfolio_returns = []
        turnover_list = []
        prev_weights = None

        for date in dates:
            w = weights_df.loc[date, assets].values
            r = returns_df.loc[date, assets].values

            # 组合收益
            port_ret = w @ r

            # 计算换手率和交易成本
            if prev_weights is not None:
                turnover = np.sum(np.abs(w - prev_weights)) / 2
                cost = turnover * self.tc * 2  # 双边
                port_ret -= cost
                turnover_list.append(turnover)
            else:
                turnover_list.append(0)

            portfolio_returns.append(port_ret)
            prev_weights = w * (1 + r)  # 权重漂移
            prev_weights = prev_weights / prev_weights.sum()

        nav = pd.Series(
            (1 + np.array(portfolio_returns)).cumprod(),
            index=dates,
            name=strategy_name,
        )

        self.results[strategy_name] = {
            "nav": nav,
            "returns": pd.Series(portfolio_returns, index=dates),
            "turnover": pd.Series(turnover_list, index=dates),
            "weights": weights_df.loc[dates],
        }

        return nav

    def add_benchmark(
        self, returns_df: pd.DataFrame, name: str, weights: Dict[str, float]
    ) -> pd.Series:
        """添加基准策略（固定权重）"""
        assets = list(weights.keys())
        dates = returns_df.index.sort_values()
        w = np.array([weights[a] for a in assets])

        port_returns = (returns_df[assets].values * w).sum(axis=1)
        nav = pd.Series(
            (1 + port_returns).cumprod(),
            index=dates,
            name=name,
        )

        self.results[name] = {
            "nav": nav,
            "returns": pd.Series(port_returns, index=dates),
        }
        return nav

    def compute_metrics(self, strategy_name: str) -> Dict:
        """
        计算策略核心风险收益指标

        Returns:
            dict with: ann_return, ann_volatility, sharpe_ratio, max_drawdown,
                       calmar_ratio, win_rate, avg_turnover
        """
        data = self.results.get(strategy_name)
        if data is None:
            raise KeyError(f"策略 '{strategy_name}' 不存在")

        nav = data["nav"]
        rets = data["returns"]

        # 年化收益
        total_return = nav.iloc[-1] / nav.iloc[0] - 1
        years = len(rets) / 12
        ann_return = (1 + total_return) ** (1 / years) - 1

        # 年化波动率
        ann_vol = rets.std() * np.sqrt(12)

        # 夏普比率
        sharpe = (ann_return - self.rf) / ann_vol if ann_vol > 0 else 0

        # 最大回撤
        cummax = nav.cummax()
        drawdown = (nav - cummax) / cummax
        max_dd = drawdown.min()

        # Calmar比率
        calmar = ann_return / abs(max_dd) if max_dd != 0 else 0

        # 月度胜率
        win_rate = (rets > 0).mean()

        metrics = {
            "策略": strategy_name,
            "年化收益率": f"{ann_return:.2%}",
            "年化波动率": f"{ann_vol:.2%}",
            "夏普比率": f"{sharpe:.2f}",
            "最大回撤": f"{max_dd:.2%}",
            "Calmar比率": f"{calmar:.2f}",
            "月度胜率": f"{win_rate:.2%}",
            "总期数(月)": len(rets),
        }

        # 换手率（如有）
        if "turnover" in data:
            metrics["月均换手率"] = f"{data['turnover'].mean():.2%}"

        return metrics

    def compare_all(self) -> pd.DataFrame:
        """对比所有策略的风险收益指标"""
        rows = []
        for name in self.results:
            rows.append(self.compute_metrics(name))
        return pd.DataFrame(rows).set_index("策略")

    def get_nav_df(self) -> pd.DataFrame:
        """获取所有策略的净值DataFrame"""
        navs = {}
        for name, data in self.results.items():
            navs[name] = data["nav"]
        return pd.DataFrame(navs)

    def get_drawdown_df(self) -> pd.DataFrame:
        """获取所有策略的回撤序列"""
        dds = {}
        for name, data in self.results.items():
            nav = data["nav"]
            cummax = nav.cummax()
            dds[name] = (nav - cummax) / cummax
        return pd.DataFrame(dds)

    def get_rolling_sharpe(self, window: int = 12) -> pd.DataFrame:
        """计算滚动夏普比率"""
        result = {}
        for name, data in self.results.items():
            rets = data["returns"]
            rolling_mean = rets.rolling(window).mean() * 12
            rolling_std = rets.rolling(window).std() * np.sqrt(12)
            result[name] = (rolling_mean - self.rf) / rolling_std
        return pd.DataFrame(result)


def run_full_backtest():
    """完整回测流程"""
    from data_loader import load_processed_data
    from macro_cycle import MacroCycleIdentifier
    from portfolio_optimizer import CycleDrivenAllocator

    # 1. 加载数据
    print("=" * 60)
    print("Step 1: 加载数据")
    print("=" * 60)
    macro, prices, returns = load_processed_data()

    # 2. 周期识别
    print("\n" + "=" * 60)
    print("Step 2: 宏观周期识别")
    print("=" * 60)
    identifier = MacroCycleIdentifier(n_regimes=4)
    cycle_df = identifier.fit(macro)

    # 3. 生成动态配置
    print("\n" + "=" * 60)
    print("Step 3: 生成动态资产配置")
    print("=" * 60)
    allocator = CycleDrivenAllocator()
    weights = allocator.generate_allocation_series(
        cycle_df, returns, lookback=36, rebalance_freq=1
    )
    print(f"配置序列: {len(weights)} 期")
    print(f"最新配置:\n{weights.iloc[-1].to_string()}")

    # 4. 回测
    print("\n" + "=" * 60)
    print("Step 4: 策略回测")
    print("=" * 60)
    engine = BacktestEngine()

    # 主策略
    engine.run(returns, weights, "宏观周期TAA策略")

    # 基准1: 等权
    engine.add_benchmark(returns, "等权基准", {
        "equity": 0.25, "bond": 0.25, "commodity": 0.25, "cash": 0.25
    })

    # 基准2: 60/40
    engine.add_benchmark(returns, "60/40基准", {
        "equity": 0.60, "bond": 0.40, "commodity": 0.0, "cash": 0.0
    })

    # 5. 输出结果
    print("\n" + "=" * 60)
    print("回测结果对比")
    print("=" * 60)
    comparison = engine.compare_all()
    print(comparison.to_string())

    # 保存结果
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    nav_df = engine.get_nav_df()
    nav_df.to_csv(OUTPUT_DIR / "reports" / "nav_comparison.csv")
    comparison.to_csv(OUTPUT_DIR / "reports" / "metrics_comparison.csv")
    weights.to_csv(OUTPUT_DIR / "reports" / "allocation_weights.csv")
    cycle_df.to_csv(OUTPUT_DIR / "reports" / "cycle_identification.csv")

    print(f"\n结果已保存至 {OUTPUT_DIR}/reports/")

    return engine, identifier, allocator


if __name__ == "__main__":
    engine, identifier, allocator = run_full_backtest()
