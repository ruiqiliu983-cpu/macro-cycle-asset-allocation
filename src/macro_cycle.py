"""
宏观周期识别模块
使用马尔可夫状态切换模型（Markov Switching Model）识别经济周期
"""
import pandas as pd
import numpy as np
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from scipy.stats import zscore
from pathlib import Path

# 周期状态定义
CYCLE_STATES = {
    0: "衰退",    # Recession
    1: "复苏",    # Recovery
    2: "过热",    # Overheating
    3: "滞胀",    # Stagflation
}

CYCLE_COLORS = {
    "衰退": "#2196F3",   # 蓝色
    "复苏": "#4CAF50",   # 绿色
    "过热": "#FF9800",   # 橙色
    "滞胀": "#F44336",   # 红色
}


class MacroCycleIdentifier:
    """
    基于马尔可夫状态切换模型的宏观经济周期识别

    方法论：
    1. 对宏观指标进行标准化处理
    2. 构建综合宏观景气指数
    3. 使用MSM模型识别2-4个经济状态
    4. 根据状态特征映射为复苏/过热/滞胀/衰退
    """

    def __init__(self, n_regimes: int = 4):
        self.n_regimes = n_regimes
        self.model = None
        self.results = None
        self.cycle_df = None

    def build_composite_index(self, macro_df: pd.DataFrame) -> pd.Series:
        """
        构建综合宏观景气指数

        方法：对各指标标准化后加权平均
        权重设计逻辑：
        - PMI (30%): 经济景气最直接的同步指标
        - CPI (15%): 通胀水平
        - PPI (15%): 生产端价格信号
        - 社融 (20%): 信用扩张程度
        - M2 (10%): 货币环境
        - 利率 (10%): 资金成本
        """
        weights = {
            "pmi": 0.30,
            "cpi_yoy": 0.15,
            "ppi_yoy": 0.15,
            "social_finance": 0.20,
            "m2_yoy": 0.10,
            "bond_yield_10y": 0.10,
        }

        available_cols = [c for c in weights if c in macro_df.columns]
        if len(available_cols) < 3:
            raise ValueError(f"宏观数据列不足，需要至少3列，当前只有: {available_cols}")

        # 标准化
        standardized = macro_df[available_cols].apply(zscore, nan_policy="omit")

        # 加权合成
        total_weight = sum(weights[c] for c in available_cols)
        composite = sum(
            standardized[c] * weights[c] / total_weight
            for c in available_cols
        )
        composite.name = "macro_index"

        return composite

    def fit(self, macro_df: pd.DataFrame) -> pd.DataFrame:
        """
        拟合马尔可夫状态切换模型

        Returns:
            DataFrame with columns: macro_index, state, cycle_name, prob_0, prob_1, ...
        """
        # Step 1: 构建综合景气指数
        composite = self.build_composite_index(macro_df)
        composite = composite.dropna()

        print(f"综合景气指数: {len(composite)} 期, 均值={composite.mean():.3f}, 标准差={composite.std():.3f}")

        # Step 2: 拟合MSM模型
        print(f"拟合 {self.n_regimes} 状态马尔可夫切换模型...")

        self.model = MarkovRegression(
            composite,
            k_regimes=self.n_regimes,
            trend="c",
            switching_variance=True,
        )

        self.results = self.model.fit(maxiter=200, disp=False)

        print(f"对数似然值: {self.results.llf:.2f}")
        print(f"AIC: {self.results.aic:.2f}")
        print(f"BIC: {self.results.bic:.2f}")

        # Step 3: 提取状态概率与最可能状态
        smoothed_probs = self.results.smoothed_marginal_probabilities
        states = smoothed_probs.values.argmax(axis=1)

        # Step 4: 构建结果DataFrame
        self.cycle_df = pd.DataFrame({
            "macro_index": composite,
            "state": states,
        }, index=composite.index)

        # 添加各状态概率
        for i in range(self.n_regimes):
            self.cycle_df[f"prob_{i}"] = smoothed_probs[i].values

        # Step 5: 映射周期名称
        self._map_cycle_names(macro_df)

        print("\n周期识别结果:")
        print(self.cycle_df["cycle_name"].value_counts().to_string())
        print(f"\n转换矩阵:\n{self.results.expected_durations}")

        return self.cycle_df

    def _map_cycle_names(self, macro_df: pd.DataFrame):
        """
        根据各状态下的宏观指标特征，映射为经济周期名称

        映射逻辑（基于美林时钟）：
        - 复苏：增长上行 + 通胀低位  → PMI高, CPI低
        - 过热：增长高位 + 通胀上行  → PMI高, CPI高
        - 滞胀：增长下行 + 通胀高位  → PMI低, CPI高
        - 衰退：增长低位 + 通胀下行  → PMI低, CPI低
        """
        state_features = []

        for state_id in range(self.n_regimes):
            mask = self.cycle_df["state"] == state_id
            if mask.sum() == 0:
                state_features.append({"growth": 0, "inflation": 0})
                continue

            periods = self.cycle_df.index[mask]
            aligned = macro_df.reindex(periods)

            growth = 0
            inflation = 0

            if "pmi" in aligned.columns:
                growth += (aligned["pmi"].mean() - macro_df["pmi"].mean()) / macro_df["pmi"].std()
            if "cpi_yoy" in aligned.columns:
                inflation += (aligned["cpi_yoy"].mean() - macro_df["cpi_yoy"].mean()) / macro_df["cpi_yoy"].std()
            if "ppi_yoy" in aligned.columns:
                inflation += (aligned["ppi_yoy"].mean() - macro_df["ppi_yoy"].mean()) / macro_df["ppi_yoy"].std()
                inflation /= 2

            state_features.append({"growth": growth, "inflation": inflation})

        # 根据增长和通胀二维象限分配周期名称
        cycle_mapping = {}
        for state_id, feat in enumerate(state_features):
            if feat["growth"] > 0 and feat["inflation"] <= 0:
                cycle_mapping[state_id] = "复苏"
            elif feat["growth"] > 0 and feat["inflation"] > 0:
                cycle_mapping[state_id] = "过热"
            elif feat["growth"] <= 0 and feat["inflation"] > 0:
                cycle_mapping[state_id] = "滞胀"
            else:
                cycle_mapping[state_id] = "衰退"

        self.cycle_df["cycle_name"] = self.cycle_df["state"].map(cycle_mapping)
        self.cycle_mapping = cycle_mapping

        for sid, name in cycle_mapping.items():
            feat = state_features[sid]
            print(f"  状态{sid} → {name} (增长={feat['growth']:.2f}, 通胀={feat['inflation']:.2f})")

    def get_current_cycle(self) -> str:
        """返回最近一期的经济周期状态"""
        if self.cycle_df is None:
            raise ValueError("请先调用 fit() 方法")
        return self.cycle_df["cycle_name"].iloc[-1]

    def get_transition_matrix(self) -> pd.DataFrame:
        """获取状态转换概率矩阵"""
        if self.results is None:
            raise ValueError("请先调用 fit() 方法")

        n = self.n_regimes
        trans = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                trans[i, j] = self.results.params[f"p[{j}->{i}]"] if f"p[{j}->{i}]" in self.results.params.index else 0

        names = [self.cycle_mapping.get(i, f"状态{i}") for i in range(n)]
        return pd.DataFrame(trans, index=names, columns=names)

    def get_cycle_asset_performance(self, returns_df: pd.DataFrame) -> pd.DataFrame:
        """
        计算各周期下各资产的平均收益与风险

        Args:
            returns_df: 月度资产收益率 (columns: equity, bond, commodity, cash)

        Returns:
            DataFrame: 各周期下的年化收益率和波动率
        """
        if self.cycle_df is None:
            raise ValueError("请先调用 fit() 方法")

        aligned = returns_df.reindex(self.cycle_df.index).dropna()
        cycle_labels = self.cycle_df.reindex(aligned.index)["cycle_name"]

        results = []
        for cycle_name in ["复苏", "过热", "滞胀", "衰退"]:
            mask = cycle_labels == cycle_name
            if mask.sum() < 2:
                continue

            cycle_returns = aligned[mask]
            for asset in aligned.columns:
                ann_return = cycle_returns[asset].mean() * 12
                ann_vol = cycle_returns[asset].std() * np.sqrt(12)
                sharpe = ann_return / ann_vol if ann_vol > 0 else 0

                results.append({
                    "cycle": cycle_name,
                    "asset": asset,
                    "ann_return": ann_return,
                    "ann_volatility": ann_vol,
                    "sharpe_ratio": sharpe,
                    "months": mask.sum(),
                })

        return pd.DataFrame(results)


if __name__ == "__main__":
    from data_loader import load_processed_data

    macro, prices, returns = load_processed_data()

    identifier = MacroCycleIdentifier(n_regimes=4)
    cycle_df = identifier.fit(macro)

    print(f"\n当前经济周期: {identifier.get_current_cycle()}")

    perf = identifier.get_cycle_asset_performance(returns)
    print("\n各周期资产表现:")
    print(perf.to_string(index=False))
