"""
资产配置优化模块
实现均值-方差优化（MVO）和 Black-Litterman 模型
"""
import pandas as pd
import numpy as np
from scipy.optimize import minimize
from typing import Dict, Optional


class MeanVarianceOptimizer:
    """
    均值-方差优化器（Markowitz）

    在各经济周期下，基于历史收益和协方差矩阵，
    求解最优资产配置权重。
    """

    ASSET_NAMES = ["equity", "bond", "commodity", "cash"]

    def __init__(self, risk_free_rate: float = 0.025):
        self.rf = risk_free_rate

    def optimize(
        self,
        expected_returns: np.ndarray,
        cov_matrix: np.ndarray,
        target: str = "max_sharpe",
        constraints: Optional[Dict] = None,
    ) -> np.ndarray:
        """
        求解最优权重

        Args:
            expected_returns: 年化期望收益率向量
            cov_matrix: 年化协方差矩阵
            target: "max_sharpe" | "min_variance" | "risk_parity"
            constraints: 权重约束 {"min_weight": 0.05, "max_weight": 0.60}

        Returns:
            最优权重向量
        """
        n = len(expected_returns)
        min_w = constraints.get("min_weight", 0.05) if constraints else 0.05
        max_w = constraints.get("max_weight", 0.60) if constraints else 0.60

        bounds = [(min_w, max_w) for _ in range(n)]
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1}]
        w0 = np.ones(n) / n

        if target == "max_sharpe":
            def neg_sharpe(w):
                ret = w @ expected_returns
                vol = np.sqrt(w @ cov_matrix @ w)
                return -(ret - self.rf) / vol if vol > 0 else 0

            result = minimize(neg_sharpe, w0, method="SLSQP", bounds=bounds, constraints=cons)

        elif target == "min_variance":
            def portfolio_var(w):
                return w @ cov_matrix @ w

            result = minimize(portfolio_var, w0, method="SLSQP", bounds=bounds, constraints=cons)

        elif target == "risk_parity":
            def risk_parity_obj(w):
                port_vol = np.sqrt(w @ cov_matrix @ w)
                marginal_contrib = cov_matrix @ w
                risk_contrib = w * marginal_contrib / port_vol
                target_contrib = port_vol / n
                return np.sum((risk_contrib - target_contrib) ** 2)

            result = minimize(risk_parity_obj, w0, method="SLSQP", bounds=bounds, constraints=cons)
        else:
            raise ValueError(f"未知优化目标: {target}")

        if result.success:
            weights = result.x / result.x.sum()  # 确保权重和为1
            return weights
        else:
            print(f"[WARN] 优化未收敛: {result.message}，返回等权重")
            return w0


class BlackLittermanOptimizer:
    """
    Black-Litterman 模型

    将市场均衡收益与投资者观点（基于宏观周期判断）结合，
    得到后验收益估计，再进行均值-方差优化。

    BL模型公式:
    E[R] = [(tau * Sigma)^-1 + P' * Omega^-1 * P]^-1
           * [(tau * Sigma)^-1 * Pi + P' * Omega^-1 * Q]
    """

    def __init__(
        self,
        risk_aversion: float = 2.5,
        tau: float = 0.05,
        risk_free_rate: float = 0.025,
    ):
        self.delta = risk_aversion
        self.tau = tau
        self.rf = risk_free_rate

    def implied_returns(
        self, cov_matrix: np.ndarray, market_weights: np.ndarray
    ) -> np.ndarray:
        """
        计算市场隐含均衡收益率

        Pi = delta * Sigma * w_mkt
        """
        return self.delta * cov_matrix @ market_weights

    def posterior_returns(
        self,
        cov_matrix: np.ndarray,
        market_weights: np.ndarray,
        views: np.ndarray,
        view_matrix: np.ndarray,
        view_confidence: np.ndarray,
    ) -> np.ndarray:
        """
        计算BL后验收益率

        Args:
            cov_matrix: 协方差矩阵 (n x n)
            market_weights: 市场均衡权重 (n,)
            views: 观点收益向量 Q (k,)
            view_matrix: 观点矩阵 P (k x n)
            view_confidence: 观点置信度 (k,)，越大越不确定

        Returns:
            后验期望收益率 (n,)
        """
        n = len(market_weights)
        Pi = self.implied_returns(cov_matrix, market_weights)

        # 观点不确定性矩阵 Omega
        Omega = np.diag(view_confidence)

        # BL后验收益
        tau_sigma = self.tau * cov_matrix
        tau_sigma_inv = np.linalg.inv(tau_sigma)
        P = view_matrix
        Omega_inv = np.linalg.inv(Omega)

        # E[R] = [(tau*Sigma)^-1 + P'*Omega^-1*P]^-1 * [(tau*Sigma)^-1*Pi + P'*Omega^-1*Q]
        left = np.linalg.inv(tau_sigma_inv + P.T @ Omega_inv @ P)
        right = tau_sigma_inv @ Pi + P.T @ Omega_inv @ views

        return left @ right

    def optimize(
        self,
        cov_matrix: np.ndarray,
        market_weights: np.ndarray,
        views: np.ndarray,
        view_matrix: np.ndarray,
        view_confidence: np.ndarray,
        constraints: Optional[Dict] = None,
    ) -> np.ndarray:
        """
        BL模型完整优化流程

        Returns:
            最优权重
        """
        # 计算后验收益
        posterior = self.posterior_returns(
            cov_matrix, market_weights, views, view_matrix, view_confidence
        )

        # 用MVO求解最优权重
        mvo = MeanVarianceOptimizer(risk_free_rate=self.rf)
        weights = mvo.optimize(posterior, cov_matrix, target="max_sharpe", constraints=constraints)

        return weights


class CycleDrivenAllocator:
    """
    周期驱动的动态资产配置器

    根据宏观周期状态，设定BL模型的观点（views），
    实现不同周期下的差异化资产配置。
    """

    # 各周期下的资产观点（基于美林时钟逻辑）
    # 正值=看好，负值=看空，幅度代表强度
    CYCLE_VIEWS = {
        "复苏": {
            "equity": 0.12,     # 股市受益于经济回暖
            "bond": 0.04,       # 债券中性偏弱
            "commodity": 0.06,  # 商品温和上涨
            "cash": 0.02,       # 现金最低配置
        },
        "过热": {
            "equity": 0.06,     # 股市中性（估值偏高）
            "bond": -0.02,      # 债券受利率上行压制
            "commodity": 0.15,  # 商品最受益（通胀驱动）
            "cash": 0.02,
        },
        "滞胀": {
            "equity": -0.05,    # 股市承压
            "bond": 0.02,       # 债券防御价值
            "commodity": 0.08,  # 商品仍有通胀支撑
            "cash": 0.03,       # 增配现金
        },
        "衰退": {
            "equity": -0.08,    # 股市下行
            "bond": 0.08,       # 债券黄金期
            "commodity": -0.05, # 商品需求下降
            "cash": 0.03,       # 现金为王
        },
    }

    # 观点置信度（越小越确信）
    VIEW_CONFIDENCE = {
        "复苏": 0.001,
        "过热": 0.002,
        "滞胀": 0.002,
        "衰退": 0.001,
    }

    def __init__(self):
        self.bl = BlackLittermanOptimizer()
        self.mvo = MeanVarianceOptimizer()
        self.allocation_history = []

    def allocate(
        self,
        cycle_name: str,
        cov_matrix: np.ndarray,
        market_weights: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        根据当前周期状态确定资产配置权重

        Args:
            cycle_name: 周期名称 (复苏/过热/滞胀/衰退)
            cov_matrix: 协方差矩阵
            market_weights: 市场均衡权重（默认等权）

        Returns:
            各资产权重字典
        """
        assets = ["equity", "bond", "commodity", "cash"]
        n = len(assets)

        if market_weights is None:
            market_weights = np.ones(n) / n

        views_dict = self.CYCLE_VIEWS.get(cycle_name, self.CYCLE_VIEWS["衰退"])
        views = np.array([views_dict[a] for a in assets])

        # 观点矩阵：绝对观点（每个资产单独一行）
        view_matrix = np.eye(n)
        confidence = np.ones(n) * self.VIEW_CONFIDENCE.get(cycle_name, 0.002)

        weights = self.bl.optimize(
            cov_matrix, market_weights, views, view_matrix, confidence,
            constraints={"min_weight": 0.05, "max_weight": 0.60}
        )

        result = {a: round(w, 4) for a, w in zip(assets, weights)}
        return result

    def generate_allocation_series(
        self,
        cycle_df: pd.DataFrame,
        returns_df: pd.DataFrame,
        lookback: int = 36,
        rebalance_freq: int = 1,
    ) -> pd.DataFrame:
        """
        生成完整的动态配置时间序列

        Args:
            cycle_df: 周期识别结果 (含 cycle_name 列)
            returns_df: 月度收益率
            lookback: 协方差矩阵回看窗口（月）
            rebalance_freq: 调仓频率（月）

        Returns:
            DataFrame: 每期的资产配置权重
        """
        assets = [c for c in returns_df.columns if c in ["equity", "bond", "commodity", "cash"]]
        aligned_dates = cycle_df.index.intersection(returns_df.index)
        aligned_dates = aligned_dates.sort_values()

        weights_list = []

        for i, date in enumerate(aligned_dates):
            if i < lookback:
                # 前lookback期使用等权
                w = {a: 1.0 / len(assets) for a in assets}
            elif i % rebalance_freq == 0:
                # 调仓日：重新计算权重
                hist_returns = returns_df.loc[aligned_dates[max(0, i - lookback):i], assets]
                cov = hist_returns.cov().values * 12  # 年化协方差

                cycle_name = cycle_df.loc[date, "cycle_name"]
                w = self.allocate(cycle_name, cov)
            # 非调仓日沿用上期权重（隐式，因为append了上一期）

            w["date"] = date
            weights_list.append(w)

        weights_df = pd.DataFrame(weights_list).set_index("date")

        # 前向填充非调仓期
        weights_df = weights_df.ffill()

        self.allocation_history = weights_df
        return weights_df


if __name__ == "__main__":
    # 简单测试
    np.random.seed(42)
    n = 4
    cov = np.array([
        [0.04, 0.005, 0.01, 0.001],
        [0.005, 0.01, 0.002, 0.0005],
        [0.01, 0.002, 0.06, 0.001],
        [0.001, 0.0005, 0.001, 0.0001],
    ])

    allocator = CycleDrivenAllocator()
    for cycle in ["复苏", "过热", "滞胀", "衰退"]:
        weights = allocator.allocate(cycle, cov)
        print(f"{cycle}: {weights}")
