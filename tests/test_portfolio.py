"""资产配置优化模块单元测试"""
import numpy as np
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.portfolio_optimizer import MeanVarianceOptimizer, BlackLittermanOptimizer, CycleDrivenAllocator

# 测试用协方差矩阵（4资产）
COV = np.array([
    [0.04, 0.005, 0.01, 0.001],
    [0.005, 0.01, 0.002, 0.0005],
    [0.01, 0.002, 0.06, 0.001],
    [0.001, 0.0005, 0.001, 0.0001],
])
EXPECTED_RETURNS = np.array([0.10, 0.04, 0.08, 0.025])


def test_mvo_weights_sum_to_one():
    mvo = MeanVarianceOptimizer()
    w = mvo.optimize(EXPECTED_RETURNS, COV, target="max_sharpe")
    assert abs(w.sum() - 1.0) < 1e-6, f"权重之和应为1, 实际为 {w.sum()}"


def test_mvo_weights_within_bounds():
    mvo = MeanVarianceOptimizer()
    constraints = {"min_weight": 0.05, "max_weight": 0.60}
    w = mvo.optimize(EXPECTED_RETURNS, COV, target="max_sharpe", constraints=constraints)
    assert all(w >= 0.05 - 1e-6), f"最小权重约束违反: {w}"
    assert all(w <= 0.60 + 1e-6), f"最大权重约束违反: {w}"


def test_mvo_min_variance():
    mvo = MeanVarianceOptimizer()
    w_mv = mvo.optimize(EXPECTED_RETURNS, COV, target="min_variance")
    w_ms = mvo.optimize(EXPECTED_RETURNS, COV, target="max_sharpe")
    vol_mv = np.sqrt(w_mv @ COV @ w_mv)
    vol_ms = np.sqrt(w_ms @ COV @ w_ms)
    assert vol_mv <= vol_ms + 1e-6, "最小方差组合的波动率应小于等于最大夏普组合"


def test_bl_posterior_returns():
    bl = BlackLittermanOptimizer()
    mkt_w = np.ones(4) / 4
    views = np.array([0.12, 0.04, 0.08, 0.025])
    P = np.eye(4)
    conf = np.ones(4) * 0.001
    posterior = bl.posterior_returns(COV, mkt_w, views, P, conf)
    assert len(posterior) == 4, f"后验收益维度应为4, 实际 {len(posterior)}"
    assert all(np.isfinite(posterior)), f"后验收益包含非有限值: {posterior}"


def test_cycle_allocator_all_cycles():
    allocator = CycleDrivenAllocator()
    for cycle in ["复苏", "过热", "滞胀", "衰退"]:
        w = allocator.allocate(cycle, COV)
        total = sum(w.values())
        assert abs(total - 1.0) < 1e-4, f"{cycle}周期权重之和应为1, 实际为 {total}"
        assert all(v >= 0 for v in w.values()), f"{cycle}周期出现负权重: {w}"


def test_cycle_allocator_differentiation():
    allocator = CycleDrivenAllocator()
    weights = {}
    for cycle in ["复苏", "过热", "滞胀", "衰退"]:
        weights[cycle] = allocator.allocate(cycle, COV)

    # 复苏期应该股票权重较高
    assert weights["复苏"]["equity"] > weights["衰退"]["equity"], \
        "复苏期股票权重应高于衰退期"

    # 衰退期应该债券权重较高
    assert weights["衰退"]["bond"] > weights["过热"]["bond"], \
        "衰退期债券权重应高于过热期"


if __name__ == "__main__":
    tests = [
        test_mvo_weights_sum_to_one,
        test_mvo_weights_within_bounds,
        test_mvo_min_variance,
        test_bl_posterior_returns,
        test_cycle_allocator_all_cycles,
        test_cycle_allocator_differentiation,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS: {test.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL: {test.__name__} - {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
