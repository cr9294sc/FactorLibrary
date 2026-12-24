"""A 股多头超额收益体系与因果时间窗对齐单元测试 (tests/python/test_evaluate_excess.py)。

覆盖审查报告 P0-09 专项治理：
1. 复利几何年化 ((prod(1+r))^(250/N) - 1) 与单利算术年化双轨准确性
2. 加法累计超额收益回撤 (DD_t = Peak_t - Cum_t) 及极值起止日期定位
3. 缺失值、全 NaN、边界长度与极端亏损条件下的数学安全性
4. evaluate_factor_v4_stats 外部基准接入与分年度统计
5. 远期持仓区间 [T+1, T+2] 严格因果对齐断言
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from factorlib.core.evaluate import (
    calc_long_excess_metrics,
    evaluate_factor_v4_stats,
)
from factorlib.core.panel import Panel
from factorlib.core.synthetic import create_synthetic_futures_panel


def _correlation_coefficient(value: object) -> float:
    assert isinstance(value, (float, np.floating))
    return float(value)


def test_geometric_annual_return_constant_series() -> None:
    """对于常数超额收益率序列，几何年化结果必须完全等于 (1 + r)^250 - 1。"""
    daily_r = 0.001  # 0.1% / day
    n_days = 250
    long_rets = np.full(n_days, daily_r)
    bench_rets = np.zeros(n_days)

    res = calc_long_excess_metrics(long_rets, bench_rets, trading_days_per_year=250.0)

    expected_ann = (1.0 + daily_r) ** 250.0 - 1.0
    expected_arith = daily_r * 250.0

    assert math.isclose(res["annual_excess_return"], expected_ann, rel_tol=1e-12)
    assert math.isclose(res["annual_excess_return_arithmetic"], expected_arith, rel_tol=1e-12)
    assert res["annual_excess_volatility"] < 1e-12
    assert res["win_rate"] == 1.0
    assert res["additive_max_drawdown"] == 0.0


def test_drawdown_peak_to_trough_and_dates() -> None:
    """验证加法累计超额收益曲线上的最大回撤与起止日期定位。"""
    # 模拟超额收益:
    # Day 0: +0.05 -> Cum: 0.05, Peak: 0.05
    # Day 1: -0.02 -> Cum: 0.03, Peak: 0.05, DD: 0.02
    # Day 2: -0.03 -> Cum: 0.00, Peak: 0.05, DD: 0.05 (Max DD)
    # Day 3: +0.04 -> Cum: 0.04, Peak: 0.05, DD: 0.01
    long_rets = np.array([0.05, 0.01, 0.00, 0.05])
    bench_rets = np.array([0.00, 0.03, 0.03, 0.01])
    # excess = [0.05, -0.02, -0.03, +0.04]
    dates = ["20230103", "20230104", "20230105", "20230106"]

    res = calc_long_excess_metrics(long_rets, bench_rets, dates=dates, trading_days_per_year=250.0)

    assert math.isclose(res["additive_max_drawdown"], 0.05, rel_tol=1e-9)
    assert res["drawdown_start"] == "20230103"
    assert res["drawdown_end"] == "20230105"
    assert len(res["cumulative_additive"]) == 4
    assert math.isclose(res["cumulative_additive"][2], 0.0, abs_tol=1e-12)
    assert math.isclose(res["cumulative_additive"][3], 0.04, abs_tol=1e-12)


def test_annual_breakdown_by_year() -> None:
    """验证分年度切分统计与全周期独立计算的一致性。"""
    dates = ["20221230", "20230103", "20230104", "20240102"]
    long_rets = np.array([0.01, 0.02, -0.01, 0.03])
    bench_rets = np.array([0.00, 0.01, 0.00, 0.01])

    res = calc_long_excess_metrics(long_rets, bench_rets, dates=dates, trading_days_per_year=250.0)
    breakdown = res["annual_breakdown"]

    assert set(breakdown.keys()) == {"2022", "2023", "2024"}
    assert "annual_excess_return" in breakdown["2023"]
    assert "annual_excess_return_arithmetic" in breakdown["2023"]
    assert "excess_sharpe" in breakdown["2023"]
    assert "additive_max_drawdown" in breakdown["2023"]
    # 2023 年 2 天: +0.01, -0.01
    assert math.isclose(breakdown["2023"]["win_rate"], 0.5)


def test_edge_cases_nan_and_empty() -> None:
    """验证全 NaN、空序列、交错 NaN 与极值亏损的鲁棒性。"""
    # 1. 空数组
    res_empty = calc_long_excess_metrics(np.array([]), np.array([]))
    assert res_empty["annual_excess_return"] == 0.0
    assert res_empty["additive_max_drawdown"] == 0.0

    # 2. 全 NaN 数组
    res_nan = calc_long_excess_metrics(
        np.array([np.nan, np.nan]), np.array([0.01, 0.02]), dates=["20230101", "20230102"]
    )
    assert res_nan["annual_excess_return"] == 0.0
    assert res_nan["excess_sharpe"] == 0.0

    # 3. 包含部分 NaN: 仅统计有效日
    long_part = np.array([np.nan, 0.02, np.nan, 0.01])
    bench_part = np.array([0.01, 0.01, 0.02, 0.00])
    # valid excess: [0.01, 0.01] (2 days)
    res_part = calc_long_excess_metrics(long_part, bench_part, trading_days_per_year=250.0)
    expected_ann = (1.0 + 0.01) ** 250.0 - 1.0
    assert math.isclose(res_part["annual_excess_return"], expected_ann, rel_tol=1e-9)

    # 4. 极端亏损 (1 + r <= 0): 安全回退至算术年化，不抛出异常或产生复数
    res_loss = calc_long_excess_metrics(
        np.array([-1.2, 0.1]), np.array([0.0, 0.0]), trading_days_per_year=250.0
    )
    assert np.isfinite(res_loss["annual_excess_return"])
    assert res_loss["annual_excess_return"] < 0.0


def test_evaluate_factor_v4_stats_with_external_benchmark() -> None:
    """验证 evaluate_factor_v4_stats 接受 external benchmark_rets 时的完整指标。"""
    panel = create_synthetic_futures_panel(n_days=60, seed=42)
    T, N = panel.shape

    # 构造因子矩阵
    factor_mat = np.random.RandomState(42).randn(T, N)

    # 构造外部基准 (例如全市场指数日收益)
    external_bench = np.full(T, 0.0005)

    v4_stats = evaluate_factor_v4_stats(
        factor_mat,
        panel,
        n_quantiles=5,
        benchmark_rets=external_bench,
        trading_days_per_year=250.0,
    )

    assert "long_analysis" in v4_stats
    summary = v4_stats["long_analysis"]["summary"]
    assert "annual_excess_return" in summary
    assert "annual_excess_return_arithmetic" in summary
    assert "annual_excess_volatility" in summary
    assert "excess_sharpe" in summary
    assert "additive_max_drawdown" in summary
    assert "daily_turnover" in summary
    assert "annual" in v4_stats["long_analysis"]

    # 验证 benchmark_nav 正确追踪外部基准
    expected_last_bench_nav = (1.0 + 0.0005) ** T
    assert math.isclose(
        v4_stats["group_analysis"]["benchmark_nav"][-1], expected_last_bench_nav, rel_tol=1e-5
    )


def test_benchmark_forward_timing_shift_logic() -> None:
    """验证基准前移构造算法确保 t 日收益覆盖的是 [T+1, T+2]，与个股远期持仓区间严格因果对齐。"""
    T = 10
    # 模拟交易日报价
    bench_close = np.array([100.0, 102.0, 101.0, 105.0, 103.0, 107.0, 106.0, 110.0, 108.0, 112.0])

    # 错误口径 (旧代码): t 日记录的是 [t-1, t]
    bench_ret_buggy = np.full(T, np.nan)
    bench_ret_buggy[1:] = bench_close[1:] / bench_close[:-1] - 1.0

    # 正确口径 (P0-09 修复): t 日记录的是 [t+1, t+2]
    bench_fwd_ret_fixed = np.full(T, np.nan)
    bench_fwd_ret_fixed[:-2] = bench_close[2:] / bench_close[1:-1] - 1.0

    # 验证在信号日 t=0:
    # 因子在 t=0 收盘生成 -> t=1 买入, t=2 卖出
    # 正确基准收益必须是 bench_close[2] / bench_close[1] - 1.0 (101.0 / 102.0 - 1.0 = -0.98%)
    assert math.isclose(bench_fwd_ret_fixed[0], 101.0 / 102.0 - 1.0, rel_tol=1e-12)

    # 错误基准旧代码记录的是 bench_close[0] / bench_close[-1] (无) 或 t=1 记录 bench_close[1]/bench_close[0]
    # 在 t=1 上，旧代码记录的是 [0->1] 的收益 (+2.0%)，相差整整 2 个交易日且方向完全相反！
    assert not math.isclose(bench_ret_buggy[0], bench_fwd_ret_fixed[0])
    assert math.isnan(bench_ret_buggy[0])
    # 在信号日 t=1 上，远期区间是 [2->3]，而旧代码记录的是 [0->1]
    assert math.isclose(bench_fwd_ret_fixed[1], 105.0 / 101.0 - 1.0, rel_tol=1e-12)
    assert math.isclose(bench_ret_buggy[1], 102.0 / 100.0 - 1.0, rel_tol=1e-12)


def test_evaluate_factor_v4_stats_splits_5d_pearson_ic_and_spearman_rank_ic() -> None:
    """验证 P1-07: evaluate_factor_v4_stats 将 ic_5d 严格计算为 Pearson IC 并独立输出 rank_ic_5d (Spearman)。"""
    from scipy.stats import pearsonr, spearmanr

    panel = create_synthetic_futures_panel(n_days=20, seed=9)
    T, N = panel.shape

    # 构造非线性单调因子与 y_5（严格正序但非直线关系，使 Pearson IC 与 Spearman RankIC 显著区分）
    lin = np.linspace(0.0, 1.0, N)
    factor_mat = np.asfortranarray(np.tile(np.exp(8.0 * lin), (T, 1)), dtype=np.float64)
    y5_mat = np.asfortranarray(np.tile(lin, (T, 1)), dtype=np.float64)
    panel.labels["y_5"] = y5_mat

    stats = evaluate_factor_v4_stats(factor_mat, panel, n_quantiles=5)
    ic_sum = stats["ic_analysis"]["summary"]
    ic_series = stats["ic_analysis"]["series"]

    expected_pearson = _correlation_coefficient(
        pearsonr(factor_mat[0, panel.mask[0]], y5_mat[0, panel.mask[0]])[0]
    )
    expected_spearman = _correlation_coefficient(
        spearmanr(factor_mat[0, panel.mask[0]], y5_mat[0, panel.mask[0]])[0]
    )

    assert "rank_ic_5d_mean" in ic_sum
    assert "rank_ic_5d_ir" in ic_sum
    assert "rank_ic_5d" in ic_series
    assert math.isclose(ic_sum["ic_5d_mean"], expected_pearson, rel_tol=1e-9, abs_tol=1e-9)
    assert math.isclose(ic_sum["rank_ic_5d_mean"], expected_spearman, rel_tol=1e-9, abs_tol=1e-9)
    assert ic_sum["rank_ic_5d_mean"] - ic_sum["ic_5d_mean"] > 0.2


def test_evaluate_factor_v4_stats_warmup_days_excluded_from_annualized_metrics() -> None:
    """验证 P2-01: evaluate_factor_v4_stats 的前导预热 NaN 零收益日不稀释年化/波动率/夏普与多头超额。"""
    panel = create_synthetic_futures_panel(n_days=30, seed=17)
    T, N = panel.shape
    warmup = 20

    rng = np.random.default_rng(77)
    factor_mat = np.full((T, N), np.nan, dtype=np.float64, order="F")
    factor_mat[warmup:, :] = rng.normal(0.0, 1.0, (T - warmup, N))

    bench = np.full(T, 0.001, dtype=np.float64)

    active_panel = Panel(
        dates=panel.dates[warmup:],
        symbols=panel.symbols,
        fields={k: np.asfortranarray(v[warmup:, :]) for k, v in panel.fields.items()},
        labels={k: np.asfortranarray(v[warmup:, :]) for k, v in panel.labels.items()},
        mask=np.asfortranarray(panel.mask[warmup:, :]),
    )
    active_factor = np.asfortranarray(factor_mat[warmup:, :])

    # 1. 外部传入 benchmark_rets 场景
    stats_full = evaluate_factor_v4_stats(factor_mat, panel, benchmark_rets=bench, n_quantiles=5)
    stats_act = evaluate_factor_v4_stats(
        active_factor, active_panel, benchmark_rets=bench[warmup:], n_quantiles=5
    )

    nav_g5 = stats_full["group_analysis"]["nav_series"]["G5"]
    assert len(nav_g5) == T
    assert all(math.isclose(x, 1.0, abs_tol=1e-12) for x in nav_g5[:warmup])

    for k in ("total_return", "annual_return", "annual_volatility", "sharpe"):
        assert math.isclose(
            stats_full["group_analysis"]["summary"]["G5"][k],
            stats_act["group_analysis"]["summary"]["G5"][k],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )

    assert math.isclose(
        stats_full["long_analysis"]["summary"]["annual_excess_return"],
        stats_act["long_analysis"]["summary"]["annual_excess_return"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        stats_full["long_analysis"]["summary"]["excess_sharpe"],
        stats_act["long_analysis"]["summary"]["excess_sharpe"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )

    # 2. 默认等权基准 (benchmark_rets=None) 场景同样对齐
    stats_full_ew = evaluate_factor_v4_stats(factor_mat, panel, n_quantiles=5)
    stats_act_ew = evaluate_factor_v4_stats(active_factor, active_panel, n_quantiles=5)
    assert math.isclose(
        stats_full_ew["long_analysis"]["summary"]["annual_excess_return"],
        stats_act_ew["long_analysis"]["summary"]["annual_excess_return"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_compute_style_exposures_tie_aware_spearman() -> None:
    """验证 P2-03: compute_style_exposures 对并列值严格采用平均秩 Spearman 相关。"""
    from factorlib.core.styles import compute_style_exposures
    from scipy.stats import spearmanr

    T, N = 5, 8
    factor = np.tile(np.array([1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0]), (T, 1))
    style = np.tile(np.array([5.0, 1.0, 3.0, 2.0, 4.0, 4.0, 6.0, 7.0]), (T, 1))
    mask = np.ones((T, N), dtype=bool)

    res = compute_style_exposures(factor, {"SIZE": style}, mask=mask, n_quantiles=4, sign=1)
    expected = _correlation_coefficient(spearmanr(factor[0], style[0])[0])
    assert math.isclose(res["rank_corr"]["SIZE"], expected, rel_tol=1e-12, abs_tol=1e-12)


def test_evaluate_v4_stats_excludes_post_warmup_inactive_days() -> None:
    """验证预热期后出现无效截面日时，group_summary 不被前导/中段 0.0 稀释波动率与年化年限。"""
    dates = np.array([f"2024-01-{d:02d}" for d in range(1, 7)])
    symbols = [f"S{i}" for i in range(6)]
    T, N = 6, 6

    factor_mat = np.tile(np.arange(1.0, 7.0), (T, 1))
    ret_mat = np.tile(np.array([-0.02, -0.01, 0.0, 0.01, 0.02, 0.04]), (T, 1))
    # 让第 3 天 (t=2) 仅剩 2 个有效标的 (< min_names=5)，成为预热期后的无效日
    mask = np.ones((T, N), dtype=bool)
    mask[2, 2:] = False

    panel = Panel(
        dates=dates,
        symbols=symbols,
        fields={"close": np.ones((T, N))},
        mask=mask,
        labels={"y_1": ret_mat, "y_5": ret_mat},
    )
    stats_with_gap = evaluate_factor_v4_stats(factor_mat, panel, n_quantiles=3, min_names=5)

    # 对照仅保留活跃日的面板：分组波动率与年化收益必须完全一致
    active_idx = [0, 1, 3, 4, 5]
    active_panel = Panel(
        dates=dates[active_idx],
        symbols=symbols,
        fields={"close": np.ones((len(active_idx), N))},
        mask=mask[active_idx],
        labels={"y_1": ret_mat[active_idx], "y_5": ret_mat[active_idx]},
    )
    stats_active_only = evaluate_factor_v4_stats(
        factor_mat[active_idx], active_panel, n_quantiles=3, min_names=5
    )

    for g_key in ("G1", "G2", "G3"):
        for metric_key in ("total_return", "annual_return", "annual_volatility", "sharpe"):
            assert math.isclose(
                stats_with_gap["group_analysis"]["summary"][g_key][metric_key],
                stats_active_only["group_analysis"]["summary"][g_key][metric_key],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )


def test_active_performance_initial_peaks_and_year_boundary() -> None:
    from factorlib.core.evaluate import calc_active_performance_metrics

    dates = ["20211231", "20221229", "20221230", "20230103"]
    r = np.array([np.nan, -0.02, 0.03, 0.0])
    b = np.array([np.nan, 0.01, 0.01, 0.005])
    m = calc_active_performance_metrics(r, b, dates=dates, stat_start=1)
    assert m["n_active_days"] == 3
    assert math.isclose(m["annualized_active_return"], 252 * (-0.015 / 3))
    assert math.isclose(
        m["annualized_relative_return"], (0.98 * 1.03 / (1.01**2 * 1.005)) ** 84 - 1
    )
    te = math.sqrt(252 * (0.025**2 + 0.025**2) / 2)
    assert math.isclose(m["tracking_error"], te)
    assert math.isclose(m["information_ratio"], -1.26 / te)
    assert math.isclose(m["active_max_drawdown"], 1.0 - 0.98 / 1.01)
    assert math.isclose(m["additive_max_drawdown"], 0.03)
    years = m["annual_breakdown"]
    assert set(years) == {"2022", "2023"}
    assert math.isclose(years["2022"]["annualized_active_return"], -1.26)
    assert math.isnan(years["2023"]["tracking_error"])
    assert math.isnan(years["2023"]["information_ratio"])
    assert math.isnan(calc_active_performance_metrics(r, r, stat_start=1)["information_ratio"])
    legacy = calc_long_excess_metrics(r, b)
    assert legacy["legacy_factorlab_annual_excess_return"] == legacy["annual_excess_return"]


@pytest.mark.parametrize("width", [12, 201])
def test_ex_ante_top_is_fixed_when_best_return_is_missing(width: int) -> None:
    # 用池外列触发 Rust 路径，两条路径均只有同样的 12 只股票。
    factor = np.tile(np.arange(width, dtype=float), (5, 1))
    mask = factor < 12
    returns = np.full_like(factor, 0.01)
    returns[:, :8] = 0.0

    def evaluate(ret: np.ndarray) -> dict:
        panel = Panel(
            dates=np.array([f"2024-01-0{d}" for d in range(1, 6)]),
            symbols=[f"S{i}" for i in range(width)],
            fields={"close": np.ones_like(factor)},
            mask=mask,
            labels={"y_1": ret},
        )
        return evaluate_factor_v4_stats(factor, panel, n_quantiles=3)

    baseline = evaluate(returns)
    changed = returns.copy()
    changed[2, 11] = np.nan
    result = evaluate(changed)
    for stats in (baseline, result):
        groups = stats["group_analysis"]
        assert groups["top_indices"] == [[8, 9, 10, 11]] * 5
        assert groups["top_turnover_series"][1:] == [0.0] * 4
        assert stats["long_analysis"]["summary"]["daily_turnover"] == 0
        assert stats["ic_analysis"]["summary"]["coverage"] == 1
    groups = result["group_analysis"]
    assert groups["daily_returns"] == baseline["group_analysis"]["daily_returns"]
    assert groups["group_coverage"]["G3"] == [1, 1, 0.75, 1, 1]
    assert groups["return_missing_ratio"] == [0, 0, 1 / 12, 0, 0]

    changed[2, 8:12] = [np.nan, np.inf, -np.inf, np.nan]
    empty_top = evaluate(changed)["group_analysis"]
    assert np.isnan(empty_top["daily_returns"]["G3"][2])
    assert empty_top["group_coverage"]["G3"][2] == 0
    assert empty_top["nav_series"]["G3"][2] == empty_top["nav_series"]["G3"][1]
    assert empty_top["summary"]["G3"]["daily_mean"] == pytest.approx(0.01)
    assert empty_top["top_turnover_series"][1:] == [0.0] * 4
