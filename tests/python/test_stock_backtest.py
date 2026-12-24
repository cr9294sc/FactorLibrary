"""A 股持仓级回测、MarketProfile 抽象与组合构建单元测试 (tests/python/test_stock_backtest.py)。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypedDict

import factorlib_core
import numpy as np
import pytest
from factorlib.core.backtest import BacktestResult, run_backtest
from factorlib.core.errors import DataAlignmentError
from factorlib.core.evaluate import evaluate_factor, run_factor_workflow
from factorlib.core.panel import Panel
from factorlib.core.report import generate_html_report, summary_dict
from factorlib.markets.profile import MarketProfile, PanelSpec
from factorlib.markets.registry import get_profile, list_profiles
from factorlib.markets.stocks.backtest import run_stock_backtest_pipeline
from factorlib.markets.stocks.config import (
    CapitalConfig,
    StockBacktestConfig,
    StockDataConfig,
    StockExecutionConfig,
    StockFeesConfig,
    StockPortfolioConfig,
)
from factorlib.markets.stocks.panel_loader import StockPanelData, build_stock_panel
from factorlib.markets.stocks.portfolio import build_stocks_portfolio_weights
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.python.oracles.stock_ledger_ref import StockLedgerRef, run_stock_ledger_ref
from tests.python.test_perturbation import _generate_synthetic_stock_raw


def _make_synthetic_stock_panel_data(T: int = 40, N: int = 12, seed: int = 7) -> StockPanelData:
    rng = np.random.default_rng(seed)
    dates = [f"202401{d + 1:02d}" if d < 31 else f"202402{d - 30:02d}" for d in range(T)]
    symbols = [f"0000{i + 1:02d}.XSHE" for i in range(N)]

    rets = rng.normal(0.0005, 0.02, size=(T, N))
    close_hfq = np.asfortranarray(10.0 * np.cumprod(1.0 + rets, axis=0))
    open_adj = np.asfortranarray(close_hfq * (1.0 + rng.normal(0.0, 0.005, size=(T, N))))
    high_adj = np.asfortranarray(np.maximum(open_adj, close_hfq) * 1.01)
    low_adj = np.asfortranarray(np.minimum(open_adj, close_hfq) * 0.99)
    vwap_adj = np.asfortranarray(0.5 * (open_adj + close_hfq))
    volume = np.asfortranarray(rng.uniform(1e5, 5e6, size=(T, N)))
    amount = np.asfortranarray(volume * close_hfq)
    log_amount = np.asfortranarray(np.log(amount))
    c2c_ret = np.asfortranarray(rets)
    ex_mat = np.ones((T, N), dtype=np.float64, order="F")

    base_univ_mask = np.ones((T, N), dtype=bool, order="F")
    limit_mask = np.ones((T, N), dtype=np.float64, order="F")
    can_buy_mask = np.ones((T, N), dtype=bool, order="F")
    can_sell_mask = np.ones((T, N), dtype=bool, order="F")
    is_susp = np.zeros((T, N), dtype=bool, order="F")
    is_st = np.zeros((T, N), dtype=bool, order="F")
    listed_days = np.asfortranarray(
        np.tile(np.arange(T, dtype=np.float64)[:, None] + 200.0, (1, N))
    )
    ind_code = np.asfortranarray(np.tile(np.array([1.0, 2.0, 3.0] * (N // 3))[:N], (T, 1)))
    bench = rng.normal(0.0003, 0.01, size=T)
    bench[-2:] = np.nan

    return StockPanelData(
        dates=dates,
        symbols=symbols,
        fields={
            "close": close_hfq.copy(),
            "open": open_adj.copy(),
            "high": high_adj.copy(),
            "low": low_adj.copy(),
            "close_hfq": close_hfq,
            "open_adj": open_adj,
            "high_adj": high_adj,
            "low_adj": low_adj,
            "vwap_adj": vwap_adj,
            "amount": amount,
            "volume": volume,
            "log_amount": log_amount,
            "c2c_ret": c2c_ret,
            "ex_cum_factor": ex_mat,
        },
        base_univ_mask=base_univ_mask,
        limit_mask=limit_mask,
        is_suspended=is_susp,
        is_st=is_st,
        stock_listed_days=listed_days,
        industry_code=ind_code,
        bench_fwd_open_1=bench,
        bench_fwd_close_1=bench,
        bench_ret=bench,
        can_buy_mask=can_buy_mask,
        can_sell_mask=can_sell_mask,
    )


def test_market_profile_registry_and_contracts() -> None:
    """验证 MarketProfile 注册中心与期货/股票双市场协议契约。"""
    assert set(list_profiles()) >= {"futures", "stocks"}
    f_prof = get_profile("futures")
    s_prof = get_profile("stocks")
    assert isinstance(f_prof, MarketProfile)
    assert isinstance(s_prof, MarketProfile)

    f_rules = f_prof.execution_rules()
    s_rules = s_prof.execution_rules()
    assert f_rules.t_plus_one is False
    assert f_rules.allow_short is True
    assert f_rules.lot_size == 1
    assert s_rules.t_plus_one is True
    assert s_rules.allow_short is False
    assert s_rules.lot_size == 100

    s_cost = s_prof.cost_model()
    assert s_cost.min_commission >= 0.0
    assert s_cost.stamp_duty_rate > 0.0


def test_stock_backtest_limit_blocking_suspension_and_odd_lot_sell() -> None:
    """验证涨跌停阻断、停牌按最后有效价盯市、买入整手100股与清仓零股语义。"""
    T, N = 5, 2
    weights = np.zeros((T, N), dtype=np.float64, order="F")
    weights[0, 0] = 0.50  # Day 1 买入 stock 0
    weights[0, 1] = 0.40  # Day 1 尝试买入 stock 1 (一字涨停阻断)
    weights[1, 0] = 0.00  # Day 2 清仓 stock 0
    weights[1, 1] = 0.00

    exec_p = np.array(
        [
            [10.0, 10.0],
            [10.0, 11.0],
            [12.0, 11.0],
            [12.0, 11.0],
            [12.0, 11.0],
        ],
        dtype=np.float64,
        order="F",
    )
    close_p = np.array(
        [
            [10.0, 10.0],
            [11.0, 11.0],
            [12.0, 11.0],
            [99.0, 11.0],  # Day 3 stock 0 停牌，脏收盘价不得污染持仓盯市
            [12.0, 11.0],
        ],
        dtype=np.float64,
        order="F",
    )
    can_buy = np.ones((T, N), dtype=bool, order="F")
    can_buy[1, 1] = False  # Day 1 stock 1 涨停不可买
    can_sell = np.ones((T, N), dtype=bool, order="F")
    is_susp = np.zeros((T, N), dtype=bool, order="F")
    is_susp[3, 0] = True

    res = factorlib_core.run_stock_backtest(
        weights,
        exec_p,
        close_p,
        can_buy,
        can_sell,
        is_susp,
        init_cash=100_000.0,
        lot_size=100,
        commission_rate=0.0001,
        min_commission=5.0,
        stamp_duty_rate=0.0005,
        transfer_fee_rate=0.00001,
        slip_ticks=0.0,
        tick_size=0.01,
        slip_bps=0.0,
    )
    ref = run_stock_ledger_ref(
        weights,
        exec_p,
        close_p,
        can_buy,
        can_sell,
        is_susp,
        init_cash=100_000.0,
        lot_size=100,
        commission_rate=0.0001,
        min_commission=5.0,
        stamp_duty_rate=0.0005,
        transfer_fee_rate=0.00001,
        slip_ticks=0.0,
        tick_size=0.01,
        slip_bps=0.0,
    )

    np.testing.assert_allclose(res["equity"], ref["equity"], atol=1e-9, rtol=0.0)
    np.testing.assert_array_equal(res["positions"], ref["positions"])
    np.testing.assert_array_equal(res["blocked_orders"], ref["blocked_orders"])
    assert res["positions"][1, 0] == 5000
    assert res["positions"][1, 1] == 0
    assert res["blocked_orders"][1] == 1
    assert res["positions"][2, 0] == 0
    assert res["tax"][2] > 0.0

    # 检验 allow_short=True 显式拒绝
    with pytest.raises(ValueError, match="暂未实现"):
        factorlib_core.run_stock_backtest(
            weights,
            exec_p,
            close_p,
            can_buy,
            can_sell,
            is_susp,
            allow_short=True,
        )


@settings(max_examples=25, deadline=None)
@given(
    seed=st.integers(min_value=1, max_value=10_000),
    slip_bps=st.sampled_from([0.0, 2.5]),
)
def test_stock_backtest_parity_with_python_oracle(seed: int, slip_bps: float) -> None:
    """随机权重/价格/停牌/涨跌停场景下，Rust 内核与纯 Python 逐日账本 |Δequity| < 1e-9。"""
    rng = np.random.default_rng(seed)
    T, N = 15, 5

    weights = np.asfortranarray(rng.uniform(-0.1, 0.4, size=(T, N)), dtype=np.float64)
    exec_p = np.asfortranarray(rng.uniform(5.0, 80.0, size=(T, N)), dtype=np.float64)
    close_p = np.asfortranarray(exec_p * rng.uniform(0.95, 1.05, size=(T, N)), dtype=np.float64)
    is_susp = np.asfortranarray(rng.random((T, N)) < 0.10, dtype=bool)
    can_buy = np.asfortranarray((rng.random((T, N)) > 0.10) & (~is_susp), dtype=bool)
    can_sell = np.asfortranarray((rng.random((T, N)) > 0.10) & (~is_susp), dtype=bool)

    res = factorlib_core.run_stock_backtest(
        weights,
        exec_p,
        close_p,
        can_buy,
        can_sell,
        is_susp,
        init_cash=1_000_000.0,
        slip_bps=slip_bps,
    )
    ref = run_stock_ledger_ref(
        weights,
        exec_p,
        close_p,
        can_buy,
        can_sell,
        is_susp,
        init_cash=1_000_000.0,
        slip_bps=slip_bps,
    )

    np.testing.assert_allclose(res["equity"], ref["equity"], atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(res["cash"], ref["cash"], atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(res["tax"], ref["tax"], atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(res["fee"], ref["fee"], atol=1e-9, rtol=0.0)
    np.testing.assert_allclose(res["slippage"], ref["slippage"], atol=1e-9, rtol=0.0)
    np.testing.assert_array_equal(res["positions"], ref["positions"])
    np.testing.assert_array_equal(res["blocked_orders"], ref["blocked_orders"])


def test_stocks_portfolio_and_dual_profile_workflow() -> None:
    """验证股票分位等权组合构建（含行业中性）与 StocksProfile 端到端评价回测工作流。"""
    sdata = _make_synthetic_stock_panel_data(T=40, N=12, seed=11)
    panel = sdata.to_panel()

    assert panel.meta["market"] == "stocks"
    assert {"y_1", "y_2", "y_5", "y_10"}.issubset(panel.labels.keys())
    assert "bench_fwd_open_1" in panel.aux_fields
    assert "bench_fwd_open_1" not in panel.fields

    # 1. 测试分位等权与行业中性组合构建（不使用全协方差）
    scores = np.asfortranarray(panel.fields["c2c_ret"], dtype=np.float64)
    scfg = StockPortfolioConfig(top_quantile=0.25, industry_neutral=True, max_single_weight=0.25)
    w = build_stocks_portfolio_weights(
        scores=scores,
        returns=panel.fields["c2c_ret"],
        mask=panel.valid_mask,
        cfg=scfg,
        sector=panel.fields["sector"],
    )
    assert np.all(w >= 0.0)
    assert np.all(w <= 0.25 + 1e-12)
    assert np.all(np.sum(w, axis=1) <= 1.0 + 1e-12)

    # 2. 通过 core.backtest.run_backtest 分发到 StocksProfile
    s_prof = get_profile("stocks")
    panel.aux_fields["vwap_open_30m_adj"] = panel.fields["open_adj"] * 1.001
    bt_res = run_backtest(panel, w, profile=s_prof, benchmark_mode="absolute")
    assert isinstance(bt_res, BacktestResult)
    assert np.all(bt_res.margin_used == 0.0)
    assert np.all(bt_res.roll_cost == 0.0)
    assert "tax" in bt_res.extras
    assert "blocked_orders" in bt_res.extras
    df = bt_res.to_dataframe()
    assert "tax" in df.columns
    assert "blocked_orders" in df.columns

    # 3. evaluate_factor 与 run_factor_workflow 在 StocksProfile 上完整跑通
    eval_res = evaluate_factor(
        panel,
        "cs_zscore(c2c_ret)",
        horizons=(1, 5),
        postprocess=s_prof.default_postprocess(),
        profile=s_prof,
    )
    assert len(eval_res.all_metrics) > 0

    wf = run_factor_workflow(
        panel=panel,
        definition="cs_zscore(c2c_ret)",
        postprocess=s_prof.default_postprocess(),
        materialize=False,
        lock_version=False,
        profile=s_prof,
    )
    assert wf.backtest_result.metrics["total_return"] is not None
    assert not wf.backtest_result.metrics["benchmark_available"]
    assert wf.v4_stats["style_exposure"]["styles"]


def test_build_stock_panel_and_profile_load_derived(tmp_path: Path) -> None:
    """验证 M1.4 build_stock_panel 落盘与 StocksProfile.load_panel 加载闭环。"""
    from datetime import date

    dates = [date(2024, 1, i) for i in range(2, 10)]
    raw_dir = tmp_path / "raw_stocks"
    derived_dir = tmp_path / "derived_stocks"
    _generate_synthetic_stock_raw(raw_dir, dates, perturb_from=None)

    cfg = StockDataConfig(
        raw_dir=raw_dir,
        derived_dir=derived_dir,
        panel_version="v1",
        start_date=dates[0],
        end_date=dates[-1],
    )
    _pdf, _ldf, meta = build_stock_panel(cfg, show_progress=False)
    assert (cfg.panel_dir / "panel_daily.parquet").exists()
    assert (cfg.panel_dir / "labels.parquet").exists()
    assert (cfg.panel_dir / "meta.json").exists()
    assert meta["market"] == "stocks"

    prof = get_profile("stocks")
    panel = prof.load_panel(PanelSpec(version="v1", panel_dir=cfg.panel_dir))
    assert panel.meta["market"] == "stocks"
    assert "y_1" in panel.labels
    assert "y_5" in panel.labels
    assert "bench_fwd_open_1" in panel.aux_fields
    assert "bench_fwd_open_1" not in panel.fields


def test_stock_backtest_vwap_open_30m_anti_lookahead() -> None:
    """验证 entry_window='vwap_open_30m' 必须使用 vwap_open_30m_adj，严禁静默回退全天 vwap_adj。"""
    from factorlib.markets.stocks.backtest import (
        _resolve_exec_and_close_prices,
    )
    from factorlib.markets.stocks.config import StockExecutionConfig

    sdata = _make_synthetic_stock_panel_data(T=10, N=6, seed=11)
    panel_no_30m = sdata.to_panel(horizons=(1,))
    assert "vwap_adj" in panel_no_30m.fields
    assert not panel_no_30m.has_any_field("vwap_open_30m_adj")

    # 1. hfq 口径缺少 vwap_open_30m_adj 时禁止静默回退到全天 vwap_adj
    with pytest.raises(ValueError, match="vwap_open_30m_adj"):
        _resolve_exec_and_close_prices(
            panel_no_30m, price_basis="hfq", entry_window="vwap_open_30m"
        )

    panel_no_30m.meta["capabilities"] = {"return_clock": "vwap_open_30m"}
    with pytest.raises(ValueError, match="vwap_open_30m_adj"):
        get_profile("stocks").build_labels(panel_no_30m, (1,))
    sdata.meta["exec_price_mode"] = "vwap_open_30m_adj"
    with pytest.raises(ValueError, match="vwap_open_30m_adj"):
        sdata.to_panel(horizons=(1,))

    # 2. 未标明时钟的 exec_vwap 不能代替原始 VWAP30
    panel_no_30m.aux_fields["exec_vwap"] = panel_no_30m.fields["vwap_adj"]
    with pytest.raises(ValueError, match="vwap_open_30m_raw"):
        _resolve_exec_and_close_prices(
            panel_no_30m, price_basis="raw", entry_window="vwap_open_30m"
        )

    with pytest.raises(ValueError, match="vwap_open_30m_adj"):
        run_backtest(
            panel_no_30m,
            np.zeros(panel_no_30m.shape),
            benchmark_mode="absolute",
            profile=get_profile("stocks"),
        )

    with pytest.raises(ValueError, match="vwap_open_30m_adj"):
        run_stock_backtest_pipeline(
            panel_no_30m, np.zeros(panel_no_30m.shape), benchmark_mode="absolute"
        )

    # 3. 显式提供 vwap_open_30m_adj 时正确选取，且标注 bilateral_conservative
    vwap30 = panel_no_30m.fields["open_adj"] * 1.005
    panel_no_30m.fields["vwap_open_30m_adj"] = np.asfortranarray(vwap30)
    panel_no_30m.meta["capabilities"] = {"has_directional_limit": False}

    exec_p, close_p = _resolve_exec_and_close_prices(
        panel_no_30m, price_basis="hfq", entry_window="vwap_open_30m"
    )
    np.testing.assert_allclose(exec_p, vwap30)
    np.testing.assert_allclose(close_p, panel_no_30m.fields["close_hfq"])

    weights = np.full(panel_no_30m.shape, 0.25, dtype=np.float64, order="F")
    bt_cfg = StockBacktestConfig(
        execution=StockExecutionConfig(entry_window="vwap_open_30m", price_basis="hfq")
    )
    res = run_stock_backtest_pipeline(
        panel_no_30m, weights, config=bt_cfg, benchmark_mode="absolute"
    )
    assert res.extras["limit_mask_mode"] == "bilateral_conservative"
    assert res.extras["entry_window"] == "vwap_open_30m"
    panel_no_30m.fields["vwap_open_30m_adj"][2, 0] = np.nan
    with pytest.raises(ValueError, match="vwap_open_30m"):
        run_stock_backtest_pipeline(panel_no_30m, weights, config=bt_cfg, benchmark_mode="absolute")


def test_benchmark_required_and_absolute_mode() -> None:
    panel = _make_synthetic_stock_panel_data(7, 3).to_panel()
    weights = np.full(panel.shape, 0.25)
    assert "bench_ret" in panel.aux_fields
    with pytest.raises(DataAlignmentError, match="bench_c2c"):
        run_stock_backtest_pipeline(panel, weights)
    result = run_stock_backtest_pipeline(panel, weights, benchmark_mode="absolute")
    assert np.isnan(result.extras["excess_returns"]).all()
    assert np.isfinite(result.metrics["sharpe"])
    assert result.metrics["benchmark_available"] is False
    summary = summary_dict(result)
    for key in (
        "bench_total_return",
        "bench_annual_return",
        "annual_excess_return",
        "excess_sharpe",
        "annualized_active_return",
        "annualized_relative_return",
        "tracking_error",
        "information_ratio",
        "active_max_drawdown",
        "additive_max_drawdown",
    ):
        assert np.isnan(result.metrics[key])
        assert np.isnan(summary[key])


def test_benchmark_override_window_and_reports(tmp_path: Path) -> None:
    import json

    from factorlib.research.stocks_suite import _summarize_backtest_with_excess

    panel = _make_synthetic_stock_panel_data(7, 3).to_panel()
    panel.dates = np.array(
        ["20221229", "20221230", "20231227", "20231228", "20231229", "20240102", "20240103"]
    )
    panel.meta["benchmark_id"] = "000905.SH"
    weights = np.full(panel.shape, 0.2)
    weights[:1] = 0.0
    prices = np.array([102.0, 109.0, 101.0, 103.0, 105.0, 99.0, 101.0])
    daily = np.r_[np.nan, prices[1:] / prices[:-1] - 1]
    panel.aux_fields["bench_c2c"] = np.broadcast_to(daily[:, None], panel.shape).copy()
    res = run_stock_backtest_pipeline(panel, weights)
    assert res.metrics["stat_start"] == 2
    assert res.metrics["n_active_days"] == 5
    np.testing.assert_array_equal(res.extras["excess_returns"][2:], res.returns[2:] - daily[2:])
    np.testing.assert_allclose(res.extras["benchmark_nav"][2:], prices[2:] / prices[1])
    assert np.isnan(res.extras["benchmark_nav"][:2]).all()

    override = np.array([np.nan, np.nan, 0.01, -0.03, 0.007, 0.024, -0.001])
    panel.aux_fields["bench_c2c"][4] = np.nan
    with pytest.raises(DataAlignmentError):
        run_stock_backtest_pipeline(panel, weights)
    res = run_backtest(
        panel,
        weights,
        config=StockBacktestConfig(),
        profile=get_profile("stocks"),
        benchmark_returns=override,
        benchmark_dates=panel.dates,
        benchmark_id="000905.SH",
    )
    np.testing.assert_array_equal(res.extras["excess_returns"][2:], res.returns[2:] - override[2:])
    assert res.metrics["metrics_schema_version"] == "active_v1"
    for alias, key in res.metrics["metric_aliases"].items():
        assert res.metrics[alias] == res.metrics[key]
    summary = summary_dict(res)
    suite = _summarize_backtest_with_excess("demo", res, override)
    assert summary["start_date"] == "20231227"
    assert summary["n_trading_days"] == suite["n_days"] == 5
    for key in (
        "annualized_active_return",
        "annualized_relative_return",
        "tracking_error",
        "information_ratio",
        "active_max_drawdown",
        "additive_max_drawdown",
    ):
        assert abs(summary[key] - res.metrics[key]) < 1e-10
        assert summary[key] == suite[key]
    assert summary["annual_breakdown"] == suite["annual_breakdown"]
    assert set(summary["annual_breakdown"]) == {"2023", "2024"}
    assert summary["annual_breakdown"]["2023"]["n_active_days"] == 3
    report = generate_html_report(res, tmp_path / "test.html")
    assert "20221229" not in report.read_text()
    assert (
        json.loads(report.with_suffix(".json").read_text())["annual_breakdown"]
        == suite["annual_breakdown"]
    )


def test_invalid_benchmark_axes_and_gaps() -> None:
    panel = _make_synthetic_stock_panel_data(7, 3).to_panel()
    panel.meta["benchmark_id"] = "000905.SH"
    weights = np.full(panel.shape, 0.2)
    valid = np.arange(7) * 0.001
    for invalid in (
        valid[:-1],
        valid[:, None],
        np.full(7, np.nan),
        np.where(valid == 0.003, np.nan, valid),
        np.where(valid == 0.005, np.inf, valid),
    ):
        with pytest.raises(DataAlignmentError):
            run_stock_backtest_pipeline(panel, weights, benchmark_returns=invalid)
    with pytest.raises(DataAlignmentError, match="benchmark_dates"):
        run_stock_backtest_pipeline(
            panel, weights, benchmark_returns=valid, benchmark_dates=panel.dates[::-1]
        )
    with pytest.raises(DataAlignmentError, match="benchmark_id"):
        run_stock_backtest_pipeline(
            panel, weights, benchmark_returns=valid, benchmark_id="000852.SH"
        )
    panel.aux_fields["bench_c2c"] = np.full(panel.shape, np.nan)
    with pytest.raises(DataAlignmentError):
        run_stock_backtest_pipeline(panel, weights)


def test_official_benchmark_loader_does_not_fill_gaps(tmp_path: Path) -> None:
    import polars as pl
    from factorlib.research.stocks_suite import _load_official_index_returns

    days = np.array(["20231228", "20231229", "20240102", "20240103", "20240104"])
    path = tmp_path / "benchmark.parquet"
    pl.DataFrame(
        {
            "order_book_id": ["000905.XSHG"] * 4,
            "trading_date": days[[1, 0, 3, 4]],
            "close": [105, 100, 101, 102],
        }
    ).write_parquet(path)
    daily = _load_official_index_returns(path, "000905.XSHG", days)
    np.testing.assert_allclose(daily, [np.nan, 0.05, np.nan, np.nan, 102 / 101 - 1])


def _check_ledger_row(actual: Mapping[str, object], expected: dict[str, Any]) -> None:
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        if key == "unfilled_orders":
            assert actual[key] == value
        else:
            assert np.max(np.abs(np.asarray(actual[key]) - value)) < 1e-9, key


@pytest.mark.parametrize("flat_fee_rate", [0.0, 0.003])
def test_stock_ledger_batch_and_daily_oracle(flat_fee_rate: float) -> None:
    # 依次触发资金缩单、停牌除权、跌停、清仓、涨停、缺价和不足一手。
    targets = np.array([1.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.01, 0.0])[:, None]
    prices = np.array([10.0, 10.0, 5.0, 5.0, 6.0, 6.0, np.nan, 6.0])[:, None]
    close = np.array([10.0, 10.2, 99.0, 5.0, 6.1, 6.0, 6.0, 6.0])[:, None]
    buy = np.ones_like(prices, dtype=bool)
    sell = buy.copy()
    suspended = ~buy
    buy[5] = sell[3] = False
    suspended[2] = True
    split = np.ones_like(prices)
    dividend = np.zeros_like(prices)
    split[2], dividend[2] = 2.0, 0.2
    benchmark = np.arange(len(prices), dtype=np.float64) * 0.001

    class LedgerCosts(TypedDict):
        init_cash: float
        slip_ticks: float
        slip_bps: float
        flat_fee_rate: float

    costs: LedgerCosts = {
        "init_cash": 10_000.0,
        "slip_ticks": 2.0,
        "slip_bps": 3.0,
        "flat_fee_rate": flat_fee_rate,
    }
    batch = factorlib_core.run_stock_backtest(
        targets,
        prices,
        close,
        buy,
        sell,
        suspended,
        benchmark_returns=benchmark,
        split_ratio=split,
        cash_dividend=dividend,
        **costs,
    )
    ledger = factorlib_core.StockLedger(close[0], prices[0], suspended[0], **costs)
    oracle = StockLedgerRef(close[0], prices[0], suspended[0], **costs)
    for t in range(1, len(prices)):
        args = (
            targets[t - 1],
            prices[t],
            close[t],
            buy[t],
            sell[t],
            suspended[t],
            split[t],
            dividend[t],
        )
        _check_ledger_row(ledger.step(*args), oracle.step(*args))
    daily = ledger.finalize(benchmark_returns=benchmark)
    assert daily.keys() == batch.keys()
    for key, value in batch.items():
        if key == "metrics":
            assert isinstance(value, dict)
            assert daily["metrics"].keys() == value.keys()
            for metric, expected in value.items():
                np.testing.assert_equal(daily["metrics"][metric], expected, err_msg=metric)
        else:
            np.testing.assert_equal(daily[key], value, err_msg=key)
    assert [o["reason"] for o in daily["unfilled_orders"]] == [
        "insufficient_cash",
        "suspended",
        "limit_down",
        "limit_up",
        "invalid_price",
        "lot_rounding",
    ]
    np.testing.assert_array_equal(daily["positions"][:, 0], [0, 900, 1800, 1800, 0, 0, 0, 0])
    assert daily["cash"][2] - daily["cash"][1] == pytest.approx(180.0, abs=1e-9)
    assert daily["valuation_prices"][2, 0] == pytest.approx(5.0, abs=1e-12)
    assert daily["slippage"][1] == pytest.approx(900 * 0.02 + 9000 * 0.0003, abs=1e-9)
    assert (daily["tax"][4] > 0) == (flat_fee_rate == 0)


def test_stock_ledger_fractional_split_and_locked_odd_lot() -> None:
    price = np.array([12.0])
    allowed = np.array([True])
    initial = {
        "init_shares": np.array([101]),
        "init_locked_shares": np.array([101]),
        "init_cash": 1000.0,
    }
    ledger = factorlib_core.StockLedger(price, price, ~allowed, **initial)
    oracle = StockLedgerRef(price, price, ~allowed, **initial)
    for t in range(3):
        args = (np.zeros(1), price / 1.5, price / 1.5, allowed, allowed, ~allowed)
        split = np.array([1.5]) if t == 0 else None
        row = ledger.step(*args, split_ratio=split, same_day=t == 0)
        _check_ledger_row(row, oracle.step(*args, split_ratio=split, same_day=t == 0))
        if t < 2:
            assert row["cash"] == 1004.0  # 半股按除权参考价 8 元补齐。
            assert row["shares"][0] == 151
            assert row["unfilled_orders"][0]["reason"] == "t_plus_one"
        else:
            assert row["shares"][0] == 0
            assert not row["unfilled_orders"]


def test_raw_split_and_hfq_equity_and_real_lot_costs() -> None:
    raw = np.array([10.0, 10.0, 5.0, 6.0])[:, None]
    factor = np.array([1.0, 1.0, 2.0, 2.0])[:, None]
    panel = Panel(
        dates=np.array(["20240102", "20240103", "20240104", "20240105"]),
        symbols=["A"],
        fields={
            "close_raw": raw,
            "vwap_open_30m_raw": raw,
            "ex_cum_factor": factor,
            "close_hfq": raw * factor,
            "vwap_open_30m_adj": raw * factor,
        },
        mask=np.ones_like(raw, dtype=bool),
    )
    weights = np.array([0.55, np.nan, 0.0, 0.0])[:, None]

    def run(basis: str, fees: StockFeesConfig, lots: bool) -> BacktestResult:
        config = StockBacktestConfig(
            capital=CapitalConfig(init_cash=10000.0),
            execution=StockExecutionConfig(
                price_basis=basis, entry_window="vwap_open_30m", lot_size=100
            ),
        )
        return run_stock_backtest_pipeline(
            panel,
            weights,
            config=config,
            fees=fees,
            respect_lot_size=lots,
            benchmark_mode="absolute",
        )

    proportional = StockFeesConfig(fee_mode="flat", fee_rate=0.003, slip_ticks=0.0)
    unadjusted = run("raw", proportional, False)
    adjusted = run("hfq", proportional, False)
    np.testing.assert_array_equal(unadjusted.positions[:, 0], [0, 550, 1100, 0])
    np.testing.assert_array_equal(adjusted.positions[:, 0], [0, 550, 550, 0])
    assert np.max(np.abs(unadjusted.returns - adjusted.returns)) < 1e-9
    assert np.max(np.abs(unadjusted.equity - adjusted.equity)) < 1e-9
    real = run(
        "raw",
        StockFeesConfig(min_commission=5.0, transfer_fee_rate=0.0, slip_ticks=1.0, slip_bps=2.0),
        True,
    )
    np.testing.assert_array_equal(real.positions[:, 0], [0, 500, 1000, 0])
    np.testing.assert_array_equal(real.fee, [0, 5, 0, 5])
    assert real.slippage == pytest.approx([0, 6, 0, 11.2], abs=1e-9)


def test_stock_ledger_same_day_purchase_stays_locked() -> None:
    price = np.array([10.0])
    allowed = np.array([True])
    ledger = factorlib_core.StockLedger(price, price, ~allowed, init_cash=5000.0)
    oracle = StockLedgerRef(price, price, ~allowed, init_cash=5000.0)
    for weight, same_day, shares in (
        (0.5, True, 200),
        (0.0, True, 200),
        (0.0, False, 200),
        (0.0, False, 0),
    ):
        args = (np.array([weight]), price, price, allowed, allowed, ~allowed)
        row = ledger.step(*args, same_day=same_day)
        _check_ledger_row(row, oracle.step(*args, same_day=same_day))
        assert row["shares"][0] == shares
        if weight == 0 and shares:
            assert row["unfilled_orders"][0]["reason"] == "t_plus_one"
