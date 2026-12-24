"""期货回测高精度对账与微观机制测试 (tests/python/test_futures_backtest_accuracy.py)。

覆盖 M2 计划全部 6 类核心验收测试：
1. Oracle 独立账本 30 日混合多品种逐日全字段对齐 (< 1e-8)
2. 换月日旧合约一字/跌停阻断 -> PendingRollLot 延迟平仓账本与零跳空 PnL
3. 动态 2D 乘数切换 (如 FB 500 -> 10) 与动态 2D 保证金率精确结算
4. flat 固定比例费率 + slip_bps 滑点模式对账
5. 双执行时钟 (day_open_30m vs session_open_30m) 切换与缺列 ValueError 显式拒绝
6. 真实 data/derived/futures/v2 (2022-2024) 烟雾回测 (成交笔数、日度会计守恒、无 NaN)
"""

from __future__ import annotations

from pathlib import Path

import factorlib_core
import numpy as np
import pytest
from factorlib.core.config import CapitalConfig
from factorlib.core.panel import Panel
from factorlib.markets.futures.backtest import run_futures_backtest_pipeline
from factorlib.markets.futures.config import BacktestConfig, ExecutionConfig, PortfolioConfig
from factorlib.markets.futures.profile import AUX_BACKTEST_FIELDS

from tests.python.oracles.futures_ledger_ref import simulate_futures_ledger_ref


def _make_base_specs() -> list[dict]:
    return [
        {
            "symbol": "FB",
            "multiplier": 500.0,
            "margin_rate": 0.12,
            "fee_type": "rate",
            "open_fee": 0.0001,
            "close_fee": 0.00012,
            "close_today_fee": 0.0002,
            "tick_size": 0.5,
            "slip_ticks": 1.0,
        },
        {
            "symbol": "RB",
            "multiplier": 10.0,
            "margin_rate": 0.10,
            "fee_type": "fixed",
            "open_fee": 3.0,
            "close_fee": 3.5,
            "close_today_fee": 6.0,
            "tick_size": 1.0,
            "slip_ticks": 1.0,
        },
        {
            "symbol": "I",
            "multiplier": 100.0,
            "margin_rate": 0.14,
            "fee_type": "rate",
            "open_fee": 0.0001,
            "close_fee": 0.0001,
            "close_today_fee": 0.0001,
            "tick_size": 0.5,
            "slip_ticks": 1.0,
        },
    ]


def test_futures_oracle_parity_30_days_mixed_scenarios():
    """T1: 30 日多品种混合复杂情景下的 Python Oracle 与 Rust 内核全数组逐日对账 (< 1e-8)。"""
    t_len, n = 30, 3
    specs = _make_base_specs()

    exec_price = np.full((t_len, n), 1000.0, dtype=np.float64, order="F")
    exec_price[:, 0] = np.linspace(100.0, 129.0, t_len)
    exec_price[:, 1] = np.linspace(3800.0, 3950.0, t_len)
    exec_price[:, 2] = np.linspace(800.0, 760.0, t_len)

    settle_price = exec_price + 2.0
    exec_price_old = exec_price - 1.5
    settle_price_old = exec_price_old + 0.5

    limit_up = np.full((t_len, n), np.inf, dtype=np.float64, order="F")
    limit_down = np.full((t_len, n), 0.0, dtype=np.float64, order="F")
    limit_up_old = np.full((t_len, n), np.inf, dtype=np.float64, order="F")
    limit_down_old = np.full((t_len, n), 0.0, dtype=np.float64, order="F")
    is_unilateral = np.zeros((t_len, n), dtype=bool, order="F")
    is_unilateral_old = np.zeros((t_len, n), dtype=bool, order="F")
    is_roll = np.zeros((t_len, n), dtype=bool, order="F")

    multiplier_mat = np.zeros((t_len, n), dtype=np.float64, order="F")
    multiplier_mat[:, 0] = 500.0
    multiplier_mat[:, 1] = 10.0
    multiplier_mat[:, 2] = 100.0
    prev_multiplier_mat = multiplier_mat.copy(order="F")

    # FB 在第 15 日换月且乘数从 500 切换为 10 (模拟 2020-02 合约修改场景)
    is_roll[15, 0] = True
    multiplier_mat[15:, 0] = 10.0
    prev_multiplier_mat[15, 0] = 500.0
    exec_price[15:, 0] = exec_price[15:, 0] * 10.0  # 换月切换至新价格尺度
    settle_price[15:, 0] = exec_price[15:, 0] + 5.0
    exec_price_old[15, 0] = 114.5
    settle_price_old[15, 0] = 115.0

    # 动态 2D 保证金率波动
    margin_rate_mat = np.zeros((t_len, n), dtype=np.float64, order="F")
    margin_rate_mat[:, 0] = np.where(np.arange(t_len) >= 12, 0.16, 0.12)
    margin_rate_mat[:, 1] = 0.11
    margin_rate_mat[:, 2] = 0.15

    # RB 第 8 日正常换月
    is_roll[8, 1] = True
    exec_price_old[8, 1] = 3835.0
    exec_price[8, 1] = 4020.0
    settle_price[8:, 1] += 180.0

    # I 第 18 日换月但旧合约跌停单边锁死 -> 第 19 日继续锁死 -> 第 20 日开板平仓
    is_roll[18, 2] = True
    is_unilateral_old[18, 2] = True
    exec_price_old[18, 2] = 740.0
    settle_price_old[18, 2] = 740.0
    is_unilateral_old[19, 2] = True
    exec_price_old[19, 2] = 735.0
    settle_price_old[19, 2] = 735.0
    exec_price_old[20, 2] = 742.0
    settle_price_old[20, 2] = 745.0

    # 普通日跌停 / 涨停 / 停牌无量场景
    limit_up[5, 1] = exec_price[5, 1]  # RB 第 5 日涨停不可加买
    limit_down[22, 1] = exec_price[22, 1]  # RB 第 22 日跌停不可卖出
    exec_price[25, 2] = np.nan  # I 第 25 日无量/停牌

    # 权重矩阵：包含多空开仓、反手翻仓、降杠杆、归零平仓
    target_weights = np.zeros((t_len, n), dtype=np.float64, order="F")
    target_weights[0:10, 0] = 0.35
    target_weights[10:20, 0] = -0.30
    target_weights[20:28, 0] = 0.25
    target_weights[1:7, 1] = 0.40
    target_weights[7:16, 1] = 0.55
    target_weights[16:21, 1] = -0.45
    target_weights[21:29, 1] = 0.10
    target_weights[2:14, 2] = 0.45
    target_weights[14:24, 2] = 0.35
    # 故意设置第 12 日重仓触发 margin deleveraging
    target_weights[12, 0] = 2.0
    target_weights[12, 1] = 2.0

    kwargs = {
        "target_weights": target_weights,
        "exec_price": exec_price,
        "exec_price_old": exec_price_old,
        "settle_price": settle_price,
        "limit_up": limit_up,
        "limit_down": limit_down,
        "is_unilateral": is_unilateral,
        "is_roll": is_roll,
        "specs": specs,
        "init_cash": 10_000_000.0,
        "max_margin_ratio": 0.45,
        "margin_safety_multiplier": 1.1,
        "lot_rounding": "round",
        "multiplier_mat": multiplier_mat,
        "prev_multiplier_mat": prev_multiplier_mat,
        "margin_rate_mat": margin_rate_mat,
        "settle_price_old": settle_price_old,
        "limit_up_old": limit_up_old,
        "limit_down_old": limit_down_old,
        "is_unilateral_old": is_unilateral_old,
        "flat_fee_rate": 0.0,
        "slip_bps": 0.8,
    }

    rust_res = factorlib_core.run_futures_backtest(**kwargs)
    py_res = simulate_futures_ledger_ref(**kwargs)

    float_keys = [
        "equity",
        "returns",
        "cash",
        "margin_used",
        "leverage",
        "gross_pnl",
        "net_pnl",
        "fee",
        "slippage",
        "roll_cost",
        "turnover",
        "long_notional",
        "short_notional",
        "net_exposure",
    ]
    for key in float_keys:
        diff = np.max(np.abs(np.asarray(rust_res[key]) - py_res[key]))
        assert diff < 1e-8, f"浮点字段 {key} Rust vs Python Oracle 差异超限: max_abs_diff={diff}"

    int_keys = [
        "positions",
        "pending_roll_positions",
        "blocked_orders",
        "blocked_limit_up",
        "blocked_limit_down",
        "blocked_unilateral",
        "blocked_no_volume",
        "blocked_roll",
        "trade_count",
        "roll_count",
    ]
    for key in int_keys:
        assert np.array_equal(np.asarray(rust_res[key]), py_res[key]), (
            f"整数字段 {key} Rust vs Python Oracle 不一致:\n"
            f"rust={np.asarray(rust_res[key])}\npy={py_res[key]}"
        )

    for mkey in ("forced_deleverage_days", "total_trades", "total_rolls", "is_bankrupt"):
        assert rust_res["metrics"][mkey] == py_res["metrics"][mkey], (
            f"指标 {mkey} Rust={rust_res['metrics'][mkey]} vs Py={py_res['metrics'][mkey]}"
        )

    assert py_res["metrics"]["forced_deleverage_days"] >= 1
    assert np.max(py_res["pending_roll_positions"]) > 0
    assert py_res["pending_roll_positions"][20, 2] == 0


def test_deferred_roll_old_contract_lock_and_zero_jump_pnl():
    """T2: 换月日旧合约被锁死进入 PendingRollLot, 解禁日精确平仓且无跨合约跳空盈利。"""
    t_len, n = 5, 1
    specs: list[factorlib_core._FuturesSpec] = [
        {
            "symbol": "RB",
            "multiplier": 10.0,
            "margin_rate": 0.10,
            "fee_type": "rate",
            "open_fee": 0.0,
            "close_fee": 0.0,
            "close_today_fee": 0.0,
            "tick_size": 1.0,
            "slip_ticks": 0.0,
        }
    ]

    exec_price = np.array([[4000.0], [4000.0], [5000.0], [5000.0], [5000.0]], order="F")
    settle_price = np.array([[4000.0], [4000.0], [5000.0], [5000.0], [5000.0]], order="F")
    exec_price_old = np.array([[np.nan], [np.nan], [3900.0], [3950.0], [np.nan]], order="F")
    settle_price_old = np.array([[np.nan], [np.nan], [3920.0], [3950.0], [np.nan]], order="F")
    is_roll = np.array([[False], [False], [True], [False], [False]], order="F")
    is_unilateral = np.zeros((t_len, n), dtype=bool, order="F")
    is_unilateral_old = np.array([[False], [False], [True], [False], [False]], order="F")
    limit_up = np.full((t_len, n), np.inf, order="F")
    limit_down = np.full((t_len, n), 0.0, order="F")
    # Day 0 close decides Day 1 long 10 lots (0.4 * 1_000_000 / 40000 = 10 lots);
    # Day 1 close sets Day 2 target = 0 so we only isolate the pending old contract!
    target_weights = np.array([[0.4], [0.0], [0.0], [0.0], [0.0]], order="F")

    res = factorlib_core.run_futures_backtest(
        target_weights=target_weights,
        exec_price=exec_price,
        exec_price_old=exec_price_old,
        settle_price=settle_price,
        limit_up=limit_up,
        limit_down=limit_down,
        is_unilateral=is_unilateral,
        is_roll=is_roll,
        specs=specs,
        init_cash=1_000_000.0,
        settle_price_old=settle_price_old,
        is_unilateral_old=is_unilateral_old,
    )

    # Day 2: 新合约跳高 +1000 不得产生跨合约利润; 旧合约从 4000 跌至 settle_old 3920 亏损 10 * (-80) * 10 = -8000
    assert int(res["blocked_roll"][2]) == 1
    assert int(res["pending_roll_positions"][2, 0]) == 10
    assert float(res["gross_pnl"][2]) == pytest.approx(-8000.0)

    # Day 3: 旧合约开板在 exec_price_old = 3950 平仓, 赚回 10 * (+30) * 10 = +3000, pending 归零
    assert int(res["pending_roll_positions"][3, 0]) == 0
    assert float(res["gross_pnl"][3]) == pytest.approx(3000.0)
    assert int(res["roll_count"][3]) == 1
    assert float(res["equity"][3]) == pytest.approx(1_000_000.0 - 5000.0)


def test_dynamic_multiplier_fb_500_to_10_roll():
    """T3: 动态 2D 乘数切换 (FB 500 -> 10) 与 prev_multiplier_mat 换月核算精度。"""
    t_len, n = 4, 1
    specs: list[factorlib_core._FuturesSpec] = [
        {
            "symbol": "FB",
            "multiplier": 10.0,
            "margin_rate": 0.10,
            "fee_type": "rate",
            "open_fee": 0.0,
            "close_fee": 0.0,
            "close_today_fee": 0.0,
            "tick_size": 0.5,
            "slip_ticks": 0.0,
        }
    ]
    exec_price = np.array([[100.0], [100.0], [1000.0], [1050.0]], order="F")
    settle_price = np.array([[100.0], [102.0], [1010.0], [1050.0]], order="F")
    exec_price_old = np.array([[np.nan], [np.nan], [104.0], [np.nan]], order="F")
    is_roll = np.array([[False], [False], [True], [False]], order="F")
    is_unilateral = np.zeros((t_len, n), dtype=bool, order="F")
    limit_up = np.full((t_len, n), np.inf, order="F")
    limit_down = np.full((t_len, n), 0.0, order="F")
    mult_mat = np.array([[500.0], [500.0], [10.0], [10.0]], order="F")
    prev_mult_mat = np.array([[500.0], [500.0], [500.0], [10.0]], order="F")

    # Day 0 close: 50% of 1M = 500_000 -> at 100 * 500 = 50_000/lot -> 10 lots
    # Day 1: 10 lots MtM (102-100)*500*10 = +10_000 => equity = 1_010_000
    # Day 2 roll: old 10 lots closed at 104 using prev_mult=500 -> (104-102)*500*10 = +10_000;
    #             new target 50% of 1_010_000 = 505_000 at 1000*10=10_000/lot -> 51 lots;
    #             new 51 lots MtM (1010-1000)*10*51 = +5_100 => total Day 2 pnl = +15_100.
    target_weights = np.array([[0.5], [0.5], [0.5], [0.0]], order="F")

    res = factorlib_core.run_futures_backtest(
        target_weights=target_weights,
        exec_price=exec_price,
        exec_price_old=exec_price_old,
        settle_price=settle_price,
        limit_up=limit_up,
        limit_down=limit_down,
        is_unilateral=is_unilateral,
        is_roll=is_roll,
        specs=specs,
        init_cash=1_000_000.0,
        multiplier_mat=mult_mat,
        prev_multiplier_mat=prev_mult_mat,
    )

    assert int(res["positions"][1, 0]) == 10
    assert int(res["positions"][2, 0]) == 51
    assert float(res["net_pnl"][1]) == pytest.approx(10_000.0)
    assert float(res["net_pnl"][2]) == pytest.approx(15_100.0)
    assert float(res["equity"][2]) == pytest.approx(1_025_100.0)


def test_flat_fee_mode_and_slip_bps():
    """T4: flat 统一费率模式 (traded_notional * flat_fee_rate) 与 slip_bps 精确扣减。"""
    t_len, n = 4, 1
    exec_vwap = np.array([[1000.0], [1000.0], [1000.0], [1000.0]], order="F")
    settle_raw = exec_vwap.copy(order="F")
    panel = Panel(
        dates=np.array(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]),
        symbols=["RB"],
        fields={
            "exec_vwap": exec_vwap,
            "exec_vwap_old": exec_vwap.copy(order="F"),
            "settle_raw": settle_raw,
            "limit_up": np.full((t_len, n), np.inf, order="F"),
            "limit_down": np.full((t_len, n), 0.0, order="F"),
            "is_unilateral": np.zeros((t_len, n), order="F"),
            "is_roll": np.zeros((t_len, n), order="F"),
            "close": settle_raw.copy(order="F"),
        },
        mask=np.ones((t_len, n), dtype=bool),
    )
    # Day 1 买入 50% 仓位: 500_000 / (1000 * 10) = 50 lots, 成交名义 500_000
    weights = np.array([[0.5], [0.5], [0.0], [0.0]], order="F")

    cfg = BacktestConfig(
        capital=CapitalConfig(init_cash=1_000_000.0),
        portfolio=PortfolioConfig(mode="cs"),
        execution=ExecutionConfig(
            max_margin_ratio=0.80,
            margin_safety_multiplier=1.0,
            fee_mode="flat",
            flat_fee_rate=0.0005,
            slip_bps=2.0,
            use_panel_specs=False,
        ),
    )
    res = run_futures_backtest_pipeline(panel, weights, config=cfg)
    # Day 1: notional = 500_000; fee = 500_000 * 0.0005 = 250.0;
    # slip_ticks (RB: slip_ticks=0.5 in fees.yaml! let's check dynamically against adapter)
    from factorlib.markets.futures.adapter import FuturesMarketAdapter

    rb_spec = FuturesMarketAdapter().contract_spec("RB")
    rb_cost = FuturesMarketAdapter().cost_model("RB")
    expected_tick_slip = 50.0 * rb_cost.slippage_ticks * rb_spec.tick_size * rb_spec.multiplier
    expected_bps_slip = 500_000.0 * 2e-4
    assert float(res.fee[1]) == pytest.approx(250.0)
    assert float(res.slippage[1]) == pytest.approx(expected_tick_slip + expected_bps_slip)
    assert float(res.gross_pnl[1]) == pytest.approx(0.0)
    assert float(res.equity[1]) == pytest.approx(
        1_000_000.0 - float(res.fee[1]) - float(res.slippage[1])
    )


def test_dual_exec_clock_switch_and_missing_error():
    """T5: day_open_30m vs session_open_30m 双时钟精确切换与缺列 ValueError 显式拒绝。"""
    t_len, n = 4, 1
    settle_raw = np.array([[1000.0], [1000.0], [1020.0], [1020.0]], order="F")
    panel = Panel(
        dates=np.array(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]),
        symbols=["RB"],
        fields={
            "exec_vwap": np.full((t_len, n), 1000.0, order="F"),
            "exec_vwap_old": np.full((t_len, n), 1000.0, order="F"),
            "exec_vwap_day_open": np.array([[990.0], [990.0], [1010.0], [1015.0]], order="F"),
            "exec_vwap_old_day_open": np.array([[990.0], [990.0], [1010.0], [1015.0]], order="F"),
            "exec_vwap_session_open": np.array([[1005.0], [1005.0], [1018.0], [1015.0]], order="F"),
            "exec_vwap_old_session_open": np.array(
                [[1005.0], [1005.0], [1018.0], [1015.0]], order="F"
            ),
            "settle_raw": settle_raw,
            "limit_up": np.full((t_len, n), np.inf, order="F"),
            "limit_down": np.full((t_len, n), 0.0, order="F"),
            "is_unilateral": np.zeros((t_len, n), order="F"),
            "is_roll": np.zeros((t_len, n), order="F"),
            "close": settle_raw.copy(order="F"),
        },
        mask=np.ones((t_len, n), dtype=bool),
    )
    weights = np.array([[0.5], [0.5], [0.0], [0.0]], order="F")

    res_day = run_futures_backtest_pipeline(
        panel,
        weights,
        config=BacktestConfig(
            capital=CapitalConfig(init_cash=1_000_000.0),
            execution=ExecutionConfig(exec_clock="day_open_30m", margin_safety_multiplier=1.0),
        ),
    )
    res_sess = run_futures_backtest_pipeline(
        panel,
        weights,
        config=BacktestConfig(
            capital=CapitalConfig(init_cash=1_000_000.0),
            execution=ExecutionConfig(exec_clock="session_open_30m", margin_safety_multiplier=1.0),
        ),
    )
    assert res_day.extras["exec_clock"] == "day_open_30m"
    assert res_sess.extras["exec_clock"] == "session_open_30m"
    # Day 1 买入在 990 vs 1005，结算在 1000 -> 日内浮动盈亏方向相反!
    assert float(res_day.gross_pnl[1]) > 0.0
    assert float(res_sess.gross_pnl[1]) < 0.0

    # 缺少 session_open_30m 字段时严禁静默回退
    panel_no_sess = Panel(
        dates=panel.dates,
        symbols=panel.symbols,
        fields={
            k: v
            for k, v in panel.fields.items()
            if k not in ("exec_vwap_session_open", "exec_vwap_old_session_open")
        },
        mask=panel.mask,
    )
    with pytest.raises(ValueError, match="session_open_30m"):
        run_futures_backtest_pipeline(
            panel_no_sess,
            weights,
            config=BacktestConfig(execution=ExecutionConfig(exec_clock="session_open_30m")),
        )


def test_real_v2_panel_2022_2024_smoke_backtest():
    """T6: 真实 data/derived/futures/v2 (2022-2024) 动量截面回测烟雾测试与会计恒等式校验。"""
    v2_dir = Path("data/derived/futures/v2")
    if not (v2_dir / "panel_daily.parquet").exists():
        pytest.skip("data/derived/futures/v2 尚未构建，跳过真实面板回测测试")

    req_fields = [
        "close",
        "exec_vwap",
        "exec_vwap_old",
        "exec_vwap_day_open",
        "exec_vwap_old_day_open",
        "exec_vwap_session_open",
        "exec_vwap_old_session_open",
        "settle_raw",
        "settle_raw_old",
        "limit_up",
        "limit_down",
        "limit_up_old",
        "limit_down_old",
        "is_unilateral",
        "is_unilateral_old",
        "is_roll",
        "multiplier",
        "prev_multiplier",
        "margin_rate",
    ]
    panel_full = Panel.load(
        v2_dir,
        fields_subset=req_fields,
        load_labels=False,
        aux_field_names=AUX_BACKTEST_FIELDS,
    )

    date_strs = np.asarray([str(d) for d in panel_full.dates])
    idx = np.where((date_strs >= "2022-01-01") & (date_strs <= "2024-12-31"))[0]
    assert len(idx) > 400

    sub_panel = Panel(
        dates=panel_full.dates[idx],
        symbols=panel_full.symbols,
        fields={k: np.asfortranarray(v[idx, :]) for k, v in panel_full.fields.items()},
        mask=panel_full.mask[idx, :].copy(),
        aux_fields={k: np.asfortranarray(v[idx, :]) for k, v in panel_full.aux_fields.items()},
        meta=dict(panel_full.meta),
    )

    # 构造简单的 10 日因果动量截面中性多空权重 (总名义杠杆 <= 0.8)
    close = sub_panel.get_field("close")
    t_sub, n_sub = close.shape
    weights = np.zeros((t_sub, n_sub), dtype=np.float64, order="F")
    for d in range(10, t_sub):
        valid = (
            sub_panel.mask[d]
            & np.isfinite(close[d])
            & np.isfinite(close[d - 10])
            & (close[d - 10] > 0.0)
        )
        if np.sum(valid) < 10:
            continue
        sig = (close[d, valid] / close[d - 10, valid]) - 1.0
        order = np.argsort(sig)
        v_idx = np.where(valid)[0]
        k = max(3, min(8, len(v_idx) // 5))
        weights[d, v_idx[order[:k]]] = -0.40 / k
        weights[d, v_idx[order[-k:]]] = 0.40 / k

    for clock in ("day_open_30m", "session_open_30m"):
        res = run_futures_backtest_pipeline(
            sub_panel,
            weights,
            config=BacktestConfig(
                capital=CapitalConfig(init_cash=20_000_000.0),
                execution=ExecutionConfig(
                    exec_clock=clock,
                    max_margin_ratio=0.50,
                    margin_safety_multiplier=1.1,
                    use_panel_specs=True,
                ),
            ),
        )
        assert int(res.metrics["total_trades"]) > 500
        assert not bool(res.metrics["is_bankrupt"])
        assert np.all(np.isfinite(res.equity))
        assert np.all(np.isfinite(res.returns))
        assert np.all(np.isfinite(res.cash))

        # 逐日账户净值恒等式验证 (< 1e-6)
        identity_err = (
            res.equity[1:] - res.equity[:-1] - res.gross_pnl[1:] + res.fee[1:] + res.slippage[1:]
        )
        assert float(np.max(np.abs(identity_err))) < 1e-6
