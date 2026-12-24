"""期货实盘离散手数与逐日盯市回测执行器 (markets/futures/backtest.py)。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import factorlib_core
import numpy as np

from factorlib.core.backtest import BacktestResult
from factorlib.core.panel import Panel
from factorlib.markets.futures.adapter import FuturesMarketAdapter
from factorlib.markets.futures.config import BacktestConfig


def _resolve_futures_exec_prices(
    panel: Panel,
    exec_clock: str,
) -> tuple[np.ndarray, np.ndarray]:
    """根据 ``exec_clock`` 解析期货开盘执行价与换月旧合约平仓价。

    显式指定 ``day_open_30m`` 或 ``session_open_30m`` 时, 若缺失对应时钟字段必须显式报错,
    严禁静默跨时钟回退导致 12 小时夜盘/日盘偏差。
    """
    if exec_clock == "day_open_30m":
        if not (
            panel.has_any_field("exec_vwap_day_open")
            and panel.has_any_field("exec_vwap_old_day_open")
        ):
            raise ValueError(
                "exec_clock='day_open_30m' 需要面板包含 'exec_vwap_day_open' 与 "
                "'exec_vwap_old_day_open' 字段 (请构建 v2 双时钟面板)"
            )
        return (
            panel.get_any_field("exec_vwap_day_open"),
            panel.get_any_field("exec_vwap_old_day_open"),
        )

    if exec_clock == "session_open_30m":
        if not (
            panel.has_any_field("exec_vwap_session_open")
            and panel.has_any_field("exec_vwap_old_session_open")
        ):
            raise ValueError(
                "exec_clock='session_open_30m' 需要面板包含 'exec_vwap_session_open' 与 "
                "'exec_vwap_old_session_open' 字段 (请构建 v2 双时钟面板)"
            )
        return (
            panel.get_any_field("exec_vwap_session_open"),
            panel.get_any_field("exec_vwap_old_session_open"),
        )

    if exec_clock != "default":
        raise ValueError(f"未知的期货执行时钟 exec_clock={exec_clock!r}")

    if panel.has_any_field("exec_vwap"):
        exec_price = panel.get_any_field("exec_vwap")
    elif panel.has_any_field("open_raw"):
        exec_price = panel.get_any_field("open_raw")
    elif panel.has_any_field("close_raw"):
        exec_price = panel.get_any_field("close_raw")
    else:
        exec_price = panel.get_field("close")

    if panel.has_any_field("exec_vwap_old"):
        exec_price_old = panel.get_any_field("exec_vwap_old")
    else:
        exec_price_old = exec_price

    return exec_price, exec_price_old


def run_futures_backtest_pipeline(
    panel: Panel,
    weights: np.ndarray,
    config: BacktestConfig | None = None,
    adapter: FuturesMarketAdapter | None = None,
) -> BacktestResult:
    """执行期货实盘离散手数与逐日盯市回测 (支持动态 2D 规格、双时钟与双费率)。"""
    if config is None:
        config = BacktestConfig()
    if adapter is None:
        adapter = FuturesMarketAdapter(
            fees_config_path=Path("configs/futures/fees.yaml"),
        )

    T, N = panel.shape
    if weights.shape != (T, N):
        raise ValueError(f"weights 形状 {weights.shape} 必须与 panel 形状 ({T}, {N}) 一致")

    # 1. 提取指定时钟下的执行价格 exec_vwap 与换月平旧价 exec_vwap_old
    exec_price, exec_price_old = _resolve_futures_exec_prices(panel, config.execution.exec_clock)

    # 2. 提取结算价格 settle_price
    if panel.has_any_field("settle_raw"):
        settle_price = panel.get_any_field("settle_raw")
    elif panel.has_any_field("settle"):
        settle_price = panel.get_any_field("settle")
    else:
        settle_price = exec_price

    # 3. 提取涨跌停与单边市标记
    if panel.has_any_field("limit_up"):
        limit_up = panel.get_any_field("limit_up")
    else:
        limit_up = np.full((T, N), np.inf, dtype=np.float64, order="F")

    if panel.has_any_field("limit_down"):
        limit_down = panel.get_any_field("limit_down")
    else:
        limit_down = np.full((T, N), 0.0, dtype=np.float64, order="F")

    if panel.has_any_field("is_unilateral"):
        is_unilateral = panel.get_any_field("is_unilateral") > 0.5
    else:
        is_unilateral = np.zeros((T, N), dtype=bool, order="F")

    if panel.has_any_field("is_roll"):
        is_roll = panel.get_any_field("is_roll") > 0.5
    else:
        is_roll = np.zeros((T, N), dtype=bool, order="F")

    # 4. 提取可选的 2D 动态合约规格与换月旧合约行情矩阵
    use_dyn = bool(config.execution.use_panel_specs)
    mult_mat = (
        np.asfortranarray(panel.get_any_field("multiplier"), dtype=np.float64)
        if (use_dyn and panel.has_any_field("multiplier"))
        else None
    )
    prev_mult_mat = (
        np.asfortranarray(panel.get_any_field("prev_multiplier"), dtype=np.float64)
        if (use_dyn and panel.has_any_field("prev_multiplier"))
        else None
    )
    margin_mat = (
        np.asfortranarray(panel.get_any_field("margin_rate"), dtype=np.float64)
        if (use_dyn and panel.has_any_field("margin_rate"))
        else None
    )
    settle_old_mat = (
        np.asfortranarray(panel.get_any_field("settle_raw_old"), dtype=np.float64)
        if (use_dyn and panel.has_any_field("settle_raw_old"))
        else None
    )
    lu_old_mat = (
        np.asfortranarray(panel.get_any_field("limit_up_old"), dtype=np.float64)
        if (use_dyn and panel.has_any_field("limit_up_old"))
        else None
    )
    ld_old_mat = (
        np.asfortranarray(panel.get_any_field("limit_down_old"), dtype=np.float64)
        if (use_dyn and panel.has_any_field("limit_down_old"))
        else None
    )
    iu_old_mat = (
        np.asfortranarray(panel.get_any_field("is_unilateral_old") > 0.5, dtype=bool)
        if (use_dyn and panel.has_any_field("is_unilateral_old"))
        else None
    )

    # 5. 组装品种基准规格 specs (提供费用结构、tick_size、滑点与缺省规格兜底)
    specs = []
    for sym in panel.symbols:
        spec = adapter.contract_spec(sym)
        cost = adapter.cost_model(sym)
        specs.append(
            {
                "symbol": sym,
                "multiplier": float(spec.multiplier),
                "margin_rate": float(spec.margin_rate),
                "fee_type": str(cost.fee_type),
                "open_fee": float(cost.open_fee),
                "close_fee": float(cost.close_fee),
                "close_today_fee": float(cost.close_today_fee),
                "tick_size": float(spec.tick_size),
                "slip_ticks": float(cost.slippage_ticks),
            }
        )

    eff_flat_fee = (
        float(config.execution.flat_fee_rate) if config.execution.fee_mode == "flat" else 0.0
    )

    # 6. 调用 Rust 计算内核
    raw_res = factorlib_core.run_futures_backtest(
        target_weights=np.asfortranarray(weights, dtype=np.float64),
        exec_price=np.asfortranarray(exec_price, dtype=np.float64),
        exec_price_old=np.asfortranarray(exec_price_old, dtype=np.float64),
        settle_price=np.asfortranarray(settle_price, dtype=np.float64),
        limit_up=np.asfortranarray(limit_up, dtype=np.float64),
        limit_down=np.asfortranarray(limit_down, dtype=np.float64),
        is_unilateral=np.asfortranarray(is_unilateral, dtype=bool),
        is_roll=np.asfortranarray(is_roll, dtype=bool),
        specs=specs,
        init_cash=float(config.capital.init_cash),
        max_margin_ratio=float(config.execution.max_margin_ratio),
        margin_safety_multiplier=float(config.execution.margin_safety_multiplier),
        lot_rounding=str(config.execution.lot_rounding),
        multiplier_mat=mult_mat,
        prev_multiplier_mat=prev_mult_mat,
        margin_rate_mat=margin_mat,
        settle_price_old=settle_old_mat,
        limit_up_old=lu_old_mat,
        limit_down_old=ld_old_mat,
        is_unilateral_old=iu_old_mat,
        flat_fee_rate=eff_flat_fee,
        slip_bps=float(config.execution.slip_bps),
    )

    extras = {
        "blocked_orders": raw_res["blocked_orders"],
        "blocked_limit_up": raw_res["blocked_limit_up"],
        "blocked_limit_down": raw_res["blocked_limit_down"],
        "blocked_unilateral": raw_res["blocked_unilateral"],
        "blocked_no_volume": raw_res["blocked_no_volume"],
        "blocked_roll": raw_res["blocked_roll"],
        "trade_count": raw_res["trade_count"],
        "roll_count": raw_res["roll_count"],
        "long_notional": raw_res["long_notional"],
        "short_notional": raw_res["short_notional"],
        "net_exposure": raw_res["net_exposure"],
        "pending_roll_positions": raw_res["pending_roll_positions"],
        "exec_clock": config.execution.exec_clock,
        "fee_mode": config.execution.fee_mode,
    }

    return BacktestResult(
        dates=panel.dates,
        symbols=panel.symbols,
        equity=raw_res["equity"],
        returns=raw_res["returns"],
        cash=raw_res["cash"],
        margin_used=raw_res["margin_used"],
        leverage=raw_res["leverage"],
        gross_pnl=raw_res["gross_pnl"],
        net_pnl=raw_res["net_pnl"],
        fee=raw_res["fee"],
        slippage=raw_res["slippage"],
        roll_cost=raw_res["roll_cost"],
        turnover=raw_res["turnover"],
        positions=raw_res["positions"],
        metrics=dict(raw_res["metrics"]),
        extras=extras,
    )


class FuturesBacktester:
    """期货 `Backtester` 协议实现。"""

    def __init__(self, fees_config_path: Path = Path("configs/futures/fees.yaml")) -> None:
        self.fees_config_path = Path(fees_config_path)

    def run(
        self,
        panel: Panel,
        weights: np.ndarray,
        config: Any | None = None,
        **kwargs: Any,
    ) -> BacktestResult:
        adapter = kwargs.get("adapter")
        if adapter is None:
            adapter = FuturesMarketAdapter(fees_config_path=self.fees_config_path)
        bt_cfg = config if isinstance(config, BacktestConfig) else BacktestConfig()
        return run_futures_backtest_pipeline(
            panel=panel, weights=weights, config=bt_cfg, adapter=adapter
        )
