"""A 股持仓级向量化回测执行器 (markets/stocks/backtest.py)。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

import factorlib_core
import numpy as np

from factorlib.core.backtest import BacktestResult
from factorlib.core.errors import DataAlignmentError
from factorlib.core.panel import Panel
from factorlib.markets.stocks.config import (
    StockBacktestConfig,
    StockExecutionConfig,
    StockFeesConfig,
    load_stock_backtest_config,
    load_stock_fees_config,
)


def _resolve_exec_and_close_prices(
    panel: Panel,
    price_basis: str,
    entry_window: str,
) -> tuple[np.ndarray, np.ndarray]:
    """根据 price_basis ('hfq' | 'raw') 与 entry_window 解析股票执行价与盯市收盘价。

    防前视红线：当 entry_window == 'vwap_open_30m' 时，严禁静默回退至全天 'vwap_adj'
    或收盘/开盘价，缺少开盘 30 分钟 VWAP 字段必须显式报错。
    """
    if price_basis == "raw":
        if entry_window == "vwap_open_30m":
            if panel.has_any_field("vwap_open_30m_raw"):
                exec_p = panel.get_any_field("vwap_open_30m_raw")
            else:
                raise ValueError(
                    "entry_window='vwap_open_30m' (price_basis='raw') 需要 'vwap_open_30m_raw' "
                    "字段；拒绝静默回退至全天均价或开盘/收盘价以防前视偏差"
                )
        elif panel.has_any_field("open_raw"):
            exec_p = panel.get_any_field("open_raw")
        elif panel.has_any_field("open"):
            exec_p = panel.get_any_field("open")
        else:
            exec_p = panel.get_any_field("open_adj")

        if panel.has_any_field("close_raw"):
            close_p = panel.get_any_field("close_raw")
        elif panel.has_any_field("close"):
            close_p = panel.get_any_field("close")
        elif panel.has_any_field("close_hfq"):
            close_p = panel.get_any_field("close_hfq")
        else:
            close_p = panel.get_any_field("close_adj")
        return exec_p, close_p

    # 默认 hfq 复权口径
    if entry_window == "vwap_open_30m":
        if panel.has_any_field("vwap_open_30m_adj"):
            exec_p = panel.get_any_field("vwap_open_30m_adj")
        else:
            raise ValueError(
                "entry_window='vwap_open_30m' (price_basis='hfq') 需要 'vwap_open_30m_adj' 字段；"
                "拒绝静默回退至全天 'vwap_adj' 或 'open_adj' 以防日内前视偏差"
            )
    elif panel.has_any_field("open_adj"):
        exec_p = panel.get_any_field("open_adj")
    elif panel.has_any_field("open_raw"):
        exec_p = panel.get_any_field("open_raw")
    elif panel.has_any_field("close_hfq"):
        exec_p = panel.get_any_field("close_hfq")
    else:
        exec_p = panel.get_any_field("close_adj")

    if panel.has_any_field("close_hfq"):
        close_p = panel.get_any_field("close_hfq")
    elif panel.has_any_field("close_adj"):
        close_p = panel.get_any_field("close_adj")
    elif panel.has_any_field("close"):
        close_p = panel.get_any_field("close")
    else:
        close_p = exec_p
    return exec_p, close_p


def _resolve_benchmark(
    panel: Panel,
    returns: np.ndarray | None,
    dates: Sequence[Any] | np.ndarray | None,
    benchmark_id: str | None,
    mode: Literal["excess", "absolute"],
) -> np.ndarray | None:
    if mode not in ("excess", "absolute"):
        raise ValueError("benchmark_mode 必须为 excess 或 absolute")
    if dates is not None:
        try:
            supplied = [datetime.fromisoformat(str(d)).date() for d in dates]
            expected = [datetime.fromisoformat(str(d)).date() for d in panel.dates]
        except (TypeError, ValueError) as exc:
            raise DataAlignmentError("benchmark_dates 必须为交易日期序列") from exc
        if supplied != expected or any(a >= b for a, b in pairwise(supplied)):
            raise DataAlignmentError("benchmark_dates 必须与面板逐日一致且严格递增")
    expected_id = panel.meta.get("benchmark_id") or panel.meta.get("config", {}).get("benchmark_id")
    if benchmark_id is not None and (not benchmark_id or benchmark_id != expected_id):
        raise DataAlignmentError("benchmark_id 与面板指数代码不一致")
    if panel.T == 0 and returns is None:
        return np.empty(0) if mode == "excess" else None
    if returns is None:
        if mode == "absolute":
            return None
        if "bench_c2c" not in panel.aux_fields or panel.N == 0:
            raise DataAlignmentError("超额模式需要 bench_c2c 或显式 benchmark_returns")
        daily = panel.aux_fields["bench_c2c"]
        if daily.shape != panel.shape:
            raise DataAlignmentError("bench_c2c 与面板形状不一致")
        returns = daily[:, 0]
    try:
        values = np.asarray(returns, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise DataAlignmentError("benchmark_returns 必须为数值序列") from exc
    if values.shape != (panel.T,) or (panel.T and not np.isfinite(values).any()):
        raise DataAlignmentError(f"benchmark_returns 必须为长度 {panel.T} 的一维序列且不能全空")
    # 只有撮合后才能确定首个实际持仓或成交日，窗口内连续性由 Rust 校验。
    return values.copy()


@dataclass(frozen=True, slots=True)
class _StockExecutionInputs:
    config: StockBacktestConfig
    fees: StockFeesConfig
    exec_p: np.ndarray
    close_p: np.ndarray
    can_buy: np.ndarray
    can_sell: np.ndarray
    is_susp: np.ndarray
    split_ratio: np.ndarray | None
    cash_dividend: np.ndarray | None
    benchmark: np.ndarray | None
    benchmark_mode: Literal["excess", "absolute"]
    ledger_kwargs: dict[str, Any]


def _corporate_actions(
    panel: Panel,
    price_basis: str,
    split_ratio: np.ndarray | None,
    cash_dividend: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    def resolve(name: str, value: np.ndarray | None) -> np.ndarray | None:
        if value is None and price_basis == "raw" and panel.has_any_field(name):
            value = panel.get_any_field(name)
        if value is None:
            return None
        if np.shape(value) != panel.shape:
            raise ValueError(f"{name} 形状 {np.shape(value)} 必须与 panel {panel.shape} 一致")
        return np.asfortranarray(value, dtype=np.float64)

    split = resolve("split_ratio", split_ratio)
    dividend = resolve("cash_dividend", cash_dividend)
    # 累计复权因子可能已包含分红，仅在没有独立公司行动时使用。
    if (
        price_basis == "raw"
        and split is None
        and dividend is None
        and panel.has_any_field("ex_cum_factor")
    ):
        ex = np.asarray(panel.get_any_field("ex_cum_factor"), dtype=np.float64)
        valid = np.isfinite(ex) & (ex > 0)
        split = np.ones(panel.shape, dtype=np.float64, order="F")
        np.divide(ex[1:], ex[:-1], out=split[1:], where=valid[1:] & valid[:-1])
    return split, dividend


def _prepare_stock_execution_inputs(
    panel: Panel,
    config: StockBacktestConfig | None,
    fees: StockFeesConfig | None,
    benchmark_returns: np.ndarray | None,
    *,
    benchmark_dates: Sequence[Any] | np.ndarray | None,
    benchmark_id: str | None,
    benchmark_mode: Literal["excess", "absolute"],
    respect_lot_size: bool,
    block_suspended: bool,
    block_limit: bool,
    split_ratio: np.ndarray | None,
    cash_dividend: np.ndarray | None,
) -> _StockExecutionInputs:
    if config is None:
        clock = panel.meta.get("capabilities", {}).get("return_clock")
        if clock in ("vwap_open_30m", "vwap_open_30m_adj"):
            config = StockBacktestConfig(
                execution=StockExecutionConfig(entry_window="vwap_open_30m")
            )
    bt_cfg = config if config is not None else StockBacktestConfig()
    fee_cfg = fees if fees is not None else StockFeesConfig()

    T, N = panel.shape
    if T:
        exec_p, close_p = _resolve_exec_and_close_prices(
            panel, bt_cfg.execution.price_basis, bt_cfg.execution.entry_window
        )
    else:
        exec_p = close_p = np.empty(panel.shape, dtype=np.float64, order="F")

    if block_suspended and panel.has_any_field("is_suspended"):
        is_susp = panel.get_any_field("is_suspended") > 0.5
    else:
        is_susp = np.zeros((T, N), dtype=bool, order="F")

    if T and bt_cfg.execution.entry_window == "vwap_open_30m":
        valid = np.isfinite(exec_p) & (exec_p > 0.0)
        missing = (~valid) & panel.mask & (~is_susp)
        if missing.any() or not valid.any():
            raise ValueError("vwap_open_30m 缺少有效早盘价格")

    def trade_mask(name: str) -> np.ndarray:
        if block_limit:
            if panel.has_any_field(name):
                return np.asfortranarray(panel.get_any_field(name) > 0.5)
            if "limit_mask" in panel.fields:
                return np.asfortranarray(np.isfinite(panel.fields["limit_mask"]))
        return np.ones(panel.shape, dtype=bool, order="F")

    bench_arr = _resolve_benchmark(
        panel, benchmark_returns, benchmark_dates, benchmark_id, benchmark_mode
    )

    eff_lot_size = int(bt_cfg.execution.lot_size) if respect_lot_size else 1

    split, dividend = _corporate_actions(
        panel, bt_cfg.execution.price_basis, split_ratio, cash_dividend
    )
    return _StockExecutionInputs(
        config=bt_cfg,
        fees=fee_cfg,
        exec_p=np.asfortranarray(exec_p, dtype=np.float64),
        close_p=np.asfortranarray(close_p, dtype=np.float64),
        can_buy=trade_mask("can_buy_mask"),
        can_sell=trade_mask("can_sell_mask"),
        is_susp=np.asfortranarray(is_susp, dtype=bool),
        split_ratio=split,
        cash_dividend=dividend,
        benchmark=bench_arr,
        benchmark_mode=benchmark_mode,
        ledger_kwargs={
            "init_cash": float(bt_cfg.capital.init_cash),
            "lot_size": eff_lot_size,
            "t_plus_one": bool(bt_cfg.execution.t_plus_one),
            "allow_short": bool(bt_cfg.execution.allow_short),
            "commission_rate": float(fee_cfg.commission_rate),
            "min_commission": float(fee_cfg.min_commission),
            "stamp_duty_rate": float(fee_cfg.stamp_duty_rate),
            "transfer_fee_rate": float(fee_cfg.transfer_fee_rate),
            "slip_ticks": float(fee_cfg.slip_ticks),
            "tick_size": float(fee_cfg.tick_size),
            "slip_bps": float(fee_cfg.slip_bps),
            "flat_fee_rate": float(fee_cfg.effective_flat_fee_rate),
        },
    )


def run_stock_backtest_pipeline(
    panel: Panel,
    weights: np.ndarray,
    config: StockBacktestConfig | None = None,
    fees: StockFeesConfig | None = None,
    benchmark_returns: np.ndarray | None = None,
    *,
    benchmark_dates: Sequence[Any] | np.ndarray | None = None,
    benchmark_id: str | None = None,
    benchmark_mode: Literal["excess", "absolute"] = "excess",
    respect_lot_size: bool = True,
    block_suspended: bool = True,
    block_limit: bool = True,
    split_ratio: np.ndarray | None = None,
    cash_dividend: np.ndarray | None = None,
) -> BacktestResult:
    """按 T+1 撮合。超额模式只用显式日收益或 bench_c2c，绝对模式不输出主动绩效。"""
    if weights.shape != panel.shape:
        raise ValueError(f"weights 形状 {weights.shape} 必须与 panel 形状 {panel.shape} 一致")
    inputs = _prepare_stock_execution_inputs(
        panel,
        config,
        fees,
        benchmark_returns,
        benchmark_dates=benchmark_dates,
        benchmark_id=benchmark_id,
        benchmark_mode=benchmark_mode,
        respect_lot_size=respect_lot_size,
        block_suspended=block_suspended,
        block_limit=block_limit,
        split_ratio=split_ratio,
        cash_dividend=cash_dividend,
    )
    return _run_stock_batch(panel, weights, inputs)


def _run_stock_batch(
    panel: Panel, weights: np.ndarray, inputs: _StockExecutionInputs
) -> BacktestResult:
    try:
        raw_res = factorlib_core.run_stock_backtest(
            target_weights=np.asfortranarray(weights, dtype=np.float64),
            exec_price=inputs.exec_p,
            close_price=inputs.close_p,
            can_buy_mask=inputs.can_buy,
            can_sell_mask=inputs.can_sell,
            is_suspended=inputs.is_susp,
            benchmark_returns=inputs.benchmark if inputs.benchmark_mode == "excess" else None,
            split_ratio=inputs.split_ratio,
            cash_dividend=inputs.cash_dividend,
            **inputs.ledger_kwargs,
        )
    except ValueError as exc:
        if str(exc).startswith("benchmark_returns"):
            raise DataAlignmentError(str(exc)) from exc
        raise

    return _stock_backtest_result(panel, inputs, raw_res)


def run_stock_closed_loop_backtest(
    panel: Panel,
    scores: np.ndarray,
    optimizer: Any,
    config: StockBacktestConfig | None = None,
    fees: StockFeesConfig | None = None,
    benchmark_returns: np.ndarray | None = None,
    *,
    factor_returns: np.ndarray | None = None,
    dates: Sequence[Any] | None = None,
    benchmark_dates: Sequence[Any] | np.ndarray | None = None,
    benchmark_id: str | None = None,
    benchmark_mode: Literal["excess", "absolute"] = "excess",
    respect_lot_size: bool = True,
    block_suspended: bool = True,
    block_limit: bool = True,
    split_ratio: np.ndarray | None = None,
    cash_dividend: np.ndarray | None = None,
    init_shares: np.ndarray | None = None,
    init_locked_shares: np.ndarray | None = None,
    progress_cb: Any | None = None,
) -> BacktestResult:
    """用 T 日收盘真实持仓求解目标，T+1 早盘撮合，收盘估值后反馈。"""
    if np.shape(scores) != panel.shape:
        raise ValueError(f"scores 形状 {np.shape(scores)} 必须与 panel {panel.shape} 一致")
    inputs = _prepare_stock_execution_inputs(
        panel,
        config,
        fees,
        benchmark_returns,
        benchmark_dates=benchmark_dates,
        benchmark_id=benchmark_id,
        benchmark_mode=benchmark_mode,
        respect_lot_size=respect_lot_size,
        block_suspended=block_suspended,
        block_limit=block_limit,
        split_ratio=split_ratio,
        cash_dividend=cash_dividend,
    )
    if panel.T == 0:
        empty = np.empty(panel.shape, dtype=np.float64, order="F")
        result = _run_stock_batch(panel, empty, inputs)
        result.extras.update(
            target_weights=empty, optimizer_diagnostics={"feedback_mode": "ledger_feedback"}
        )
        return result

    ledger = factorlib_core.StockLedger(
        inputs.close_p[0],
        inputs.exec_p[0],
        inputs.is_susp[0],
        init_shares=init_shares,
        init_locked_shares=init_locked_shares,
        **inputs.ledger_kwargs,
    )

    def feedback_fn(t: int, target_w_t: np.ndarray) -> np.ndarray:
        day = t + 1
        if t != ledger.day_index or day >= panel.T:
            raise DataAlignmentError(f"账本反馈日期错位: t={t}, ledger={ledger.day_index}")
        step_res = ledger.step(
            target_w_t,
            inputs.exec_p[day],
            inputs.close_p[day],
            inputs.can_buy[day],
            inputs.can_sell[day],
            inputs.is_susp[day],
            split_ratio=None if inputs.split_ratio is None else inputs.split_ratio[day],
            cash_dividend=None if inputs.cash_dividend is None else inputs.cash_dividend[day],
        )
        return step_res["actual_weights"]

    targets = optimizer.build_weights(
        panel,
        scores,
        factor_returns=factor_returns,
        dates=dates,
        last_hold=ledger.actual_weights,
        reserve_cash=inputs.config.execution.reserve_cash,
        progress_cb=progress_cb,
        feedback_fn=feedback_fn,
    )
    if ledger.day_index != panel.T - 1 or np.shape(targets) != panel.shape:
        raise DataAlignmentError("账本反馈或优化器目标权重未覆盖完整面板")
    try:
        raw_res = ledger.finalize(
            benchmark_returns=inputs.benchmark if inputs.benchmark_mode == "excess" else None
        )
    except ValueError as exc:
        if str(exc).startswith("benchmark_returns"):
            raise DataAlignmentError(str(exc)) from exc
        raise

    result = _stock_backtest_result(panel, inputs, raw_res)
    result.extras.update(
        target_weights=np.asfortranarray(targets, dtype=np.float64),
        optimizer_diagnostics=dict(getattr(optimizer, "last_diagnostics", {})),
    )
    return result


def _stock_backtest_result(
    panel: Panel, inputs: _StockExecutionInputs, raw_res: factorlib_core._Stock
) -> BacktestResult:
    T = panel.T
    bt_cfg, fee_cfg = inputs.config, inputs.fees
    bench_arr, benchmark_mode = inputs.benchmark, inputs.benchmark_mode
    caps = panel.meta.get("capabilities")
    limit_mode = (
        "bilateral_conservative"
        if isinstance(caps, dict) and caps.get("has_directional_limit") is False
        else "directional"
    )
    zeros_t = np.zeros(T, dtype=np.float64)
    extras: dict[str, Any] = {
        "tax": raw_res["tax"],
        "actual_weights": np.asfortranarray(raw_res["actual_weights"], dtype=np.float64),
        "valuation_prices": np.asfortranarray(raw_res["valuation_prices"], dtype=np.float64),
        "holding_pnl": np.asarray(raw_res["holding_pnl"], dtype=np.float64),
        "trading_pnl": np.asarray(raw_res["trading_pnl"], dtype=np.float64),
        "trading_timing_gap": np.asarray(raw_res["trading_timing_gap"], dtype=np.float64),
        "unfilled_orders": [
            {
                **order,
                "symbol": panel.symbols[order["symbol_idx"]],
                "date": str(panel.dates[order["day"]])[:10],
            }
            for order in raw_res["unfilled_orders"]
        ],
        "blocked_orders": raw_res["blocked_orders"],
        "blocked_t1": raw_res["blocked_t1"],
        "blocked_susp": raw_res["blocked_susp"],
        "blocked_limit": raw_res["blocked_limit"],
        "excess_returns": raw_res["excess_returns"],
        "limit_mask_mode": limit_mode,
        "entry_window": bt_cfg.execution.entry_window,
        "price_basis": bt_cfg.execution.price_basis,
        "fee_mode": fee_cfg.fee_mode,
        "fee_rate": float(fee_cfg.effective_flat_fee_rate),
        "reserve_cash": float(getattr(bt_cfg.execution, "reserve_cash", 1.0)),
    }
    extras["benchmark_mode"] = benchmark_mode
    if bench_arr is not None:
        start = raw_res["metrics"]["stat_start"]
        window = bench_arr[start:]
        if benchmark_mode == "absolute":
            if not np.isfinite(window).all() or np.any(window <= -1.0):
                raise DataAlignmentError("显式 benchmark_returns 在统计窗口内无效")
        else:
            nav = np.full(T, np.nan)
            nav[start:] = np.cumprod(1.0 + window)
            extras["benchmark_returns"] = bench_arr
            extras["benchmark_nav"] = nav

    return BacktestResult(
        dates=panel.dates,
        symbols=panel.symbols,
        equity=raw_res["equity"],
        returns=raw_res["returns"],
        cash=raw_res["cash"],
        margin_used=zeros_t,
        leverage=raw_res["leverage"],
        gross_pnl=raw_res["gross_pnl"],
        net_pnl=raw_res["net_pnl"],
        fee=raw_res["fee"],
        slippage=raw_res["slippage"],
        roll_cost=zeros_t.copy(),
        turnover=raw_res["turnover"],
        positions=raw_res["positions"],
        metrics=dict(raw_res["metrics"]),
        extras=extras,
    )


class StocksBacktester:
    """A 股 `Backtester` 协议实现。"""

    def __init__(
        self,
        fees_config_path: Path = Path("configs/stocks/fees.yaml"),
        backtest_config_path: Path = Path("configs/stocks/backtest.yaml"),
    ) -> None:
        self.fees_config_path = Path(fees_config_path)
        self.backtest_config_path = Path(backtest_config_path)

    def run(
        self,
        panel: Panel,
        weights: np.ndarray,
        config: Any | None = None,
        **kwargs: Any,
    ) -> BacktestResult:
        fees_cfg = (
            load_stock_fees_config(self.fees_config_path)
            if self.fees_config_path.exists()
            else StockFeesConfig()
        )
        if isinstance(config, StockBacktestConfig):
            bt_cfg = config
        else:
            bt_cfg = (
                load_stock_backtest_config(self.backtest_config_path)
                if self.backtest_config_path.exists()
                else StockBacktestConfig()
            )

        return run_stock_backtest_pipeline(
            panel=panel,
            weights=weights,
            config=bt_cfg,
            fees=fees_cfg,
            benchmark_returns=kwargs.get("benchmark_returns"),
            benchmark_dates=kwargs.get("benchmark_dates"),
            benchmark_id=kwargs.get("benchmark_id"),
            benchmark_mode=kwargs.get("benchmark_mode", "excess"),
            split_ratio=kwargs.get("split_ratio"),
            cash_dividend=kwargs.get("cash_dividend"),
        )
