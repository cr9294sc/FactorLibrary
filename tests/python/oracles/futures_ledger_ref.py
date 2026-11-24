"""期货日频逐日盯市回测独立 Python Oracle 对账账本 (tests/python/oracles/futures_ledger_ref.py).

严格遵循纯 Python 逐日会计恒等式，独立于 Rust `futures.rs` 重现：
1. T-1 权重经 T 日开盘 30m VWAP 与动态 2D 乘数离散化为目标手数；
2. PendingRollLot 换月阻断延迟平仓账本与独立旧合约 MtM 盯市；
3. Step 1B 换月平旧开新双边费用（严禁跨合约价差跳空进入 PnL）；
4. 物理单边市 / 停牌无量 / 涨跌停阻断统计与互斥优先级；
5. 保证金安全边际等比例降杠杆；
6. realistic（按 open/close 费率与 tick 滑点）与 flat（按统一比例费率 + bps 滑点）双费用模式；
7. 账户净值守恒：equity[d] = equity[d-1] + gross_pnl[d] - fee[d] - slippage[d]。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class _PendingRollLot:
    lots: int
    settle: float
    mult: float
    margin_rate: float


def _round_lots(raw: float, mode: str) -> int:
    """对齐 Rust `RoundingMode::Round` (`raw.round()`) 与 `RoundingMode::Floor` (向零截断)。"""
    if not math.isfinite(raw):
        return 0
    if mode == "floor":
        return math.floor(raw) if raw >= 0.0 else math.ceil(raw)
    return int(math.copysign(math.floor(abs(raw) + 0.5), raw)) if abs(raw) >= 0.5 else 0


def _dyn_pos_val(mat: np.ndarray | None, d: int, i: int, fallback: float) -> float:
    if mat is None:
        return fallback
    v = float(mat[d, i])
    if math.isfinite(v) and v > 0.0:
        return v
    return fallback


def _calc_trade_cost(
    closed_lots: float,
    opened_lots: float,
    price: float,
    mult: float,
    spec: dict[str, Any],
    flat_fee_rate: float,
    slip_bps: float,
) -> tuple[float, float]:
    n_trade = closed_lots + opened_lots
    if n_trade <= 0.0:
        return 0.0, 0.0

    notional = n_trade * price * mult
    if flat_fee_rate > 0.0:
        fee = notional * flat_fee_rate
    else:
        fee_type = str(spec.get("fee_type", "rate")).lower()
        open_fee = float(spec.get("open_fee", 0.0))
        close_fee = float(spec.get("close_fee", 0.0))
        if fee_type == "fixed":
            fee = closed_lots * close_fee + opened_lots * open_fee
        else:
            fee = price * mult * (closed_lots * close_fee + opened_lots * open_fee)

    slip_ticks = float(spec.get("slip_ticks", 0.0))
    tick_size = float(spec.get("tick_size", 0.0))
    tick_slip = n_trade * (slip_ticks * tick_size) * mult
    bps_slip = notional * (max(slip_bps, 0.0) / 10_000.0)
    return fee, tick_slip + bps_slip


def simulate_futures_ledger_ref(
    target_weights: np.ndarray,
    exec_price: np.ndarray,
    exec_price_old: np.ndarray,
    settle_price: np.ndarray,
    limit_up: np.ndarray,
    limit_down: np.ndarray,
    is_unilateral: np.ndarray,
    is_roll: np.ndarray,
    specs: list[dict[str, Any]],
    *,
    init_cash: float = 10_000_000.0,
    max_margin_ratio: float = 0.50,
    margin_safety_multiplier: float = 1.1,
    lot_rounding: str = "round",
    multiplier_mat: np.ndarray | None = None,
    prev_multiplier_mat: np.ndarray | None = None,
    margin_rate_mat: np.ndarray | None = None,
    settle_price_old: np.ndarray | None = None,
    limit_up_old: np.ndarray | None = None,
    limit_down_old: np.ndarray | None = None,
    is_unilateral_old: np.ndarray | None = None,
    flat_fee_rate: float = 0.0,
    slip_bps: float = 0.0,
) -> dict[str, Any]:
    """纯 Python 逐日独立推演期货账户账本 (返回与 Rust 对齐的完整字典)。"""
    t_len, n = target_weights.shape

    equity = np.zeros(t_len, dtype=np.float64)
    returns = np.zeros(t_len, dtype=np.float64)
    cash = np.zeros(t_len, dtype=np.float64)
    margin_used = np.zeros(t_len, dtype=np.float64)
    leverage = np.zeros(t_len, dtype=np.float64)
    gross_pnl = np.zeros(t_len, dtype=np.float64)
    net_pnl = np.zeros(t_len, dtype=np.float64)
    fee_arr = np.zeros(t_len, dtype=np.float64)
    slippage_arr = np.zeros(t_len, dtype=np.float64)
    roll_cost_arr = np.zeros(t_len, dtype=np.float64)
    turnover_arr = np.zeros(t_len, dtype=np.float64)
    long_notional_arr = np.zeros(t_len, dtype=np.float64)
    short_notional_arr = np.zeros(t_len, dtype=np.float64)
    net_exposure_arr = np.zeros(t_len, dtype=np.float64)

    blocked_orders = np.zeros(t_len, dtype=np.int64)
    blocked_limit_up = np.zeros(t_len, dtype=np.int64)
    blocked_limit_down = np.zeros(t_len, dtype=np.int64)
    blocked_unilateral = np.zeros(t_len, dtype=np.int64)
    blocked_no_volume = np.zeros(t_len, dtype=np.int64)
    blocked_roll = np.zeros(t_len, dtype=np.int64)
    trade_count_arr = np.zeros(t_len, dtype=np.int64)
    roll_count_arr = np.zeros(t_len, dtype=np.int64)

    positions = np.zeros((t_len, n), dtype=np.int64, order="F")
    pending_roll_positions = np.zeros((t_len, n), dtype=np.int64, order="F")

    current_lots = [0] * n
    pending_lots: list[list[_PendingRollLot]] = [[] for _ in range(n)]

    equity[0] = init_cash
    cash[0] = init_cash
    prev_settle = []
    for i in range(n):
        sp0 = float(settle_price[0, i])
        ep0 = float(exec_price[0, i])
        if math.isfinite(sp0) and sp0 > 0.0:
            prev_settle.append(sp0)
        elif math.isfinite(ep0) and ep0 > 0.0:
            prev_settle.append(ep0)
        else:
            prev_settle.append(1.0)
    prev_mult = [
        _dyn_pos_val(multiplier_mat, 0, i, float(specs[i]["multiplier"])) for i in range(n)
    ]

    is_bankrupt = False
    forced_deleverage_days = 0

    for d in range(1, t_len):
        prev_e = equity[d - 1]
        daily_gross_pnl = 0.0
        daily_fee = 0.0
        daily_slippage = 0.0
        daily_roll_cost = 0.0
        daily_traded_notional = 0.0

        day_blocked_orders = 0
        day_blocked_lu = 0
        day_blocked_ld = 0
        day_blocked_unilat = 0
        day_blocked_novol = 0
        day_blocked_roll = 0
        day_trades = 0
        day_rolls = 0

        curr_mults = [
            _dyn_pos_val(multiplier_mat, d, i, float(specs[i]["multiplier"])) for i in range(n)
        ]
        curr_margins = [
            _dyn_pos_val(margin_rate_mat, d, i, float(specs[i]["margin_rate"])) for i in range(n)
        ]

        # -------------------------------------------------------------
        # Step 1A: 优先清理前期因阻断挂起的旧合约待平持仓 (pending_lots)
        # -------------------------------------------------------------
        for i in range(n):
            if not pending_lots[i]:
                continue
            old_unilat = (
                bool(is_unilateral_old[d, i])
                if is_unilateral_old is not None
                else bool(is_unilateral[d, i])
            )
            old_lu = (
                float(limit_up_old[d, i])
                if limit_up_old is not None and math.isfinite(float(limit_up_old[d, i]))
                else math.inf
            )
            old_ld = (
                float(limit_down_old[d, i])
                if limit_down_old is not None and math.isfinite(float(limit_down_old[d, i]))
                else -math.inf
            )

            p_old_raw = float(exec_price_old[d, i])
            p_cur_raw = float(exec_price[d, i])
            has_distinct_old_exec = (
                math.isfinite(p_old_raw)
                and p_old_raw > 0.0
                and (abs(p_old_raw - p_cur_raw) > 1e-12 or not math.isfinite(p_cur_raw))
            )

            remaining: list[_PendingRollLot] = []
            for entry in pending_lots[i]:
                pend_l = entry.lots
                exit_blocked = old_unilat or (
                    has_distinct_old_exec
                    and (
                        (pend_l > 0 and p_old_raw <= old_ld + 1e-6)
                        or (pend_l < 0 and p_old_raw >= old_lu - 1e-6)
                    )
                )
                if exit_blocked:
                    day_blocked_roll += 1
                    day_blocked_orders += 1
                    remaining.append(entry)
                else:
                    p_exit = p_old_raw if has_distinct_old_exec else entry.settle
                    pnl_close = float(pend_l) * (p_exit - entry.settle) * entry.mult
                    n_trade = float(abs(pend_l))
                    f_close, s_close = _calc_trade_cost(
                        n_trade, 0.0, p_exit, entry.mult, specs[i], flat_fee_rate, slip_bps
                    )
                    notional = n_trade * p_exit * entry.mult

                    daily_gross_pnl += pnl_close
                    daily_fee += f_close
                    daily_slippage += s_close
                    daily_roll_cost += f_close + s_close
                    daily_traded_notional += notional
                    day_trades += 1
                    day_rolls += 1
            pending_lots[i] = remaining

        # -------------------------------------------------------------
        # Step 1B: 当日换月展期处理 (平旧仓，遇阻断则转入 pending_lots)
        # -------------------------------------------------------------
        rolled_prev_lots = [0] * n
        for i in range(n):
            if bool(is_roll[d, i]) and current_lots[i] != 0:
                old_l = current_lots[i]
                old_m = _dyn_pos_val(prev_multiplier_mat, d, i, prev_mult[i])
                old_unilat = (
                    bool(is_unilateral_old[d, i])
                    if is_unilateral_old is not None
                    else bool(is_unilateral[d, i])
                )
                old_lu = (
                    float(limit_up_old[d, i])
                    if limit_up_old is not None and math.isfinite(float(limit_up_old[d, i]))
                    else math.inf
                )
                old_ld = (
                    float(limit_down_old[d, i])
                    if limit_down_old is not None and math.isfinite(float(limit_down_old[d, i]))
                    else -math.inf
                )

                p_old_raw = float(exec_price_old[d, i])
                roll_blocked = old_unilat or (
                    math.isfinite(p_old_raw)
                    and p_old_raw > 0.0
                    and (
                        (old_l > 0 and p_old_raw <= old_ld + 1e-6)
                        or (old_l < 0 and p_old_raw >= old_lu - 1e-6)
                    )
                )

                if roll_blocked:
                    pending_lots[i].append(
                        _PendingRollLot(
                            lots=old_l,
                            settle=prev_settle[i],
                            mult=old_m,
                            margin_rate=curr_margins[i],
                        )
                    )
                    current_lots[i] = 0
                    day_blocked_roll += 1
                    day_blocked_orders += 1
                else:
                    rolled_prev_lots[i] = old_l
                    p_old = (
                        p_old_raw
                        if math.isfinite(p_old_raw) and p_old_raw > 0.0
                        else prev_settle[i]
                    )
                    pnl_close = float(old_l) * (p_old - prev_settle[i]) * old_m
                    n_trade = float(abs(old_l))
                    f_close, s_close = _calc_trade_cost(
                        n_trade, 0.0, p_old, old_m, specs[i], flat_fee_rate, slip_bps
                    )
                    notional = n_trade * p_old * old_m

                    daily_gross_pnl += pnl_close
                    daily_fee += f_close
                    daily_slippage += s_close
                    daily_roll_cost += f_close + s_close
                    daily_traded_notional += notional
                    day_trades += 1
                    day_rolls += 1
                    current_lots[i] = 0

        # -------------------------------------------------------------
        # Step 2: 目标手数离散化
        # -------------------------------------------------------------
        if prev_e <= 0.0:
            is_bankrupt = True
        if is_bankrupt:
            target_lots = [0] * n
        else:
            target_lots = list(current_lots)
            for i in range(n):
                w = float(target_weights[d - 1, i])
                p_exec = float(exec_price[d, i])
                curr_m = curr_mults[i]
                if math.isfinite(w) and curr_m > 0.0:
                    if math.isfinite(p_exec) and p_exec > 0.0:
                        raw_l = (w * prev_e) / (p_exec * curr_m)
                        target_lots[i] = _round_lots(raw_l, lot_rounding)
                    elif w == 0.0:
                        target_lots[i] = 0
                    elif math.isfinite(prev_settle[i]) and prev_settle[i] > 0.0:
                        raw_l = (w * prev_e) / (prev_settle[i] * curr_m)
                        target_lots[i] = _round_lots(raw_l, lot_rounding)
                    else:
                        target_lots[i] = current_lots[i]
                else:
                    target_lots[i] = current_lots[i]

        # -------------------------------------------------------------
        # Step 3: 涨跌停、物理单边市与停牌无成交执行阻断 (P0-07 互斥优先级)
        # -------------------------------------------------------------
        limit_up_locked = [False] * n
        limit_down_locked = [False] * n
        for i in range(n):
            p_exec = float(exec_price[d, i])
            p_up = float(limit_up[d, i])
            p_down = float(limit_down[d, i])

            if math.isfinite(p_up) and math.isfinite(p_exec) and p_exec >= p_up - 1e-6:
                limit_up_locked[i] = True
            if math.isfinite(p_down) and math.isfinite(p_exec) and p_exec <= p_down + 1e-6:
                limit_down_locked[i] = True

            delta = target_lots[i] - current_lots[i]
            if delta == 0:
                continue

            if bool(is_unilateral[d, i]):
                day_blocked_unilat += 1
                day_blocked_orders += 1
                target_lots[i] = current_lots[i]
            elif not (math.isfinite(p_exec) and p_exec > 0.0):
                day_blocked_novol += 1
                day_blocked_orders += 1
                target_lots[i] = current_lots[i]
            elif delta > 0 and limit_up_locked[i]:
                day_blocked_lu += 1
                day_blocked_orders += 1
                target_lots[i] = current_lots[i]
            elif delta < 0 and limit_down_locked[i]:
                day_blocked_ld += 1
                day_blocked_orders += 1
                target_lots[i] = current_lots[i]

        # -------------------------------------------------------------
        # Step 4: 保证金总占用校验与动态去杠杆 (含待平旧仓保证金占用)
        # -------------------------------------------------------------
        pending_margin = 0.0
        for sym_pending in pending_lots:
            for entry in sym_pending:
                pending_margin += (
                    float(abs(entry.lots))
                    * entry.settle
                    * entry.mult
                    * (entry.margin_rate * margin_safety_multiplier)
                )

        active_est_margin = 0.0
        for i in range(n):
            p_ep = float(exec_price[d, i])
            p = p_ep if math.isfinite(p_ep) and p_ep > 0.0 else prev_settle[i]
            eff_rate = curr_margins[i] * margin_safety_multiplier
            active_est_margin += float(abs(target_lots[i])) * p * curr_mults[i] * eff_rate

        max_allowed_margin = max(max_margin_ratio * prev_e, 0.0)
        if pending_margin + active_est_margin > max_allowed_margin and active_est_margin > 1e-6:
            forced_deleverage_days += 1
            avail_active = max(max_allowed_margin - pending_margin, 0.0)
            margin_scale = min(1.0, max(0.0, avail_active / active_est_margin))
            for i in range(n):
                scaled_l = _round_lots(float(target_lots[i]) * margin_scale, "floor")
                delta = scaled_l - current_lots[i]
                p_ep = float(exec_price[d, i])
                blocked_delev = (
                    bool(is_unilateral[d, i])
                    or not (math.isfinite(p_ep) and p_ep > 0.0)
                    or (delta > 0 and limit_up_locked[i])
                    or (delta < 0 and limit_down_locked[i])
                )
                if delta != 0 and not blocked_delev:
                    target_lots[i] = scaled_l
                else:
                    target_lots[i] = current_lots[i]

        # -------------------------------------------------------------
        # Step 5: 执行活跃合约调仓撮合并扣除交易费用与滑点
        # -------------------------------------------------------------
        for i in range(n):
            delta = target_lots[i] - current_lots[i]
            if delta == 0:
                continue

            p_ep = float(exec_price[d, i])
            p_exec = p_ep if math.isfinite(p_ep) and p_ep > 0.0 else prev_settle[i]
            curr_m = curr_mults[i]
            n_trade = float(abs(delta))
            day_trades += 1

            prev_l = current_lots[i]
            if (prev_l > 0 and delta < 0) or (prev_l < 0 and delta > 0):
                closed_lots = float(min(abs(prev_l), abs(delta)))
                opened_lots = float(max(abs(delta) - abs(prev_l), 0))
            else:
                closed_lots = 0.0
                opened_lots = n_trade

            trade_fee, trade_slip = _calc_trade_cost(
                closed_lots, opened_lots, p_exec, curr_m, specs[i], flat_fee_rate, slip_bps
            )
            notional = n_trade * p_exec * curr_m

            if (
                rolled_prev_lots[i] != 0
                and target_lots[i] != 0
                and ((target_lots[i] > 0) == (rolled_prev_lots[i] > 0))
                and n_trade > 0.0
            ):
                roll_reopen = float(min(abs(rolled_prev_lots[i]), abs(target_lots[i]))) / n_trade
                daily_roll_cost += (trade_fee + trade_slip) * roll_reopen

            daily_fee += trade_fee
            daily_slippage += trade_slip
            daily_traded_notional += notional

        # -------------------------------------------------------------
        # Step 6: 逐日盯市 (Mark-to-Market) 结算（活跃合约 + 待平旧合约双账本）
        # -------------------------------------------------------------
        for i in range(n):
            curr_m = curr_mults[i]
            raw_sp = float(settle_price[d, i])
            raw_ep = float(exec_price[d, i])
            if math.isfinite(raw_sp) and raw_sp > 0.0:
                p_settle = raw_sp
            elif math.isfinite(raw_ep) and raw_ep > 0.0:
                p_settle = raw_ep
            else:
                p_settle = prev_settle[i]

            p_exec = raw_ep if math.isfinite(raw_ep) and raw_ep > 0.0 else p_settle

            delta = target_lots[i] - current_lots[i]
            pnl = (
                float(current_lots[i]) * (p_settle - prev_settle[i])
                + float(delta) * (p_settle - p_exec)
            ) * curr_m

            daily_gross_pnl += pnl

            current_lots[i] = target_lots[i]
            prev_settle[i] = p_settle
            prev_mult[i] = curr_m
            positions[d, i] = current_lots[i]

            if pending_lots[i]:
                sp_old_opt: float | None = None
                if settle_price_old is not None:
                    v = float(settle_price_old[d, i])
                    if (
                        math.isfinite(v)
                        and v > 0.0
                        and (bool(is_roll[d, i]) or abs(v - p_settle) > 1e-12)
                    ):
                        sp_old_opt = v

                sum_pend = 0
                for entry in pending_lots[i]:
                    p_old_s = sp_old_opt if sp_old_opt is not None else entry.settle
                    daily_gross_pnl += float(entry.lots) * (p_old_s - entry.settle) * entry.mult
                    entry.settle = p_old_s
                    sum_pend += entry.lots
                pending_roll_positions[d, i] = sum_pend

        # -------------------------------------------------------------
        # Step 7: 净资产结算与守恒指标
        # -------------------------------------------------------------
        delta_e = daily_gross_pnl - daily_fee - daily_slippage
        curr_e = prev_e + delta_e

        margin_curr = 0.0
        day_long_notional = 0.0
        day_short_notional = 0.0
        for i in range(n):
            l_act = current_lots[i]
            if l_act != 0:
                signed_notional = float(l_act) * prev_settle[i] * prev_mult[i]
                if signed_notional > 0.0:
                    day_long_notional += signed_notional
                else:
                    day_short_notional += abs(signed_notional)
                margin_curr += abs(signed_notional) * (curr_margins[i] * margin_safety_multiplier)
            for entry in pending_lots[i]:
                signed_notional = float(entry.lots) * entry.settle * entry.mult
                if signed_notional > 0.0:
                    day_long_notional += signed_notional
                else:
                    day_short_notional += abs(signed_notional)
                margin_curr += abs(signed_notional) * (entry.margin_rate * margin_safety_multiplier)

        notional_curr = day_long_notional + day_short_notional
        day_net_exposure = day_long_notional - day_short_notional

        equity[d] = curr_e
        returns[d] = delta_e / max(prev_e, 1.0)
        cash[d] = curr_e - margin_curr
        margin_used[d] = margin_curr
        leverage[d] = notional_curr / max(curr_e, 1.0)
        gross_pnl[d] = daily_gross_pnl
        net_pnl[d] = delta_e
        fee_arr[d] = daily_fee
        slippage_arr[d] = daily_slippage
        roll_cost_arr[d] = daily_roll_cost
        turnover_arr[d] = daily_traded_notional / max(prev_e, 1.0)
        long_notional_arr[d] = day_long_notional
        short_notional_arr[d] = day_short_notional
        net_exposure_arr[d] = day_net_exposure

        blocked_orders[d] = day_blocked_orders
        blocked_limit_up[d] = day_blocked_lu
        blocked_limit_down[d] = day_blocked_ld
        blocked_unilateral[d] = day_blocked_unilat
        blocked_no_volume[d] = day_blocked_novol
        blocked_roll[d] = day_blocked_roll
        trade_count_arr[d] = day_trades
        roll_count_arr[d] = day_rolls

    total_trades = int(np.sum(trade_count_arr))
    total_rolls = int(np.sum(roll_count_arr))

    return {
        "equity": equity,
        "returns": returns,
        "cash": cash,
        "margin_used": margin_used,
        "leverage": leverage,
        "gross_pnl": gross_pnl,
        "net_pnl": net_pnl,
        "fee": fee_arr,
        "slippage": slippage_arr,
        "roll_cost": roll_cost_arr,
        "turnover": turnover_arr,
        "positions": positions,
        "pending_roll_positions": pending_roll_positions,
        "blocked_orders": blocked_orders,
        "blocked_limit_up": blocked_limit_up,
        "blocked_limit_down": blocked_limit_down,
        "blocked_unilateral": blocked_unilateral,
        "blocked_no_volume": blocked_no_volume,
        "blocked_roll": blocked_roll,
        "trade_count": trade_count_arr,
        "roll_count": roll_count_arr,
        "long_notional": long_notional_arr,
        "short_notional": short_notional_arr,
        "net_exposure": net_exposure_arr,
        "metrics": {
            "forced_deleverage_days": forced_deleverage_days,
            "total_trades": total_trades,
            "total_rolls": total_rolls,
            "is_bankrupt": is_bankrupt,
        },
    }
