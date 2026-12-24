"""纯 Python A 股持仓级逐日账本参考实现 (tests/python/oracles/stock_ledger_ref.py)。

用于与 Rust `factorlib_core.run_stock_backtest` 做逐日资金、持仓、税费与阻塞订单对账，
要求 ``|Δequity| < 1e-9``。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np


def _is_valid_price(p: float) -> bool:
    return math.isfinite(p) and p > 0.0


_I64_MAX = (1 << 63) - 1


def _valuation(close: float, price: float, suspended: bool, previous: float) -> float:
    if suspended:
        return previous
    if _is_valid_price(close):
        return close
    return price if _is_valid_price(price) else previous


def _validate_actions(split: np.ndarray | None, dividend: np.ndarray | None) -> None:
    if split is not None and not (np.isfinite(split) & (split > 0)).all():
        raise ValueError("split_ratio 须为正有限值")
    if dividend is not None and not (np.isfinite(dividend) & (dividend >= 0)).all():
        raise ValueError("cash_dividend 须为非负有限值")


@dataclass(slots=True)
class _Row:
    day: int
    cash: float
    shares: list[int]
    valuation_prices: list[float]
    actual_weights: list[float] = field(default_factory=list)
    equity: float = 0.0
    returns: float = 0.0
    leverage: float = 0.0
    gross_pnl: float = 0.0
    holding_pnl: float = 0.0
    trading_pnl: float = 0.0
    trading_timing_gap: float = 0.0
    net_pnl: float = 0.0
    fee: float = 0.0
    slippage: float = 0.0
    tax: float = 0.0
    turnover: float = 0.0
    blocked_orders: int = 0
    blocked_t1: int = 0
    blocked_susp: int = 0
    blocked_limit: int = 0
    unfilled_orders: list[dict[str, Any]] = field(default_factory=list)

    def mark(self) -> None:
        # 按标的顺序累加，避免 NumPy 规约或 Python 补偿求和改变 f64 舍入。
        values = []
        market_value = 0.0
        for qty, price in zip(self.shares, self.valuation_prices, strict=True):
            value = qty * price
            values.append(value)
            market_value += value
        self.equity = self.cash + market_value
        if not math.isfinite(self.equity):
            raise ValueError("股票账户权益非有限值")
        self.leverage = market_value / max(self.equity, 1.0)
        self.actual_weights = [v / self.equity if self.equity > 0 else 0.0 for v in values]

    def apply_actions(
        self, locked: list[int], split: np.ndarray | None, dividend: np.ndarray | None
    ) -> None:
        for i, old in enumerate(self.shares):
            ratio = 1.0 if split is None else float(split[i])
            div = 0.0 if dividend is None else float(dividend[i])
            if not old or (ratio == 1 and div == 0):
                continue
            ref = max((self.valuation_prices[i] - div) / ratio, 0.0)
            exact = old * ratio
            if exact >= float(_I64_MAX) or not math.isfinite(ref):
                raise ValueError(f"公司行动超出可表示范围，标的 {i}")
            qty = math.floor(exact)
            self.cash += old * div + (exact - qty) * ref
            locked[i] = min(math.floor(locked[i] * ratio), qty)
            self.shares[i] = qty
            self.valuation_prices[i] = ref

    def unfilled(self, i: int, side: str, requested: int, filled: int, reason: str) -> None:
        if reason in ("suspended", "invalid_price"):
            self.blocked_susp += 1
        elif reason in ("limit_up", "limit_down"):
            self.blocked_limit += 1
        elif reason == "t_plus_one":
            self.blocked_t1 += 1
        self.unfilled_orders.append(
            {
                "day": self.day,
                "symbol_idx": i,
                "side": side,
                "requested_shares": requested,
                "filled_shares": filled,
                "unfilled_shares": requested - filled,
                "reason": reason,
            }
        )


_VECTORS = {"shares": np.int64, "valuation_prices": np.float64, "actual_weights": np.float64}


def _aggregate(rows: list[_Row], n: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for item in fields(_Row):
        key = item.name
        if key in ("day", "unfilled_orders"):
            continue
        values = [getattr(row, key) for row in rows]
        if key in _VECTORS:
            result["positions" if key == "shares" else key] = np.asarray(
                values, dtype=_VECTORS[key]
            ).reshape(len(rows), n)
        else:
            result[key] = np.asarray(
                values, dtype=np.int64 if key.startswith("blocked_") else np.float64
            )
    result["unfilled_orders"] = [order.copy() for row in rows for order in row.unfilled_orders]
    return result


class StockLedgerRef:
    """独立逐日账本。第 0 行为初始快照，step 接受上期目标和本期行情。"""

    def __init__(
        self,
        init_close_price: np.ndarray,
        init_exec_price: np.ndarray,
        init_is_suspended: np.ndarray,
        init_cash: float = 10_000_000.0,
        lot_size: int = 100,
        t_plus_one: bool = True,
        allow_short: bool = False,
        commission_rate: float = 0.0001,
        min_commission: float = 5.0,
        stamp_duty_rate: float = 0.0005,
        transfer_fee_rate: float = 0.00001,
        slip_ticks: float = 1.0,
        tick_size: float = 0.01,
        slip_bps: float = 0.0,
        flat_fee_rate: float = 0.0,
        init_shares: np.ndarray | None = None,
        init_locked_shares: np.ndarray | None = None,
    ) -> None:
        if allow_short:
            raise ValueError("A 股融券做空回测暂未实现 (allow_short=False)")
        if not isinstance(lot_size, (int, np.integer)) or not 1 <= lot_size <= _I64_MAX:
            raise ValueError("lot_size 必须为正整数")
        if not _is_valid_price(init_cash):
            raise ValueError("init_cash 必须为正有限数")
        if not 0 <= flat_fee_rate < 1:
            raise ValueError("flat_fee_rate 必须位于 [0, 1)")
        costs = (
            commission_rate,
            min_commission,
            stamp_duty_rate,
            transfer_fee_rate,
            slip_ticks,
            tick_size,
            slip_bps,
        )
        if any(not math.isfinite(x) or x < 0 for x in costs):
            raise ValueError("费率和滑点参数必须为非负有限数")
        self._lot = int(lot_size)
        self._t1 = t_plus_one
        self._flat = float(flat_fee_rate)
        self._commission = float(commission_rate)
        self._minimum = float(min_commission)
        self._stamp = float(stamp_duty_rate)
        self._transfer = float(transfer_fee_rate)
        self._tick_slip = float(slip_ticks) * float(tick_size)
        self._bps_slip = float(slip_bps) / 10_000.0

        n = len(init_close_price)
        inputs = (
            init_close_price,
            init_exec_price,
            init_is_suspended,
            init_shares,
            init_locked_shares,
        )
        if any(np.shape(a) != (n,) for a in inputs if a is not None):
            raise ValueError("初始价格、停牌掩码与持仓长度必须一致")
        for a in (init_shares, init_locked_shares):
            if a is not None and any(not 0 <= x <= _I64_MAX or int(x) != x for x in a):
                raise ValueError("初始持仓必须为非负整数")
        shares = [0] * n if init_shares is None else list(map(int, init_shares))
        self._locked = [0] * n if init_locked_shares is None else list(map(int, init_locked_shares))
        if any(self._locked[i] > shares[i] for i in range(n)):
            raise ValueError("须满足 0 <= init_locked_shares <= init_shares")
        prices = [
            _valuation(
                float(init_close_price[i]),
                float(init_exec_price[i]),
                bool(init_is_suspended[i]),
                0.0,
            )
            for i in range(n)
        ]
        initial = _Row(0, float(init_cash), shares, prices)
        initial.mark()
        self._history = [initial]

    @property
    def day_index(self) -> int:
        return len(self._history) - 1

    @property
    def n_symbols(self) -> int:
        return len(self._locked)

    @property
    def equity(self) -> float:
        return self._history[-1].equity

    @property
    def cash(self) -> float:
        return self._history[-1].cash

    @property
    def shares(self) -> np.ndarray:
        return np.asarray(self._history[-1].shares, dtype=np.int64)

    @property
    def actual_weights(self) -> np.ndarray:
        return np.asarray(self._history[-1].actual_weights, dtype=np.float64)

    @property
    def valuation_prices(self) -> np.ndarray:
        return np.asarray(self._history[-1].valuation_prices, dtype=np.float64)

    def _costs(self, delta: int, price: float) -> tuple[float, float, float]:
        amount = abs(delta) * price
        slip = abs(delta) * self._tick_slip + amount * self._bps_slip
        if self._flat > 0:
            return amount * self._flat, 0.0, slip
        fee = max(amount * self._commission, self._minimum) + amount * self._transfer
        return fee, amount * self._stamp if delta < 0 else 0.0, slip

    def _order_delta(
        self,
        row: _Row,
        i: int,
        weight: float,
        price: float,
        can_buy: bool,
        can_sell: bool,
        suspended: bool,
        locked: int,
    ) -> int:
        shares = row.shares[i]
        if not math.isfinite(weight) or (weight <= 0 and not shares):
            return 0
        sellable = shares - locked if self._t1 else shares
        if suspended or not _is_valid_price(price):
            # 缺价意向只参考除权昨收，不能用当日收盘价。
            ref = price if _is_valid_price(price) else row.valuation_prices[i]
            change = -float(shares)
            if weight > 0:
                change = weight * self.equity / ref - shares if _is_valid_price(ref) else 0.0
            row.unfilled(
                i,
                "sell" if change < 0 else "buy",
                int(min(abs(change), _I64_MAX)),
                0,
                "suspended" if suspended else "invalid_price",
            )
            return 0
        if weight <= 0:
            if not can_sell:
                row.unfilled(i, "sell", shares, 0, "limit_down")
                return 0
            if sellable < shares:
                row.unfilled(i, "sell", shares, sellable, "t_plus_one")
            return -sellable

        change = weight * max(self.equity, 0.0) / price - shares
        qty = min(int(min(abs(change) / self._lot, _I64_MAX)) * self._lot, _I64_MAX)
        if not qty:
            if abs(change) >= 1:
                row.unfilled(
                    i, "buy" if change >= 0 else "sell", int(abs(change)), 0, "lot_rounding"
                )
            return 0
        if change >= 0:
            if can_buy:
                return qty
            row.unfilled(i, "buy", qty, 0, "limit_up")
            return 0
        capped = min(qty, sellable)
        if capped < qty:
            if can_sell:
                row.unfilled(i, "sell", qty, capped, "t_plus_one")
            else:
                row.unfilled(i, "sell", qty - capped, 0, "t_plus_one")
        if capped and not can_sell:
            row.unfilled(i, "sell", capped, 0, "limit_down")
            return 0
        return -capped

    def _constrain_cash(self, row: _Row, deltas: list[int], prices: list[float]) -> None:
        available = row.cash
        for i, delta in enumerate(deltas):
            if delta < 0:
                fee, tax, slip = self._costs(delta, prices[i])
                available += -delta * prices[i] - (fee + tax + slip)

        def buy_need() -> float:
            total = 0.0
            for i, delta in enumerate(deltas):
                if delta > 0:
                    fee, _, slip = self._costs(delta, prices[i])
                    total += delta * prices[i] + fee + slip
            return total

        cap = max(available, 0.0)
        need = buy_need()
        if need <= cap:
            return
        original = deltas.copy()
        scale = cap / need
        for i, delta in enumerate(original):
            if delta > 0:
                deltas[i] = min(math.floor(delta * scale / self._lot) * self._lot, _I64_MAX)
        # 最低佣金不会等比例下降，按标的顺序逐手回退。
        need = buy_need()
        while need > cap + 1e-9:
            for i, delta in enumerate(deltas):
                if delta >= self._lot:
                    deltas[i] -= self._lot
                    need = buy_need()
                    if need <= cap + 1e-9:
                        break
        for i, requested in enumerate(original):
            if requested > deltas[i]:
                row.unfilled(i, "buy", requested, deltas[i], "insufficient_cash")

    def step(
        self,
        target_weights: np.ndarray,
        exec_price: np.ndarray,
        close_price: np.ndarray,
        can_buy_mask: np.ndarray,
        can_sell_mask: np.ndarray,
        is_suspended: np.ndarray,
        split_ratio: np.ndarray | None = None,
        cash_dividend: np.ndarray | None = None,
        same_day: bool = False,
    ) -> dict[str, Any]:
        """校验盯市恒等式后提交快照。same_day 保留锁仓并锁定本次买入。"""
        n = self.n_symbols
        inputs = (
            target_weights,
            exec_price,
            close_price,
            can_buy_mask,
            can_sell_mask,
            is_suspended,
            split_ratio,
            cash_dividend,
        )
        if any(np.shape(a) != (n,) for a in inputs if a is not None):
            raise ValueError(f"单日权重、行情与掩码长度均须为 {n}")
        _validate_actions(split_ratio, cash_dividend)
        prev = self._history[-1]
        row = _Row(prev.day + 1, prev.cash, prev.shares.copy(), prev.valuation_prices.copy())
        locked = self._locked.copy()
        if split_ratio is not None or cash_dividend is not None:
            row.apply_actions(locked, split_ratio, cash_dividend)
        prices = list(map(float, exec_price))
        deltas = [
            self._order_delta(
                row,
                i,
                float(target_weights[i]),
                prices[i],
                bool(can_buy_mask[i]),
                bool(can_sell_mask[i]),
                bool(is_suspended[i]),
                locked[i],
            )
            for i in range(n)
        ]
        row.blocked_orders = row.blocked_t1 + row.blocked_susp + row.blocked_limit
        self._constrain_cash(row, deltas, prices)
        traded = 0.0
        for i, delta in enumerate(deltas):
            price = prices[i]
            ref = row.valuation_prices[i]
            mtm = _valuation(float(close_price[i]), price, bool(is_suspended[i]), ref)
            row.holding_pnl += row.shares[i] * (mtm - ref)
            if delta:
                fee, tax, slip = self._costs(delta, price)
                row.fee += fee
                row.tax += tax
                row.slippage += slip
                traded += abs(delta) * price
                row.cash -= delta * price + fee + tax + slip
                row.trading_pnl += delta * (mtm - price)
                row.shares[i] += delta
                if row.shares[i] > _I64_MAX:
                    raise ValueError(f"持仓股数溢出，标的 {i}")
            row.valuation_prices[i] = mtm
            locked[i] = min(locked[i] + max(delta, 0), row.shares[i]) if same_day else 0

        if row.cash < -1e-9:
            raise ValueError(f"成交后可用现金不足: {row.cash}")
        row.cash = max(row.cash, 0.0)
        row.mark()
        row.gross_pnl = row.holding_pnl + row.trading_pnl
        row.net_pnl = row.gross_pnl - row.fee - row.tax - row.slippage
        expected = prev.equity + row.net_pnl
        tol = 1e-6 + 1e-12 * max(abs(row.equity), abs(expected))
        if not math.isfinite(expected) or abs(row.equity - expected) > tol:
            raise ValueError(f"股票逐日盯市恒等式异常: {row.equity=}, {expected=}")
        base = max(prev.equity, 1.0)
        row.turnover = traded / base
        row.returns = row.net_pnl / base
        row.trading_timing_gap = row.trading_pnl / base
        self._locked = locked
        self._history.append(row)
        result = {item.name: getattr(row, item.name) for item in fields(row)}
        for key, dtype in _VECTORS.items():
            result[key] = np.asarray(result[key], dtype=dtype)
        result["unfilled_orders"] = [order.copy() for order in row.unfilled_orders]
        return result

    def finalize(self) -> dict[str, Any]:
        return _aggregate(self._history, self.n_symbols)


def run_stock_ledger_ref(
    target_weights: np.ndarray,
    exec_price: np.ndarray,
    close_price: np.ndarray,
    can_buy_mask: np.ndarray,
    can_sell_mask: np.ndarray,
    is_suspended: np.ndarray,
    *,
    init_cash: float = 10_000_000.0,
    lot_size: int = 100,
    t_plus_one: bool = True,
    allow_short: bool = False,
    commission_rate: float = 0.0001,
    min_commission: float = 5.0,
    stamp_duty_rate: float = 0.0005,
    transfer_fee_rate: float = 0.00001,
    slip_ticks: float = 1.0,
    tick_size: float = 0.01,
    slip_bps: float = 0.0,
    flat_fee_rate: float = 0.0,
    split_ratio: np.ndarray | None = None,
    cash_dividend: np.ndarray | None = None,
    init_shares: np.ndarray | None = None,
    init_locked_shares: np.ndarray | None = None,
) -> dict[str, Any]:
    """以 T 日目标驱动 T+1 执行，首日只记录初始持仓和估值。"""
    t, n = target_weights.shape
    matrices = (
        exec_price,
        close_price,
        can_buy_mask,
        can_sell_mask,
        is_suspended,
        split_ratio,
        cash_dividend,
    )
    if any(a.shape != (t, n) for a in matrices if a is not None):
        raise ValueError("所有行情与掩码矩阵维度必须完全一致 (T, N)")
    if t:
        _validate_actions(
            None if split_ratio is None else split_ratio[0],
            None if cash_dividend is None else cash_dividend[0],
        )
    ledger = StockLedgerRef(
        close_price[0] if t else np.zeros(n),
        exec_price[0] if t else np.zeros(n),
        is_suspended[0] if t else np.zeros(n, dtype=bool),
        init_cash=init_cash,
        lot_size=lot_size,
        t_plus_one=t_plus_one,
        allow_short=allow_short,
        commission_rate=commission_rate,
        min_commission=min_commission,
        stamp_duty_rate=stamp_duty_rate,
        transfer_fee_rate=transfer_fee_rate,
        slip_ticks=slip_ticks,
        tick_size=tick_size,
        slip_bps=slip_bps,
        flat_fee_rate=flat_fee_rate,
        init_shares=init_shares,
        init_locked_shares=init_locked_shares,
    )
    if not t:
        return _aggregate([], n)
    for d in range(1, t):
        ledger.step(
            target_weights[d - 1],
            exec_price[d],
            close_price[d],
            can_buy_mask[d],
            can_sell_mask[d],
            is_suspended[d],
            split_ratio=None if split_ratio is None else split_ratio[d],
            cash_dividend=None if cash_dividend is None else cash_dividend[d],
        )
    return ledger.finalize()
