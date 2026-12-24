"""目标持仓价格漂移与账本实际持仓换算。"""

import numpy as np

from factorlib.core.optimizer_base import PositionDriftBase, drift_positions


def realized_weights_from_ledger(
    shares: np.ndarray, valuation_prices: np.ndarray, equity: float
) -> np.ndarray:
    """按账户总权益估值，保留实际现金占比。"""
    quantities = np.asarray(shares, dtype=np.float64)
    prices = np.asarray(valuation_prices, dtype=np.float64)
    if quantities.ndim != 1 or quantities.shape != prices.shape:
        raise ValueError("shares 与 valuation_prices 必须为等长一维数组")
    if not np.isfinite(equity) or equity <= 0:
        raise ValueError("equity 必须为有限正数")
    if not np.all(np.isfinite(quantities)) or np.any(quantities < 0):
        raise ValueError("shares 必须为非负有限数")
    if not np.all(np.isfinite(prices)) or np.any(prices < 0):
        raise ValueError("valuation_prices 必须为非负有限数")
    return quantities * prices / equity


class PositionDriftTracker(PositionDriftBase):
    """A 股逐日仅多头持仓漂移追踪器（复用 ``PositionDriftBase``）。"""

    def __init__(self, *, reserve_cash: float = 1.0) -> None:
        super().__init__(reserve_cash=reserve_cash, long_only=True)

    def update_realized_weights(self, actual_weights: np.ndarray) -> np.ndarray:
        """记录收盘实际权重，保留未投资现金及价格漂移。"""
        weights = np.asarray(actual_weights, dtype=np.float64)
        if weights.ndim != 1 or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("actual_weights 必须为非负有限的一维数组")
        self._last_hold = weights.copy()
        return self._last_hold.copy()

    def update_from_ledger(
        self, shares: np.ndarray, valuation_prices: np.ndarray, equity: float
    ) -> np.ndarray:
        """用实际持仓替换代理持仓，不调整现金比例。"""
        return self.update_realized_weights(
            realized_weights_from_ledger(shares, valuation_prices, equity)
        )


__all__ = ["PositionDriftTracker", "drift_positions", "realized_weights_from_ledger"]
