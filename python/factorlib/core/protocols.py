"""核心层消费的最小结构协议。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

    from factorlib.core.backtest import BacktestResult
    from factorlib.core.panel import Panel


@runtime_checkable
class PanelMarketProtocol(Protocol):
    @property
    def meta(self) -> Mapping[str, object]: ...


@runtime_checkable
class BacktesterProtocol(Protocol):
    def run(
        self, panel: Panel, weights: np.ndarray, config: Any | None = None, **kwargs: Any
    ) -> BacktestResult: ...


class BacktestProfileProtocol(Protocol):
    name: str

    def backtester(self) -> BacktesterProtocol: ...


def resolve_panel_market(panel: PanelMarketProtocol, default: str = "futures") -> str:
    """只读取市场标识，不加载市场实现。"""
    meta = getattr(panel, "meta", None)
    market = meta.get("market") if isinstance(meta, Mapping) else None
    if isinstance(market, str) and market.strip():
        return market.strip().lower()
    return default


def require_profile[T](profile: T | None) -> T:
    if profile is None:
        raise ValueError("此操作依赖市场实现，请显式传入 profile")
    return profile
