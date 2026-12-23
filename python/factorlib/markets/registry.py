"""市场 Profile 注册中心 (markets/registry.py)。"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import MappingProxyType
from typing import Any

from factorlib.core.config import load_gp_config, load_ml_config
from factorlib.core.errors import ConfigError
from factorlib.markets.profile import MarketProfile


def _builtin_profiles() -> dict[str, Callable[[], MarketProfile]]:
    def _make_futures() -> MarketProfile:
        from factorlib.markets.futures.profile import FuturesProfile

        return FuturesProfile()

    def _make_stocks() -> MarketProfile:
        from factorlib.markets.stocks.profile import StocksProfile

        return StocksProfile()

    return {"futures": _make_futures, "stocks": _make_stocks}


_profiles = _builtin_profiles()
_BUILTIN_NAMES = frozenset(_profiles)
PROFILES = MappingProxyType(_profiles)


def register_profile(name: str, factory: Callable[[], MarketProfile]) -> None:
    """注册市场 Profile 工厂函数。"""
    key = str(name).strip().lower()
    if not key:
        raise ValueError("market profile name 不能为空")
    if key in _BUILTIN_NAMES:
        raise ValueError(f"禁止覆盖内置市场 Profile: {key!r}")
    _profiles[key] = factory


def get_profile(name: str = "futures") -> MarketProfile:
    """按市场名称获取对应 `MarketProfile` 实例。"""
    key = str(name).strip().lower()
    if key not in PROFILES:
        raise KeyError(f"未知的市场 Profile: {name!r}，已注册市场: {sorted(PROFILES.keys())}")
    return PROFILES[key]()


def list_profiles() -> list[str]:
    """返回所有已注册市场名称列表。"""
    return sorted(PROFILES.keys())


def validate_profile_configs(market: str, config_dir: Path | None = None) -> dict[str, Any]:
    """按市场 profile 校验整套配置文件（data / universe / fees / backtest / gp / ml）。"""
    from factorlib.markets.futures import config as futures_config

    m = str(market).strip().lower()
    cfg_root = Path(config_dir) if config_dir is not None else Path("configs") / m
    if m == "futures":
        return {
            "data": futures_config.load_data_config(cfg_root / "data.yaml"),
            "universe": futures_config.load_universe_config(cfg_root / "universe.yaml"),
            "backtest": futures_config.load_backtest_config(cfg_root / "backtest.yaml"),
            "gp": load_gp_config(cfg_root / "gp_default.yaml"),
            "ml": load_ml_config(cfg_root / "ml_default.yaml"),
        }
    if m == "stocks":
        from factorlib.markets.stocks.config import (
            load_stock_backtest_config,
            load_stock_data_config,
            load_stock_datasets_config,
            load_stock_fees_config,
        )

        _, datasets_map = load_stock_datasets_config(cfg_root / "data.yaml")
        return {
            "data": load_stock_data_config(cfg_root / "data.yaml"),
            "datasets": datasets_map,
            "universe": futures_config.load_universe_config(cfg_root / "universe.yaml"),
            "fees": load_stock_fees_config(cfg_root / "fees.yaml"),
            "backtest": load_stock_backtest_config(cfg_root / "backtest.yaml"),
            "gp": load_gp_config(cfg_root / "gp_default.yaml"),
            "ml": load_ml_config(cfg_root / "ml_default.yaml"),
        }
    raise ConfigError(f"不支持的市场配置校验: {market!r}")
