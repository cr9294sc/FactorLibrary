"""股票单期优化配置与嵌套参数校验。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Self

import numpy as np

from factorlib.core.errors import ConfigError
from factorlib.core.optimizer_base import BaseSignalShaperConfig
from factorlib.markets.stocks.config import (
    STOCK_GUARD_NAMES,
    STOCK_OPTIMIZER_SECTIONS,
    STOCK_STYLE_FACTORS,
)


@dataclass(frozen=True)
class SignalShaperConfig(BaseSignalShaperConfig):
    """股票信号塑形配置，拒绝未声明的字段。"""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> Self:
        return _parse_layer(cls, raw, ("signal_shaper", "shaper"))


@dataclass(frozen=True)
class DynamicRiskGuardConfig:
    """动态风控守卫配置。

    Attributes
    ----------
    enabled:
        是否启用风控守卫（关闭时全部交易日视为常态体制）。
    lookback_days:
        SIZE 累计收益的回看窗口（交易日，默认 10）。
    stress_z_threshold:
        滚动 Z-Score 冲击触发阈值（取负向：``z <= -threshold``）。
    cumret_threshold:
        SIZE 累计收益触发阈值（默认 -3%）。
    vol_multiplier:
        防守体制下低波倾斜权重的放大倍数。
    power_scale:
        防守体制下头部幂次的收缩倍数（``>= 0``）。
    size_tilt:
        防守体制下注入的大市值正向倾斜强度。
    zscore_window:
        Z-Score 的滚动窗口（默认 252 个交易日，仅使用历史样本）。
    """

    enabled: bool = True
    lookback_days: int = 10
    stress_z_threshold: float = 1.5
    cumret_threshold: float = -0.03
    vol_multiplier: float = 1.8
    power_scale: float = 0.85
    size_tilt: float = 0.15
    zscore_window: int = 252

    def __post_init__(self) -> None:
        if int(self.lookback_days) < 1:
            raise ValueError(f"risk_guard.lookback_days 必须 >= 1, 实际 {self.lookback_days}")
        if int(self.zscore_window) < 2:
            raise ValueError(f"risk_guard.zscore_window 必须 >= 2, 实际 {self.zscore_window}")
        if float(self.stress_z_threshold) <= 0.0:
            raise ValueError(
                f"risk_guard.stress_z_threshold 必须 > 0, 实际 {self.stress_z_threshold}"
            )
        if float(self.cumret_threshold) > 0.0:
            raise ValueError(f"risk_guard.cumret_threshold 必须 <= 0, 实际 {self.cumret_threshold}")
        if float(self.vol_multiplier) <= 0.0:
            raise ValueError(f"risk_guard.vol_multiplier 必须 > 0, 实际 {self.vol_multiplier}")
        if float(self.power_scale) < 0.0:
            raise ValueError(f"risk_guard.power_scale 必须 >= 0, 实际 {self.power_scale}")
        if float(self.size_tilt) < 0.0:
            raise ValueError(f"risk_guard.size_tilt 必须 >= 0, 实际 {self.size_tilt}")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> DynamicRiskGuardConfig:
        return _parse_layer(cls, raw, ("risk_guard", "riskguard", "guard", "adaptive_stress_guard"))


@dataclass(frozen=True)
class ConvexOptimizerConfig:
    """单期多因子 QP 求解配置。"""

    barra_config: str | None = None
    benchmark_weights_path: str | None = None
    benchmark_weight_mode: str = "mkt_cap_proxy"
    proxy_rank_range: tuple[int, int] | None = (301, 800)
    alpha_scale: float = 1.0
    risk_aversion: float = 2.5
    trade_penalty_scale: float = 1.0
    include_specific_risk: bool = True
    cash_buffer_max: float = 0.02
    max_single_weight: float = 0.03
    max_active_weight: float = 0.015
    max_daily_turnover: float = 0.15
    style_deviation_default: float = 0.25
    style_deviation_overrides: dict[str, float] = field(
        default_factory=lambda: {"SIZE": 0.15, "BETA": 0.20}
    )
    industry_deviation: float = 0.02
    respect_t_close_suspend: bool = True
    persistence: float = 0.35
    buy_hurdle: bool = True
    hurdle_penalty: float = 0.45
    asymmetric_trade_penalty: tuple[float, float] = (1.00, 0.45)
    hysteresis_band: float = 0.0
    solver_priority: tuple[str, ...] = ("MOSEK", "CLARABEL", "OSQP")
    mosek_license_file: str | None = None
    mosek_num_threads: int = 1
    slack_penalty: float = 1000.0
    allow_slack_fallback: bool = True
    max_iterations: int = 200

    def __post_init__(self) -> None:
        if self.benchmark_weight_mode not in ("constituent", "mkt_cap_proxy", "absolute_neutral"):
            raise ValueError(
                "optimizer.benchmark_weight_mode 必须为 'constituent' / 'mkt_cap_proxy' / "
                f"'absolute_neutral', 实际 {self.benchmark_weight_mode!r}"
            )
        if self.proxy_rank_range is not None:
            if len(self.proxy_rank_range) != 2:
                raise ValueError("optimizer.proxy_rank_range 必须为二元组或 None")
            lo, hi = int(self.proxy_rank_range[0]), int(self.proxy_rank_range[1])
            if lo < 1 or hi < lo:
                raise ValueError(f"optimizer.proxy_rank_range 非法: {self.proxy_rank_range!r}")
            object.__setattr__(self, "proxy_rank_range", (lo, hi))
        if float(self.alpha_scale) < 0.0:
            raise ValueError(f"optimizer.alpha_scale 必须 >= 0, 实际 {self.alpha_scale}")
        if not np.isfinite(self.risk_aversion) or self.risk_aversion < 0.0:
            raise ValueError("optimizer.risk_aversion 必须为非负有限数")
        if (
            type(self.trade_penalty_scale) not in (float, int)
            or not np.isfinite(self.trade_penalty_scale)
            or self.trade_penalty_scale < 0
        ):
            raise ConfigError("optimizer.trade_penalty_scale 必须为非负有限数")
        if not (0.0 <= float(self.cash_buffer_max) < 1.0):
            raise ValueError(
                f"optimizer.cash_buffer_max 必须在 [0, 1) 之间, 实际 {self.cash_buffer_max}"
            )
        if not (0.0 < float(self.max_single_weight) <= 1.0):
            raise ValueError(
                f"optimizer.max_single_weight 必须在 (0, 1] 之间, 实际 {self.max_single_weight}"
            )
        if float(self.max_active_weight) < 0.0:
            raise ValueError(
                f"optimizer.max_active_weight 必须 >= 0, 实际 {self.max_active_weight}"
            )
        if float(self.max_daily_turnover) <= 0.0:
            raise ValueError(
                f"optimizer.max_daily_turnover 必须 > 0, 实际 {self.max_daily_turnover}"
            )
        if float(self.style_deviation_default) < 0.0:
            raise ValueError("optimizer.style_deviation_default 必须 >= 0")
        if float(self.industry_deviation) < 0.0:
            raise ValueError("optimizer.industry_deviation 必须 >= 0")
        if not (0.0 <= float(self.persistence) < 1.0):
            raise ValueError(f"optimizer.persistence 必须在 [0, 1) 之间, 实际 {self.persistence}")
        if float(self.hurdle_penalty) < 0.0:
            raise ValueError(f"optimizer.hurdle_penalty 必须 >= 0, 实际 {self.hurdle_penalty}")
        trade_pen = tuple(self.asymmetric_trade_penalty)
        if len(trade_pen) != 2:
            raise ValueError("optimizer.asymmetric_trade_penalty 必须为二元组 (buy, sell)")
        if any(
            type(value) not in (float, int) or not np.isfinite(value) or value < 0
            for value in trade_pen
        ):
            raise ValueError("optimizer.asymmetric_trade_penalty 两个分量都必须 >= 0")
        if float(self.hysteresis_band) < 0.0:
            raise ValueError(f"optimizer.hysteresis_band 必须 >= 0, 实际 {self.hysteresis_band}")
        object.__setattr__(
            self, "asymmetric_trade_penalty", (float(trade_pen[0]), float(trade_pen[1]))
        )
        overrides = {str(k).upper(): float(v) for k, v in self.style_deviation_overrides.items()}
        if any(v < 0.0 for v in overrides.values()):
            raise ValueError("optimizer.style_deviation_overrides 的取值必须 >= 0")
        object.__setattr__(self, "style_deviation_overrides", overrides)
        solvers = tuple(str(s).strip().upper() for s in self.solver_priority if str(s).strip())
        if not solvers:
            raise ValueError("optimizer.solver_priority 不能为空")
        object.__setattr__(self, "solver_priority", solvers)
        for key in ("barra_config", "benchmark_weights_path", "mosek_license_file"):
            path = getattr(self, key)
            if path is not None and (not isinstance(path, str) or not path.strip()):
                raise ConfigError(f"optimizer.{key} 必须为非空路径或 None")
        if type(self.mosek_num_threads) is not int or self.mosek_num_threads < 1:
            raise ConfigError("optimizer.mosek_num_threads 必须为正整数")
        if float(self.slack_penalty) <= 0.0:
            raise ValueError(f"optimizer.slack_penalty 必须 > 0, 实际 {self.slack_penalty}")
        if int(self.max_iterations) < 1:
            raise ValueError(f"optimizer.max_iterations 必须 >= 1, 实际 {self.max_iterations}")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> ConvexOptimizerConfig:
        try:
            return cls(**_optimizer_kwargs(raw, layers=False))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ConfigError(f"optimizer 配置非法: {exc}") from exc


@dataclass(frozen=True)
class BarraOptimizerConfig(ConvexOptimizerConfig):
    """Barra 组合优化器总配置（在求解配置之上叠加塑形与风控配置）。"""

    shaper: SignalShaperConfig = field(default_factory=SignalShaperConfig)
    risk_guard: DynamicRiskGuardConfig = field(default_factory=DynamicRiskGuardConfig)
    seq_shape: bool = True

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> BarraOptimizerConfig:
        try:
            return cls(**_optimizer_kwargs(raw, layers=True))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ConfigError(f"optimizer 配置非法: {exc}") from exc


def _checked_mapping(raw: Any, allowed: set[str], section: str) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{section} 必须为映射")
    for name in raw:
        if name not in allowed:
            raise ConfigError(f"未知配置项 {section}.{name}")
    return dict(raw)


def _validate_types(data: Mapping[str, Any], defaults: Any) -> None:
    for key, value in data.items():
        default = getattr(defaults, key)
        if isinstance(default, (bool, int)) and type(value) is not type(default):
            raise ConfigError(f"optimizer.{key} 必须为 {type(default).__name__}")
        if isinstance(default, float) and (
            type(value) not in (int, float) or not np.isfinite(value)
        ):
            raise ConfigError(f"optimizer.{key} 必须为有限数值")


def _parse_layer(cls: type, raw: Mapping[str, Any] | None, aliases: tuple[str, ...]) -> Any:
    data = {} if raw is None else raw
    if isinstance(data, Mapping) and len(data) == 1 and next(iter(data)) in aliases:
        data = next(iter(data.values()))
    values = _checked_mapping(data, {f.name for f in fields(cls)}, aliases[0])
    _validate_types(values, cls())
    try:
        return cls(**values)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError(f"{aliases[0]} 配置非法: {exc}") from exc


def _optimizer_kwargs(raw: Mapping[str, Any] | None, *, layers: bool) -> dict[str, Any]:
    """嵌套 YAML 与 Python 平铺参数共用校验，禁止同一参数从两个位置注入。"""
    allowed = {f.name for f in fields(ConvexOptimizerConfig)}
    if layers:
        allowed.update(("shaper", "guard", "risk_guard", "seq_shape"))
    data = _checked_mapping(
        {} if raw is None else raw, allowed | STOCK_OPTIMIZER_SECTIONS.keys(), "optimizer"
    )
    for section, keys in STOCK_OPTIMIZER_SECTIONS.items():
        values = _checked_mapping(data.pop(section, {}), keys, f"optimizer.{section}")
        for name, value in values.items():
            key = "solver_priority" if name == "priority" else name
            if key in data:
                raise ConfigError(f"optimizer.{key} 重复配置")
            data[key] = value

    if "guard" in data:
        if "risk_guard" in data:
            raise ConfigError("optimizer.guard 与 risk_guard 重复配置")
        guard = _checked_mapping(data.pop("guard"), set(STOCK_GUARD_NAMES), "optimizer.guard")
        data["risk_guard"] = {STOCK_GUARD_NAMES[k]: v for k, v in guard.items()}

    penalty = data.get("asymmetric_trade_penalty")
    if isinstance(penalty, Mapping):
        if set(penalty) != {"buy", "sell"}:
            raise ConfigError("optimizer.asymmetric_trade_penalty 必须且只能包含 buy 和 sell")
        data["asymmetric_trade_penalty"] = (penalty["buy"], penalty["sell"])
    if "style_deviation_overrides" in data:
        overrides = data["style_deviation_overrides"]
        if not isinstance(overrides, Mapping) or any(
            str(k).upper() not in STOCK_STYLE_FACTORS
            or type(v) not in (float, int)
            or not np.isfinite(v)
            for k, v in overrides.items()
        ):
            raise ConfigError("optimizer.style_deviation_overrides 必须为有效风格到有限数值的映射")
    for name in ("solver_priority", "asymmetric_trade_penalty", "proxy_rank_range"):
        if name not in data or (name == "proxy_rank_range" and data[name] is None):
            continue
        if not isinstance(data[name], (list, tuple)):
            raise ConfigError(f"optimizer.{name} 必须为序列")
    if any(not isinstance(v, str) or not v.strip() for v in data.get("solver_priority", ())):
        raise ConfigError("optimizer.solver_priority 必须包含有效名称")
    _validate_types(data, BarraOptimizerConfig() if layers else ConvexOptimizerConfig())
    for name, cls in (("shaper", SignalShaperConfig), ("risk_guard", DynamicRiskGuardConfig)):
        if name in data:
            section = _checked_mapping(
                data[name], {f.name for f in fields(cls)}, f"optimizer.{name}"
            )
            _validate_types(section, cls())
            data[name] = cls(**section)
    return data
