"""基于历史 SIZE 收益的动态风控。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import DynamicRiskGuardConfig, SignalShaperConfig

_EPS = 1e-12


def _trailing_sum(values: np.ndarray, window: int) -> np.ndarray:
    """严格因果的尾部滚动求和（第 t 行为 ``values[max(0, t-window+1) : t+1]`` 之和）。"""
    n = values.size
    csum = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(values, dtype=np.float64)))
    idx = np.arange(n)
    lo = np.maximum(0, idx - int(window) + 1)
    return csum[idx + 1] - csum[lo]


def _trailing_zscore(values: np.ndarray, window: int, *, min_obs: int = 20) -> np.ndarray:
    """严格因果的滚动 Z-Score：仅使用 ``t`` 之前（不含 ``t``）的 ``window`` 个观测。"""
    n = values.size
    out = np.zeros(n, dtype=np.float64)
    c1 = np.concatenate((np.zeros(1, dtype=np.float64), np.cumsum(values, dtype=np.float64)))
    c2 = np.concatenate(
        (np.zeros(1, dtype=np.float64), np.cumsum(values * values, dtype=np.float64))
    )
    for t in range(n):
        hi = t
        lo = max(0, t - int(window))
        count = hi - lo
        if count < int(min_obs):
            continue
        mean = (c1[hi] - c1[lo]) / float(count)
        var = (c2[hi] - c2[lo]) / float(count) - mean * mean
        std = float(np.sqrt(max(var, 0.0)))
        if std <= 1e-12:
            continue
        out[t] = (float(values[t]) - mean) / std
    return out


@dataclass(frozen=True)
class RiskGuardState:
    """逐日风控体制状态（长度均为交易日数 ``T``）。

    Attributes
    ----------
    active:
        是否处于防守体制。
    stress_score:
        压力分数（正值表示承压；取负向 Z-Score 与累计跌幅比例的较大者）。
    vol_weight_scale:
        低波倾斜权重乘子（防守期 ``vol_multiplier``，否则 1.0）。
    power_scale:
        头部幂次乘子（防守期 ``power_scale``，否则 1.0）。
    size_tilt:
        希望注入的大市值正向倾斜强度（防守期 ``size_tilt``，否则 0.0）。
    """

    active: np.ndarray
    stress_score: np.ndarray
    vol_weight_scale: np.ndarray
    power_scale: np.ndarray
    size_tilt: np.ndarray

    def __post_init__(self) -> None:
        active = np.asarray(self.active, dtype=bool).ravel()
        stress = np.asarray(self.stress_score, dtype=np.float64).ravel()
        vol_scale = np.asarray(self.vol_weight_scale, dtype=np.float64).ravel()
        power_scale = np.asarray(self.power_scale, dtype=np.float64).ravel()
        tilt = np.asarray(self.size_tilt, dtype=np.float64).ravel()
        lengths = {active.size, stress.size, vol_scale.size, power_scale.size, tilt.size}
        if len(lengths) != 1:
            raise ValueError(f"RiskGuardState 各字段长度必须一致, 实际 {sorted(lengths)}")
        object.__setattr__(self, "active", active)
        object.__setattr__(self, "stress_score", stress)
        object.__setattr__(self, "vol_weight_scale", vol_scale)
        object.__setattr__(self, "power_scale", power_scale)
        object.__setattr__(self, "size_tilt", tilt)


class DynamicRiskGuard:
    """动态风控守卫：识别微盘流动性危机并给出当日塑形参数修正。

    判定逻辑（第 ``t`` 日严格只用 ``<= t`` 的数据）：

    - ``cum10_t``：SIZE 因子日收益的 ``lookback_days`` 日累计收益；
    - ``z_t``：``cum10`` 相对「此前 252 个交易日」样本的滚动 Z-Score（不含当日）；
    - ``cum10_t <= cumret_threshold`` 或 ``z_t <= -stress_z_threshold`` 时进入防守体制。
    """

    def __init__(
        self,
        cfg: DynamicRiskGuardConfig | None = None,
        *,
        factor_names: Sequence[str] | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else DynamicRiskGuardConfig()
        self.factor_names = tuple(str(n) for n in factor_names) if factor_names else ()

    def reset(self) -> None:
        """守卫按传入的历史序列计算，无跨次缓存。"""

    def assess(
        self,
        factor_returns: np.ndarray,
        dates: Sequence[Any] | None = None,
        *,
        factor_names: Sequence[str] | None = None,
    ) -> RiskGuardState:
        """评估 ``(T, K)`` Barra 因子日收益矩阵的逐日风控体制状态。

        ``SIZE`` 列按名字定位（大小写不敏感）；无法定位（缺失因子名）时
        ``active`` 全为 ``False``，即不触发防守体制。
        """
        fr = np.asarray(factor_returns, dtype=np.float64)
        if fr.ndim != 2:
            raise ValueError(f"factor_returns 必须为 (T, K) 二维矩阵, 实际 {fr.shape}")
        n_days, n_factors = fr.shape
        if dates is not None and len(dates) != n_days:
            raise ValueError(f"dates 长度 {len(dates)} 与 factor_returns 行数 {n_days} 不一致")
        names = tuple(
            str(n) for n in (factor_names if factor_names is not None else self.factor_names)
        )
        if len(names) != n_factors:
            names = ()

        size_idx: int | None = None
        for pos, name in enumerate(names):
            if name.strip().upper() == "SIZE":
                size_idx = pos
                break

        if not self.cfg.enabled or size_idx is None:
            return RiskGuardState(
                active=np.zeros(n_days, dtype=bool),
                stress_score=np.zeros(n_days, dtype=np.float64),
                vol_weight_scale=np.ones(n_days, dtype=np.float64),
                power_scale=np.ones(n_days, dtype=np.float64),
                size_tilt=np.zeros(n_days, dtype=np.float64),
            )

        size_ret = np.where(np.isfinite(fr[:, size_idx]), fr[:, size_idx], 0.0)
        cum_ret = _trailing_sum(size_ret, int(self.cfg.lookback_days))
        zscore = _trailing_zscore(cum_ret, int(self.cfg.zscore_window))
        threshold = float(self.cfg.cumret_threshold)
        stress_floor = max(abs(threshold), _EPS)
        active = (cum_ret <= threshold) | (zscore <= -abs(float(self.cfg.stress_z_threshold)))
        drop_score = np.where(cum_ret < 0.0, -cum_ret / stress_floor, 0.0)
        stress_score = np.maximum(-zscore, drop_score)
        return RiskGuardState(
            active=active,
            stress_score=stress_score,
            vol_weight_scale=np.where(active, float(self.cfg.vol_multiplier), 1.0),
            power_scale=np.where(active, float(self.cfg.power_scale), 1.0),
            size_tilt=np.where(active, float(self.cfg.size_tilt), 0.0),
        )

    def apply(
        self,
        state: RiskGuardState,
        t: int,
        shaper_cfg: SignalShaperConfig,
    ) -> tuple[float, float, float]:
        """返回第 ``t`` 日调整后的 ``(vol_weight, power, size_tilt)`` 三元组。

        不修改传入的 ``shaper_cfg``（frozen dataclass），返回值为新标量。
        """
        if not isinstance(state, RiskGuardState):
            raise TypeError(f"state 必须为 RiskGuardState, 实际 {type(state).__name__}")
        idx = int(t)
        if idx < 0 or idx >= state.active.size:
            raise ValueError(f"t={t} 超出 RiskGuardState 长度 {state.active.size}")
        vol_weight = float(shaper_cfg.vol_weight) * float(state.vol_weight_scale[idx])
        power = float(shaper_cfg.power) * float(state.power_scale[idx])
        return vol_weight, power, float(state.size_tilt[idx])
