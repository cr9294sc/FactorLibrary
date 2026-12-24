"""期货四模式组合优化器与严格因果 StrategyBase 沙箱 (markets/futures/optimizer.py)。

支持四类期货组合构建模式，兼容 CS（截面多空市场中性）与 TS（无方向限制时序 CTA）：
1. ``rule``：增强规则模式（波动率倒数平价 + Ledoit-Wolf 目标波动率 + 单品种/总杠杆/保证金预算上限 + 换手缓冲）；
2. ``lp``：纯线性规划与双期 Horizon LP（支持非对称买卖惩罚、多空杠杆与保证金预算约束）；
3. ``qp``：14 因子结构化风险模型 QP/SOCP（6 风格 + 7 板块 + 净敞口 + 保证金约束，MOSEK/CLARABEL/OSQP 三级容错）；
4. ``custom``：自定义 ``StrategyBase`` Python 策略沙箱，逐日仅暴露 ``<= t`` 因果切片。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, cast

import numpy as np

from factorlib.core.optimizer_base import (
    BaseSignalShaper,
    BaseSignalShaperConfig,
    CvxpySolverRunner,
    PositionDriftBase,
    StrategyBase,
    _coerce_like,
    load_strategy_class_from_code,
    soft_industry_neutralize,
)
from factorlib.core.panel import Panel
from factorlib.core.portfolio import apply_turnover_buffer
from factorlib.markets.futures.adapter import FuturesMarketAdapter
from factorlib.markets.futures.portfolio import _estimate_shrinkage_covariance
from factorlib.markets.futures.risk_model import (
    FUTURES_SECTOR_NAMES,
    FUTURES_STYLE_FACTORS,
    FuturesRiskModel,
    compute_chained_daily_returns,
    resolve_panel_sector_names,
)

try:  # pragma: no cover
    import cvxpy as cp
except ImportError:  # pragma: no cover
    cp = None  # type: ignore[assignment]

try:  # pragma: no cover
    import pandas as _real_pd  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _real_pd = None


def _clip_futures_weights(
    w: np.ndarray,
    *,
    max_single_weight: float,
    max_gross_leverage: float,
    margin_rates: np.ndarray | None = None,
    margin_safety_multiplier: float = 1.1,
    max_margin_ratio: float | None = None,
    tradable: np.ndarray | None = None,
) -> np.ndarray:
    """将有符号权重投影至单品种上限、总杠杆与保证金预算可行域。"""
    out = np.nan_to_num(
        np.asarray(w, dtype=np.float64).ravel(), nan=0.0, posinf=0.0, neginf=0.0
    ).copy()
    if tradable is not None:
        out = np.where(np.asarray(tradable, dtype=bool), out, 0.0)
    if max_single_weight > 0.0:
        out = np.clip(out, -float(max_single_weight), float(max_single_weight))

    gross = float(np.sum(np.abs(out)))
    if gross > float(max_gross_leverage) > 0.0:
        out *= float(max_gross_leverage) / gross

    if margin_rates is not None and max_margin_ratio is not None and max_margin_ratio > 0.0:
        m_req = float(
            np.sum(
                np.abs(out)
                * np.maximum(np.asarray(margin_rates, dtype=np.float64), 0.0)
                * float(margin_safety_multiplier)
            )
        )
        if m_req > float(max_margin_ratio) > 0.0:
            out *= float(max_margin_ratio) / m_req
    return np.ascontiguousarray(out, dtype=np.float64)


@dataclass(frozen=True)
class FuturesOptimizerConfig:
    """期货四模式组合优化器配置。"""

    mode: str = "rule"  # rule | lp | qp | custom
    strategy_style: str = "cs"  # cs | ts
    target_volatility: float = 0.12
    vol_lookback: int = 20
    cov_shrink_lookback: int = 120
    max_single_weight: float = 0.12
    max_gross_leverage: float = 2.0
    max_margin_ratio: float = 0.50
    margin_safety_multiplier: float = 1.1
    rebalance_buffer: float = 0.0
    sector_neutral_rule: bool = False
    net_exposure_min: float = -0.05
    net_exposure_max: float = 0.05
    max_daily_turnover: float = 1.0
    min_exec_volume_20d_rate: float = 0.0
    min_lot_capital: float = 0.0

    # 信号塑形
    enable_shaper: bool = False
    shaper: BaseSignalShaperConfig = field(
        default_factory=lambda: BaseSignalShaperConfig(
            ind_neutral_weight=0.0,
            vol_weight=0.0,
            power=1.0,
            memory=0.0,
        )
    )

    # LP / QP 惩罚与扩展
    risk_aversion: float = 1.0
    alpha_scale: float = 1.0
    turnover_penalty: float = 0.002
    buy_penalty: float = 1.0
    sell_penalty: float = 1.0
    horizon_enabled: bool = False
    horizon_persistence: float = 0.35
    horizon_discount: float = 0.80
    hysteresis_band: float = 0.0

    style_bounds: dict[str, float] = field(default_factory=dict)
    sector_bounds: dict[str, float] = field(default_factory=dict)
    solver_priority: tuple[str, ...] = ("MOSEK", "CLARABEL", "OSQP", "SCS")
    max_iterations: int = 5000
    mosek_license_file: Path | None = None

    # Custom StrategyBase 模式
    custom_code: str = ""
    custom_strategy_class: str | None = None
    custom_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        m = str(self.mode or "rule").strip().lower()
        if m not in ("rule", "lp", "qp", "custom"):
            raise ValueError(f"mode 必须为 rule/lp/qp/custom 之一, 实际 {self.mode!r}")
        object.__setattr__(self, "mode", m)

        s = str(self.strategy_style or "cs").strip().lower()
        if s not in ("cs", "ts"):
            raise ValueError(f"strategy_style 必须为 cs 或 ts, 实际 {self.strategy_style!r}")
        object.__setattr__(self, "strategy_style", s)

        if float(self.max_single_weight) <= 0.0:
            raise ValueError(f"max_single_weight 必须 > 0, 实际 {self.max_single_weight}")
        if float(self.max_gross_leverage) <= 0.0:
            raise ValueError(f"max_gross_leverage 必须 > 0, 实际 {self.max_gross_leverage}")
        if not (0.0 < float(self.max_margin_ratio) <= 1.0):
            raise ValueError(f"max_margin_ratio 必须在 (0, 1] 之间, 实际 {self.max_margin_ratio}")
        if float(self.net_exposure_min) > float(self.net_exposure_max):
            raise ValueError(
                f"net_exposure_min ({self.net_exposure_min}) 不得大于 net_exposure_max ({self.net_exposure_max})"
            )

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> FuturesOptimizerConfig:
        data = dict(raw or {})
        base = cls()
        kwargs: dict[str, Any] = {}
        shaper_raw = data.get("shaper")
        if isinstance(shaper_raw, Mapping):
            kwargs["shaper"] = BaseSignalShaperConfig.from_dict(shaper_raw)
        for f in fields(cls):
            name = f.name
            if name in (
                "shaper",
                "style_bounds",
                "sector_bounds",
                "custom_config",
                "mosek_license_file",
            ):
                continue
            if name in data and data[name] not in (None, ""):
                kwargs[name] = _coerce_like(data[name], getattr(base, name))
        if isinstance(data.get("style_bounds"), Mapping):
            kwargs["style_bounds"] = {
                str(k).upper(): float(v)
                for k, v in dict(data["style_bounds"]).items()
                if v not in (None, "")
            }
        if isinstance(data.get("sector_bounds"), Mapping):
            kwargs["sector_bounds"] = {
                str(k).strip(): float(v)
                for k, v in dict(data["sector_bounds"]).items()
                if v not in (None, "")
            }
        if isinstance(data.get("custom_config"), Mapping):
            kwargs["custom_config"] = dict(data["custom_config"])
        lic = data.get("mosek_license_file")
        if lic:
            kwargs["mosek_license_file"] = Path(str(lic))
        return cls(**kwargs)


@dataclass
class FuturesSolveResult:
    """期货单截面日组合求解结果与完整敞口/保证金诊断。"""

    weights: np.ndarray
    objective: float
    solver_used: str
    fallback_level: int
    status: str
    gross_leverage: float
    net_exposure: float
    margin_utilization: float
    style_exposures: list[dict[str, Any]] = field(default_factory=list)
    sector_exposures: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _readonly(arr: np.ndarray) -> np.ndarray:
    cp_arr = np.asarray(arr, dtype=np.float64).copy()
    cp_arr.flags.writeable = False
    return cp_arr


class FuturesCausalDataLoader:
    """期货严格因果 StrategyBase 只读上下文数据加载器（仅暴露 ``<= _current_t``）。"""

    def __init__(
        self,
        panel: Panel,
        scores: np.ndarray,
        risk_model: FuturesRiskModel,
        margin_rates: np.ndarray,
        multipliers: np.ndarray,
        *,
        exec_clock: str = "default",
    ) -> None:
        self._panel = panel
        self._scores = np.asarray(scores, dtype=np.float64)
        self._risk_model = risk_model
        self._margin_rates = np.asarray(margin_rates, dtype=np.float64)
        self._multipliers = np.asarray(multipliers, dtype=np.float64)
        self._returns = compute_chained_daily_returns(panel, exec_clock=exec_clock)
        self._sector_names = tuple(resolve_panel_sector_names(panel))
        self._current_t: int = 0
        self._prev_weights: np.ndarray = np.zeros(panel.N, dtype=np.float64)
        self._tradable_mask: np.ndarray = np.ones(panel.N, dtype=bool)
        self._cached_cov_t: int = -1
        self._cached_cov_tuple: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def set_step(
        self,
        t: int,
        prev_weights: np.ndarray,
        tradable_mask: np.ndarray,
    ) -> None:
        self._current_t = int(t)
        self._prev_weights = np.asarray(prev_weights, dtype=np.float64).copy()
        self._tradable_mask = np.asarray(tradable_mask, dtype=bool).copy()
        self._cached_cov_t = -1

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(self._panel.symbols)

    @property
    def current_date(self) -> str:
        return str(self._panel.dates[self._current_t])[:10]

    @property
    def alpha(self) -> np.ndarray:
        return _readonly(self._scores[self._current_t])

    @property
    def prev_weights(self) -> np.ndarray:
        return _readonly(self._prev_weights)

    @property
    def settle_returns(self) -> np.ndarray:
        return _readonly(self._returns[: self._current_t + 1, :])

    @property
    def styles(self) -> dict[str, np.ndarray]:
        t = self._current_t
        return {
            s_name: _readonly(self._risk_model.exposures[t, :, 1 + idx])
            for idx, s_name in enumerate(FUTURES_STYLE_FACTORS)
        }

    @property
    def sectors(self) -> tuple[str, ...]:
        return self._sector_names

    @property
    def vol(self) -> np.ndarray:
        t = self._current_t
        lo = max(0, t - 19)
        win = self._returns[lo : t + 1, :]
        vols = np.full(self._panel.N, 0.20, dtype=np.float64)
        for j in range(self._panel.N):
            col = win[:, j]
            fin = col[np.isfinite(col)]
            if fin.size >= 5:
                vols[j] = max(float(np.std(fin, ddof=1) * np.sqrt(252.0)), 1e-4)
        vols.flags.writeable = False
        return vols

    @property
    def cov(self) -> np.ndarray:
        t = self._current_t
        if self._cached_cov_t != t or self._cached_cov_tuple is None:
            self._cached_cov_tuple = self._risk_model.estimate_covariance(t)
            self._cached_cov_t = t
        x_t, f_t, spec_var = self._cached_cov_tuple
        full_cov = x_t @ f_t @ x_t.T + np.diag(spec_var)
        full_cov.flags.writeable = False
        return full_cov

    @property
    def margin_rates(self) -> np.ndarray:
        return _readonly(self._margin_rates[self._current_t])

    @property
    def multipliers(self) -> np.ndarray:
        return _readonly(self._multipliers[self._current_t])

    @property
    def tradable_mask(self) -> np.ndarray:
        arr = self._tradable_mask.copy()
        arr.flags.writeable = False
        return arr

    def get_field(self, name: str, window: int = 20) -> np.ndarray:
        mat = self._panel.get_any_field(name)
        hi = self._current_t + 1
        lo = max(0, hi - max(1, int(window)))
        return _readonly(mat[lo:hi, :])


def _resolve_margin_and_multiplier_mats(
    panel: Panel,
    adapter: FuturesMarketAdapter | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    T, N = panel.shape
    adp = adapter or FuturesMarketAdapter()
    default_m = np.array(
        [float(adp.contract_spec(s).multiplier) for s in panel.symbols], dtype=np.float64
    )
    default_mr = np.array(
        [float(adp.contract_spec(s).margin_rate) for s in panel.symbols], dtype=np.float64
    )

    if panel.has_any_field("multiplier"):
        mult = np.asarray(panel.get_any_field("multiplier"), dtype=np.float64).copy()
        bad = ~np.isfinite(mult) | (mult <= 0.0)
        mult[bad] = np.broadcast_to(default_m, (T, N))[bad]
    else:
        mult = np.broadcast_to(default_m, (T, N)).copy()

    if panel.has_any_field("margin_rate"):
        mr = np.asarray(panel.get_any_field("margin_rate"), dtype=np.float64).copy()
        bad = ~np.isfinite(mr) | (mr <= 0.0)
        mr[bad] = np.broadcast_to(default_mr, (T, N))[bad]
    else:
        mr = np.broadcast_to(default_mr, (T, N)).copy()
    return mult, mr


def _resolve_exec_clock_cols(exec_clock: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """按执行时钟选择对应的执行价字段与开盘成交量字段优先级。"""
    if str(exec_clock or "default").strip().lower() == "session_open_30m":
        return (
            ("exec_vwap_session_open", "exec_vwap", "exec_vwap_day_open"),
            ("exec_volume_session_open", "exec_volume", "exec_volume_day_open"),
        )
    return (
        ("exec_vwap_day_open", "exec_vwap", "exec_vwap_session_open"),
        ("exec_volume_day_open", "exec_volume", "exec_volume_session_open"),
    )


def _precompute_causal_tradability_mats(
    panel: Panel,
    *,
    exec_clock: str,
    min_exec_volume_20d_rate: float,
    min_lot_capital: float,
    max_single_weight: float,
    mult_mat: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """严格因果预计算开盘 30m 流动性合格掩码与最小 1 手资金门槛掩码。"""
    T, N = panel.shape
    exec_vol_ok: np.ndarray | None = None
    one_lot_ok: np.ndarray | None = None

    if float(min_exec_volume_20d_rate) > 0.0:
        _, vol_cols = _resolve_exec_clock_cols(exec_clock)
        vol_mat: np.ndarray | None = None
        for vc in vol_cols:
            if panel.has_any_field(vc):
                vol_mat = np.asarray(panel.get_any_field(vc), dtype=np.float64)
                break
        if vol_mat is not None and T > 0:
            pos = (np.isfinite(vol_mat) & (vol_mat > 0.0)).astype(np.int32)
            csum = np.vstack([np.zeros((1, N), dtype=np.int32), np.cumsum(pos, axis=0)])
            lo_idx = np.maximum(0, np.arange(T) - 19)
            hi_idx = np.arange(T) + 1
            win_len = (hi_idx - lo_idx)[:, None].astype(np.float64)
            rate = (csum[hi_idx] - csum[lo_idx]) / np.maximum(win_len, 1.0)
            exec_vol_ok = rate >= float(min_exec_volume_20d_rate)

    if float(min_lot_capital) > 0.0 and float(max_single_weight) > 0.0:
        px_mat: np.ndarray | None = None
        for pc in ("settle_raw", "close_raw", "close"):
            if panel.has_any_field(pc):
                px_mat = np.asarray(panel.get_any_field(pc), dtype=np.float64)
                break
        if px_mat is not None:
            one_lot_val = np.abs(px_mat) * np.maximum(mult_mat, 0.0)
            max_lot_budget = float(min_lot_capital) * float(max_single_weight) * 1.25
            one_lot_ok = (
                np.isfinite(one_lot_val) & (one_lot_val > 0.0) & (one_lot_val <= max_lot_budget)
            )

    return exec_vol_ok, one_lot_ok


def _resolve_futures_tradable_mask(
    panel: Panel,
    t: int,
    *,
    exec_clock: str = "default",
    exec_vol_ok_row: np.ndarray | None = None,
    one_lot_ok_row: np.ndarray | None = None,
) -> np.ndarray:
    mask_row = np.asarray(panel.mask[t], dtype=bool).copy()
    if panel.has_any_field("is_unilateral"):
        mask_row &= ~(np.asarray(panel.get_any_field("is_unilateral")[t], dtype=np.float64) > 0.5)
    ep_cols, _ = _resolve_exec_clock_cols(exec_clock)
    for ep_col in ep_cols:
        if panel.has_any_field(ep_col):
            ep = np.asarray(panel.get_any_field(ep_col)[t], dtype=np.float64)
            mask_row &= np.isfinite(ep) & (ep > 0.0)
            break
    if exec_vol_ok_row is not None:
        mask_row &= np.asarray(exec_vol_ok_row, dtype=bool)
    if one_lot_ok_row is not None:
        mask_row &= np.asarray(one_lot_ok_row, dtype=bool)
    return mask_row


class FuturesPortfolioOptimizer:
    """期货四模式统一组合优化器 (Rule / Horizon LP / 14-Factor QP / Custom StrategyBase)。"""

    def __init__(
        self,
        cfg: FuturesOptimizerConfig | None = None,
        *,
        risk_model: FuturesRiskModel | None = None,
        adapter: FuturesMarketAdapter | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else FuturesOptimizerConfig()
        self.risk_model = risk_model
        self.adapter = adapter or FuturesMarketAdapter()
        self.shaper = BaseSignalShaper(self.cfg.shaper)
        self._solver_runner = CvxpySolverRunner(
            solver_priority=self.cfg.solver_priority,
            max_iterations=int(self.cfg.max_iterations),
            mosek_license_file=self.cfg.mosek_license_file,
        )

    def _effective_net_bounds(self) -> tuple[float, float]:
        if self.cfg.strategy_style == "ts" and (
            abs(self.cfg.net_exposure_min + 0.05) < 1e-9
            and abs(self.cfg.net_exposure_max - 0.05) < 1e-9
        ):
            lev = float(self.cfg.max_gross_leverage)
            return -lev, lev
        return float(self.cfg.net_exposure_min), float(self.cfg.net_exposure_max)

    def _exposure_diagnostics(
        self,
        w: np.ndarray,
        exposures_t: np.ndarray | None,
        margin_row: np.ndarray,
    ) -> tuple[float, float, float, list[dict[str, Any]], list[dict[str, Any]]]:
        gross_lev = float(np.sum(np.abs(w)))
        net_exp = float(np.sum(w))
        margin_util = float(
            np.sum(
                np.abs(w) * np.maximum(margin_row, 0.0) * float(self.cfg.margin_safety_multiplier)
            )
        )

        style_list: list[dict[str, Any]] = []
        sector_list: list[dict[str, Any]] = []
        if exposures_t is not None and exposures_t.shape[1] >= 14:
            for idx, s_name in enumerate(FUTURES_STYLE_FACTORS):
                exp_val = float(np.dot(w, exposures_t[:, 1 + idx]))
                b_val = self.cfg.style_bounds.get(s_name)
                style_list.append(
                    {
                        "factor": s_name,
                        "exposure": round(exp_val, 4),
                        "bound": b_val,
                        "within_bound": True
                        if b_val is None
                        else abs(exp_val) <= float(b_val) + 1e-3,
                    }
                )
            sec_offset = 1 + len(FUTURES_STYLE_FACTORS)
            for idx, sec_name in enumerate(FUTURES_SECTOR_NAMES):
                exp_val = float(np.dot(w, exposures_t[:, sec_offset + idx]))
                b_val = self.cfg.sector_bounds.get(sec_name)
                sector_list.append(
                    {
                        "sector": sec_name,
                        "exposure": round(exp_val, 4),
                        "bound": b_val,
                        "within_bound": True
                        if b_val is None
                        else abs(exp_val) <= float(b_val) + 1e-3,
                    }
                )
        return gross_lev, net_exp, margin_util, style_list, sector_list

    def _solve_rule_day(
        self,
        alpha: np.ndarray,
        *,
        w_prev: np.ndarray,
        returns_win: np.ndarray,
        tradable: np.ndarray,
        margin_row: np.ndarray,
        sector_codes: np.ndarray | None = None,
    ) -> FuturesSolveResult:
        active = np.asarray(tradable, dtype=bool) & np.isfinite(alpha)
        active_idx = np.flatnonzero(active)
        if active_idx.size == 0:
            w = np.where(~tradable, w_prev, 0.0)
            return FuturesSolveResult(
                weights=w,
                objective=0.0,
                solver_used="Rule-InvVol",
                fallback_level=1,
                status="empty_active",
                gross_leverage=float(np.sum(np.abs(w))),
                net_exposure=float(np.sum(w)),
                margin_utilization=0.0,
            )

        raw_s = alpha[active_idx].copy()
        if self.cfg.strategy_style == "cs":
            if self.cfg.sector_neutral_rule and sector_codes is not None:
                scored = soft_industry_neutralize(raw_s, sector_codes[active_idx], 1.0)
            else:
                scored = raw_s - float(np.mean(raw_s))
        else:
            scored = raw_s

        if np.all(np.abs(scored) < 1e-12):
            w = np.where(~tradable, w_prev, 0.0)
            return FuturesSolveResult(
                weights=w,
                objective=0.0,
                solver_used="Rule-InvVol",
                fallback_level=1,
                status="zero_signal",
                gross_leverage=float(np.sum(np.abs(w))),
                net_exposure=float(np.sum(w)),
                margin_utilization=0.0,
            )

        k = active_idx.size
        win_vol = returns_win[-min(returns_win.shape[0], self.cfg.vol_lookback) :, active_idx]
        ann_vols = np.zeros(k, dtype=np.float64)
        for j in range(k):
            fin = win_vol[:, j][np.isfinite(win_vol[:, j])]
            ann_vols[j] = max(
                float(np.std(fin, ddof=1) * np.sqrt(252.0)) if fin.size >= 5 else 0.20, 1e-4
            )

        inv_vol_w = scored / ann_vols
        win_cov = returns_win[
            -min(returns_win.shape[0], self.cfg.cov_shrink_lookback) :, active_idx
        ]
        cov_mat = _estimate_shrinkage_covariance(win_cov, list(active_idx), ann_vols)
        port_var = float(inv_vol_w @ cov_mat @ inv_vol_w)
        port_vol = float(np.sqrt(max(port_var, 1e-12)))
        gross_abs = float(np.sum(np.abs(inv_vol_w)))
        if port_vol > 1e-6 and gross_abs > 1e-12:
            scale_vol = float(self.cfg.target_volatility) / port_vol
            scale_lev = float(self.cfg.max_gross_leverage) / gross_abs
            w_act = inv_vol_w * min(scale_vol, scale_lev)
        else:
            w_act = inv_vol_w

        w_full = np.where(~tradable, w_prev, 0.0)
        w_full[active_idx] = w_act
        w_full = _clip_futures_weights(
            w_full,
            max_single_weight=self.cfg.max_single_weight,
            max_gross_leverage=self.cfg.max_gross_leverage,
            margin_rates=margin_row,
            margin_safety_multiplier=self.cfg.margin_safety_multiplier,
            max_margin_ratio=self.cfg.max_margin_ratio,
        )
        if self.cfg.rebalance_buffer > 0.0 and np.any(np.abs(w_prev) > 1e-12):
            w_full = apply_turnover_buffer(
                w_prev,
                w_full,
                active,
                rebalance_buffer=float(self.cfg.rebalance_buffer),
                max_gross_leverage=float(self.cfg.max_gross_leverage),
            )
            w_full = _clip_futures_weights(
                w_full,
                max_single_weight=self.cfg.max_single_weight,
                max_gross_leverage=self.cfg.max_gross_leverage,
                margin_rates=margin_row,
                margin_safety_multiplier=self.cfg.margin_safety_multiplier,
                max_margin_ratio=self.cfg.max_margin_ratio,
            )

        return FuturesSolveResult(
            weights=w_full,
            objective=float(np.dot(np.nan_to_num(alpha, nan=0.0), w_full)),
            solver_used="Rule-InvVol",
            fallback_level=1,
            status="optimal",
            gross_leverage=float(np.sum(np.abs(w_full))),
            net_exposure=float(np.sum(w_full)),
            margin_utilization=float(
                np.sum(np.abs(w_full) * margin_row * self.cfg.margin_safety_multiplier)
            ),
            diagnostics={"port_vol_est": round(port_vol, 4)},
        )

    def _solve_cvxpy_day(
        self,
        alpha: np.ndarray,
        *,
        w_prev: np.ndarray,
        tradable: np.ndarray,
        exposures_t: np.ndarray | None,
        factor_cov: np.ndarray | None,
        spec_var: np.ndarray | None,
        margin_row: np.ndarray,
        returns_win: np.ndarray,
        use_risk: bool,
    ) -> FuturesSolveResult:
        if cp is None:
            res = self._solve_rule_day(
                alpha,
                w_prev=w_prev,
                returns_win=returns_win,
                tradable=tradable,
                margin_row=margin_row,
            )
            res.fallback_level = 3
            res.solver_used = "Rule-Fallback(NoCVXPY)"
            return res

        active = np.asarray(tradable, dtype=bool) & np.isfinite(alpha)
        active_idx = np.flatnonzero(active)
        locked_mask = (~active) & (np.abs(w_prev) > 1e-12) & (~tradable)

        if active_idx.size == 0:
            w_hold = np.where(locked_mask, w_prev, 0.0)
            return FuturesSolveResult(
                weights=w_hold,
                objective=0.0,
                solver_used="LockedOnly",
                fallback_level=1,
                status="empty_active",
                gross_leverage=float(np.sum(np.abs(w_hold))),
                net_exposure=float(np.sum(w_hold)),
                margin_utilization=float(
                    np.sum(np.abs(w_hold) * margin_row * self.cfg.margin_safety_multiplier)
                ),
            )

        w_locked = np.where(locked_mask, w_prev, 0.0)
        locked_gross = float(np.sum(np.abs(w_locked)))
        locked_net = float(np.sum(w_locked))
        locked_margin = float(
            np.sum(np.abs(w_locked) * margin_row * float(self.cfg.margin_safety_multiplier))
        )

        k = active_idx.size
        alpha_act = np.nan_to_num(alpha[active_idx], nan=0.0)
        w_prev_act = w_prev[active_idx]
        m_eff_act = np.maximum(margin_row[active_idx], 0.0) * float(
            self.cfg.margin_safety_multiplier
        )
        net_min, net_max = self._effective_net_bounds()
        initial_build = float(np.sum(np.abs(w_prev))) < 1e-6

        # Factor covariance sqrt for QP
        f_sqrt: np.ndarray | None = None
        x_act: np.ndarray | None = None
        spec_std_act: np.ndarray | None = None
        locked_factor_exp: np.ndarray | None = None
        if use_risk and exposures_t is not None and factor_cov is not None and spec_var is not None:
            eigs, vecs = np.linalg.eigh(0.5 * (factor_cov + factor_cov.T))
            eigs_pos = np.maximum(eigs, 1e-10)
            f_sqrt = np.sqrt(eigs_pos)[:, None] * vecs.T
            x_act = exposures_t[active_idx, :]
            spec_std_act = np.sqrt(np.maximum(spec_var[active_idx], 1e-6))
            locked_factor_exp = w_locked @ exposures_t

        for level, relaxed in ((1, False), (2, True)):
            w = cp.Variable(k)
            w_abs = cp.Variable(k, nonneg=True)
            b = cp.Variable(k, nonneg=True)
            s = cp.Variable(k, nonneg=True)

            constraints: list[Any] = [
                w_abs >= w,
                w_abs >= -w,
                w <= float(self.cfg.max_single_weight),
                w >= -float(self.cfg.max_single_weight),
                w - w_prev_act == b - s,
                cp.sum(w_abs) + locked_gross <= float(self.cfg.max_gross_leverage),
                cp.sum(cp.multiply(m_eff_act, w_abs)) + locked_margin
                <= float(self.cfg.max_margin_ratio),
            ]
            slacks: list[Any] = []

            # 净敞口约束 (TS 默认放宽至 ±max_gross_leverage; Level 2 可 L1 松弛)
            net_expr = cp.sum(w) + locked_net
            if relaxed:
                net_sl = cp.Variable(nonneg=True)
                slacks.append(net_sl)
                constraints.extend([net_expr <= net_max + net_sl, net_expr >= net_min - net_sl])
            else:
                constraints.extend([net_expr <= net_max, net_expr >= net_min])

            # 日内换手约束 (初始建仓期放宽，避免无法达到目标总杠杆)
            if (not initial_build) and float(self.cfg.max_daily_turnover) < 10.0:
                if relaxed:
                    to_sl = cp.Variable(nonneg=True)
                    slacks.append(to_sl)
                    constraints.append(cp.sum(b + s) <= float(self.cfg.max_daily_turnover) + to_sl)
                else:
                    constraints.append(cp.sum(b + s) <= float(self.cfg.max_daily_turnover))

            # 6 风格与 7 板块净暴露上限（空白默认，按需施加）
            if exposures_t is not None and exposures_t.shape[1] >= 14:
                x_e_act = exposures_t[active_idx, :]
                x_e_lock = w_locked @ exposures_t
                for idx, s_name in enumerate(FUTURES_STYLE_FACTORS):
                    b_val = self.cfg.style_bounds.get(s_name)
                    if b_val is None:
                        continue
                    col_idx = 1 + idx
                    exp_s = x_e_act[:, col_idx] @ w + float(x_e_lock[col_idx])
                    if relaxed:
                        sl = cp.Variable(nonneg=True)
                        slacks.append(sl)
                        constraints.extend(
                            [exp_s <= float(b_val) + sl, exp_s >= -float(b_val) - sl]
                        )
                    else:
                        constraints.extend([exp_s <= float(b_val), exp_s >= -float(b_val)])

                sec_offset = 1 + len(FUTURES_STYLE_FACTORS)
                for idx, sec_name in enumerate(FUTURES_SECTOR_NAMES):
                    b_val = self.cfg.sector_bounds.get(sec_name)
                    if b_val is None:
                        continue
                    col_idx = sec_offset + idx
                    if not np.any(np.abs(x_e_act[:, col_idx]) > 0.5):
                        continue
                    exp_sec = x_e_act[:, col_idx] @ w + float(x_e_lock[col_idx])
                    if relaxed:
                        sl = cp.Variable(nonneg=True)
                        slacks.append(sl)
                        constraints.extend(
                            [exp_sec <= float(b_val) + sl, exp_sec >= -float(b_val) - sl]
                        )
                    else:
                        constraints.extend([exp_sec <= float(b_val), exp_sec >= -float(b_val)])

            tc_pen = float(self.cfg.turnover_penalty)
            obj_terms = float(self.cfg.alpha_scale) * (alpha_act @ w) - tc_pen * (
                float(self.cfg.buy_penalty) * cp.sum(b) + float(self.cfg.sell_penalty) * cp.sum(s)
            )
            # 极小 abs 正则确保 w_abs 紧贴 |w|
            obj_terms = obj_terms - 1e-8 * cp.sum(w_abs)

            if use_risk and f_sqrt is not None and x_act is not None and spec_std_act is not None:
                lam_r = float(self.cfg.risk_aversion)
                f_exp = x_act.T @ w + locked_factor_exp
                port_risk = cp.sum_squares(f_sqrt @ f_exp) + cp.sum_squares(
                    cp.multiply(spec_std_act, w)
                )
                obj_terms = obj_terms - 0.5 * lam_r * port_risk

            if self.cfg.horizon_enabled:
                w2 = cp.Variable(k)
                w2_abs = cp.Variable(k, nonneg=True)
                b2 = cp.Variable(k, nonneg=True)
                s2 = cp.Variable(k, nonneg=True)
                disc = float(self.cfg.horizon_discount)
                pers = float(self.cfg.horizon_persistence)
                constraints.extend(
                    [
                        w2_abs >= w2,
                        w2_abs >= -w2,
                        w2 <= float(self.cfg.max_single_weight),
                        w2 >= -float(self.cfg.max_single_weight),
                        w2 - w == b2 - s2,
                        cp.sum(w2_abs) + locked_gross <= float(self.cfg.max_gross_leverage),
                        cp.sum(cp.multiply(m_eff_act, w2_abs)) + locked_margin
                        <= float(self.cfg.max_margin_ratio),
                        cp.sum(w2) + locked_net <= net_max,
                        cp.sum(w2) + locked_net >= net_min,
                    ]
                )
                obj_terms = obj_terms + disc * (
                    float(self.cfg.alpha_scale) * ((pers * alpha_act) @ w2)
                    - tc_pen
                    * (
                        float(self.cfg.buy_penalty) * cp.sum(b2)
                        + float(self.cfg.sell_penalty) * cp.sum(s2)
                    )
                    - 1e-8 * cp.sum(w2_abs)
                )
                if (
                    use_risk
                    and f_sqrt is not None
                    and x_act is not None
                    and spec_std_act is not None
                ):
                    f_exp2 = x_act.T @ w2 + locked_factor_exp
                    risk2 = cp.sum_squares(f_sqrt @ f_exp2) + cp.sum_squares(
                        cp.multiply(spec_std_act, w2)
                    )
                    obj_terms = obj_terms - 0.5 * disc * float(self.cfg.risk_aversion) * risk2

            if slacks:
                obj_terms = obj_terms - 200.0 * sum(slacks)

            prob = cp.Problem(cp.Maximize(obj_terms), constraints)
            solver_used, solve_status, ok = self._solver_runner.solve_problem(prob)
            if ok and w.value is not None:
                w_sol = np.asarray(w.value, dtype=np.float64).ravel()
                w_full = w_locked.copy()
                w_full[active_idx] = w_sol
                if float(self.cfg.hysteresis_band) > 0.0 and not initial_build:
                    small = active & (np.abs(w_full - w_prev) < float(self.cfg.hysteresis_band))
                    w_full[small] = w_prev[small]
                w_full = _clip_futures_weights(
                    w_full,
                    max_single_weight=self.cfg.max_single_weight,
                    max_gross_leverage=self.cfg.max_gross_leverage,
                    margin_rates=margin_row,
                    margin_safety_multiplier=self.cfg.margin_safety_multiplier,
                    max_margin_ratio=self.cfg.max_margin_ratio,
                )
                gross_l, net_e, m_util, s_exp, sec_exp = self._exposure_diagnostics(
                    w_full, exposures_t, margin_row
                )
                return FuturesSolveResult(
                    weights=w_full,
                    objective=float(cast(float, prob.value or 0.0)),
                    solver_used=solver_used,
                    fallback_level=level,
                    status=solve_status,
                    gross_leverage=gross_l,
                    net_exposure=net_e,
                    margin_utilization=m_util,
                    style_exposures=s_exp,
                    sector_exposures=sec_exp,
                    diagnostics={"horizon": bool(self.cfg.horizon_enabled), "relaxed": relaxed},
                )

        # Level 3 兜底
        fb = self._solve_rule_day(
            alpha,
            w_prev=w_prev,
            returns_win=returns_win,
            tradable=tradable,
            margin_row=margin_row,
        )
        fb.fallback_level = 3
        fb.status = "fallback"
        fb.solver_used = "Level3-RuleFallback"
        gross_l, net_e, m_util, s_exp, sec_exp = self._exposure_diagnostics(
            fb.weights, exposures_t, margin_row
        )
        fb.gross_leverage = gross_l
        fb.net_exposure = net_e
        fb.margin_utilization = m_util
        fb.style_exposures = s_exp
        fb.sector_exposures = sec_exp
        return fb

    def solve_one_day(
        self,
        alpha_1d: np.ndarray,
        *,
        panel: Panel,
        t_idx: int,
        w_prev: np.ndarray | None = None,
        risk_model: FuturesRiskModel | None = None,
        margin_row: np.ndarray | None = None,
        loader: FuturesCausalDataLoader | None = None,
        exec_clock: str = "default",
        exec_vol_ok_row: np.ndarray | None = None,
        one_lot_ok_row: np.ndarray | None = None,
    ) -> FuturesSolveResult:
        """在指定交易日 ``t_idx`` 上求解四模式之一并返回完整权重与风格/板块/保证金诊断。"""
        N = panel.N
        prev_w = (
            np.zeros(N, dtype=np.float64)
            if w_prev is None
            else np.asarray(w_prev, dtype=np.float64)
        )
        mult_mat: np.ndarray | None = None
        if margin_row is None or (one_lot_ok_row is None and self.cfg.min_lot_capital > 0.0):
            mult_mat, mr_mat = _resolve_margin_and_multiplier_mats(panel, self.adapter)
            if margin_row is None:
                margin_row = mr_mat[t_idx]
        assert margin_row is not None
        if (exec_vol_ok_row is None and self.cfg.min_exec_volume_20d_rate > 0.0) or (
            one_lot_ok_row is None and self.cfg.min_lot_capital > 0.0
        ):
            assert mult_mat is not None or panel.N >= 0
            ev_mat, ol_mat = _precompute_causal_tradability_mats(
                panel,
                exec_clock=exec_clock,
                min_exec_volume_20d_rate=self.cfg.min_exec_volume_20d_rate,
                min_lot_capital=self.cfg.min_lot_capital,
                max_single_weight=self.cfg.max_single_weight,
                mult_mat=mult_mat
                if mult_mat is not None
                else _resolve_margin_and_multiplier_mats(panel, self.adapter)[0],
            )
            if exec_vol_ok_row is None and ev_mat is not None:
                exec_vol_ok_row = ev_mat[t_idx]
            if one_lot_ok_row is None and ol_mat is not None:
                one_lot_ok_row = ol_mat[t_idx]

        tradable = _resolve_futures_tradable_mask(
            panel,
            t_idx,
            exec_clock=exec_clock,
            exec_vol_ok_row=exec_vol_ok_row,
            one_lot_ok_row=one_lot_ok_row,
        )
        rm = risk_model or self.risk_model
        if rm is None:
            rm = FuturesRiskModel.fit(panel, exec_clock=exec_clock)
            self.risk_model = rm

        exposures_t, factor_cov, spec_var = rm.estimate_covariance(
            t_idx, lookback=self.cfg.cov_shrink_lookback
        )
        returns_win = rm.daily_returns[: t_idx + 1, :]
        sector_codes = (
            np.asarray(panel.get_any_field("sector")[t_idx], dtype=np.float64)
            if panel.has_any_field("sector")
            else None
        )

        # 可选信号塑形
        alpha_eff = np.asarray(alpha_1d, dtype=np.float64).copy()
        if self.cfg.enable_shaper:
            resvol_t = exposures_t[:, 2] if exposures_t.shape[1] >= 3 else None
            alpha_eff = self.shaper.shape_scores(
                alpha_eff, industry=sector_codes, resvol=resvol_t
            ).ravel()

        if self.cfg.mode == "custom":
            if loader is None:
                mult_mat, mr_mat = _resolve_margin_and_multiplier_mats(panel, self.adapter)
                loader = FuturesCausalDataLoader(
                    panel,
                    np.broadcast_to(alpha_eff, (panel.T, N)),
                    rm,
                    mr_mat,
                    mult_mat,
                )
            loader.set_step(t_idx, prev_w, tradable)
            cls_obj, cls_name = load_strategy_class_from_code(
                self.cfg.custom_code, self.cfg.custom_strategy_class, base_class=StrategyBase
            )
            try:
                inst = cls_obj(config=dict(self.cfg.custom_config), dataloader=loader)
            except TypeError:
                inst = cls_obj()
                inst.config = dict(self.cfg.custom_config)
                inst.dataloader = loader

            valid_t = tradable & np.isfinite(alpha_eff)
            idx_arr = np.flatnonzero(valid_t)
            if idx_arr.size == 0:
                raw_w = np.where(~tradable, prev_w, 0.0)
            else:
                if _real_pd is not None:
                    sig_arg: Any = _real_pd.Series(
                        alpha_eff[idx_arr],
                        index=[panel.symbols[j] for j in idx_arr],
                        dtype=np.float64,
                    )
                    nz = np.flatnonzero(np.abs(prev_w) > 1e-12)
                    hold_arg: Any = (
                        _real_pd.Series(
                            prev_w[nz], index=[panel.symbols[j] for j in nz], dtype=np.float64
                        )
                        if nz.size > 0
                        else None
                    )
                else:
                    sig_arg = {panel.symbols[j]: float(alpha_eff[j]) for j in idx_arr}
                    hold_arg = {
                        panel.symbols[j]: float(prev_w[j])
                        for j in range(N)
                        if abs(prev_w[j]) > 1e-12
                    } or None
                pos_out = inst.generate_positions(sig_arg, hold_arg)
                sym_to_idx = {s: j for j, s in enumerate(panel.symbols)}
                raw_w = np.zeros(N, dtype=np.float64)
                if pos_out is not None:
                    if hasattr(pos_out, "items") and callable(pos_out.items):
                        for k_s, val in cast(Mapping[object, float], pos_out).items():
                            j_idx = sym_to_idx.get(str(k_s))
                            if j_idx is not None and val is not None and np.isfinite(float(val)):
                                raw_w[j_idx] = float(val)
                    else:
                        arr_out = np.asarray(pos_out, dtype=np.float64).ravel()
                        if arr_out.size == N:
                            raw_w = np.nan_to_num(arr_out, nan=0.0)
                raw_w = np.where(~tradable, prev_w, raw_w)
                raw_w = _clip_futures_weights(
                    raw_w,
                    max_single_weight=self.cfg.max_single_weight,
                    max_gross_leverage=self.cfg.max_gross_leverage,
                    margin_rates=margin_row,
                    margin_safety_multiplier=self.cfg.margin_safety_multiplier,
                    max_margin_ratio=self.cfg.max_margin_ratio,
                )

            gross_l, net_e, m_util, s_exp, sec_exp = self._exposure_diagnostics(
                raw_w, exposures_t, margin_row
            )
            return FuturesSolveResult(
                weights=raw_w,
                objective=float(np.dot(np.nan_to_num(alpha_eff, nan=0.0), raw_w)),
                solver_used=f"StrategyBase:{cls_name}",
                fallback_level=1,
                status="optimal",
                gross_leverage=gross_l,
                net_exposure=net_e,
                margin_utilization=m_util,
                style_exposures=s_exp,
                sector_exposures=sec_exp,
                diagnostics={"strategy_class": cls_name},
            )

        if self.cfg.mode in ("lp", "qp"):
            return self._solve_cvxpy_day(
                alpha_eff,
                w_prev=prev_w,
                tradable=tradable,
                exposures_t=exposures_t,
                factor_cov=factor_cov,
                spec_var=spec_var,
                margin_row=margin_row,
                returns_win=returns_win,
                use_risk=(self.cfg.mode == "qp"),
            )

        res = self._solve_rule_day(
            alpha_eff,
            w_prev=prev_w,
            returns_win=returns_win,
            tradable=tradable,
            margin_row=margin_row,
            sector_codes=sector_codes,
        )
        gross_l, net_e, m_util, s_exp, sec_exp = self._exposure_diagnostics(
            res.weights, exposures_t, margin_row
        )
        res.gross_leverage = gross_l
        res.net_exposure = net_e
        res.margin_utilization = m_util
        res.style_exposures = s_exp
        res.sector_exposures = sec_exp
        return res

    def build_weights(
        self,
        panel: Panel,
        scores: np.ndarray,
        *,
        exec_clock: str = "default",
        progress_cb: Callable[[int, int, str], None] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """逐日严格因果构建全回测期 ``(T, N)`` 有符号目标权重矩阵及求解统计信息。"""
        T, N = panel.shape
        if scores.shape != (T, N):
            raise ValueError(f"scores 形状 {scores.shape} 与面板 {(T, N)} 不一致")

        rm = self.risk_model or FuturesRiskModel.fit(panel, exec_clock=exec_clock)
        self.risk_model = rm
        mult_mat, mr_mat = _resolve_margin_and_multiplier_mats(panel, self.adapter)
        exec_vol_ok_mat, one_lot_ok_mat = _precompute_causal_tradability_mats(
            panel,
            exec_clock=exec_clock,
            min_exec_volume_20d_rate=self.cfg.min_exec_volume_20d_rate,
            min_lot_capital=self.cfg.min_lot_capital,
            max_single_weight=self.cfg.max_single_weight,
            mult_mat=mult_mat,
        )
        filtered_illiquid_count = (
            int(np.sum(panel.mask & ~exec_vol_ok_mat)) if exec_vol_ok_mat is not None else 0
        )
        filtered_oversized_lot_count = (
            int(np.sum(panel.mask & ~one_lot_ok_mat)) if one_lot_ok_mat is not None else 0
        )
        self.shaper.reset()

        weights = np.zeros((T, N), dtype=np.float64, order="F")
        tracker = PositionDriftBase(reserve_cash=1.0, long_only=False)

        loader: FuturesCausalDataLoader | None = None
        if self.cfg.mode == "custom":
            loader = FuturesCausalDataLoader(
                panel, scores, rm, mr_mat, mult_mat, exec_clock=exec_clock
            )

        # 获取盯市/执行价行用于真实多空漂移递推
        if exec_clock == "day_open_30m" and panel.has_any_field("exec_vwap_day_open"):
            ep_mat = panel.get_any_field("exec_vwap_day_open")
        elif exec_clock == "session_open_30m" and panel.has_any_field("exec_vwap_session_open"):
            ep_mat = panel.get_any_field("exec_vwap_session_open")
        elif panel.has_any_field("exec_vwap"):
            ep_mat = panel.get_any_field("exec_vwap")
        else:
            ep_mat = panel.get_field("close")
        sp_mat = (
            panel.get_any_field("settle_raw")
            if panel.has_any_field("settle_raw")
            else panel.get_field("close")
        )

        solver_counts: dict[str, int] = {}
        fallback_counts: dict[int, int] = {}
        iso_dates = [str(d)[:10] for d in panel.dates]

        for t in range(T):
            w_prev = (
                tracker.last_hold
                if tracker.last_hold is not None
                else np.zeros(N, dtype=np.float64)
            )
            res = self.solve_one_day(
                scores[t],
                panel=panel,
                t_idx=t,
                w_prev=w_prev,
                risk_model=rm,
                margin_row=mr_mat[t],
                loader=loader,
                exec_clock=exec_clock,
                exec_vol_ok_row=exec_vol_ok_mat[t] if exec_vol_ok_mat is not None else None,
                one_lot_ok_row=one_lot_ok_mat[t] if one_lot_ok_mat is not None else None,
            )
            weights[t, :] = res.weights
            tracker.update(res.weights, ep_mat[t], sp_mat[t])
            solver_counts[res.solver_used] = solver_counts.get(res.solver_used, 0) + 1
            fallback_counts[res.fallback_level] = fallback_counts.get(res.fallback_level, 0) + 1
            if progress_cb is not None:
                progress_cb(t + 1, T, iso_dates[t])

        return np.asfortranarray(weights, dtype=np.float64), {
            "mode": self.cfg.mode,
            "strategy_style": self.cfg.strategy_style,
            "solver_counts": solver_counts,
            "fallback_counts": fallback_counts,
            "filtered_illiquid_count": filtered_illiquid_count,
            "filtered_oversized_lot_count": filtered_oversized_lot_count,
        }


__all__ = [
    "FuturesCausalDataLoader",
    "FuturesOptimizerConfig",
    "FuturesPortfolioOptimizer",
    "FuturesSolveResult",
]
