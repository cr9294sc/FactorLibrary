"""面板对齐、逐日求解与运行诊断。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from factorlib.core.errors import ConfigError, DataAlignmentError
from factorlib.markets.stocks.config import STOCK_STYLE_FACTORS, validate_stock_cash

from .config import BarraOptimizerConfig
from .guard import DynamicRiskGuard, RiskGuardState
from .shaper import SignalShaper, centered_rank_scores
from .solver import ConvexOptimizer, OptimizerResult, _validate_constituents

_EPS = 1e-12

_SUSPEND_FIELD_CANDIDATES: tuple[str, ...] = (
    "is_suspended",
    "suspend_stock",
    "barra_suspend",
    "suspend",
)
_INDUSTRY_FIELD_CANDIDATES: tuple[str, ...] = (
    "barra_industry",
    "barra_sector",
    "industry_code",
    "sector",
)
_MKT_CAP_FIELD_CANDIDATES: tuple[str, ...] = ("mkt_cap", "market_cap", "float_mkt_cap")
_RESVOL_FIELD_CANDIDATES: tuple[str, ...] = ("barra_resvol", "resvol")
_SPEC_VAR_FIELD_CANDIDATES: tuple[str, ...] = (
    "spec_var",
    "barra_spec_var",
    "specific_variance",
    "specific_var",
)


def _first_field(panel: Any, candidates: Sequence[str]) -> np.ndarray | None:
    """按候选名顺序从面板 ``aux_fields``/``fields`` 中读取首个可用字段。"""
    for key in candidates:
        if hasattr(panel, "has_any_field"):
            if panel.has_any_field(key):
                return panel.get_any_field(key)
        else:
            for fields in (getattr(panel, "aux_fields", {}), getattr(panel, "fields", {})):
                if fields is not None and key in fields:
                    return fields[key]
    return None


@dataclass(frozen=True)
class _ExposureBundle:
    """逐日因子暴露的按需重建器（避免物化 ``(T, N, 42)`` 大张量）。"""

    names: tuple[str, ...]
    style_columns: tuple[int, ...]
    style_mats: tuple[np.ndarray, ...]
    industry_columns: tuple[int, ...]
    industry_codes: tuple[int, ...]
    country_columns: tuple[int, ...]
    industry_field: np.ndarray | None
    n_symbols: int
    from_risk_store: bool

    def row(self, t: int) -> np.ndarray:
        """返回第 ``t`` 日的 ``(N, F)`` 暴露矩阵。"""
        matrix = np.zeros((self.n_symbols, len(self.names)), dtype=np.float64)
        for col, mat in zip(self.style_columns, self.style_mats, strict=True):
            matrix[:, col] = mat[t]
        if self.industry_field is not None:
            codes_t = np.rint(
                np.where(np.isfinite(self.industry_field[t]), self.industry_field[t], -1.0)
            ).astype(np.int64)
            for col, code in zip(self.industry_columns, self.industry_codes, strict=True):
                matrix[:, col] = (codes_t == code).astype(np.float64)
        for col in self.country_columns:
            matrix[:, col] = 1.0
        return matrix


@dataclass
class _RunDiagnostics:
    solvers: Counter[str] = field(default_factory=Counter)
    levels: Counter[int] = field(default_factory=Counter)
    missing_dates: list[str] = field(default_factory=list)
    reasons: list[dict[str, Any]] = field(default_factory=list)
    total_slack: float = 0.0
    max_slack: float = 0.0

    def record(
        self, date: str, result: OptimizerResult, cov_issue: str | None, equal_proxy: bool
    ) -> None:
        self.solvers[result.solver_used] += 1
        self.levels[result.fallback_level] += 1
        slack = result.diagnostics["slack_used"]
        self.total_slack += slack
        self.max_slack = max(self.max_slack, slack)
        reasons = []
        if cov_issue:
            self.missing_dates.append(date)
            reasons.append(cov_issue)
        if equal_proxy:
            reasons.append("mkt_cap_proxy 无有效市值或排名区间，回退等权基准")
        if result.diagnostics["fallback_reason"]:
            reasons.append(result.diagnostics["fallback_reason"])
        if reasons:
            self.reasons.append(
                {
                    "date": date,
                    "fallback_level": result.fallback_level,
                    "solver_used": result.solver_used,
                    "reason": "；".join(reasons),
                }
            )

    def summary(
        self, *, store_present: bool, spec_source: str, benchmark_mode: str, feedback_mode: str
    ) -> dict[str, Any]:
        return {
            "risk_store_present": store_present,
            "risk_store_complete": store_present and not self.missing_dates,
            "cov_available_days": self.levels.total() - len(self.missing_dates),
            "cov_missing_days": len(self.missing_dates),
            "cov_missing_dates": tuple(self.missing_dates),
            "spec_var_source": spec_source,
            "solver_counts": dict(self.solvers),
            "fallback_level_counts": dict(self.levels),
            "total_slack_used": self.total_slack,
            "max_slack_used": self.max_slack,
            "degraded_days": len(self.reasons),
            "degrade_reasons": tuple(self.reasons),
            "benchmark_weight_mode": benchmark_mode,
            "feedback_mode": feedback_mode,
        }


class BarraPortfolioOptimizer:
    """Barra 组合优化器门面：信号塑形 -> 动态风控 -> 凸优化 -> 逐日目标权重。

    ``constituent`` 强制逐日真实权重。市值代理和绝对中性仅在对应模式下启用。
    """

    def __init__(
        self,
        cfg: BarraOptimizerConfig | None = None,
        *,
        risk_store: Any | None = None,
        require_covariance: bool = False,
        style_exposures: Mapping[str, np.ndarray] | np.ndarray | None = None,
        force_numpy: bool = False,
        factor_names: Sequence[str] | None = None,
        benchmark_weights: Any | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else BarraOptimizerConfig()
        self.risk_store = risk_store
        self.require_covariance = require_covariance
        self.style_exposures = style_exposures
        self.factor_names = tuple(str(n) for n in factor_names) if factor_names else ()
        self.benchmark_weights = benchmark_weights
        self.shaper = SignalShaper(self.cfg.shaper)
        store_names = tuple(str(n) for n in getattr(risk_store, "factors", ()) or ())
        self.guard = DynamicRiskGuard(
            self.cfg.risk_guard,
            factor_names=self.factor_names or store_names,
        )
        self.optimizer = ConvexOptimizer(self.cfg, force_numpy=force_numpy)
        self._alpha_ema: np.ndarray | None = None
        self.last_diagnostics: dict[str, Any] = {}

    def reset(self) -> None:
        """清除上次实验的信号记忆、追高门槛与聚合诊断。"""
        self.shaper.reset()
        self.guard.reset()
        self._alpha_ema = None
        self.last_diagnostics = {}

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def build_weights(
        self,
        panel: Any,
        scores: np.ndarray,
        *,
        factor_returns: np.ndarray | None = None,
        dates: Sequence[Any] | None = None,
        last_hold: np.ndarray | None = None,
        reserve_cash: float = 1.0,
        progress_cb: Callable[[int, int, str], None] | None = None,
        feedback_fn: Callable[[int, np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        """逐日滚动求解目标权重矩阵 ``(T, N, order='F')``。

        Parameters
        ----------
        panel:
            研究面板（需提供 ``mask``、``fields``/``aux_fields``；字段缺失自动容错）。
        scores:
            ``(T, N)`` 原始信号；``cfg.seq_shape`` 为真时先经 :class:`SignalShaper`。
        factor_returns:
            可选 ``(T, K)`` Barra 因子日收益，用于驱动 :class:`DynamicRiskGuard`。
        dates:
            可选日期序列（默认取 ``panel.dates``），用于风险库协方差按日对齐。
        last_hold:
            第 0 日 ``w_prev``，保留实际现金比例。无反馈时续用上一日目标权重。
        reserve_cash:
            目标投资比例（``1 - 现金``），取值 ``(0, 1]``。
        feedback_fn:
            仅在 ``t = 0 .. T-2`` 求解后调用 ``feedback_fn(t, target.copy())``。
            目标在 t+1 日早盘执行，反馈的 t+1 日收盘实际权重直接作为该日 w_prev。
        """
        self.reset()
        strict_cov = self.require_covariance and self.cfg.risk_aversion > 0.0
        if strict_cov and self.risk_store is None:
            raise DataAlignmentError("正式风险实验需要 Barra 风险库 (risk_store)，禁止无协方差继续")
        cash_min = validate_stock_cash(reserve_cash, self.cfg.cash_buffer_max)
        n_days, n_symbols = panel.shape
        raw_scores = np.asarray(scores, dtype=np.float64)
        if raw_scores.shape != (n_days, n_symbols):
            raise ValueError(f"scores 形状 {raw_scores.shape} 与面板 {(n_days, n_symbols)} 不一致")
        date_list = tuple(str(d)[:10] for d in panel.dates)
        if len(date_list) != n_days:
            raise DataAlignmentError(f"dates 长度 {len(date_list)} 与面板交易日数 {n_days} 不一致")

        if dates is not None and tuple(str(d)[:10] for d in dates) != date_list:
            from factorlib.markets.stocks.profile import _normalize_date

            if tuple(map(_normalize_date, dates)) != tuple(map(_normalize_date, date_list)):
                raise DataAlignmentError("dates 与面板交易日错位")
        constituent = self._resolve_constituent_matrix(panel)
        bundle = self._resolve_exposures(panel)
        industry = bundle.industry_field
        suspend = self._resolve_suspend(panel)
        mkt_cap = _first_field(panel, _MKT_CAP_FIELD_CANDIDATES)
        resvol = _first_field(panel, _RESVOL_FIELD_CANDIDATES)
        spec_var, spec_source = self._resolve_spec_variance(panel)

        guard_state: RiskGuardState | None = None
        if factor_returns is not None and self.cfg.risk_guard.enabled:
            fr = np.asarray(factor_returns, dtype=np.float64)
            if fr.ndim != 2 or fr.shape[0] != n_days:
                raise ValueError(
                    f"factor_returns 形状 {fr.shape} 必须为 (T={n_days}, K) 的二维矩阵"
                )
            guard_state = self.guard.assess(
                fr, date_list, factor_names=self._guard_names(fr.shape[1])
            )

        diagnostics = _RunDiagnostics()
        weights = np.zeros((n_days, n_symbols), dtype=np.float64, order="F")
        prev = np.zeros(n_symbols, dtype=np.float64)
        if last_hold is not None:
            prev = np.asarray(last_hold, dtype=np.float64).ravel()
            if prev.size != n_symbols:
                raise ValueError(f"last_hold 长度 {prev.size} 与股票数 {n_symbols} 不一致")
            prev = np.where(np.isfinite(prev), np.clip(prev, 0.0, None), 0.0)
        self._alpha_ema = np.zeros(n_symbols, dtype=np.float64)

        for t, date in enumerate(date_list):
            cov_sqrt, cov_issue = self._factor_cov_sqrt(date, bundle)
            if strict_cov and cov_issue:
                raise DataAlignmentError(f"{date} factor_cov_sqrt 缺失或无效: {cov_issue}")
            mask_active = np.asarray(panel.mask[t], dtype=bool).copy()
            ind_row = industry[t] if industry is not None else None
            resvol_row = resvol[t] if resvol is not None else None
            cap_row = mkt_cap[t] if mkt_cap is not None else None
            shaped = self._shape_row(raw_scores[t], ind_row, resvol_row, cap_row, guard_state, t)

            wb_row, equal_proxy = self._benchmark_row(t, cap_row, mask_active, constituent)
            exposures_t = bundle.row(t) if bundle.names else None
            result = self.solve_one_day(
                shaped,
                exposures=exposures_t,
                industry=ind_row,
                spec_var=spec_var[t] if spec_var is not None else None,
                factor_cov_sqrt=cov_sqrt,
                wb=wb_row,
                w_prev=prev,
                alpha_ema=self._alpha_ema,
                mask_active=mask_active,
                mask_suspend=suspend[t] if suspend is not None else None,
                style_columns=bundle.style_columns,
                style_names=bundle.names,
                cash_buffer=cash_min,
            )
            weights[t] = result.weights
            diagnostics.record(date, result, cov_issue, equal_proxy)
            persistence = self.cfg.persistence
            self._alpha_ema = persistence * self._alpha_ema + (1.0 - persistence) * np.where(
                np.isfinite(shaped), shaped, 0.0
            )
            if feedback_fn is None:
                prev = result.weights
            elif t + 1 < n_days:
                prev = np.asarray(feedback_fn(t, result.weights.copy()), dtype=np.float64)
                if prev.shape != (n_symbols,) or not np.isfinite(prev).all() or np.any(prev < 0):
                    raise DataAlignmentError(
                        f"{date} 账本反馈必须为长度 {n_symbols} 的非负有限权重"
                    )
            if progress_cb is not None:
                progress_cb(t + 1, n_days, date)
        self.last_diagnostics = diagnostics.summary(
            store_present=self.risk_store is not None,
            spec_source=spec_source,
            benchmark_mode=self.cfg.benchmark_weight_mode,
            feedback_mode="ledger_feedback" if feedback_fn is not None else "target_proxy",
        )
        return weights

    def solve_one_day(
        self,
        scores_t: np.ndarray,
        *,
        exposures: np.ndarray | None = None,
        industry: np.ndarray | None = None,
        spec_var: np.ndarray | None = None,
        factor_cov_sqrt: np.ndarray | None = None,
        wb: np.ndarray | None = None,
        w_prev: np.ndarray | None = None,
        alpha_ema: np.ndarray | None = None,
        mask_active: np.ndarray | None = None,
        mask_suspend: np.ndarray | None = None,
        style_columns: Sequence[int] | None = None,
        style_names: Sequence[str] | None = None,
        cash_buffer: float = 0.0,
    ) -> OptimizerResult:
        """求解单日目标权重（``scores_t`` 应为已塑形的 alpha）。"""
        if (
            self.require_covariance
            and self.cfg.risk_aversion > 0.0
            and (factor_cov_sqrt is None or exposures is None)
        ):
            raise DataAlignmentError("正式风险实验单日求解需要 factor_cov_sqrt 与 exposures")
        return self.optimizer.solve(
            scores_t,
            w_prev=w_prev,
            wb=wb,
            exposures=exposures,
            industry=industry,
            spec_var=spec_var,
            factor_cov_sqrt=factor_cov_sqrt,
            style_columns=style_columns,
            style_names=style_names,
            alpha_ema=alpha_ema,
            mask_active=mask_active,
            mask_suspend=mask_suspend,
            cash_buffer=cash_buffer,
        )

    # ------------------------------------------------------------------
    # 内部：字段解析、塑形、基准与风险库
    # ------------------------------------------------------------------
    def _shape_row(
        self,
        row: np.ndarray,
        industry_row: np.ndarray | None,
        resvol_row: np.ndarray | None,
        cap_row: np.ndarray | None,
        guard_state: RiskGuardState | None,
        t: int,
    ) -> np.ndarray:
        """对单日截面塑形（含风控动态参数覆盖）。"""
        if self.cfg.seq_shape:
            if guard_state is not None:
                vol_weight, power, size_tilt = self.guard.apply(guard_state, t, self.cfg.shaper)
            else:
                vol_weight = float(self.cfg.shaper.vol_weight)
                power = float(self.cfg.shaper.power)
                size_tilt = 0.0
            return self.shaper.shape_scores(
                row,
                industry=industry_row,
                resvol=resvol_row,
                vol_weight=vol_weight,
                power=power,
                size=cap_row,
                size_tilt=size_tilt,
            )[0]
        shaped = np.asarray(row, dtype=np.float64).copy()
        if guard_state is not None and cap_row is not None:
            _, _, size_tilt = self.guard.apply(guard_state, t, self.cfg.shaper)
            if size_tilt != 0.0:
                shaped = shaped + size_tilt * centered_rank_scores(cap_row)
        return shaped

    def _guard_names(self, n_factors: int) -> tuple[str, ...]:
        """定位 SIZE 因子所需的因子名列表（优先构造参数，其次风险库）。"""
        if len(self.factor_names) == n_factors:
            return self.factor_names
        store_names = tuple(str(n) for n in getattr(self.risk_store, "factors", ()) or ())
        if len(store_names) == n_factors:
            return store_names
        return ()

    def _factor_cov_sqrt(
        self, date: str, bundle: _ExposureBundle
    ) -> tuple[np.ndarray | None, str | None]:
        """只有风险库提供的因子顺序才能与其协方差平方根直接配对。"""
        if self.risk_store is None:
            return None, "缺少 risk_store，无法获取因子协方差"
        if not bundle.from_risk_store or not bundle.names:
            return None, "风险库缺少因子顺序"
        getter = getattr(self.risk_store, "get_factor_cov_sqrt", None)
        if getter is None:
            return None, "风险库缺少 get_factor_cov_sqrt"
        try:
            sqrt = getter(date)
        except (KeyError, FileNotFoundError) as exc:
            return None, f"因子协方差缺失 ({type(exc).__name__})"
        if sqrt is None:
            return None, "因子协方差缺失"
        try:
            arr = np.asarray(sqrt)
            if arr.dtype.kind not in "iuf":
                return None, "因子协方差平方根必须为实数矩阵"
            arr = np.asarray(arr, dtype=np.float64)
        except (TypeError, ValueError, OverflowError):
            return None, "因子协方差平方根无法转换为数值矩阵"
        expected = (len(bundle.names), len(bundle.names))
        if arr.shape != expected:
            return None, f"因子协方差平方根形状 {arr.shape} 与 {expected} 不匹配"
        if not np.isfinite(arr).all():
            return None, "因子协方差平方根含非有限值"
        return arr, None

    def _resolve_exposures(self, panel: Any) -> _ExposureBundle:
        """构建按需重建的因子暴露 bundle（优先风险库 42 因子结构）。"""
        n_days, n_symbols = panel.shape
        store = self.risk_store
        store_names = tuple(str(n) for n in getattr(store, "factors", ()) or ())
        industry_field = _first_field(panel, _INDUSTRY_FIELD_CANDIDATES)
        if store is not None and store_names:
            styles = getattr(store, "style_factors", None)
            style_set = {
                str(n).upper() for n in (STOCK_STYLE_FACTORS if styles is None else styles)
            }
            style_cols: list[int] = []
            style_mats: list[np.ndarray] = []
            industry_cols: list[int] = []
            industry_codes: list[int] = []
            country_cols: list[int] = []
            for col, name in enumerate(store_names):
                upper = name.upper()
                if upper in style_set:
                    field = _first_field(panel, (f"barra_{name.lower()}",))
                    if field is None:
                        continue
                    style_cols.append(col)
                    style_mats.append(field)
                elif upper == "COUNTRY":
                    country_cols.append(col)
                elif name.isdigit():
                    industry_cols.append(col)
                    industry_codes.append(int(name))
            return _ExposureBundle(
                names=store_names,
                style_columns=tuple(style_cols),
                style_mats=tuple(style_mats),
                industry_columns=tuple(industry_cols),
                industry_codes=tuple(industry_codes),
                country_columns=tuple(country_cols),
                industry_field=industry_field,
                n_symbols=n_symbols,
                from_risk_store=True,
            )

        style_cols = []
        style_mats = []
        names: list[str] = []
        external = self.style_exposures
        if isinstance(external, Mapping):
            for key, value in external.items():
                mat = np.asarray(value, dtype=np.float64)
                if mat.shape != (n_days, n_symbols):
                    raise ValueError(
                        f"style_exposures[{key!r}] 形状 {mat.shape} 与面板 "
                        f"{(n_days, n_symbols)} 不一致"
                    )
                names.append(str(key).upper())
                style_cols.append(len(names) - 1)
                style_mats.append(mat)
        elif external is not None:
            arr = np.asarray(external, dtype=np.float64)
            if arr.ndim == 2:
                arr = arr[:, :, None]
            if arr.ndim != 3 or arr.shape[:2] != (n_days, n_symbols):
                raise ValueError(f"style_exposures 形状 {arr.shape} 必须为 (T, N, K) 或 (T, N)")
            for k in range(arr.shape[2]):
                names.append(
                    STOCK_STYLE_FACTORS[k] if k < len(STOCK_STYLE_FACTORS) else f"STYLE{k}"
                )
                style_cols.append(k)
                style_mats.append(arr[:, :, k])
        else:
            for name in STOCK_STYLE_FACTORS:
                field = _first_field(panel, (f"barra_{name.lower()}",))
                if field is None:
                    continue
                names.append(name)
                style_cols.append(len(names) - 1)
                style_mats.append(field)
        return _ExposureBundle(
            names=tuple(names),
            style_columns=tuple(style_cols),
            style_mats=tuple(style_mats),
            industry_columns=(),
            industry_codes=(),
            country_columns=(),
            industry_field=industry_field,
            n_symbols=n_symbols,
            from_risk_store=False,
        )

    def _resolve_suspend(self, panel: Any) -> np.ndarray | None:
        """读取停牌标记矩阵（多别名容错，缺失返回 ``None``）。"""
        raw = _first_field(panel, _SUSPEND_FIELD_CANDIDATES)
        if raw is None:
            return None
        return np.isfinite(raw) & (raw > 0.5)

    def _resolve_spec_variance(self, panel: Any) -> tuple[np.ndarray | None, str]:
        """优先使用面板上的方差或波动率，其次使用对齐后的风险库方差。"""
        if not self.cfg.include_specific_risk:
            return None, "none"
        raw = _first_field(panel, _SPEC_VAR_FIELD_CANDIDATES)
        source = "panel_field"
        if raw is None:
            raw = _first_field(panel, ("spec_vol_ewma", "barra_spec_vol"))
            source = "panel_vol"
        if raw is None:
            loader = getattr(self.risk_store, "load_specific_variance", None)
            if loader is None:
                return None, "none"
            try:
                raw = loader(panel.dates, panel.symbols)
            except (FileNotFoundError, KeyError):
                return None, "none"
            if raw is None:
                return None, "none"
            source = "risk_store"
        values = np.asarray(raw, dtype=np.float64)
        if values.shape != panel.shape:
            raise DataAlignmentError(f"特质风险形状 {values.shape} 与面板 {panel.shape} 不匹配")
        if source == "panel_vol":
            values = np.square(np.maximum(values, 0.0))
        return values, source

    def _resolve_constituent_matrix(self, panel: Any) -> np.ndarray | None:
        """全时段校验发生在第一日求解前，避免中途切换基准。"""
        if self.cfg.benchmark_weight_mode != "constituent":
            return None
        raw = self.benchmark_weights
        if raw is None:
            from factorlib.markets.stocks.profile import StocksProfile

            raw = StocksProfile._load_benchmark_weights(self.cfg, panel)
        elif hasattr(raw, "columns"):
            from factorlib.markets.stocks.profile import _normalize_date, _symbol_key

            if tuple(map(_symbol_key, raw.columns)) != tuple(map(_symbol_key, panel.symbols)):
                raise DataAlignmentError("constituent 权重证券顺序与面板错位")
            if hasattr(raw, "index") and tuple(map(_normalize_date, raw.index)) != tuple(
                map(_normalize_date, panel.dates)
            ):
                raise DataAlignmentError("constituent 权重日期与面板错位")
        return _validate_constituents(raw, panel.shape)

    def _benchmark_row(
        self,
        t: int,
        cap_row: np.ndarray | None,
        mask_active: np.ndarray,
        constituent: np.ndarray | None,
    ) -> tuple[np.ndarray | None, bool]:
        """返回基准权重与是否使用等权回退。"""
        mode = self.cfg.benchmark_weight_mode
        if mode == "absolute_neutral":
            return None, False
        if mode == "constituent":
            if constituent is None:
                raise ConfigError("constituent 缺少真实成分权重")
            return constituent[t], False
        proxy = self._proxy_benchmark_row(cap_row, mask_active)
        if proxy is None:
            return self._equal_benchmark_row(mask_active), True
        return proxy, False

    def _proxy_benchmark_row(
        self, cap_row: np.ndarray | None, mask_active: np.ndarray
    ) -> np.ndarray | None:
        """按市值排序取 ``proxy_rank_range`` 段并归一化的基准代理。"""
        if cap_row is None or self.cfg.proxy_rank_range is None:
            return None
        valid = mask_active & np.isfinite(cap_row) & (cap_row > 0.0)
        candidates = np.flatnonzero(valid)
        if candidates.size == 0:
            return None
        order = candidates[np.argsort(-cap_row[candidates], kind="mergesort")]
        lo = max(1, int(self.cfg.proxy_rank_range[0]))
        hi = min(int(order.size), int(self.cfg.proxy_rank_range[1]))
        if lo > hi:
            return None
        selected = order[lo - 1 : hi]
        caps = cap_row[selected]
        total = float(np.sum(caps))
        if total <= _EPS:
            return None
        row = np.zeros(cap_row.size, dtype=np.float64)
        row[selected] = caps / total
        return row

    def _equal_benchmark_row(self, mask_active: np.ndarray) -> np.ndarray:
        """等权基准兜底（无市值字段或代理区间为空时使用）。"""
        row = np.zeros(mask_active.size, dtype=np.float64)
        selected = np.flatnonzero(mask_active)
        if selected.size == 0:
            return row
        row[selected] = 1.0 / float(selected.size)
        return row
