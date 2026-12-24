"""单期 Barra 低秩 QP、求解器调度与降级诊断。"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from factorlib.core.errors import ConfigError, DataAlignmentError
from factorlib.core.optimizer_base import CvxpySolverRunner, average_rank_1d, mosek_license_env
from factorlib.core.optimizer_base import available_cvxpy_solvers as available_cvxpy_solvers

from .config import ConvexOptimizerConfig

try:  # pragma: no cover - 依赖探测分支
    import cvxpy as cp
except ImportError:  # pragma: no cover - 无 cvxpy 的纯 NumPy 环境
    cp = None

_EPS = 1e-12


def _get_cvxpy() -> Any:
    # 同时支持旧模块入口和求解器模块的依赖探测。
    from . import cp as package_cp

    if cp is None or package_cp is None:
        raise RuntimeError(
            '当前环境缺少 cvxpy，请执行 pip install -e ".[barra]" 安装 Barra 优化依赖，'
            "或显式设置 force_numpy=True。"
        )
    return cp


def _vector_or_none(value: Any, n_symbols: int, name: str) -> np.ndarray | None:
    """把可选的一维向量转换为 float64 数组并校验长度。"""
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.float64).ravel()
    if arr.size != n_symbols:
        raise ValueError(f"{name} 长度 {arr.size} 与股票数 {n_symbols} 不一致")
    return arr


def _bool_vector(value: Any, n_symbols: int, name: str, default: bool) -> np.ndarray:
    """把可选的布尔掩码转换为定长 bool 数组。"""
    if value is None:
        return np.full(n_symbols, default, dtype=bool)
    arr = np.asarray(value)
    if arr.size != n_symbols:
        raise ValueError(f"{name} 长度 {arr.size} 与股票数 {n_symbols} 不一致")
    return arr.astype(bool).ravel().copy()


def _solve_ratio(total: float) -> float:
    """安全倒数：避免除零产生的 inf/nan。"""
    return 0.0 if abs(total) <= _EPS else 1.0 / total


def _validate_constituents(raw: Any, shape: tuple[int, ...]) -> np.ndarray:
    try:
        values = np.asarray(raw)
        if values.dtype.kind not in "iuf":
            raise DataAlignmentError("constituent 权重必须为数值矩阵")
        weights = np.asarray(values, dtype=np.float64)
    except (ValueError, TypeError, OverflowError) as exc:
        raise DataAlignmentError("constituent 权重必须为数值矩阵") from exc
    if weights.shape != shape:
        raise DataAlignmentError(f"benchmark_weights 形状 {weights.shape} 与 {shape} 不匹配")
    totals = weights.sum(axis=-1)
    if not np.all(np.isfinite(totals)) or np.any(totals <= _EPS) or np.any(weights < 0):
        raise DataAlignmentError("constituent 每日权重必须有限、非负且总和为正")
    return weights


@dataclass
class OptimizerResult:
    """单日优化求解结果。

    Attributes
    ----------
    weights:
        ``(N,)`` 目标权重（纯多头、已满足求解后的可行性截断）。
    objective:
        目标函数值（最大化方向；NumPy 降级路径为解析复算值）。
    solver_used:
        实际使用的求解器名称（``MOSEK`` / ``CLARABEL`` / ``OSQP`` / ``NUMPY`` / ``FALLBACK``）。
    fallback_level:
        容错层级：1=硬约束求解成功，2=引入 L1 松弛，3=持仓归一化保底，0=纯 NumPy 降级。
    status:
        求解状态字符串（``optimal`` / ``fallback`` / ``optimal_numpy`` 等）。
    diagnostics:
        诊断信息（现金缓冲、换手、风格偏离、初始建仓豁免等）。
    """

    weights: np.ndarray
    objective: float
    solver_used: str
    fallback_level: int
    status: str
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _SolveContext:
    """单日求解的规范化输入上下文（内部使用）。"""

    alpha: np.ndarray
    alpha_ema: np.ndarray | None
    w_prev: np.ndarray
    wb: np.ndarray | None
    w_base: np.ndarray
    exposures: np.ndarray | None
    style_columns: tuple[int, ...]
    style_names: tuple[str, ...]
    industry: np.ndarray | None
    spec_var: np.ndarray | None
    factor_cov_sqrt: np.ndarray | None
    mask_locked: np.ndarray
    cash_min: float
    use_active_bound: bool
    initial_build: bool
    max_single: float
    max_active: float

    @property
    def n_symbols(self) -> int:
        return int(self.alpha.size)


class ConvexOptimizer:
    """凸优化求解器（Barra 低秩协方差 QP）。

    目标函数（单期，最大化）::

        alpha_scale * alpha^T w
        - trade_penalty_scale * (buy_pen * sum(b) + sell_pen * sum(s))
        - hurdle_penalty * sum(max(alpha - ema_alpha, 0) * b)
        - risk_aversion/2 * (||L^T X^T (w - w_base)||^2 + sum(spec_var * (w - w_base)^2))

    其中 ``b, s >= 0`` 且 ``b - s = w - w_prev``。约束覆盖满仓/现金缓冲、单票上限、
    主动权重上限、风格/行业偏离、换手上限、停牌与不可投资锁定。
    """

    def __init__(
        self,
        cfg: ConvexOptimizerConfig | None = None,
        *,
        force_numpy: bool = False,
    ) -> None:
        self.cfg = cfg if cfg is not None else ConvexOptimizerConfig()
        self.force_numpy = bool(force_numpy)
        self._solver_runner = CvxpySolverRunner(
            solver_priority=self.cfg.solver_priority,
            max_iterations=int(self.cfg.max_iterations),
            mosek_license_file=self.cfg.mosek_license_file,
            mosek_num_threads=self.cfg.mosek_num_threads,
        )

    # ------------------------------------------------------------------
    # 公开求解入口
    # ------------------------------------------------------------------
    def solve(
        self,
        alpha: np.ndarray,
        *,
        w_prev: np.ndarray | None = None,
        wb: np.ndarray | None = None,
        exposures: np.ndarray | None = None,
        industry: np.ndarray | None = None,
        spec_var: np.ndarray | None = None,
        factor_cov_sqrt: np.ndarray | None = None,
        style_columns: Sequence[int] | None = None,
        style_names: Sequence[str] | None = None,
        alpha_ema: np.ndarray | None = None,
        mask_active: np.ndarray | None = None,
        mask_suspend: np.ndarray | None = None,
        cash_buffer: float | None = None,
    ) -> OptimizerResult:
        """求解单日目标权重。

        Parameters
        ----------
        alpha:
            ``(N,)`` 当日预期收益/塑形后信号；非有限处视为不可投资。
        w_prev:
            漂移后的真实持仓 ``(N,)``（昨日收盘盯市后的权重）。
        wb:
            基准权重 ``(N,)``；``None`` 或 ``absolute_neutral`` 模式时按绝对中性处理。
        exposures:
            ``(N, K)`` 因子暴露矩阵（与 ``factor_cov_sqrt``/``style_columns`` 对齐）。
        industry:
            ``(N,)`` 行业编码；缺失用 NaN 表示。
        spec_var:
            ``(N,)`` 特质方差（日频方差量纲）。
        factor_cov_sqrt:
            ``(K, K)`` 因子协方差平方根 ``L``，满足 ``L L^T = F``。
        style_columns:
            风格因子在 ``exposures`` 中的列下标（默认全部列）。
        style_names:
            与 ``exposures`` 列或 ``style_columns`` 对齐的风格名（用于偏离覆盖）。
        alpha_ema:
            alpha 的慢速 EMA（用于防追高跳升门槛）。
        mask_active:
            可投资掩码（universe）；``None`` 表示全部可投资。
        mask_suspend:
            停牌掩码；受 ``respect_t_close_suspend`` 控制是否锁定。
        cash_buffer:
            现金缓冲下界（默认 0），上界为 ``cfg.cash_buffer_max``。
        """
        ctx = self._build_context(
            alpha,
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
        if self.force_numpy:
            return self._solve_numpy(ctx)
        return self._solve_cvxpy(ctx)

    # ------------------------------------------------------------------
    # 输入规范化
    # ------------------------------------------------------------------
    def _build_context(
        self,
        alpha: Any,
        *,
        w_prev: Any,
        wb: Any,
        exposures: Any,
        industry: Any,
        spec_var: Any,
        factor_cov_sqrt: Any,
        style_columns: Sequence[int] | None,
        style_names: Sequence[str] | None,
        alpha_ema: Any,
        mask_active: Any,
        mask_suspend: Any,
        cash_buffer: float | None,
    ) -> _SolveContext:
        alpha_arr = np.asarray(alpha, dtype=np.float64).ravel()
        n = int(alpha_arr.size)
        if n == 0:
            raise ValueError("alpha 不能为空")

        prev = _vector_or_none(w_prev, n, "w_prev")
        if prev is None:
            prev = np.zeros(n, dtype=np.float64)
        prev = np.where(np.isfinite(prev), np.clip(prev, 0.0, None), 0.0)

        active = _bool_vector(mask_active, n, "mask_active", True)
        investable = active & np.isfinite(alpha_arr)
        alpha_clean = np.where(investable, alpha_arr, 0.0)

        suspend = _bool_vector(mask_suspend, n, "mask_suspend", False)
        locked = ~investable | suspend if self.cfg.respect_t_close_suspend else ~investable

        if self.cfg.benchmark_weight_mode == "constituent":
            if wb is None:
                raise ConfigError("constituent 单日求解必须提供真实权重 wb")
            wb_arr = _validate_constituents(wb, (n,))
            wb_arr = wb_arr / wb_arr.sum()
        else:
            wb_arr = _vector_or_none(wb, n, "wb")
        if wb_arr is not None:
            wb_arr = np.where(np.isfinite(wb_arr), wb_arr, 0.0)
        if self.cfg.benchmark_weight_mode == "absolute_neutral" or wb_arr is None:
            neutral = True
            w_base = np.zeros(n, dtype=np.float64)
        else:
            neutral = False
            w_base = wb_arr.copy()

        ema_arr = _vector_or_none(alpha_ema, n, "alpha_ema")
        if ema_arr is not None:
            ema_arr = np.where(np.isfinite(ema_arr), ema_arr, 0.0)

        expo: np.ndarray | None = None
        style_cols: tuple[int, ...] = ()
        col_names: tuple[str, ...] = ()
        if exposures is not None:
            arr = np.asarray(exposures, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            if arr.ndim != 2 or arr.shape[0] != n:
                raise ValueError(f"exposures 形状非法: {arr.shape}, 期望 (N={n}, K)")
            if arr.shape[1] > 0:
                expo = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if expo is not None:
            if style_columns is None:
                style_cols = tuple(range(expo.shape[1]))
            else:
                style_cols = tuple(int(c) for c in style_columns)
                if any(c < 0 or c >= expo.shape[1] for c in style_cols):
                    raise ValueError("style_columns 存在越界下标")
            raw_names = tuple(str(x) for x in style_names) if style_names else ()
            if len(raw_names) == expo.shape[1]:
                col_names = tuple(raw_names[c].upper() for c in style_cols)
            elif len(raw_names) == len(style_cols):
                col_names = tuple(x.upper() for x in raw_names)
            else:
                col_names = tuple(f"STYLE_{c}" for c in style_cols)

        ind_arr: np.ndarray | None = None
        if industry is not None:
            raw_ind = np.asarray(industry, dtype=np.float64).ravel()
            if raw_ind.size != n:
                raise ValueError(f"industry 长度 {raw_ind.size} 与股票数 {n} 不一致")
            ind_arr = np.where(np.isfinite(raw_ind), np.rint(raw_ind), -1.0)

        sv: np.ndarray | None = None
        if spec_var is not None and self.cfg.include_specific_risk:
            raw_sv = np.asarray(spec_var, dtype=np.float64).ravel()
            if raw_sv.size != n:
                raise ValueError(f"spec_var 长度 {raw_sv.size} 与股票数 {n} 不一致")
            usable = np.isfinite(raw_sv) & (raw_sv >= 0.0)
            if np.any(usable):
                sv = np.where(usable, raw_sv, 0.0)

        cov_sqrt: np.ndarray | None = None
        if factor_cov_sqrt is not None:
            if expo is None:
                raise DataAlignmentError("factor_cov_sqrt 缺少匹配的 exposures")
            arr = np.asarray(factor_cov_sqrt, dtype=np.float64)
            if arr.shape != (expo.shape[1], expo.shape[1]):
                raise DataAlignmentError(
                    f"factor_cov_sqrt 形状 {arr.shape} 必须为 ({expo.shape[1]}, {expo.shape[1]})"
                )
            if not np.all(np.isfinite(arr)):
                raise DataAlignmentError("factor_cov_sqrt 必须为有限数值矩阵")
            cov_sqrt = arr

        cash_min = 0.0 if cash_buffer is None else float(cash_buffer)
        if not np.isfinite(cash_min) or cash_min < 0.0:
            raise ConfigError(f"cash_buffer 必须 >= 0, 实际 {cash_min}")
        if cash_min > float(self.cfg.cash_buffer_max) + 1e-12:
            raise ConfigError(
                f"cash_buffer={cash_min} 超过 optimizer.cash_buffer_max={self.cfg.cash_buffer_max}"
            )

        initial_build = float(np.sum(np.abs(prev))) <= 1e-12
        return _SolveContext(
            alpha=alpha_clean,
            alpha_ema=ema_arr,
            w_prev=prev,
            wb=wb_arr,
            w_base=w_base,
            exposures=expo,
            style_columns=style_cols,
            style_names=col_names,
            industry=ind_arr,
            spec_var=sv,
            factor_cov_sqrt=cov_sqrt,
            mask_locked=locked,
            cash_min=cash_min,
            use_active_bound=not neutral,
            initial_build=initial_build,
            max_single=float(self.cfg.max_single_weight),
            max_active=float(self.cfg.max_active_weight),
        )

    # ------------------------------------------------------------------
    # 纯 NumPy 降级路径
    # ------------------------------------------------------------------
    def _solve_numpy(self, ctx: _SolveContext) -> OptimizerResult:
        """信号排序 + 上限截断 + 逐次归一化的纯 NumPy 目标权重构造。"""
        cash = min(max(ctx.cash_min, 0.0), float(self.cfg.cash_buffer_max))
        invest = 1.0 - cash
        prev = ctx.w_prev
        w = prev.copy()
        free = ~ctx.mask_locked
        turnover_clipped = False
        if np.any(free):
            target_free = invest - float(np.sum(w[ctx.mask_locked]))
            target_free = max(0.0, min(target_free, float(np.count_nonzero(free)) * ctx.max_single))
            pref = _preference_scores(ctx.alpha[free])
            if ctx.use_active_bound and ctx.wb is not None:
                wb_free = ctx.wb[free]
                lo = np.maximum(0.0, wb_free - ctx.max_active)
                hi = np.minimum(ctx.max_single, wb_free + ctx.max_active)
            else:
                lo = np.zeros(int(np.count_nonzero(free)), dtype=np.float64)
                hi = np.full(int(np.count_nonzero(free)), ctx.max_single, dtype=np.float64)
            lo = np.minimum(lo, hi)
            w[free] = _allocate_with_bounds(pref, lo, hi, target_free)
        else:
            w[:] = prev
        if not ctx.initial_build:
            diff = w - prev
            gross = float(np.sum(np.abs(diff)))
            if gross > float(self.cfg.max_daily_turnover) and gross > _EPS:
                w = prev + (float(self.cfg.max_daily_turnover) / gross) * diff
                turnover_clipped = True
        w = np.clip(np.where(np.isfinite(w), w, 0.0), 0.0, ctx.max_single)
        if np.any(ctx.mask_locked):
            w[ctx.mask_locked] = ctx.w_prev[ctx.mask_locked]
        w = self._apply_hysteresis_band(ctx, w, cash)
        w = np.ascontiguousarray(w, dtype=np.float64)
        return self._result(
            ctx,
            w,
            cash=1.0 - float(w.sum()),
            solver="NUMPY",
            level=0,
            status="optimal_numpy",
            reason="force_numpy=True",
            turnover_clipped=turnover_clipped,
        )

    def _solve_cvxpy(self, ctx: _SolveContext) -> OptimizerResult:
        cvxpy = _get_cvxpy()
        solvers = self._solver_order()
        attempts: list[str] = []
        last_error = "无可用求解器"
        solve_errors: tuple[type[Exception], ...] = (
            cvxpy.error.SolverError,
            cvxpy.error.DCPError,
            cvxpy.error.DGPError,
            cvxpy.error.DPPError,
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            ArithmeticError,
        )
        for level in (1, 2):
            if level == 2 and not self.cfg.allow_slack_fallback:
                break
            problem, variables = self._build_problem(ctx, relaxed=(level == 2))
            for solver in solvers:
                attempts.append(solver)
                errors = solve_errors
                try:
                    if solver == "MOSEK":
                        import mosek

                        errors = (*solve_errors, mosek.Error)
                    with self._mosek_license_env():
                        problem.solve(solver=solver, **self._solver_kwargs(solver))
                except errors as exc:
                    last_error = f"{solver}: {type(exc).__name__}: {exc}"
                    continue
                status = str(problem.status)
                if status in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE):
                    raw = variables["w"].value
                    if raw is None or not np.all(np.isfinite(raw)):
                        last_error = f"{solver}: 求解权重缺失或非有限"
                        continue
                    cash = self._cash_value(variables, ctx)
                    weights = self._postprocess_weights(raw, ctx)
                    weights = self._apply_hysteresis_band(ctx, weights, cash)
                    tolerance = 1e-4
                    if level == 1 and not self._feasible_within_tolerance(
                        ctx, weights, cash, tol=tolerance
                    ):
                        last_error = f"{solver}: 解未满足硬约束, 降级至松弛层级"
                        continue
                    if abs(float(np.sum(weights)) - (1.0 - cash)) > tolerance:
                        last_error = (
                            f"{solver}: 权重和 {float(np.sum(weights)):.6f} 与满仓目标不一致"
                        )
                        continue
                    result = self._result(
                        ctx,
                        weights,
                        cash=cash,
                        solver=solver,
                        level=level,
                        status=status,
                        slack=self._slack_total(variables["slacks"]),
                        reason=last_error if len(attempts) > 1 else None,
                        attempts=tuple(attempts),
                    )
                    result.diagnostics["solver_objective"] = problem.value
                    return result
                last_error = f"{solver}: status={status}"
        return self._fallback_result(ctx, reason=last_error, attempts=tuple(attempts))

    def _apply_hysteresis_band(
        self,
        ctx: _SolveContext,
        weights: np.ndarray,
        cash: float,
    ) -> np.ndarray:
        """启用滞回带时，保留带内旧持仓并重分配剩余权重。"""
        band = float(self.cfg.hysteresis_band)
        if band <= 0.0 or ctx.initial_build:
            return weights
        free = ~ctx.mask_locked
        hold_mask = free & (np.abs(weights - ctx.w_prev) < band)
        if not np.any(hold_mask):
            return weights
        trade_mask = free & (~hold_mask)
        if not np.any(trade_mask):
            return weights
        out = weights.copy()
        out[hold_mask] = np.clip(ctx.w_prev[hold_mask], 0.0, ctx.max_single)
        target_total = max(0.0, 1.0 - float(cash))
        fixed_sum = float(np.sum(out[~trade_mask]))
        rem_target = target_total - fixed_sum
        n_trade = int(np.count_nonzero(trade_mask))
        if rem_target < -1e-6 or rem_target > n_trade * ctx.max_single + 1e-6:
            return weights
        rem_target = max(0.0, min(rem_target, n_trade * ctx.max_single))
        pref = np.clip(weights[trade_mask], 0.0, None)
        if float(np.sum(pref)) <= _EPS:
            pref = np.ones(n_trade, dtype=np.float64)
        out[trade_mask] = _allocate_with_bounds(
            pref,
            np.zeros(n_trade, dtype=np.float64),
            np.full(n_trade, ctx.max_single, dtype=np.float64),
            rem_target,
        )
        return np.ascontiguousarray(out, dtype=np.float64)

    def _solver_order(self) -> list[str]:
        """按配置优先级筛选当前环境已安装的 cvxpy 求解器。"""
        return self._solver_runner.solver_order()

    def _solver_kwargs(self, solver: str) -> dict[str, Any]:
        """构造求解器专属参数（MOSEK 默认单线程）。"""
        return self._solver_runner.solver_kwargs(solver)

    @contextlib.contextmanager
    def _mosek_license_env(self) -> Any:
        """在求解期间临时指向 ``MOSEKLM_LICENSE_FILE``（退出后还原）。"""
        with mosek_license_env(self.cfg.mosek_license_file):
            yield

    def _build_problem(self, ctx: _SolveContext, *, relaxed: bool) -> tuple[Any, dict[str, Any]]:
        """构造 cvxpy 问题；``relaxed=True`` 时引入风格/行业/换手的 L1 松弛。"""
        assert cp is not None
        n = ctx.n_symbols
        w = cp.Variable(n)
        buy = cp.Variable(n, nonneg=True)
        sell = cp.Variable(n, nonneg=True)
        cash = cp.Variable()
        constraints: list[Any] = [
            cp.sum(w) == 1.0 - cash,
            cash >= ctx.cash_min,
            cash <= float(self.cfg.cash_buffer_max),
            w >= 0.0,
            w <= ctx.max_single,
            buy - sell == w - ctx.w_prev,
        ]
        style_slacks: list[Any] = []
        industry_slacks: list[Any] = []
        turnover_slacks: list[Any] = []
        locked = np.flatnonzero(ctx.mask_locked)
        if locked.size > 0:
            constraints.append(w[locked] == ctx.w_prev[locked])
        if ctx.use_active_bound and ctx.wb is not None:
            constraints.append(cp.abs(w - ctx.wb) <= ctx.max_active)
        self._append_exposure_constraints(
            constraints, w, ctx, relaxed, style_slacks, industry_slacks
        )
        if not ctx.initial_build:
            if relaxed:
                turnover_slack = cp.Variable(nonneg=True)
                constraints.append(
                    cp.sum(buy + sell) <= float(self.cfg.max_daily_turnover) + turnover_slack
                )
                turnover_slacks.append(turnover_slack)
            else:
                constraints.append(cp.sum(buy + sell) <= float(self.cfg.max_daily_turnover))

        objective: Any = float(self.cfg.alpha_scale) * cp.sum(cp.multiply(ctx.alpha, w))
        buy_pen, sell_pen = self.cfg.asymmetric_trade_penalty
        objective -= self.cfg.trade_penalty_scale * (
            buy_pen * cp.sum(buy) + sell_pen * cp.sum(sell)
        )
        if ctx.alpha_ema is not None and self.cfg.buy_hurdle and float(self.cfg.hurdle_penalty) > 0:
            jump = np.maximum(ctx.alpha - ctx.alpha_ema, 0.0)
            if np.any(jump > 0.0):
                objective = objective - float(self.cfg.hurdle_penalty) * cp.sum(
                    cp.multiply(jump, buy)
                )
        if float(self.cfg.risk_aversion) > 0.0:
            objective = objective - 0.5 * float(self.cfg.risk_aversion) * self._risk_expression(
                w, ctx
            )

        slack_terms = style_slacks + industry_slacks + turnover_slacks
        if slack_terms:
            slack_total = slack_terms[0]
            for term in slack_terms[1:]:
                slack_total = slack_total + term
            objective = objective - float(self.cfg.slack_penalty) * slack_total

        problem = cp.Problem(cp.Maximize(objective), constraints)
        return problem, {"w": w, "cash": cash, "slacks": slack_terms}

    def _append_exposure_constraints(
        self,
        constraints: list[Any],
        var: Any,
        ctx: _SolveContext,
        relaxed: bool,
        style_slacks: list[Any],
        industry_slacks: list[Any],
    ) -> None:
        """追加风格与行业暴露偏离约束（可带 L1 松弛）。"""
        assert cp is not None
        if ctx.exposures is not None:
            for pos, col in enumerate(ctx.style_columns):
                delta = self._style_delta(ctx.style_names[pos])
                dev = cp.sum(cp.multiply(ctx.exposures[:, col], var - ctx.w_base))
                if relaxed:
                    slack = cp.Variable(nonneg=True)
                    constraints.append(dev <= delta + slack)
                    constraints.append(dev >= -delta - slack)
                    style_slacks.append(slack)
                else:
                    constraints.append(dev <= delta)
                    constraints.append(dev >= -delta)
        if ctx.industry is not None:
            valid_codes = np.unique(ctx.industry[ctx.industry >= 0.0])
            delta_ind = float(self.cfg.industry_deviation)
            for code in valid_codes:
                indicator = (ctx.industry == code).astype(np.float64)
                dev = cp.sum(cp.multiply(indicator, var - ctx.w_base))
                if relaxed:
                    slack = cp.Variable(nonneg=True)
                    constraints.append(dev <= delta_ind + slack)
                    constraints.append(dev >= -delta_ind - slack)
                    industry_slacks.append(slack)
                else:
                    constraints.append(dev <= delta_ind)
                    constraints.append(dev >= -delta_ind)

    def _style_delta(self, name: str) -> float:
        """取风格偏离上限（``style_deviation_overrides`` 覆盖默认值）。"""
        overrides = self.cfg.style_deviation_overrides
        return float(overrides.get(str(name).upper(), self.cfg.style_deviation_default))

    def _risk_expression(self, var: Any, ctx: _SolveContext) -> Any:
        """构造低秩因子风险 + 对角特质风险二次型 ``||L^T y||^2 + sum(spec_var*resid^2)``。"""
        assert cp is not None
        expr: Any = 0.0
        residual = var - ctx.w_base
        if ctx.exposures is not None and ctx.factor_cov_sqrt is not None:
            y = ctx.exposures.T @ residual
            expr += cp.sum_squares(ctx.factor_cov_sqrt.T @ y)
        if ctx.spec_var is not None:
            expr += cp.sum(cp.multiply(ctx.spec_var, cp.square(residual)))
        return expr

    def _cash_value(self, variables: dict[str, Any], ctx: _SolveContext) -> float:
        """读取求解后的现金缓冲并裁剪到合法区间。"""
        cash = variables["cash"].value
        if cash is None:
            return float(ctx.cash_min)
        return float(
            np.clip(float(np.asarray(cash).ravel()[0]), ctx.cash_min, self.cfg.cash_buffer_max)
        )

    def _slack_total(self, slacks: Sequence[Any]) -> float:
        """统计松弛变量总量（用于诊断）。"""
        total = 0.0
        for slack in slacks:
            value = getattr(slack, "value", None)
            if value is not None:
                total += max(0.0, float(np.asarray(value).ravel()[0]))
        return float(total)

    def _postprocess_weights(self, raw: Any, ctx: _SolveContext) -> np.ndarray:
        """求解结果数值清理：去 NaN、截断到 ``[0, max_single]``、回填锁定持仓。"""
        weights = np.asarray(raw, dtype=np.float64).ravel()
        weights = np.where(np.isfinite(weights), weights, 0.0)
        weights = np.clip(weights, 0.0, ctx.max_single)
        if np.any(ctx.mask_locked):
            weights[ctx.mask_locked] = ctx.w_prev[ctx.mask_locked]
        return np.ascontiguousarray(weights, dtype=np.float64)

    def _fallback_weights(self, ctx: _SolveContext) -> np.ndarray:
        """Level3 保底权重：``w_prev`` 归一化（无持仓时按等权建仓）。"""
        invest = 1.0 - min(max(ctx.cash_min, 0.0), float(self.cfg.cash_buffer_max))
        prev = ctx.w_prev
        total = float(np.sum(prev))
        if total > _EPS:
            weights = prev * (invest * _solve_ratio(total))
        else:
            weights = np.zeros(ctx.n_symbols, dtype=np.float64)
            free = ~ctx.mask_locked
            count = int(np.count_nonzero(free))
            if count > 0:
                weights[free] = min(invest / float(count), ctx.max_single)
        return self._postprocess_weights(weights, ctx)

    def _fallback_result(
        self,
        ctx: _SolveContext,
        *,
        reason: str,
        attempts: tuple[str, ...] = (),
    ) -> OptimizerResult:
        if ctx.initial_build:
            if self.cfg.benchmark_weight_mode == "constituent":
                raise ConfigError(f"constituent 初始建仓求解失败，禁止等权回退: {reason}")
            reason += "；无历史持仓，回退等权建仓"
        weights = self._fallback_weights(ctx)
        return self._result(
            ctx,
            weights,
            cash=1.0 - float(weights.sum()),
            solver="FALLBACK",
            level=3,
            status="fallback",
            reason=reason,
            attempts=attempts,
        )

    def _result(
        self,
        ctx: _SolveContext,
        weights: np.ndarray,
        *,
        cash: float,
        solver: str,
        level: int,
        status: str,
        slack: float = 0.0,
        reason: str | None = None,
        attempts: tuple[str, ...] = (),
        turnover_clipped: bool = False,
    ) -> OptimizerResult:
        """对最终持仓复算单期目标，单独记录松弛成本与求解器原始值。"""
        objective = self._objective_value(ctx, weights)
        diagnostics: dict[str, Any] = {
            "cash_buffer": float(cash),
            "invested": float(np.sum(weights)),
            "turnover": float(np.sum(np.abs(weights - ctx.w_prev))),
            "initial_build": ctx.initial_build,
            "n_locked": int(np.count_nonzero(ctx.mask_locked)),
            "n_style": len(ctx.style_columns),
            "max_style_deviation": self._max_style_deviation(ctx, weights),
            "solver": solver,
            "solver_used": solver,
            "fallback_level": level,
            "slack_used": float(slack),
            "slack_cost": self.cfg.slack_penalty * slack,
            "fallback_reason": reason,
            "attempts": attempts,
            "cov_available": ctx.factor_cov_sqrt is not None,
            "spec_var_available": ctx.spec_var is not None,
            "status": status,
            "numpy_mode": solver == "NUMPY",
            "objective_recomputed": objective,
        }
        if turnover_clipped:
            diagnostics["turnover_clipped"] = True
        if level == 3:
            diagnostics["reason"] = reason
        return OptimizerResult(weights, objective, solver, level, status, diagnostics)

    def _max_style_deviation(self, ctx: _SolveContext, weights: np.ndarray) -> float:
        """计算求解后风格偏离的最大绝对值（诊断用）。"""
        if ctx.exposures is None or not ctx.style_columns:
            return 0.0
        residual = weights - ctx.w_base
        values = [abs(float(np.dot(ctx.exposures[:, col], residual))) for col in ctx.style_columns]
        return float(max(values)) if values else 0.0

    def _feasible_within_tolerance(
        self,
        ctx: _SolveContext,
        weights: np.ndarray,
        cash: float,
        *,
        tol: float,
    ) -> bool:
        """校验 Level1 解是否满足全部硬约束（数值容差内）。

        求解器可能返回 ``optimal_inaccurate``；若其违反满仓/上限/风格/行业/换手约束，
        则视为该级失败并降级至 Level2 松弛层级。
        """
        if abs(float(np.sum(weights)) - (1.0 - cash)) > tol:
            return False
        if float(np.min(weights)) < -tol:
            return False
        if float(np.max(weights)) > ctx.max_single + tol:
            return False
        if (
            ctx.use_active_bound
            and ctx.wb is not None
            and float(np.max(np.abs(weights - ctx.wb))) > ctx.max_active + tol
        ):
            return False
        if not ctx.initial_build:
            turnover = float(np.sum(np.abs(weights - ctx.w_prev)))
            if turnover > float(self.cfg.max_daily_turnover) + tol:
                return False
        residual = weights - ctx.w_base
        if ctx.exposures is not None:
            for pos, col in enumerate(ctx.style_columns):
                deviation = abs(float(np.dot(ctx.exposures[:, col], residual)))
                if deviation > self._style_delta(ctx.style_names[pos]) + tol:
                    return False
        if ctx.industry is not None:
            for code in np.unique(ctx.industry[ctx.industry >= 0.0]):
                indicator = (ctx.industry == code).astype(np.float64)
                bound = float(self.cfg.industry_deviation) + tol
                if abs(float(np.dot(indicator, residual))) > bound:
                    return False
        return True

    def _objective_value(self, ctx: _SolveContext, weights: np.ndarray) -> float:
        """按与 cvxpy 目标一致的口径复算 NumPy 目标值（诊断/降级路径使用）。"""
        residual = weights - ctx.w_base
        value = float(self.cfg.alpha_scale) * float(np.dot(ctx.alpha, weights))
        diff = weights - ctx.w_prev
        buys = np.clip(diff, 0.0, None)
        sells = np.clip(-diff, 0.0, None)
        buy_pen, sell_pen = self.cfg.asymmetric_trade_penalty
        value -= self.cfg.trade_penalty_scale * (
            buy_pen * float(np.sum(buys)) + sell_pen * float(np.sum(sells))
        )
        if ctx.alpha_ema is not None and self.cfg.buy_hurdle:
            jump = np.maximum(ctx.alpha - ctx.alpha_ema, 0.0)
            value -= float(self.cfg.hurdle_penalty) * float(np.dot(jump, buys))
        if float(self.cfg.risk_aversion) > 0.0:
            quad = 0.0
            if ctx.exposures is not None and ctx.factor_cov_sqrt is not None:
                z = ctx.factor_cov_sqrt.T @ (ctx.exposures.T @ residual)
                quad += float(np.dot(z, z))
            if ctx.spec_var is not None:
                quad += float(np.dot(ctx.spec_var, residual * residual))
            value -= 0.5 * float(self.cfg.risk_aversion) * quad
        return float(value)


def _preference_scores(alpha: np.ndarray) -> np.ndarray:
    """把当日 alpha 转为 ``[0, 1]`` 的排序偏好（1 为最优），用于 NumPy 降级分配。"""
    n = int(alpha.size)
    out = np.zeros(n, dtype=np.float64)
    valid = np.isfinite(alpha)
    count = int(np.count_nonzero(valid))
    if count <= 0:
        return np.full(n, 1.0, dtype=np.float64)
    ranks = average_rank_1d(alpha[valid])
    out[valid] = ranks / float(max(count, 1))
    return out


def _allocate_with_bounds(
    preference: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    total: float,
) -> np.ndarray:
    """在逐票上下界内按偏好比例分配权重，并精确命中 ``sum(w) == total``。

    采用「排序 -> 偏好比例分配 -> 上限截断 -> 逐次归一化（二分比例乘子）」策略：
    ``w = lower + min(lambda * preference, upper - lower)``，对 ``lambda`` 二分即可
    保证单调命中目标投资比例；最后把浮点残差按偏好在剩余容量的股票上补齐。
    """
    n = int(preference.size)
    lo = np.clip(np.asarray(lower, dtype=np.float64).ravel(), 0.0, None)
    hi = np.clip(np.asarray(upper, dtype=np.float64).ravel(), 0.0, None)
    lo = np.minimum(lo, hi)
    capacity = np.maximum(hi - lo, 0.0)
    target = float(np.clip(total, 0.0, float(np.sum(lo) + np.sum(capacity))))
    need = target - float(np.sum(lo))
    if need <= _EPS or n == 0:
        return lo

    pref = np.asarray(preference, dtype=np.float64).ravel()
    if pref.size != n:
        raise ValueError("preference 长度与上下界不一致")
    pref = np.where(np.isfinite(pref) & (pref > 0.0), pref, 0.0)
    if float(np.max(pref)) <= _EPS:
        pref = np.ones(n, dtype=np.float64)

    def allocate(multiplier: float) -> np.ndarray:
        return np.minimum(multiplier * pref, capacity)

    high = 1.0
    while float(np.sum(allocate(high))) < need and high < 1e12:
        high *= 2.0
    low = 0.0
    for _ in range(100):
        mid = 0.5 * (low + high)
        if float(np.sum(allocate(mid))) < need:
            low = mid
        else:
            high = mid
    extra = allocate(high)
    extra_sum = float(np.sum(extra))
    if extra_sum > _EPS:
        extra = extra * (need * _solve_ratio(extra_sum))
    extra = np.minimum(extra, capacity)
    residual = need - float(np.sum(extra))
    if residual > 0.0:
        order = np.argsort(-pref, kind="mergesort")
        for idx in order:
            room = capacity[idx] - extra[idx]
            if room <= 0.0:
                continue
            add = min(residual, float(room))
            extra[idx] += add
            residual -= add
            if residual <= _EPS:
                break
    return lo + extra
