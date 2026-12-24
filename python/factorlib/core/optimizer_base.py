"""股期共享组合优化器核心底座 (factorlib/core/optimizer_base.py)。

严格遵守分层导入红线（不导入任何 ``factorlib.markets`` 模块），为 A 股与期货提供：
1. 截面信号塑形原语 (`centered_rank_scores`, `soft_industry_neutralize`, `BaseSignalShaper`);
2. 统一 CVXPY 多求解器运行器 (`available_cvxpy_solvers`, `CvxpySolverRunner`, `mosek_license_env`);
3. 通用持仓价格漂移基类 (`drift_positions`, `PositionDriftBase`, 支持仅多头与多空双向);
4. 独立 `StrategyBase` 沙箱加载工具 (`StrategyBase`, `load_strategy_class_from_code`)。
"""

from __future__ import annotations

import ast
import contextlib
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np

try:  # pragma: no cover - 依赖探测分支
    import cvxpy as cp
    import cvxpy.error as _cp_error
except ImportError:  # pragma: no cover - 无 cvxpy 的纯 NumPy 环境
    cp = None
    _cp_error = None

logger = logging.getLogger(__name__)
_EPS = 1e-12
_SOLVER_CACHE: tuple[str, ...] | None = None


def _coerce_like(value: Any, default: Any) -> Any:
    if default is None:
        return value
    if isinstance(default, bool):
        return bool(value)
    if isinstance(default, int):
        return int(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, tuple):
        if value is None:
            return None
        items = tuple(value)
        if items and all(isinstance(seed, int) for seed in default):
            return tuple(int(v) for v in items)
        if items and all(isinstance(seed, float) for seed in default):
            return tuple(float(v) for v in items)
        return items
    if isinstance(default, dict):
        return {str(k).upper(): float(v) for k, v in dict(value or {}).items()}
    if isinstance(default, str):
        return str(value)
    return value


def _kwargs_from_raw(raw: Mapping[str, Any], defaults: Any, names: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in names:
        if name in raw:
            out[name] = _coerce_like(raw[name], getattr(defaults, name))
    return out


def _as_row_matrix(values: Any, n_rows: int, n_cols: int, name: str) -> np.ndarray | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size != n_cols:
            raise ValueError(f"{name} 长度 {arr.size} 与标的数量 {n_cols} 不一致")
        arr = np.broadcast_to(arr, (n_rows, n_cols))
    if arr.shape != (n_rows, n_cols):
        raise ValueError(f"{name} 形状 {arr.shape} 与 (T={n_rows}, N={n_cols}) 不一致")
    return arr


# ==============================================================================
# 1) 信号塑形共享原语
# ==============================================================================


def average_rank_1d(values: np.ndarray) -> np.ndarray:
    """一维平均秩（1-based），并列样本取平均名次。"""
    n = int(values.size)
    ranks = np.empty(n, dtype=np.float64)
    if n == 0:
        return ranks
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    boundaries = np.flatnonzero(sorted_vals[1:] != sorted_vals[:-1]) + 1
    starts = np.concatenate((np.array([0], dtype=np.int64), boundaries))
    ends = np.concatenate((boundaries, np.array([n], dtype=np.int64)))
    avg = 0.5 * (starts.astype(np.float64) + ends.astype(np.float64) + 1.0)
    ranks[order] = np.repeat(avg, ends - starts)
    return ranks


_average_rank_1d = average_rank_1d


def centered_rank_scores(values: np.ndarray) -> np.ndarray:
    """单行居中秩映射 ``r = (2*rank(s) - (k+1)) / (k-1)``。"""
    arr = np.asarray(values, dtype=np.float64).ravel()
    out = np.zeros(arr.size, dtype=np.float64)
    valid = np.isfinite(arr)
    k = int(np.count_nonzero(valid))
    if k <= 1:
        return out
    ranks = average_rank_1d(arr[valid])
    out[valid] = (2.0 * ranks - (k + 1.0)) / (k - 1.0)
    return out


def soft_industry_neutralize(
    ranks: np.ndarray,
    industry: np.ndarray | None,
    eta: float,
    *,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """软行业/板块中性化 ``r' = r - eta * mean_{j in group(i)}(r)``。"""
    r = np.asarray(ranks, dtype=np.float64).ravel().copy()
    if industry is None or float(eta) == 0.0:
        return r
    ind = np.asarray(industry, dtype=np.float64).ravel()
    if ind.size != r.size:
        raise ValueError(f"industry 长度 {ind.size} 与 ranks 长度 {r.size} 不一致")
    mask = np.isfinite(ind)
    if valid is not None:
        mask &= np.asarray(valid, dtype=bool).ravel()
    if not np.any(mask):
        return r
    targets = np.flatnonzero(mask)
    codes = np.rint(ind[mask]).astype(np.int64)
    for code in np.unique(codes):
        sel = targets[codes == code]
        if sel.size == 0:
            continue
        r[sel] -= float(eta) * float(np.mean(r[sel]))
    return r


def demean_standardize(row: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """截面去均值并除以标准差（``center_rank=False`` 时的原始信号标准化分支）。"""
    out = np.zeros(row.size, dtype=np.float64)
    if not np.any(valid):
        return out
    vals = row[valid]
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    if std > _EPS:
        out[valid] = (vals - mean) / std
    return out


@dataclass(frozen=True)
class BaseSignalShaperConfig:
    """共享截面信号塑形配置基类。"""

    center_rank: bool = True
    ind_neutral_weight: float = 0.42
    vol_weight: float = 0.12
    power: float = 1.8
    memory: float = 0.75

    def __post_init__(self) -> None:
        if not (0.0 <= float(self.ind_neutral_weight) <= 1.0):
            raise ValueError(
                f"shaper.ind_neutral_weight 必须在 [0, 1] 之间, 实际 {self.ind_neutral_weight}"
            )
        if float(self.vol_weight) < 0.0:
            raise ValueError(f"shaper.vol_weight 必须 >= 0, 实际 {self.vol_weight}")
        if float(self.power) < 1.0:
            raise ValueError(f"shaper.power 必须 >= 1.0, 实际 {self.power}")
        if not (0.0 <= float(self.memory) < 1.0):
            raise ValueError(f"shaper.memory 必须在 [0, 1) 之间, 实际 {self.memory}")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> Any:
        data = dict(raw or {})
        if isinstance(data.get("signal_shaper"), Mapping):
            data = dict(data["signal_shaper"])
        base = cls()
        names = tuple(f.name for f in fields(cls))
        return cls(**_kwargs_from_raw(data, base, names))


class BaseSignalShaper:
    """逐日执行居中秩映射、软分组中性化、低波倾斜、幂次放大和 EMA 慢速记忆。"""

    def __init__(self, cfg: BaseSignalShaperConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else BaseSignalShaperConfig()
        self._state: np.ndarray | None = None

    def reset(self) -> None:
        """清空 EMA 慢速记忆状态。"""
        self._state = None

    @property
    def state(self) -> np.ndarray | None:
        """返回 EMA 状态的副本；尚未处理任何截面时返回 ``None``。"""
        return None if self._state is None else self._state.copy()

    def shape_scores(
        self,
        scores: np.ndarray,
        *,
        industry: np.ndarray | None = None,
        resvol: np.ndarray | None = None,
        vol_weight: float | None = None,
        power: float | None = None,
        size: np.ndarray | None = None,
        size_tilt: float = 0.0,
    ) -> np.ndarray:
        """对 ``(T, N)`` 或 ``(N,)`` 信号逐日塑形，返回 ``(T, N)`` Fortran 数组。"""
        raw = np.asarray(scores, dtype=np.float64)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        if raw.ndim != 2:
            raise ValueError(f"scores 必须为 (T, N) 二维矩阵, 实际 {raw.shape}")
        n_rows, n_cols = raw.shape
        ind_mat = _as_row_matrix(industry, n_rows, n_cols, "industry")
        vol_mat = _as_row_matrix(resvol, n_rows, n_cols, "resvol")
        size_mat = _as_row_matrix(size, n_rows, n_cols, "size")

        eta_ind = float(self.cfg.ind_neutral_weight)
        eff_vol = max(0.0, float(self.cfg.vol_weight if vol_weight is None else vol_weight))
        eff_power = max(0.0, float(self.cfg.power if power is None else power))
        mu = float(self.cfg.memory)
        tilt = float(size_tilt)

        state = self._state
        if state is not None and state.size != n_cols:
            state = None
        out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
        for t in range(n_rows):
            row = raw[t]
            valid = np.isfinite(row)
            if not np.any(valid):
                alpha = np.zeros(n_cols, dtype=np.float64)
            else:
                if self.cfg.center_rank:
                    ranks = centered_rank_scores(row)
                else:
                    ranks = demean_standardize(row, valid)
                neutral_ranks = soft_industry_neutralize(
                    ranks, ind_mat[t] if ind_mat is not None else None, eta_ind, valid=valid
                )
                tilted = centered_rank_scores(neutral_ranks)
                if vol_mat is not None and eff_vol > 0.0:
                    vol_ranks = centered_rank_scores(vol_mat[t])
                    tilted = tilted - eff_vol * vol_ranks
                alpha = np.sign(tilted) * np.power(np.abs(tilted), eff_power)
                if size_mat is not None and tilt != 0.0:
                    alpha = alpha + tilt * centered_rank_scores(size_mat[t])
            if state is None:
                state = np.where(valid, alpha, 0.0)
            else:
                state = np.where(valid, mu * state + (1.0 - mu) * alpha, state)
            out[t] = np.where(valid, state, np.nan)
        self._state = state
        return np.asfortranarray(out, dtype=np.float64)


# ==============================================================================
# 2) CVXPY 求解器统一运行器
# ==============================================================================


def available_cvxpy_solvers() -> tuple[str, ...]:
    """返回当前环境 cvxpy 已安装的求解器名称元组；cvxpy 缺失时返回空元组。"""
    global _SOLVER_CACHE
    if _SOLVER_CACHE is None:
        if cp is None or _cp_error is None:  # pragma: no cover - 由测试覆盖
            _SOLVER_CACHE = ()
        else:
            try:
                _SOLVER_CACHE = tuple(str(s) for s in cp.installed_solvers())
            except (_cp_error.SolverError, ImportError, OSError, RuntimeError, ValueError):
                logger.warning("CVXPY 求解器探测失败，可用列表置空", exc_info=True)
                _SOLVER_CACHE = ()
    return _SOLVER_CACHE


@contextlib.contextmanager
def mosek_license_env(license_path: Path | str | None) -> Any:
    """在作用域内设置 ``MOSEKLM_LICENSE_FILE``（退出后恢复原值）。"""
    if not license_path:
        yield
        return
    p = Path(license_path)
    if not p.exists():
        yield
        return
    previous = os.environ.get("MOSEKLM_LICENSE_FILE")
    os.environ["MOSEKLM_LICENSE_FILE"] = str(p)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("MOSEKLM_LICENSE_FILE", None)
        else:
            os.environ["MOSEKLM_LICENSE_FILE"] = previous


class CvxpySolverRunner:
    """跨市场统一的 CVXPY 求解器探测、参数调度与级联降级运行器。"""

    def __init__(
        self,
        solver_priority: Sequence[str] = ("MOSEK", "CLARABEL", "OSQP", "SCS"),
        *,
        max_iterations: int = 5000,
        mosek_license_file: Path | str | None = None,
        mosek_num_threads: int = 1,
    ) -> None:
        if type(mosek_num_threads) is not int or mosek_num_threads < 1:
            raise ValueError("mosek_num_threads 必须为正整数")
        self.mosek_num_threads = mosek_num_threads
        self.solver_priority = tuple(str(s).upper() for s in solver_priority)
        self.max_iterations = max(100, int(max_iterations))
        self.mosek_license_file = (
            Path(mosek_license_file) if mosek_license_file is not None else None
        )

    def solver_order(self) -> list[str]:
        """按优先级返回当前环境可用 CVXPY 求解器序列。"""
        installed = set(available_cvxpy_solvers())
        order = [s for s in self.solver_priority if s in installed]
        if not order:
            for fallback in ("CLARABEL", "SCS", "OSQP", "SCIPY", "HIGHS"):
                if fallback in installed:
                    order.append(fallback)
                    break
        return order

    def solver_kwargs(self, solver: str) -> dict[str, Any]:
        """生成特定求解器的标准执行参数（MOSEK 默认单线程）。"""
        s = solver.upper()
        if s == "MOSEK":
            return {"mosek_params": {"MSK_IPAR_NUM_THREADS": self.mosek_num_threads}}
        if s == "CLARABEL":
            return {"max_iter": self.max_iterations}
        if s == "OSQP":
            return {"max_iter": self.max_iterations, "eps_abs": 1e-8, "eps_rel": 1e-8}
        if s == "SCS":
            return {"max_iters": self.max_iterations}
        return {}

    def solve_problem(self, problem: Any) -> tuple[str, str, bool]:
        """按求解器优先级顺序求解 CVXPY 问题，返回 ``(solver_used, status, ok)``。"""
        if cp is None or _cp_error is None:
            return "numpy", "unavailable", False
        ok_statuses = {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}
        solve_errors: tuple[type[Exception], ...] = (
            _cp_error.SolverError,
            _cp_error.DCPError,
            _cp_error.DGPError,
            _cp_error.DPPError,
            ImportError,
            OSError,
            RuntimeError,
            ValueError,
            ArithmeticError,
        )
        with mosek_license_env(self.mosek_license_file):
            for solver in self.solver_order():
                errors = solve_errors
                try:
                    if solver == "MOSEK":
                        # MOSEK 许可错误可能直接从原生接口传出。
                        import mosek

                        errors = (*solve_errors, mosek.Error)
                    problem.solve(solver=solver, **self.solver_kwargs(solver))
                except errors:
                    logger.warning("求解器 %s 调用失败，跳过本次尝试", solver, exc_info=True)
                    continue
                if problem.status in ok_statuses:
                    return solver, str(problem.status), True
        return "none", str(getattr(problem, "status", "failed")), False


# ==============================================================================
# 3) 通用持仓价格漂移基类 (支持仅多头股票与多空双向期货)
# ==============================================================================


def drift_positions(
    prev_weights: np.ndarray,
    prev_exec_price: np.ndarray,
    prev_close_price: np.ndarray,
    *,
    reserve_cash: float = 1.0,
    long_only: bool = True,
) -> np.ndarray:
    """按真实价格变动递推昨日漂移持仓。

    - ``long_only=True``（A 股模式）按 ``w_i * (close / exec)`` 漂移后，
      线性归一化至 ``reserve_cash``。
    - ``long_only=False``（期货多空模式）按权益变化
      ``w_i * (1 + r_i) / (1 + sum(w * r))`` 保留有符号净值杠杆。
    """
    weights = np.asarray(prev_weights, dtype=np.float64).ravel()
    exec_price = np.asarray(prev_exec_price, dtype=np.float64).ravel()
    close_price = np.asarray(prev_close_price, dtype=np.float64).ravel()
    if exec_price.size != weights.size or close_price.size != weights.size:
        raise ValueError(
            "prev_weights / prev_exec_price / prev_close_price 长度必须一致, "
            f"实际 {weights.size} / {exec_price.size} / {close_price.size}"
        )
    usable = (
        np.isfinite(exec_price)
        & np.isfinite(close_price)
        & (exec_price > 0.0)
        & (close_price > 0.0)
    )
    if not np.any(usable):
        return weights.copy()

    if long_only:
        ratio = np.ones_like(weights)
        ratio[usable] = close_price[usable] / exec_price[usable]
        drifted = weights * ratio
        total = float(np.nansum(drifted))
        if not np.isfinite(total) or total <= _EPS:
            return weights.copy()
        return np.ascontiguousarray(reserve_cash * drifted / total, dtype=np.float64)

    ret = np.zeros_like(weights)
    ret[usable] = (close_price[usable] / exec_price[usable]) - 1.0
    port_ret = float(np.nansum(weights * ret))
    denom = max(1.0 + port_ret, 1e-6)
    drifted = weights * (1.0 + ret) / denom
    return np.ascontiguousarray(drifted, dtype=np.float64)


class PositionDriftBase:
    """逐日持仓漂移追踪器（严格因果，同时支持 A 股多头与期货多空双向权重）。"""

    def __init__(self, *, reserve_cash: float = 1.0, long_only: bool = True) -> None:
        if long_only and not (0.0 < float(reserve_cash) <= 1.0):
            raise ValueError(f"reserve_cash 必须在 (0, 1] 之间, 实际 {reserve_cash}")
        self.reserve_cash = float(reserve_cash)
        self.long_only = bool(long_only)
        self._last_hold: np.ndarray | None = None

    @property
    def last_hold(self) -> np.ndarray | None:
        return None if self._last_hold is None else self._last_hold.copy()

    def reset(self) -> None:
        self._last_hold = None

    def update(
        self,
        target_weights: np.ndarray,
        exec_price_row: np.ndarray | None = None,
        close_price_row: np.ndarray | None = None,
        *,
        reserve_cash: float | None = None,
    ) -> np.ndarray:
        weights = np.asarray(target_weights, dtype=np.float64).ravel()
        cash = self.reserve_cash if reserve_cash is None else float(reserve_cash)
        if self.long_only and not (0.0 < cash <= 1.0):
            raise ValueError(f"reserve_cash 必须在 (0, 1] 之间, 实际 {cash}")
        if exec_price_row is None or close_price_row is None:
            if self.long_only:
                total = float(np.nansum(weights))
                drifted = (
                    weights.copy()
                    if total <= _EPS
                    else np.ascontiguousarray(cash * weights / total, dtype=np.float64)
                )
            else:
                drifted = weights.copy()
        else:
            drifted = drift_positions(
                weights,
                exec_price_row,
                close_price_row,
                reserve_cash=cash,
                long_only=self.long_only,
            )
        self._last_hold = np.ascontiguousarray(drifted, dtype=np.float64)
        return self._last_hold.copy()


# ==============================================================================
# 4) 轻量化 StrategyBase 基类与源码安全加载工具
# ==============================================================================


class StrategyBase:
    """共享自定义策略基类（供期货与 A 股沙箱策略统一继承）。"""

    def __init__(
        self,
        config: Mapping[str, Any] | None = None,
        dataloader: Any | None = None,
        **kwargs: Any,
    ) -> None:
        self.config: dict[str, Any] = dict(config or {})
        self.dataloader = dataloader
        for k, v in kwargs.items():
            setattr(self, k, v)

    def generate_positions(
        self, signals: Any, last_hold: Any | None
    ) -> Any:  # pragma: no cover - 由子类覆写
        raise NotImplementedError(
            "StrategyBase 子类必须实现 generate_positions(signals, last_hold)"
        )


def load_strategy_class_from_code(
    code: str,
    strategy_class_name: str | None = None,
    *,
    base_class: type[Any] = StrategyBase,
    extra_globals: Mapping[str, Any] | None = None,
) -> tuple[type[Any], str]:
    """执行策略源码，定位 ``StrategyBase`` 子类或实现 ``generate_positions`` 的类。"""
    src = (code or "").strip()
    if not src:
        raise ValueError("自定义策略 Python 源码不能为空")
    try:
        ast.parse(src)
    except SyntaxError as exc:
        raise ValueError(f"策略 Python 语法错误 (line {exc.lineno}): {exc.msg}") from exc

    mod_name = "factorlib_user_custom_strategy"
    namespace: dict[str, Any] = {
        "__name__": mod_name,
        "StrategyBase": base_class,
    }
    if extra_globals:
        namespace.update(extra_globals)
    exec(compile(src, "<custom_strategy.py>", "exec"), namespace, namespace)

    req_name = (strategy_class_name or "").strip()
    if req_name:
        target = namespace.get(req_name)
        if target is None or not isinstance(target, type):
            raise ValueError(f"未在源码中找到指定的策略类: {req_name}")
        return target, req_name

    candidates: list[tuple[str, type[Any]]] = []
    for k, v in namespace.items():
        if not isinstance(v, type) or v is base_class or v is StrategyBase:
            continue
        if v.__module__ != mod_name:
            continue
        is_sub = False
        try:
            is_sub = issubclass(v, (base_class, StrategyBase))
        except TypeError:
            is_sub = False
        if is_sub or hasattr(v, "generate_positions"):
            candidates.append((k, v))

    if not candidates:
        raise ValueError(
            "源码中未找到任何继承 StrategyBase 或实现 "
            "generate_positions(signals, last_hold) 的策略类"
        )
    cls_name, cls_obj = candidates[-1]
    return cls_obj, cls_name


__all__ = [
    "BaseSignalShaper",
    "BaseSignalShaperConfig",
    "CvxpySolverRunner",
    "PositionDriftBase",
    "StrategyBase",
    "available_cvxpy_solvers",
    "average_rank_1d",
    "centered_rank_scores",
    "demean_standardize",
    "drift_positions",
    "load_strategy_class_from_code",
    "mosek_license_env",
    "soft_industry_neutralize",
]
