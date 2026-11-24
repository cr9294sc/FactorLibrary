"""股期共享六阶闭环后端控制器基类与诊断工具 (factorlib/core/closed_loop_base.py)。

严格遵守分层导入红线（不导入任何 ``factorlib.markets`` 模块），抽离如下市场无关基础设施：
1. 标准化时间字符串、截面 Z-Score、日度 Spearman RankIC 与 IC 汇总；
2. 内存 Panel 与信号矩阵安全日期切片 (`slice_panel`)；
3. 因果 Purged Walk-Forward 多因子岭回归线性合成 (`fit_purged_walk_forward_linear`)；
4. 后台异步回测任务状态机、进度推送、CSV 路径安全解析与工作区内策略源码安全读取 (`ClosedLoopControllerBase`)。
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from factorlib.core.panel import Panel
from factorlib.core.workbench import _sanitize_json_value

logger = logging.getLogger(__name__)


def iso_str(val: Any) -> str:
    """把日期对象或紧凑字符串格式化为 ``YYYY-MM-DD``。"""
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    s = str(val).strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s[:10]


def cs_zscore_matrix(mat: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """对 ``(T, N)`` 矩阵逐日做严格因果截面 Z-Score 标准化。"""
    arr = np.asarray(mat, dtype=np.float64)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float64, order="F")
    for t in range(T):
        row = arr[t, :]
        valid = np.isfinite(row)
        if mask is not None:
            valid = valid & mask[t, :]
        k = int(np.sum(valid))
        if k < 2:
            continue
        vals = row[valid]
        mean = float(np.mean(vals))
        std = float(np.std(vals))
        if std > 1e-12:
            out[t, valid] = (vals - mean) / std
        else:
            out[t, valid] = 0.0
    return out


def rank_1d(vals: np.ndarray) -> np.ndarray:
    """一维升序排列名次 (1..K)。"""
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(vals) + 1, dtype=np.float64)
    return ranks


def compute_daily_rank_ic_series(
    scores: np.ndarray,
    label_mat: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    min_cross_section: int = 5,
) -> np.ndarray:
    """逐日计算截面 Spearman RankIC 序列。"""
    T, _ = scores.shape
    ic_arr = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        s_row = scores[t, :]
        y_row = label_mat[t, :]
        valid = np.isfinite(s_row) & np.isfinite(y_row)
        if mask is not None:
            valid = valid & mask[t, :]
        if int(np.sum(valid)) < min_cross_section:
            continue
        sr = rank_1d(s_row[valid])
        yr = rank_1d(y_row[valid])
        sr_c = sr - np.mean(sr)
        yr_c = yr - np.mean(yr)
        denom = float(np.sqrt(np.sum(sr_c * sr_c) * np.sum(yr_c * yr_c)))
        if denom > 1e-12:
            ic_arr[t] = float(np.sum(sr_c * yr_c) / denom)
    return ic_arr


def summarize_ic(ic_series: np.ndarray) -> tuple[float, float, float]:
    """从日度 IC 序列计算 ``(mean_ic, icir, win_rate)``。"""
    valid = ic_series[np.isfinite(ic_series)]
    if valid.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(valid))
    std = float(np.std(valid))
    icir = float(mean / std) if std > 1e-12 else 0.0
    win_rate = float(np.mean(valid > 0.0))
    return mean, icir, win_rate


def slice_panel(
    panel: Panel,
    scores: np.ndarray | None,
    start_date: str | None,
    end_date: str | None,
) -> tuple[Panel, np.ndarray | None, np.ndarray]:
    """按 ``[start_date, end_date]`` 切片 ``Panel`` 与信号矩阵，返回 ``(sliced_panel, sliced_scores, keep_mask)``。"""
    iso_dates = [iso_str(d) for d in panel.dates]
    s_iso = iso_str(start_date) if start_date else None
    e_iso = iso_str(end_date) if end_date else None
    keep = np.array(
        [(s_iso is None or d >= s_iso) and (e_iso is None or d <= e_iso) for d in iso_dates],
        dtype=bool,
    )
    if not np.any(keep):
        raise ValueError(
            f"所选日期区间 [{s_iso}, {e_iso}] 与面板交易日 [{iso_dates[0]} ~ {iso_dates[-1]}] 无交集"
        )
    if np.all(keep):
        return panel, scores, keep

    sliced = Panel(
        dates=panel.dates[keep],
        symbols=list(panel.symbols),
        fields={k: np.asfortranarray(v[keep, :]) for k, v in panel.fields.items()},
        mask=np.asfortranarray(panel.mask[keep, :]),
        labels={k: np.asfortranarray(v[keep, :]) for k, v in panel.labels.items()},
        aux_fields={k: np.asfortranarray(v[keep, :]) for k, v in panel.aux_fields.items()},
        meta=dict(panel.meta),
    )
    sliced_scores = np.asfortranarray(scores[keep, :]) if scores is not None else None
    return sliced, sliced_scores, keep


def fit_purged_walk_forward_linear(
    factor_mats: list[np.ndarray],
    label_mat: np.ndarray,
    mask: np.ndarray,
    *,
    purge_days: int = 5,
    l2_alpha: float = 10.0,
    retrain_step: int = 40,
    min_train_days: int = 60,
    min_obs_per_day: int = 10,
    standardize_output: bool = True,
) -> np.ndarray:
    """严格因果 Purged Walk-Forward 多因子截面岭回归/树近似合成（强制 ``purge_window >= h``）。"""
    K = len(factor_mats)
    T, N = label_mat.shape
    if K == 1:
        return (
            cs_zscore_matrix(factor_mats[0], mask)
            if standardize_output
            else np.asfortranarray(factor_mats[0], dtype=np.float64)
        )

    z_mats = [cs_zscore_matrix(m, mask) for m in factor_mats]
    out = np.full((T, N), np.nan, dtype=np.float64, order="F")
    weights = np.ones(K, dtype=np.float64) / float(K)

    for t in range(T):
        train_end = t - max(1, int(purge_days))
        if train_end >= min_train_days and (t % max(1, retrain_step) == 0):
            train_start = max(0, train_end - 240)
            xtx = np.eye(K, dtype=np.float64) * float(l2_alpha)
            xty = np.zeros(K, dtype=np.float64)
            n_obs = 0
            for tau in range(train_start, train_end):
                y_row = label_mat[tau, :]
                valid = mask[tau, :] & np.isfinite(y_row)
                for k in range(K):
                    valid = valid & np.isfinite(z_mats[k][tau, :])
                cnt = int(np.sum(valid))
                if cnt < min_obs_per_day:
                    continue
                x_tau = np.column_stack([z_mats[k][tau, valid] for k in range(K)])
                y_tau = y_row[valid] - float(np.mean(y_row[valid]))
                xtx += (x_tau.T @ x_tau) / float(cnt)
                xty += (x_tau.T @ y_tau) / float(cnt)
                n_obs += 1
            if n_obs >= 5:
                try:
                    w_new = np.linalg.solve(xtx, xty)
                    w_norm = float(np.sum(np.abs(w_new)))
                    if w_norm > 1e-12:
                        weights = w_new / w_norm
                except np.linalg.LinAlgError:
                    pass

        row_sum = np.zeros(N, dtype=np.float64)
        w_sum = np.zeros(N, dtype=np.float64)
        for k in range(K):
            fk = z_mats[k][t, :]
            ok = np.isfinite(fk) & mask[t, :]
            row_sum[ok] += weights[k] * fk[ok]
            w_sum[ok] += abs(weights[k])
        valid_t = w_sum > 1e-12
        out[t, valid_t] = row_sum[valid_t] / w_sum[valid_t]

    return cs_zscore_matrix(out, mask) if standardize_output else out


class ClosedLoopControllerBase:
    """A 股与期货六阶闭环控制器共享基类（路径安全、任务队列、Walk-Forward 线性合成与 CSV 查询）。"""

    _task_thread_prefix: str = "closed-loop"

    def __init__(self, workbench_service: Any, root: Path | None = None) -> None:
        self.svc = workbench_service
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[3]
        self._signal_cache: dict[str, dict[str, Any]] = {}
        self._run_records: list[dict[str, Any]] = []
        self._panel_lock = threading.Lock()
        self._task_lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}

    def _resolve_path(self, p_str: str | None, default_rel: str) -> Path:
        raw = (p_str or "").strip() or default_rel
        p = Path(raw)
        return p if p.is_absolute() else (self.root / p)

    def read_strategy_source(self, path_str: str) -> dict[str, Any]:
        """读取工作区内本地 StrategyBase Python 文件源码（严格禁止目录穿越）。"""
        raw = (path_str or "").strip()
        if not raw:
            raise ValueError("策略文件路径不能为空")
        p = Path(raw)
        resolved = (p if p.is_absolute() else (self.root / p)).resolve()
        root_resolved = self.root.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError("禁止读取工作区目录之外的文件")
        if not resolved.is_file():
            raise ValueError(f"策略文件不存在: {raw}")
        return {
            "status": "ok",
            "path": str(resolved.relative_to(root_resolved)),
            "code": resolved.read_text(encoding="utf-8"),
        }

    def _fit_purged_walk_forward_linear(
        self,
        factor_mats: list[np.ndarray],
        label_mat: np.ndarray,
        mask: np.ndarray,
        *,
        purge_days: int = 5,
        l2_alpha: float = 10.0,
        retrain_step: int = 40,
        min_train_days: int = 60,
        min_obs_per_day: int = 10,
        standardize_output: bool = True,
    ) -> np.ndarray:
        return fit_purged_walk_forward_linear(
            factor_mats,
            label_mat,
            mask,
            purge_days=purge_days,
            l2_alpha=l2_alpha,
            retrain_step=retrain_step,
            min_train_days=min_train_days,
            min_obs_per_day=min_obs_per_day,
            standardize_output=standardize_output,
        )

    def run_backtest(
        self,
        body: dict[str, Any],
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:  # pragma: no cover - 由市场子类实现
        raise NotImplementedError

    def start_backtest_task(self, body: dict[str, Any]) -> dict[str, Any]:
        """异步派发后台线程执行全链路回测，立即返回 ``task_id`` 避免阻塞 FastAPI 事件循环。"""
        task_id = f"bt_task_{uuid.uuid4().hex[:12]}"
        with self._task_lock:
            self._tasks[task_id] = {
                "task_id": task_id,
                "status": "running",
                "progress": {
                    "pct": 0.0,
                    "stage": "任务已入队，准备启动...",
                    "current_day": 0,
                    "total_days": 0,
                    "current_date": "",
                    "elapsed_sec": 0.0,
                },
                "result": None,
                "error": None,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }

        def _on_progress(prog: dict[str, Any]) -> None:
            with self._task_lock:
                if task_id in self._tasks:
                    self._tasks[task_id]["progress"] = prog

        def _worker() -> None:
            try:
                res = self.run_backtest(body, progress_cb=_on_progress)
                with self._task_lock:
                    if task_id in self._tasks:
                        self._tasks[task_id]["status"] = "completed"
                        self._tasks[task_id]["result"] = res
            except Exception as exc:  # noqa: BLE001 - 捕获全链路异常回传前端
                logger.exception("后台闭环回测任务 %s 失败: %s", task_id, exc)
                with self._task_lock:
                    if task_id in self._tasks:
                        self._tasks[task_id]["status"] = "failed"
                        self._tasks[task_id]["error"] = str(exc)

        th = threading.Thread(
            target=_worker, name=f"{self._task_thread_prefix}-{task_id}", daemon=True
        )
        th.start()
        return {"status": "accepted", "task_id": task_id}

    def get_task_status(self, task_id: str) -> dict[str, Any] | None:
        """查询异步回测任务的实时进度与完成结果。"""
        with self._task_lock:
            t = self._tasks.get(task_id)
            if t is None:
                return None
            return _sanitize_json_value(dict(t))

    def get_run_csv_path(self, run_folder: str) -> Path | None:
        safe_name = Path(run_folder).name
        csv_file = self.svc.runs_dir / safe_name / "daily_equity.csv"
        return csv_file if csv_file.exists() else None


__all__ = [
    "ClosedLoopControllerBase",
    "compute_daily_rank_ic_series",
    "cs_zscore_matrix",
    "fit_purged_walk_forward_linear",
    "iso_str",
    "rank_1d",
    "slice_panel",
    "summarize_ic",
]
