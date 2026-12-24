"""市场无关的面板日期切片、截面标准化与 JSON 序列化工具 (core/panel_utils.py)。"""

from __future__ import annotations

import dataclasses
import math
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from factorlib.core.panel import Panel

_EPS = 1e-12


def to_iso_date_str(val: Any) -> str:
    """将日期对象或 8 位数字日期规范化为 ``YYYY-MM-DD``。"""
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    text = str(val).strip()
    if len(text) == 8 and text.isdigit():
        return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    return text[:10]


iso_str = to_iso_date_str


def to_json_safe(obj: Any) -> Any:
    """将 NumPy 标量、数组、非有限浮点数与 Path 递归映射为标准 JSON 值。"""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        val = obj.item()
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return val
    if isinstance(obj, np.ndarray):
        return to_json_safe(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_json_safe(x) for x in obj]
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return to_json_safe(dataclasses.asdict(obj))
    return str(obj)


def cs_zscore_matrix(mat: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """对 ``(T, N)`` 矩阵逐日执行因果截面 Z-Score 标准化。"""
    arr = np.asarray(mat, dtype=np.float64)
    n_days, n_syms = arr.shape
    out = np.full((n_days, n_syms), np.nan, dtype=np.float64, order="F")
    for t in range(n_days):
        row = arr[t, :]
        valid = np.isfinite(row) if mask is None else (np.isfinite(row) & mask[t, :])
        if int(np.sum(valid)) < 2:
            continue
        vals = row[valid]
        std = float(np.std(vals))
        out[t, valid] = (vals - float(np.mean(vals))) / std if std > _EPS else 0.0
    return out


def slice_panel(
    panel: Panel,
    scores: np.ndarray | None,
    start_date: str | None,
    end_date: str | None,
) -> tuple[Panel, np.ndarray | None, np.ndarray]:
    """按闭区间 ``[start_date, end_date]`` 切片 ``Panel`` 与信号矩阵。"""
    iso_dates = [to_iso_date_str(d) for d in panel.dates]
    start_iso = to_iso_date_str(start_date) if start_date else None
    end_iso = to_iso_date_str(end_date) if end_date else None
    keep = np.array(
        [
            (start_iso is None or d >= start_iso) and (end_iso is None or d <= end_iso)
            for d in iso_dates
        ],
        dtype=bool,
    )
    if not np.any(keep):
        raise ValueError(
            f"日期区间 [{start_iso}, {end_iso}] 与面板交易日 [{iso_dates[0]} ~ {iso_dates[-1]}] 无交集"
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
