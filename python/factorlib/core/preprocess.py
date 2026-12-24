"""按信息可见时点分离样本掩码，提供只读面板的分块特征预处理。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import DTypeLike
from scipy.special import ndtri
from scipy.stats import rankdata

Features = np.ndarray | Sequence[np.ndarray]

# 共享 float32 预处理同时使用 ATOL 和 RTOL，Rust/NumPy 算子对账独立保持 1e-9。
PREPROCESS_F32_ATOL: float = 1e-5
PREPROCESS_F32_RTOL: float = 1e-4
PREPROCESS_OPS_REF_ATOL: float = 1e-9

FEATURE_SOURCE_COMPLETED_TRANSFORMS: dict[str, tuple[str, ...]] = {
    "raw": (),
    "panel_field": (),
    "barra_exposure": ("mad_winsorize", "cs_zscore"),
    "anon400": ("mad_winsorize", "cs_zscore"),
    "postprocessed_factor": ("mad_winsorize", "cs_zscore"),
}
_STEPS = {"mad_winsorize", "cs_zscore", "rank_gauss", "causal_ts_zscore"}
_BlockTransform = Callable[[np.ndarray], None]


def _checked_mask(mask: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.dtype != np.bool_ or arr.shape != shape:
        raise ValueError(f"掩码必须是形状为 {shape} 的布尔数组")
    return arr


def universe_mask(
    base_mask: np.ndarray,
    *,
    trading_mask: np.ndarray | None = None,
    listed_mask: np.ndarray | None = None,
) -> np.ndarray:
    """合并截至 T 日已知的基础池、交易状态与上市资格。"""
    base = np.asarray(base_mask)
    result = _checked_mask(base, base.shape).copy()
    for condition in (trading_mask, listed_mask):
        if condition is not None:
            result &= _checked_mask(condition, base.shape)
    return result


def signal_mask(
    universe: np.ndarray,
    features: Features,
    *,
    min_feature_coverage: float = 0.5,
) -> np.ndarray:
    """特征可为单面板、末轴为通道的数组，或同形面板序列。至少一个通道须有效。"""
    if not 0 <= min_feature_coverage <= 1:
        raise ValueError("min_feature_coverage 必须在 [0, 1] 内")
    pool = _checked_mask(universe, universe.shape)
    if isinstance(features, np.ndarray):
        if features.shape == pool.shape:
            return pool & np.isfinite(features)
        if features.shape[:-1] != pool.shape or features.shape[-1] == 0:
            raise ValueError("特征与基础池形状不一致或通道为空")
        n_features = features.shape[-1]
        counts = np.count_nonzero(np.isfinite(features), axis=-1)
    else:
        n_features = len(features)
        if not n_features or any(mat.shape != pool.shape for mat in features):
            raise ValueError("特征与基础池形状不一致或通道为空")
        # 多因子面板逐个累计，避免额外复制整个特征立方体。
        counts = np.zeros(pool.shape, dtype=np.int32)
        for mat in features:
            counts += np.isfinite(mat)
    return pool & (counts > 0) & (counts / n_features >= min_feature_coverage)


def build_ex_ante_mask(
    base_mask: np.ndarray,
    features: Features,
    *,
    trading_mask: np.ndarray | None = None,
    listed_mask: np.ndarray | None = None,
    min_feature_coverage: float = 0.5,
) -> np.ndarray:
    """生成归一化、推理、分组及换手共用的事前信号池。"""
    pool = universe_mask(base_mask, trading_mask=trading_mask, listed_mask=listed_mask)
    return signal_mask(pool, features, min_feature_coverage=min_feature_coverage)


def loss_mask(signal: np.ndarray, target: np.ndarray) -> np.ndarray:
    """仅在已通过成熟日校验的监督切片内使用有限目标。"""
    return _checked_mask(signal, target.shape) & np.isfinite(target)


def metric_mask(selected: np.ndarray, realized: np.ndarray) -> np.ndarray:
    """冻结成员后配对可观测收益，缺失位置不补位。"""
    return _checked_mask(selected, realized.shape) & np.isfinite(realized)


def quantile_members(
    factor_row: np.ndarray,
    signal_row: np.ndarray,
    n_quantiles: int,
    min_names: int,
) -> list[np.ndarray]:
    """升序分组，并列按标的下标升序，边界与 Rust 正数 round 一致。"""
    if n_quantiles < 2:
        raise ValueError("n_quantiles 必须 >= 2")
    indices = np.flatnonzero(signal_row)
    if indices.size < max(n_quantiles, min_names):
        return []
    ordered = indices[np.argsort(factor_row[indices], kind="stable")]
    cuts = (np.arange(1, n_quantiles) * indices.size + n_quantiles // 2) // n_quantiles
    return np.split(ordered, cuts)


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} 必须是正整数")


def _check_scale(name: str, value: float) -> None:
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} 必须为有限正数")


def _output_dtype(dtype: DTypeLike) -> np.dtype:
    result = np.dtype(dtype)
    if dtype is None or result not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("dtype 必须为 float32 或 float64")
    return result


def _matrix(mat: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    mat = np.asarray(mat)
    if mat.ndim != 2 or mat.dtype.kind not in "iuf":
        raise ValueError("mat 必须是二维实数矩阵")
    return mat, None if mask is None else _checked_mask(mask, mat.shape)


def _apply_blocks(
    mat: np.ndarray,
    mask: np.ndarray | None,
    transforms: Sequence[_BlockTransform],
    chunk_days: int | None,
    dtype: DTypeLike,
) -> np.ndarray:
    mat, mask = _matrix(mat, mask)
    if chunk_days is None:
        chunk_days = max(1, len(mat))
    _positive_int("chunk_days", chunk_days)
    out = np.empty(mat.shape, dtype=_output_dtype(dtype))
    for start in range(0, len(mat), chunk_days):
        days = slice(start, start + chunk_days)
        # 仅工作块可写，整条变换链完成后再降精度，避免大偏移量下丢失截面差异。
        block = (
            out[days] if out.dtype == np.float64 else np.empty(mat[days].shape, dtype=np.float64)
        )
        block[:] = mat[days]
        valid = np.isfinite(block)
        if mask is not None:
            valid &= mask[days]
        block[~valid] = np.nan
        for transform in transforms:
            transform(block)
        if out.dtype != np.float64:
            out[days] = block
    return out


def _cross_section(
    block: np.ndarray,
    *,
    step: str,
    min_names: int,
    n_mad: float,
    ddof: int,
    eps: float | None,
    clip: float | None,
) -> None:
    for row in block:
        valid = np.isfinite(row)
        x = row[valid]
        if x.size < min_names:
            if step != "mad_winsorize":
                row[valid] = np.nan
            continue
        if step == "mad_winsorize":
            med = np.median(x)
            mad = np.median(np.abs(x - med))
            if mad > 1e-12:
                radius = n_mad * 1.4826 * mad
                row[valid] = np.clip(x, med - radius, med + radius)
            continue
        if x.size == 1:
            row[valid] = 0.0
            continue
        if step == "cs_zscore":
            mean = x.mean()
            std = x.std(ddof=ddof)
            if std <= 1e-12 * max(1.0, abs(mean)):
                row[valid] = 0.0
                continue
            scores = (x - mean) / std
        else:
            q = (rankdata(x, method="average") - 0.5) / x.size
            if eps is not None:
                q = np.clip(q, eps, 1.0 - eps)
            scores = ndtri(q)
        row[valid] = scores if clip is None else np.clip(scores, -clip, clip)


def _cs_step(
    step: str,
    min_names: int,
    *,
    n_mad: float = 5.0,
    clip: float | None = None,
    ddof: int = 0,
    eps: float | None = None,
) -> _BlockTransform:
    _positive_int("min_names", min_names)
    if step == "mad_winsorize":
        _check_scale("n_mad", n_mad)
    elif clip is not None:
        _check_scale("clip", clip)
    if ddof not in (0, 1):
        raise ValueError("ddof 必须为 0 或 1")
    if step == "rank_gauss" and eps is not None and not 0 < eps < 0.5:
        raise ValueError("eps 必须在 (0, 0.5) 内")
    return partial(
        _cross_section, step=step, min_names=min_names, n_mad=n_mad, ddof=ddof, eps=eps, clip=clip
    )


def cs_mad_winsorize(
    mat: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    n_mad: float = 5.0,
    min_names: int = 3,
    chunk_days: int | None = None,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """逐日 MAD 去极值，样本不足或 MAD 退化时保留有效值。"""
    step = _cs_step("mad_winsorize", min_names, n_mad=n_mad)
    return _apply_blocks(mat, mask, [step], chunk_days, dtype)


def cs_zscore_transform(
    mat: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    clip: float | None = None,
    min_names: int = 2,
    ddof: int = 0,
    chunk_days: int | None = None,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """逐日标准化，退化截面的有效位置置零。"""
    step = _cs_step("cs_zscore", min_names, clip=clip, ddof=ddof)
    return _apply_blocks(mat, mask, [step], chunk_days, dtype)


def cs_rank_gauss(
    mat: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    min_names: int = 1,
    clip: float | None = None,
    eps: float | None = None,
    chunk_days: int | None = None,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """将逐日平均秩对应的分位点映射到标准正态分布。"""
    step = _cs_step("rank_gauss", min_names, clip=clip, eps=eps)
    return _apply_blocks(mat, mask, [step], chunk_days, dtype)


class CausalRollingZScore:
    """按交易日推进环形窗口，缺失日占用窗口但不参与统计。"""

    def __init__(
        self,
        window: int = 20,
        min_periods: int = 5,
        clip: float | None = 5.0,
        ddof: int = 0,
        dtype: DTypeLike = np.float32,
    ) -> None:
        _positive_int("window", window)
        _positive_int("min_periods", min_periods)
        if min_periods > window:
            raise ValueError("min_periods 不能超过 window")
        if clip is not None:
            _check_scale("clip", clip)
        if ddof not in (0, 1):
            raise ValueError("ddof 必须为 0 或 1")
        self._window = window
        self._min_periods = min_periods
        self._clip = clip
        self._ddof = ddof
        self._dtype = _output_dtype(dtype)
        self.reset()

    def reset(self) -> None:
        """清空历史及列数约束。"""
        self._buffer: np.ndarray | None = None
        self._days = 0

    def update(self, chunk: np.ndarray, mask_chunk: np.ndarray | None = None) -> np.ndarray:
        """追加连续交易日，返回当前块的独立结果。"""
        return _apply_blocks(chunk, mask_chunk, [self._transform], None, self._dtype)

    def _transform(self, block: np.ndarray) -> None:
        if self._buffer is None:
            self._buffer = np.empty((min(self._window, len(block)), block.shape[1]))
        elif block.shape[1] != self._buffer.shape[1]:
            raise ValueError("连续块的列数必须一致")
        for row in block:
            slot = self._days % self._window
            if slot == len(self._buffer):
                # 按实际到达的天数扩容，超长窗口无需预分配全部历史。
                grown = np.empty((min(2 * slot, self._window), block.shape[1]))
                grown[:slot] = self._buffer
                self._buffer = grown
            self._buffer[slot] = row
            self._days += 1
            if self._days < self._min_periods:
                row.fill(np.nan)
                continue
            history = self._buffer[: self._days]
            # 以当日值为原点，避免直接用平方和减均值平方导致消减误差。
            delta = history - row
            valid = np.isfinite(delta)
            count = valid.sum(axis=0)
            mean_delta = delta.sum(axis=0, where=valid) / np.maximum(count, 1)
            mean = row + mean_delta
            delta -= mean_delta
            np.square(delta, out=delta)
            variance = delta.sum(axis=0, where=valid) / np.maximum(count - self._ddof, 1)
            std = np.sqrt(variance)
            varying = std > 1e-12 * np.maximum(1.0, np.abs(mean))
            row.fill(0.0)
            np.divide(-mean_delta, std, out=row, where=varying)
            if self._clip is not None:
                np.clip(row, -self._clip, self._clip, out=row)
            row[count < self._min_periods] = np.nan


def causal_rolling_zscore(
    mat: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    window: int = 20,
    min_periods: int = 5,
    clip: float | None = 5.0,
    ddof: int = 0,
    chunk_days: int | None = None,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """仅使用含当日在内的最近 window 个交易日。"""
    rolling = CausalRollingZScore(window, min_periods, clip, ddof, dtype)
    return _apply_blocks(mat, mask, [rolling._transform], chunk_days, dtype)


def _checked_steps(steps: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(steps, str) or any(
        not isinstance(step, str) or step not in _STEPS for step in steps
    ):
        raise ValueError(f"{name} 必须是已知预处理步骤的序列")
    return tuple(steps)


def _verify_standardized(mat: np.ndarray, mask: np.ndarray | None) -> None:
    """按日检查典型位置和尺度，允许掩码子集、并列秩和零方差日。"""
    locations, scales = [], []
    for t, row in enumerate(mat):
        valid = np.isfinite(row)
        if mask is not None:
            valid &= mask[t]
        if not valid.any():
            continue
        values = row[valid].astype(np.float64, copy=False)
        locations.append(abs(np.median(values)))
        scale = values.std()
        if scale > 1e-12:
            scales.append(scale)
    if not locations:
        raise ValueError("pre_standardized 缺少有效样本，无法核验")
    if np.median(locations) > 3.0 or (scales and not 0.1 <= np.median(scales) <= 5.0):
        raise ValueError("pre_standardized 特征的截面中位数或标准差明显偏离标准化量级")


def resolve_preprocessing_steps(
    mat: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    requested_steps: Sequence[str],
    pre_standardized: bool = False,
    feature_source: str = "raw",
    completed_transforms: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """仅扣除来源声明完成且通过核验的步骤，保持请求顺序。"""
    requested = _checked_steps(requested_steps, "requested_steps")
    if not pre_standardized:
        return requested
    if completed_transforms is None:
        completed_transforms = FEATURE_SOURCE_COMPLETED_TRANSFORMS.get(feature_source, ())
    completed = _checked_steps(completed_transforms, "completed_transforms")
    if feature_source == "raw" or not completed:
        raise ValueError("pre_standardized 需要非 raw 的 feature_source 和已完成的变换")
    mat, mask = _matrix(mat, mask)
    if "cs_zscore" in completed or "rank_gauss" in completed:
        _verify_standardized(mat, mask)
    return tuple(step for step in requested if step not in completed)


def preprocess_feature_matrix(
    mat: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    steps: Sequence[str] = ("mad_winsorize", "rank_gauss"),
    pre_standardized: bool = False,
    feature_source: str = "raw",
    completed_transforms: Sequence[str] | None = None,
    n_mad: float = 5.0,
    clip: float | None = None,
    eps: float | None = None,
    min_names: int = 3,
    causal_ts_window: int | None = None,
    causal_ts_min_periods: int = 5,
    chunk_days: int | None = None,
    dtype: DTypeLike = np.float32,
) -> tuple[np.ndarray, dict[str, Any]]:
    """按请求顺序在块内执行变换，仅显式请求时启用时序标准化。"""
    applied = resolve_preprocessing_steps(
        mat,
        mask,
        requested_steps=steps,
        pre_standardized=pre_standardized,
        feature_source=feature_source,
        completed_transforms=completed_transforms,
    )
    transforms: list[_BlockTransform] = []
    for step in applied:
        if step == "causal_ts_zscore":
            window = 20 if causal_ts_window is None else causal_ts_window
            rolling = CausalRollingZScore(window, causal_ts_min_periods, clip)
            transforms.append(rolling._transform)
        else:
            transforms.append(_cs_step(step, min_names, n_mad=n_mad, clip=clip, eps=eps))
    result = _apply_blocks(mat, mask, transforms, chunk_days, dtype)
    return result, {
        "applied_steps": applied,
        "skipped_steps": tuple(step for step in steps if step not in applied),
        "feature_source": feature_source,
        "pre_standardized_verified": pre_standardized,
    }
