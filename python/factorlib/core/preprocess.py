"""按信息可见时点分离事前选股、监督样本和事后收益配对。"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

Features = np.ndarray | Sequence[np.ndarray]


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
