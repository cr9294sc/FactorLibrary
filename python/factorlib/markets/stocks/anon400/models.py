"""匿名因子实证研究建模模块 (anon400/models.py)。

严格遵循 QuantENV x FactorLibrary v3.1 融合计划第 2、9、10.1、10.3 节契约:
1. 高维流式 Ridge (`StreamingRidgeConfig`, `StreamingRidgeModel`, `StreamingRidgeResult`,
   `fit_predict_streaming_ridge`):
   - 目标 Rank-Gauss 变换严格限定于训练期 `loss_mask`，绝不让目标缺失反噬特征标准化或
     推理期 `signal_mask`;
   - 按交易日块使用 Chan 并行中心化更新在 `float64` 中累加 `X^T X` 与 `X^T y`，绝不物化
     完整 `(T * N, F)` 矩阵;
   - 显式记录截距策略、正则化网格、病态矩阵条件数检测与 SVD/lstsq 回退策略及相对残差检查;
   - 超参 `alpha` 仅在满足 `purge >= h` 与严格标签成熟日校验的 train/val 区间选择。
2. 五种子 ResidualMLP (`ResidualMLPConfig`, `ResidualMLP`, `SeedRunResult`,
   `ResidualMLPResult`, `fit_predict_residual_mlp_ensemble`):
   - 默认预登记 5 个随机种子 `(42, 101, 202, 303, 404)`;
   - 逐日截面可微 Pearson IC 损失，显式分离并统计样本不足日与零方差截面日，杜绝 NaN 梯度
     与除零;
   - 先逐种子报告预测与指标，再报告等权融合预测、指标与种子离散度;
   - 检查点与超参选择严格限定于 train/val，支持 CPU/CUDA 确定性训练及 RSS/VRAM 峰值记录。
3. 审计元数据 (`RunAuditMetadata`):
   - 记录代码版本 (git SHA)、数据指纹、日历范围、随机种子、超参、实际设备、内存峰值、
     零方差日统计与退出状态，支持原子 JSON/NPZ 落盘。
"""

from __future__ import annotations

import gc
import math
import random
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

import numpy as np
import scipy.linalg
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

from factorlib.core.errors import (
    ConfigError,
    DataAlignmentError,
    LookaheadViolationError,
    SolverError,
)
from factorlib.core.io import write_json_atomic, write_npz_atomic
from factorlib.core.labels import (
    assert_label_maturity,
    label_maturity_idx,
    parse_label_horizon,
    validate_trading_dates,
)
from factorlib.core.preprocess import cs_rank_gauss, loss_mask, metric_mask
from factorlib.dl.stitch import bag_seed_predictions
from factorlib.ml.dataset import memory_budget_in_bytes, peak_rss_mb
from factorlib.ml.splits import WalkForwardFold

DEFAULT_RIDGE_ALPHAS: tuple[float, ...] = tuple(float(a) for a in np.logspace(0, 6, 13))
DEFAULT_MLP_SEEDS: tuple[int, ...] = (42, 101, 202, 303, 404)

TargetTransformMode = Literal["rank_gauss", "none"]
RidgeSelectionMetric = Literal["rank_ic", "pearson_ic", "mse"]
MLPCheckpointMetric = Literal["val_rank_ic", "val_pearson_ic", "val_loss"]
EnsembleMethod = Literal["cs_zscore_equal", "raw_equal"]
ExitStatus = Literal["completed", "failed", "paused_insufficient_data"]

__all__ = [
    "DEFAULT_MLP_SEEDS",
    "DEFAULT_RIDGE_ALPHAS",
    "DateFeatureChunk",
    "FeatureChunkProvider",
    "ICLossStats",
    "ModelSplit",
    "ResidualMLP",
    "ResidualMLPConfig",
    "ResidualMLPResult",
    "RunAuditMetadata",
    "SeedRunResult",
    "StreamingRidgeConfig",
    "StreamingRidgeModel",
    "StreamingRidgeResult",
    "array_chunk_provider",
    "build_calendar_split",
    "compute_cross_sectional_metrics",
    "compute_seed_dispersion",
    "daily_cross_sectional_ic_loss",
    "fit_predict_residual_mlp_ensemble",
    "fit_predict_streaming_ridge",
    "get_git_sha",
]


@dataclass(frozen=True)
class DateFeatureChunk:
    """按交易日分块提供的只读特征切片。

    Attributes
    ----------
    day_indices:
        一维严格递增的交易日行索引 `(B,)`，对应全局日历。
    X:
        三维特征张量 `(B, N, F)`，允许只读视图，本模块严禁原地修改。
    signal_mask:
        二维事前布尔掩码 `(B, N)`，仅由截至 T 日已知特征覆盖与基础池决定。
    """

    day_indices: np.ndarray
    X: np.ndarray
    signal_mask: np.ndarray

    def __post_init__(self) -> None:
        days = np.asarray(self.day_indices)
        if days.ndim != 1 or days.dtype.kind not in "iu":
            raise DataAlignmentError("DateFeatureChunk.day_indices 必须是一维整型数组")
        if days.size > 1 and bool(np.any(days[1:] <= days[:-1])):
            raise DataAlignmentError("DateFeatureChunk.day_indices 必须严格递增且无重复")
        if self.X.ndim != 3 or self.X.dtype.kind not in "iuf":
            raise DataAlignmentError(
                f"DateFeatureChunk.X 必须是三维实数数组 (B, N, F)，实际形状 {self.X.shape}"
            )
        if self.X.shape[0] != days.size:
            raise DataAlignmentError(
                f"DateFeatureChunk.X 首维 {self.X.shape[0]} 与 day_indices 长度 {days.size} 不一致"
            )
        mask = np.asarray(self.signal_mask)
        if mask.dtype != np.bool_ or mask.shape != self.X.shape[:2]:
            raise DataAlignmentError(
                f"DateFeatureChunk.signal_mask 必须是形状为 {self.X.shape[:2]} 的布尔数组"
            )


FeatureChunkProvider = Callable[[np.ndarray], Iterator[DateFeatureChunk]]


def array_chunk_provider(
    X_cube: np.ndarray,
    signal_mask: np.ndarray,
    *,
    chunk_days: int = 32,
) -> FeatureChunkProvider:
    """将内存/memmap `(T, N, F)` 特征立方体与 `(T, N)` 掩码封装为分块迭代器工厂。"""
    _validate_positive_int("chunk_days", chunk_days)
    if X_cube.ndim != 3 or X_cube.dtype.kind not in "iuf":
        raise DataAlignmentError(f"X_cube 必须是三维实数数组 (T, N, F)，实际形状 {X_cube.shape}")
    mask = np.asarray(signal_mask)
    if mask.dtype != np.bool_ or mask.shape != X_cube.shape[:2]:
        raise DataAlignmentError(
            f"signal_mask 必须是形状为 {X_cube.shape[:2]} 的布尔数组，实际 {mask.shape}/{mask.dtype}"
        )

    t_total = int(X_cube.shape[0])

    def _iter_chunks(day_indices: np.ndarray) -> Iterator[DateFeatureChunk]:
        days = _validate_day_indices(day_indices, n_dates=t_total, name="day_indices")
        for start in range(0, days.size, chunk_days):
            sub_days = days[start : start + chunk_days]
            # 对连续切片直接使用视图，避免不必要的整块拷贝。
            if sub_days.size > 0 and int(sub_days[-1] - sub_days[0]) == sub_days.size - 1:
                row_sel: slice | np.ndarray = slice(int(sub_days[0]), int(sub_days[-1]) + 1)
            else:
                row_sel = sub_days
            yield DateFeatureChunk(
                day_indices=sub_days,
                X=X_cube[row_sel],
                signal_mask=mask[row_sel],
            )

    return _iter_chunks


@dataclass(frozen=True)
class ModelSplit:
    """严格隔离的单折 train / val / test / optional holdout 交易日切分。"""

    name: str
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray
    horizon: int
    purge_days: int
    holdout_indices: np.ndarray | None = None

    def __post_init__(self) -> None:
        if isinstance(self.horizon, bool) or not isinstance(self.horizon, int) or self.horizon < 1:
            raise ConfigError(f"horizon 必须是正整数，实际 {self.horizon!r}")
        if (
            isinstance(self.purge_days, bool)
            or not isinstance(self.purge_days, int)
            or self.purge_days < 0
        ):
            raise ConfigError(f"purge_days 必须是非负整数，实际 {self.purge_days!r}")
        min_purge = label_maturity_idx(0, self.horizon)
        if self.purge_days < min_purge:
            raise LookaheadViolationError(
                f"purge_days ({self.purge_days}) 必须 >= horizon + 1 ({min_purge})"
            )

        tr = _validate_day_indices(self.train_indices, name="train_indices", allow_empty=False)
        va = _validate_day_indices(self.val_indices, name="val_indices", allow_empty=False)
        te = _validate_day_indices(self.test_indices, name="test_indices", allow_empty=False)

        assert_label_maturity(int(tr.max()), int(va.min()), self.horizon)
        assert_label_maturity(int(va.max()), int(te.min()), self.horizon)
        _assert_purge_gap(int(tr.max()), int(va.min()), self.purge_days, "train->val")
        _assert_purge_gap(int(va.max()), int(te.min()), self.purge_days, "val->test")

        object.__setattr__(self, "train_indices", tr)
        object.__setattr__(self, "val_indices", va)
        object.__setattr__(self, "test_indices", te)

        if self.holdout_indices is not None:
            ho = _validate_day_indices(
                self.holdout_indices, name="holdout_indices", allow_empty=False
            )
            assert_label_maturity(int(te.max()), int(ho.min()), self.horizon)
            _assert_purge_gap(int(te.max()), int(ho.min()), self.purge_days, "test->holdout")
            object.__setattr__(self, "holdout_indices", ho)

    @classmethod
    def from_walk_forward_fold(
        cls,
        fold: WalkForwardFold,
        *,
        horizon: int,
        name: str | None = None,
        holdout_indices: np.ndarray | None = None,
    ) -> ModelSplit:
        """从 `WalkForwardFold` 构建并通过标签成熟日校验的 `ModelSplit`。"""
        purge_tr = int(fold.val_indices.min()) - int(fold.train_indices.max()) - 1
        purge_va = int(fold.test_indices.min()) - int(fold.val_indices.max()) - 1
        purge_days = min(purge_tr, purge_va)
        return cls(
            name=name or f"fold_{fold.fold_idx}_{fold.predict_year}",
            train_indices=fold.train_indices,
            val_indices=fold.val_indices,
            test_indices=fold.test_indices,
            horizon=horizon,
            purge_days=purge_days,
            holdout_indices=holdout_indices,
        )


def build_calendar_split(
    dates: Sequence[object] | np.ndarray,
    *,
    train_end: str,
    val_start: str,
    val_end: str,
    test_start: str,
    test_end: str,
    horizon: int,
    purge_days: int | None = None,
    name: str = "frozen_split",
    holdout_start: str | None = None,
    holdout_end: str | None = None,
) -> ModelSplit:
    """按冻结日历区间构建切分，并强制在 train->val、val->test 边界执行成熟日 Purge。"""
    calendar = validate_trading_dates(dates)
    if not calendar:
        raise DataAlignmentError("交易日历为空")
    iso_dates = np.array([d.isoformat() for d in calendar], dtype=object)
    eff_purge = label_maturity_idx(0, horizon) if purge_days is None else int(purge_days)
    min_purge = label_maturity_idx(0, horizon)
    if eff_purge < min_purge:
        raise LookaheadViolationError(f"purge_days ({eff_purge}) 必须 >= horizon + 1 ({min_purge})")

    def _parse_iso(val: str, label: str) -> str:
        try:
            return date.fromisoformat(str(val).strip()[:10]).isoformat()
        except ValueError as exc:
            raise ConfigError(f"{label} 不是合法 ISO 日期: {val!r}") from exc

    tr_end = _parse_iso(train_end, "train_end")
    va_start = _parse_iso(val_start, "val_start")
    va_end = _parse_iso(val_end, "val_end")
    te_start = _parse_iso(test_start, "test_start")
    te_end = _parse_iso(test_end, "test_end")

    raw_train = np.flatnonzero(iso_dates <= tr_end).astype(np.int64)
    raw_val = np.flatnonzero((iso_dates >= va_start) & (iso_dates <= va_end)).astype(np.int64)
    raw_test = np.flatnonzero((iso_dates >= te_start) & (iso_dates <= te_end)).astype(np.int64)

    if raw_train.size == 0 or raw_val.size == 0 or raw_test.size == 0:
        raise DataAlignmentError(
            f"日历切分存在空区间: train={raw_train.size}, val={raw_val.size}, test={raw_test.size}"
        )

    # 剔除在冻结日尚未成熟的尾部样本 (确保 maturity < next_start)。
    val_freeze = int(raw_val.min())
    train_idx = raw_train[raw_train + min_purge < val_freeze]
    if train_idx.size == 0:
        raise LookaheadViolationError("执行标签成熟日 Purge 后训练集为空")

    test_freeze = int(raw_test.min())
    val_idx = raw_val[raw_val + min_purge < test_freeze]
    if val_idx.size == 0:
        raise LookaheadViolationError("执行标签成熟日 Purge 后验证集为空")

    test_idx = raw_test
    ho_idx: np.ndarray | None = None
    if holdout_start is not None:
        hs = _parse_iso(holdout_start, "holdout_start")
        if holdout_end is not None:
            he = _parse_iso(holdout_end, "holdout_end")
            raw_ho = np.flatnonzero((iso_dates >= hs) & (iso_dates <= he)).astype(np.int64)
        else:
            raw_ho = np.flatnonzero(iso_dates >= hs).astype(np.int64)
        if raw_ho.size == 0:
            raise DataAlignmentError("holdout 日历区间为空")
        ho_freeze = int(raw_ho.min())
        test_idx = raw_test[raw_test + min_purge < ho_freeze]
        if test_idx.size == 0:
            raise LookaheadViolationError("执行留出边界 Purge 后测试集为空")
        ho_idx = raw_ho

    # 再按显式 eff_purge 检查或截断，确保所有相邻边界至少间隔 eff_purge 日。
    train_idx = train_idx[train_idx < val_freeze - eff_purge]
    val_idx = val_idx[val_idx < test_freeze - eff_purge]
    if train_idx.size == 0 or val_idx.size == 0:
        raise LookaheadViolationError(f"按 purge_days={eff_purge} 隔离后训练或验证集为空")
    if ho_idx is not None:
        ho_freeze = int(ho_idx.min())
        test_idx = test_idx[test_idx < ho_freeze - eff_purge]
        if test_idx.size == 0:
            raise LookaheadViolationError(f"按 purge_days={eff_purge} 隔离后测试集为空")

    return ModelSplit(
        name=name,
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
        horizon=horizon,
        purge_days=eff_purge,
        holdout_indices=ho_idx,
    )


@dataclass(frozen=True)
class RunAuditMetadata:
    """结构化建模审计与运行元数据。"""

    model_name: str
    code_version: str
    data_fingerprint: str
    feature_group: str
    target_label: str
    horizon: int
    calendar_start: str
    calendar_end: str
    train_date_range: tuple[str, str]
    val_date_range: tuple[str, str]
    test_date_range: tuple[str, str]
    purge_days: int
    random_seeds: tuple[int, ...]
    hyperparameters: dict[str, Any]
    device_used: str
    peak_rss_mb: float
    peak_vram_mb: float
    zero_variance_days: dict[str, int]
    insufficient_sample_days: dict[str, int]
    exit_status: ExitStatus
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转换为可严格通过 JSON (`allow_nan=False`) 序列化的字典。"""
        return _sanitize_for_json(asdict(self))


@dataclass(frozen=True)
class StreamingRidgeConfig:
    """高维流式 Ridge 回归配置。"""

    alphas: tuple[float, ...] = DEFAULT_RIDGE_ALPHAS
    fit_intercept: bool = True
    target_transform: TargetTransformMode = "rank_gauss"
    target_clip: float | None = None
    target_eps: float | None = 1e-6
    standardize_features: bool = False
    min_names_per_day: int = 5
    chunk_days: int = 32
    condition_number_threshold: float = 1e10
    residual_tol: float = 1e-6
    selection_metric: RidgeSelectionMetric = "rank_ic"
    memory_budget_mb: float | None = 8192.0
    non_finite_fill: float = 0.0
    feature_group: str = "anon"
    target_label: str = "y_5"
    data_fingerprint: str = "unspecified"
    random_seed: int = 42

    def __post_init__(self) -> None:
        if not self.alphas:
            raise ConfigError("alphas 不能为空")
        parsed_alphas: list[float] = []
        for alpha in self.alphas:
            if isinstance(alpha, bool) or not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
                raise ConfigError(f"alpha 必须为有限正数，实际 {alpha!r}")
            parsed_alphas.append(float(alpha))
        object.__setattr__(self, "alphas", tuple(parsed_alphas))
        if self.target_transform not in ("rank_gauss", "none"):
            raise ConfigError(f"不支持的 target_transform: {self.target_transform!r}")
        if self.target_clip is not None and (
            not math.isfinite(self.target_clip) or self.target_clip <= 0.0
        ):
            raise ConfigError("target_clip 必须为有限正数或 None")
        if self.target_eps is not None and not (0.0 < self.target_eps < 0.5):
            raise ConfigError("target_eps 必须在 (0, 0.5) 内或为 None")
        _validate_positive_int("min_names_per_day", self.min_names_per_day)
        _validate_positive_int("chunk_days", self.chunk_days)
        if (
            not math.isfinite(self.condition_number_threshold)
            or self.condition_number_threshold <= 0.0
        ):
            raise ConfigError("condition_number_threshold 必须为有限正数")
        if not math.isfinite(self.residual_tol) or self.residual_tol <= 0.0:
            raise ConfigError("residual_tol 必须为有限正数")
        if self.selection_metric not in ("rank_ic", "pearson_ic", "mse"):
            raise ConfigError(f"不支持的 selection_metric: {self.selection_metric!r}")
        if not math.isfinite(self.non_finite_fill):
            raise ConfigError("non_finite_fill 必须为有限数值")
        parse_label_horizon(self.target_label)
        memory_budget_in_bytes(self.memory_budget_mb)

    @property
    def intercept_strategy(self) -> str:
        return "centered_normal_equations" if self.fit_intercept else "none"


@dataclass(frozen=True)
class _StreamingMoments:
    """Chan 并行中心化更新得到的流式 float64 二阶矩统计量。"""

    n_samples: int
    mean_x: np.ndarray
    mean_y: float
    gram: np.ndarray
    rhs: np.ndarray
    yy: float


@dataclass(frozen=True)
class _RidgeSolveDiagnostics:
    coef: np.ndarray
    intercept: float
    solver_used: str
    condition_number: float
    relative_residual: float


class StreamingRidgeModel:
    """基于 float64 分块 Gram/RHS 累加的高维 Ridge 回归模型。"""

    def __init__(self, config: StreamingRidgeConfig | None = None) -> None:
        self.config = StreamingRidgeConfig() if config is None else config
        self.n_features_: int = 0
        self.best_alpha_: float | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0
        self.feat_mean_: np.ndarray | None = None
        self.feat_std_: np.ndarray | None = None
        self.solver_used_: str = "unfitted"
        self.condition_number_: float = float("nan")
        self.relative_residual_: float = float("nan")
        self.alpha_table_: list[dict[str, Any]] = []
        self.train_n_samples_: int = 0
        self.train_zero_variance_days_: int = 0
        self.train_insufficient_sample_days_: int = 0
        self._cached_val_indices_: np.ndarray | None = None
        self._cached_val_preds_: np.ndarray | None = None
        self._cached_val_sig_mask_: np.ndarray | None = None

    def _ensure_fitted(self) -> tuple[np.ndarray, float]:
        if self.coef_ is None or self.best_alpha_ is None:
            raise RuntimeError("StreamingRidgeModel 尚未拟合，请先调用 fit_streaming()")
        return self.coef_, self.intercept_

    def _transform_features(self, x_block: np.ndarray) -> np.ndarray:
        out = np.asarray(x_block, dtype=np.float64)
        out = np.where(np.isfinite(out), out, self.config.non_finite_fill)
        if self.feat_mean_ is not None and self.feat_std_ is not None:
            out = (out - self.feat_mean_) / self.feat_std_
        return out

    def fit_streaming(
        self,
        chunk_provider: FeatureChunkProvider,
        target_mat: np.ndarray,
        train_indices: np.ndarray,
        val_indices: np.ndarray,
        *,
        horizon: int,
        purge_days: int | None = None,
    ) -> StreamingRidgeModel:
        """流式拟合模型，并在严格时间隔离的验证集上选择正则化系数 `alpha`。"""
        tr = _validate_day_indices(train_indices, n_dates=target_mat.shape[0], name="train_indices")
        va = _validate_day_indices(val_indices, n_dates=target_mat.shape[0], name="val_indices")
        min_purge = label_maturity_idx(0, horizon)
        eff_purge = min_purge if purge_days is None else int(purge_days)
        if eff_purge < min_purge:
            raise LookaheadViolationError(
                f"purge_days ({eff_purge}) 必须 >= horizon + 1 ({min_purge})"
            )
        assert_label_maturity(int(tr.max()), int(va.min()), horizon)
        _assert_purge_gap(int(tr.max()), int(va.min()), eff_purge, "train->val")

        # 1. 可选特征标准化: 严格仅使用 chunk.signal_mask，完全不接触 target_mat。
        if self.config.standardize_features:
            f_mean, f_std, n_feat = _streaming_feature_stats(
                chunk_provider,
                tr,
                non_finite_fill=self.config.non_finite_fill,
                memory_budget_bytes=memory_budget_in_bytes(self.config.memory_budget_mb),
            )
            self.feat_mean_ = f_mean
            self.feat_std_ = f_std
            self.n_features_ = n_feat
        else:
            self.feat_mean_ = None
            self.feat_std_ = None

        # 2. 流式累加训练期 float64 X^T X 与 X^T y。
        moments, tr_zero_var, tr_insuff, n_feat = _accumulate_ridge_moments(
            chunk_provider,
            target_mat=target_mat,
            train_indices=tr,
            config=self.config,
            feat_mean=self.feat_mean_,
            feat_std=self.feat_std_,
        )
        self.n_features_ = n_feat
        self.train_n_samples_ = moments.n_samples
        self.train_zero_variance_days_ = tr_zero_var
        self.train_insufficient_sample_days_ = tr_insuff

        if moments.n_samples == 0:
            raise DataAlignmentError("训练期 loss_mask 上没有任何有效监督样本")

        # 3. 按 alpha 网格求解正规方程 (含条件数检测 + SVD/lstsq 回退 + 相对残差校验)。
        candidates: list[_RidgeSolveDiagnostics] = []
        for alpha in self.config.alphas:
            solved = _solve_ridge_normal_equations(
                moments,
                alpha=alpha,
                fit_intercept=self.config.fit_intercept,
                cond_threshold=self.config.condition_number_threshold,
                residual_tol=self.config.residual_tol,
            )
            candidates.append(solved)

        # 4. 仅流式扫描一次验证集，同时为所有 alpha 累积预测并评估验证指标。
        val_preds_per_alpha: list[np.ndarray] = [
            np.full((va.size, target_mat.shape[1]), np.nan, dtype=np.float64)
            for _ in self.config.alphas
        ]
        val_signal_mask = np.zeros((va.size, target_mat.shape[1]), dtype=bool)
        val_pos_map = {int(day): idx for idx, day in enumerate(va.tolist())}

        seen_val = 0
        for chunk in _iter_checked_chunks(
            chunk_provider,
            va,
            expected_n_stocks=target_mat.shape[1],
            expected_n_features=self.n_features_,
        ):
            b_size = chunk.day_indices.size
            x_mat = chunk.X
            sig_m = chunk.signal_mask
            for local_i, day in enumerate(chunk.day_indices.tolist()):
                out_row = val_pos_map[day]
                row_sig = sig_m[local_i]
                val_signal_mask[out_row] = row_sig
                if not np.any(row_sig):
                    continue
                x_valid = self._transform_features(x_mat[local_i, row_sig, :])
                for a_idx, diag in enumerate(candidates):
                    val_preds_per_alpha[a_idx][out_row, row_sig] = x_valid @ diag.coef + (
                        diag.intercept
                    )
            seen_val += b_size
        if seen_val != va.size:
            raise DataAlignmentError(f"验证集流式覆盖天数 {seen_val} 与请求天数 {va.size} 不一致")

        val_target = np.asarray(target_mat[va], dtype=np.float64)
        # 若使用 Rank-Gauss，计算 MSE 时也对齐验证期有限目标尺度的副本，
        # 仅用于评估超参，不触碰任何特征。
        if self.config.selection_metric == "mse" and self.config.target_transform == "rank_gauss":
            val_loss_m = loss_mask(val_signal_mask, val_target)
            val_target_for_mse = cs_rank_gauss(
                val_target,
                val_loss_m,
                min_names=self.config.min_names_per_day,
                clip=self.config.target_clip,
                eps=self.config.target_eps,
                chunk_days=self.config.chunk_days,
                dtype=np.float64,
            )
        else:
            val_target_for_mse = val_target

        best_idx = 0
        best_score = -float("inf")
        alpha_table: list[dict[str, Any]] = []

        for a_idx, (alpha, diag) in enumerate(zip(self.config.alphas, candidates, strict=True)):
            vp = val_preds_per_alpha[a_idx]
            vm = compute_cross_sectional_metrics(
                vp,
                val_target,
                val_signal_mask,
                min_names=self.config.min_names_per_day,
                eps=1e-12,
            )
            paired = metric_mask(val_signal_mask & np.isfinite(vp), val_target_for_mse)
            if np.any(paired):
                diff = vp[paired] - val_target_for_mse[paired]
                val_mse = float(np.mean(diff * diff))
            else:
                val_mse = float("nan")

            if self.config.selection_metric == "rank_ic":
                score = vm["ic_mean"] if vm["valid_days"] > 0 else -float("inf")
            elif self.config.selection_metric == "pearson_ic":
                score = vm["pearson_ic_mean"] if vm["valid_days"] > 0 else -float("inf")
            else:
                score = -val_mse if math.isfinite(val_mse) else -float("inf")

            if score > best_score:
                best_score = score
                best_idx = a_idx

            alpha_table.append(
                {
                    "alpha": float(alpha),
                    "solver_used": diag.solver_used,
                    "condition_number": float(diag.condition_number),
                    "relative_residual": float(diag.relative_residual),
                    "coef_l2_norm": float(np.linalg.norm(diag.coef)),
                    "intercept": float(diag.intercept),
                    "val_selection_score": float(score) if math.isfinite(score) else None,
                    "val_rank_ic": vm["ic_mean"],
                    "val_rank_ic_ir": vm["ic_ir"],
                    "val_pearson_ic": vm["pearson_ic_mean"],
                    "val_mse": val_mse,
                    "val_valid_days": int(vm["valid_days"]),
                    "val_zero_variance_days": int(vm["zero_variance_days"]),
                    "val_insufficient_sample_days": int(vm["insufficient_sample_days"]),
                }
            )

        winner = candidates[best_idx]
        self.best_alpha_ = float(self.config.alphas[best_idx])
        self.coef_ = winner.coef.copy()
        self.intercept_ = float(winner.intercept)
        self.solver_used_ = winner.solver_used
        self.condition_number_ = float(winner.condition_number)
        self.relative_residual_ = float(winner.relative_residual)
        self.alpha_table_ = alpha_table
        self._cached_val_indices_ = va.copy()
        self._cached_val_preds_ = val_preds_per_alpha[best_idx].copy()
        self._cached_val_sig_mask_ = val_signal_mask.copy()
        return self

    def predict_chunk(self, X_chunk: np.ndarray, signal_mask_chunk: np.ndarray) -> np.ndarray:
        """对单个 `(B, N, F)` 特征块按事前 `signal_mask` 生成预测 `(B, N)`。"""
        coef, intercept = self._ensure_fitted()
        if X_chunk.ndim != 3 or X_chunk.shape[2] != self.n_features_:
            raise DataAlignmentError(
                f"特征块形状非法: 期望 (*, *, {self.n_features_})，实际 {X_chunk.shape}"
            )
        mask = np.asarray(signal_mask_chunk)
        if mask.dtype != np.bool_ or mask.shape != X_chunk.shape[:2]:
            raise DataAlignmentError("signal_mask_chunk 必须是与前两维一致的布尔数组")
        preds = np.full(mask.shape, np.nan, dtype=np.float64)
        for i in range(mask.shape[0]):
            row_sig = mask[i]
            if np.any(row_sig):
                x_valid = self._transform_features(X_chunk[i, row_sig, :])
                preds[i, row_sig] = x_valid @ coef + intercept
        return preds

    def predict_days(
        self,
        chunk_provider: FeatureChunkProvider,
        day_indices: np.ndarray,
        *,
        n_stocks: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """流式预测指定交易日集合，返回 `(predictions, signal_mask)`，形状均为 `(len(days), N)`。"""
        self._ensure_fitted()
        days = _validate_day_indices(day_indices, name="day_indices")
        preds = np.full((days.size, n_stocks), np.nan, dtype=np.float64)
        sig_out = np.zeros((days.size, n_stocks), dtype=bool)
        if days.size == 0:
            return preds, sig_out
        pos_map = {int(d): i for i, d in enumerate(days.tolist())}
        seen = 0
        for chunk in _iter_checked_chunks(
            chunk_provider,
            days,
            expected_n_stocks=n_stocks,
            expected_n_features=self.n_features_,
        ):
            p_block = self.predict_chunk(chunk.X, chunk.signal_mask)
            for local_i, day in enumerate(chunk.day_indices.tolist()):
                out_row = pos_map[day]
                preds[out_row] = p_block[local_i]
                sig_out[out_row] = chunk.signal_mask[local_i]
            seen += chunk.day_indices.size
        if seen != days.size:
            raise DataAlignmentError(f"预测流式覆盖天数 {seen} 与请求天数 {days.size} 不一致")
        return preds, sig_out


@dataclass(frozen=True)
class StreamingRidgeResult:
    """高维流式 Ridge 完整训练、验证与测试结果。"""

    model: StreamingRidgeModel
    best_alpha: float
    alpha_table: list[dict[str, Any]]
    coef: np.ndarray
    intercept: float
    intercept_strategy: str
    solver_used: str
    condition_number: float
    relative_residual: float
    train_n_samples: int
    val_n_samples: int
    test_n_samples: int
    val_predictions: np.ndarray
    test_predictions: np.ndarray
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    train_metrics: dict[str, float]
    feature_names: tuple[str, ...]
    metadata: RunAuditMetadata

    def save_artifacts(self, out_dir: str | Path) -> dict[str, Path]:
        """原子写出审计元数据、alpha 寻优表、权重与验证/测试预测。"""
        target_dir = Path(out_dir)
        meta_path = target_dir / "metadata.json"
        alpha_path = target_dir / "alpha_table.json"
        weights_path = target_dir / "ridge_weights.npz"
        preds_path = target_dir / "predictions.npz"

        write_json_atomic(meta_path, self.metadata.to_dict(), indent=2)
        write_json_atomic(alpha_path, _sanitize_for_json(self.alpha_table), indent=2)
        write_npz_atomic(
            weights_path,
            coef=self.coef,
            intercept=np.array([self.intercept], dtype=np.float64),
            best_alpha=np.array([self.best_alpha], dtype=np.float64),
            feat_mean=(
                self.model.feat_mean_
                if self.model.feat_mean_ is not None
                else np.empty((0,), dtype=np.float64)
            ),
            feat_std=(
                self.model.feat_std_
                if self.model.feat_std_ is not None
                else np.empty((0,), dtype=np.float64)
            ),
        )
        write_npz_atomic(
            preds_path,
            val_predictions=self.val_predictions,
            test_predictions=self.test_predictions,
        )
        return {
            "metadata": meta_path,
            "alpha_table": alpha_path,
            "weights": weights_path,
            "predictions": preds_path,
        }


def fit_predict_streaming_ridge(
    feature_source: FeatureChunkProvider | np.ndarray,
    target_mat: np.ndarray,
    dates: Sequence[object] | np.ndarray,
    split: ModelSplit,
    *,
    config: StreamingRidgeConfig | None = None,
    signal_mask: np.ndarray | None = None,
    feature_names: Sequence[str] | None = None,
    code_version: str | None = None,
    compute_train_metrics: bool = True,
) -> StreamingRidgeResult:
    """运行流式 float64 高维 Ridge 拟合、验证集选 `alpha` 与样本外推理。"""
    cfg = StreamingRidgeConfig() if config is None else config
    horizon = parse_label_horizon(cfg.target_label)
    if horizon != split.horizon:
        raise ConfigError(
            f"StreamingRidgeConfig.target_label ({cfg.target_label}, h={horizon}) "
            f"与 ModelSplit.horizon ({split.horizon}) 不一致"
        )
    calendar = validate_trading_dates(dates)
    t_total, n_stocks = target_mat.shape
    if len(calendar) != t_total:
        raise DataAlignmentError(f"dates 长度 {len(calendar)} 与 target_mat 行数 {t_total} 不一致")
    provider = _resolve_chunk_provider(
        feature_source, signal_mask=signal_mask, chunk_days=cfg.chunk_days
    )

    model = StreamingRidgeModel(cfg)
    model.fit_streaming(
        provider,
        target_mat,
        split.train_indices,
        split.val_indices,
        horizon=split.horizon,
        purge_days=split.purge_days,
    )

    if (
        model._cached_val_indices_ is not None
        and model._cached_val_preds_ is not None
        and model._cached_val_sig_mask_ is not None
        and np.array_equal(model._cached_val_indices_, split.val_indices)
    ):
        val_preds = model._cached_val_preds_
        val_sig = model._cached_val_sig_mask_
        model._cached_val_indices_ = None
        model._cached_val_preds_ = None
        model._cached_val_sig_mask_ = None
    else:
        val_preds, val_sig = model.predict_days(provider, split.val_indices, n_stocks=n_stocks)
    test_preds, test_sig = model.predict_days(provider, split.test_indices, n_stocks=n_stocks)

    # 事后指标评估: test_target 仅在预测与参数完全冻结后读取。
    val_metrics = compute_cross_sectional_metrics(
        val_preds,
        np.asarray(target_mat[split.val_indices], dtype=np.float64),
        val_sig,
        min_names=cfg.min_names_per_day,
    )
    test_metrics = compute_cross_sectional_metrics(
        test_preds,
        np.asarray(target_mat[split.test_indices], dtype=np.float64),
        test_sig,
        min_names=cfg.min_names_per_day,
    )
    train_metrics = (
        _streaming_ridge_train_metrics(
            model, provider, target_mat, split.train_indices, min_names=cfg.min_names_per_day
        )
        if compute_train_metrics
        else {}
    )

    names = (
        tuple(str(n) for n in feature_names)
        if feature_names is not None
        else tuple(f"f{i}" for i in range(model.n_features_))
    )
    if len(names) != model.n_features_:
        raise DataAlignmentError(
            f"feature_names 长度 {len(names)} 与特征维度 {model.n_features_} 不一致"
        )

    assert model.best_alpha_ is not None
    assert model.coef_ is not None

    metadata = RunAuditMetadata(
        model_name="streaming_ridge",
        code_version=get_git_sha() if code_version is None else code_version,
        data_fingerprint=cfg.data_fingerprint,
        feature_group=cfg.feature_group,
        target_label=cfg.target_label,
        horizon=split.horizon,
        calendar_start=calendar[0].isoformat(),
        calendar_end=calendar[-1].isoformat(),
        train_date_range=(
            calendar[int(split.train_indices[0])].isoformat(),
            calendar[int(split.train_indices[-1])].isoformat(),
        ),
        val_date_range=(
            calendar[int(split.val_indices[0])].isoformat(),
            calendar[int(split.val_indices[-1])].isoformat(),
        ),
        test_date_range=(
            calendar[int(split.test_indices[0])].isoformat(),
            calendar[int(split.test_indices[-1])].isoformat(),
        ),
        purge_days=split.purge_days,
        random_seeds=(cfg.random_seed,),
        hyperparameters={
            "alphas": list(cfg.alphas),
            "best_alpha": float(model.best_alpha_),
            "fit_intercept": cfg.fit_intercept,
            "intercept_strategy": cfg.intercept_strategy,
            "target_transform": cfg.target_transform,
            "target_clip": cfg.target_clip,
            "target_eps": cfg.target_eps,
            "standardize_features": cfg.standardize_features,
            "min_names_per_day": cfg.min_names_per_day,
            "chunk_days": cfg.chunk_days,
            "condition_number_threshold": cfg.condition_number_threshold,
            "residual_tol": cfg.residual_tol,
            "selection_metric": cfg.selection_metric,
            "solver_used": model.solver_used_,
            "condition_number": float(model.condition_number_),
            "relative_residual": float(model.relative_residual_),
        },
        device_used="cpu",
        peak_rss_mb=peak_rss_mb(),
        peak_vram_mb=0.0,
        zero_variance_days={
            "train": int(model.train_zero_variance_days_),
            "val": int(val_metrics["zero_variance_days"]),
            "test": int(test_metrics["zero_variance_days"]),
        },
        insufficient_sample_days={
            "train": int(model.train_insufficient_sample_days_),
            "val": int(val_metrics["insufficient_sample_days"]),
            "test": int(test_metrics["insufficient_sample_days"]),
        },
        exit_status="completed",
        extra={
            "n_features": int(model.n_features_),
            "split_name": split.name,
            "train_n_samples": int(model.train_n_samples_),
            "val_n_samples": int(np.count_nonzero(val_sig)),
            "test_n_samples": int(np.count_nonzero(test_sig)),
        },
    )

    return StreamingRidgeResult(
        model=model,
        best_alpha=float(model.best_alpha_),
        alpha_table=model.alpha_table_,
        coef=model.coef_.copy(),
        intercept=float(model.intercept_),
        intercept_strategy=cfg.intercept_strategy,
        solver_used=model.solver_used_,
        condition_number=float(model.condition_number_),
        relative_residual=float(model.relative_residual_),
        train_n_samples=int(model.train_n_samples_),
        val_n_samples=int(np.count_nonzero(val_sig)),
        test_n_samples=int(np.count_nonzero(test_sig)),
        val_predictions=val_preds,
        test_predictions=test_preds,
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        train_metrics=train_metrics,
        feature_names=names,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# PyTorch 5-Seed ResidualMLP 与逐日截面 IC 损失
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ICLossStats:
    """单批或累计逐日截面 IC 损失诊断计数。"""

    mean_ic: float
    valid_days: int
    zero_variance_days: int
    zero_variance_target_days: int
    zero_variance_pred_days: int
    insufficient_sample_days: int


def daily_cross_sectional_ic_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    min_names: int = 5,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, ICLossStats]:
    """计算逐日截面可微负 Pearson IC 损失 `1.0 - mean(IC)`。

    严禁除零与 NaN 梯度:
    - 样本不足日 (`valid_count < min_names`) 与目标零方差日 (`var_y <= eps`) 单独计数并从
      均值中剔除;
    - 预测零方差日 (`var_p <= eps` 且 `var_y > eps`) 单独计数，分母使用 `sqrt((var_p+eps)*(var_y+eps))`
      以保持梯度有限并引导模型脱离常数塌缩;
    - 若整批无任何有效日，返回与计算图相连的 `0.0` 张量。
    """
    if pred.dim() == 1:
        pred = pred.unsqueeze(0)
        target = target.unsqueeze(0)
        mask = mask.unsqueeze(0)
    if pred.shape != target.shape or pred.shape != mask.shape:
        raise DataAlignmentError(
            f"IC 损失输入形状不一致: pred={tuple(pred.shape)}, "
            f"target={tuple(target.shape)}, mask={tuple(mask.shape)}"
        )

    valid = mask.bool() & torch.isfinite(target)
    if not bool(torch.isfinite(torch.where(valid, pred, torch.zeros_like(pred))).all().item()):
        raise SolverError("ResidualMLP 预测输出在有效掩码内出现 NaN/Inf")

    p_clean = torch.where(valid, pred, torch.zeros_like(pred))
    y_clean = torch.where(valid, target, torch.zeros_like(target))
    w = valid.to(dtype=pred.dtype)

    counts = w.sum(dim=1)
    denom_cnt = counts.clamp(min=1.0).unsqueeze(1)
    p_mean = p_clean.sum(dim=1, keepdim=True) / denom_cnt
    y_mean = y_clean.sum(dim=1, keepdim=True) / denom_cnt

    dp = (p_clean - p_mean) * w
    dy = (y_clean - y_mean) * w

    cov = (dp * dy).sum(dim=1)
    var_p = (dp * dp).sum(dim=1)
    var_y = (dy * dy).sum(dim=1)

    insuff_mask = counts < float(min_names)
    zero_var_y_mask = (~insuff_mask) & (var_y <= eps)
    zero_var_p_mask = (~insuff_mask) & (~zero_var_y_mask) & (var_p <= eps)
    zero_var_any_mask = zero_var_y_mask | zero_var_p_mask

    ok_mask = (~insuff_mask) & (~zero_var_y_mask)
    # 在 sqrt 之前把无效行的方差替换为安全正数，杜绝反向传播出现 NaN 梯度。
    safe_var_p = torch.where(ok_mask, var_p, torch.zeros_like(var_p))
    safe_var_y = torch.where(ok_mask, var_y, torch.ones_like(var_y))
    safe_cov = torch.where(ok_mask, cov, torch.zeros_like(cov))

    denom = torch.sqrt((safe_var_p + eps) * (safe_var_y + eps))
    ics = torch.clamp(safe_cov / denom, min=-1.0, max=1.0)

    n_ok = int(ok_mask.sum().item())
    n_insuff = int(insuff_mask.sum().item())
    n_zv_y = int(zero_var_y_mask.sum().item())
    n_zv_p = int(zero_var_p_mask.sum().item())
    n_zv_any = int(zero_var_any_mask.sum().item())

    if n_ok == 0:
        loss = pred.sum() * 0.0
        mean_ic_val = 0.0
    else:
        mean_ic_t = ics[ok_mask].mean()
        loss = 1.0 - mean_ic_t
        mean_ic_val = float(mean_ic_t.detach().item())

    return loss, ICLossStats(
        mean_ic=mean_ic_val,
        valid_days=n_ok,
        zero_variance_days=n_zv_any,
        zero_variance_target_days=n_zv_y,
        zero_variance_pred_days=n_zv_p,
        insufficient_sample_days=n_insuff,
    )


class _ResidualBlock(nn.Module):
    """Pre-LayerNorm 残差前馈块。"""

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = F.gelu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + h


class ResidualMLP(nn.Module):
    """面向截面因子预测的残差多层感知机。支持 `(B, N, F)` 与 `(M, F)` 输入。"""

    def __init__(
        self,
        n_features: int,
        hidden_dim: int = 128,
        n_blocks: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        _validate_positive_int("n_features", n_features)
        _validate_positive_int("hidden_dim", hidden_dim)
        _validate_positive_int("n_blocks", n_blocks)
        if not (0.0 <= dropout < 1.0):
            raise ConfigError(f"dropout 必须在 [0, 1) 内，实际 {dropout!r}")

        self.n_features = int(n_features)
        self.hidden_dim = int(hidden_dim)
        self.n_blocks = int(n_blocks)
        self.dropout = float(dropout)

        self.in_norm = nn.LayerNorm(self.n_features)
        self.in_proj = nn.Linear(self.n_features, self.hidden_dim)
        self.in_drop = nn.Dropout(self.dropout)
        self.blocks = nn.ModuleList(
            [_ResidualBlock(self.hidden_dim, self.dropout) for _ in range(self.n_blocks)]
        )
        self.out_norm = nn.LayerNorm(self.hidden_dim)
        self.head = nn.Linear(self.hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.n_features:
            raise DataAlignmentError(
                f"ResidualMLP 输入特征维 {x.shape[-1]} 与模型定义 {self.n_features} 不一致"
            )
        h = self.in_drop(F.gelu(self.in_proj(self.in_norm(x))))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_norm(h)).squeeze(-1)


@dataclass(frozen=True)
class ResidualMLPConfig:
    """5 种子 ResidualMLP 集成训练配置。"""

    seeds: tuple[int, ...] = DEFAULT_MLP_SEEDS
    hidden_dim: int = 128
    n_blocks: int = 2
    dropout: float = 0.25
    lr: float = 1e-3
    weight_decay: float = 1e-3
    epochs: int = 20
    patience: int = 6
    batch_days: int = 4
    chunk_days: int = 64
    min_names_per_day: int = 5
    ic_eps: float = 1e-8
    grad_clip_norm: float = 1.0
    standardize_features: bool = False
    target_transform: TargetTransformMode = "rank_gauss"
    target_clip: float | None = None
    target_eps: float | None = 1e-6
    device: str = "auto"
    deterministic: bool = True
    checkpoint_metric: MLPCheckpointMetric = "val_rank_ic"
    ensemble_method: EnsembleMethod = "cs_zscore_equal"
    ensemble_zscore_clip: float = 4.0
    non_finite_fill: float = 0.0
    feature_group: str = "anon"
    target_label: str = "y_5"
    data_fingerprint: str = "unspecified"
    hyperparam_grid: tuple[dict[str, Any], ...] | None = None
    memory_budget_mb: float | None = 8192.0
    max_vram_mb: float | None = 10240.0

    def __post_init__(self) -> None:
        if not self.seeds:
            raise ConfigError("seeds 不能为空")
        parsed_seeds: list[int] = []
        for s in self.seeds:
            if isinstance(s, bool) or not isinstance(s, int):
                raise ConfigError(f"随机种子必须是整数，实际 {s!r}")
            parsed_seeds.append(int(s))
        if len(set(parsed_seeds)) != len(parsed_seeds):
            raise ConfigError(f"seeds 包含重复随机种子: {parsed_seeds}")
        object.__setattr__(self, "seeds", tuple(parsed_seeds))
        _validate_positive_int("hidden_dim", self.hidden_dim)
        _validate_positive_int("n_blocks", self.n_blocks)
        if not (0.0 <= self.dropout < 1.0):
            raise ConfigError(f"dropout 必须在 [0, 1) 内，实际 {self.dropout!r}")
        if not math.isfinite(self.lr) or self.lr <= 0.0:
            raise ConfigError("lr 必须为有限正数")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ConfigError("weight_decay 必须为有限非负数")
        _validate_positive_int("epochs", self.epochs)
        _validate_positive_int("patience", self.patience)
        _validate_positive_int("batch_days", self.batch_days)
        _validate_positive_int("chunk_days", self.chunk_days)
        _validate_positive_int("min_names_per_day", self.min_names_per_day)
        if not math.isfinite(self.ic_eps) or self.ic_eps <= 0.0:
            raise ConfigError("ic_eps 必须为有限正数")
        if not math.isfinite(self.grad_clip_norm) or self.grad_clip_norm <= 0.0:
            raise ConfigError("grad_clip_norm 必须为有限正数")
        if self.target_transform not in ("rank_gauss", "none"):
            raise ConfigError(f"不支持的 target_transform: {self.target_transform!r}")
        if self.target_clip is not None and (
            not math.isfinite(self.target_clip) or self.target_clip <= 0.0
        ):
            raise ConfigError("target_clip 必须为有限正数或 None")
        if self.target_eps is not None and not (0.0 < self.target_eps < 0.5):
            raise ConfigError("target_eps 必须在 (0, 0.5) 内或为 None")
        if self.checkpoint_metric not in ("val_rank_ic", "val_pearson_ic", "val_loss"):
            raise ConfigError(f"不支持的 checkpoint_metric: {self.checkpoint_metric!r}")
        if self.ensemble_method not in ("cs_zscore_equal", "raw_equal"):
            raise ConfigError(f"不支持的 ensemble_method: {self.ensemble_method!r}")
        if not math.isfinite(self.ensemble_zscore_clip) or self.ensemble_zscore_clip <= 0.0:
            raise ConfigError("ensemble_zscore_clip 必须为有限正数")
        if not math.isfinite(self.non_finite_fill):
            raise ConfigError("non_finite_fill 必须为有限数值")
        parse_label_horizon(self.target_label)
        memory_budget_in_bytes(self.memory_budget_mb)
        memory_budget_in_bytes(self.max_vram_mb)
        if self.hyperparam_grid is not None:
            _resolve_mlp_hp_candidates(
                {
                    "hidden_dim": self.hidden_dim,
                    "n_blocks": self.n_blocks,
                    "dropout": self.dropout,
                    "lr": self.lr,
                    "weight_decay": self.weight_decay,
                },
                self.hyperparam_grid,
            )


@dataclass(frozen=True)
class SeedRunResult:
    """单个随机种子的完整预测与诊断统计。"""

    seed: int
    best_epoch: int
    best_val_score: float
    val_predictions: np.ndarray
    test_predictions: np.ndarray
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]
    train_zero_variance_days: int
    train_zero_variance_target_days: int
    train_zero_variance_pred_days: int
    train_insufficient_sample_days: int
    val_zero_variance_days: int
    val_insufficient_sample_days: int
    test_zero_variance_days: int
    test_insufficient_sample_days: int
    history: list[dict[str, float]]


@dataclass(frozen=True)
class ResidualMLPResult:
    """多种子 ResidualMLP 集成结果（先各种子结果，后等权融合结果及种子离散度）。"""

    seed_results: tuple[SeedRunResult, ...]
    ensemble_val_predictions: np.ndarray
    ensemble_test_predictions: np.ndarray
    ensemble_val_metrics: dict[str, float]
    ensemble_test_metrics: dict[str, float]
    val_seed_dispersion: dict[str, float]
    test_seed_dispersion: dict[str, float]
    selected_hyperparams: dict[str, Any]
    hyperparam_table: list[dict[str, Any]]
    feature_names: tuple[str, ...]
    metadata: RunAuditMetadata

    def report_rows(self) -> list[dict[str, Any]]:
        """按契约顺序输出报告行: 全部独立种子在前，等权融合在最后。"""
        rows: list[dict[str, Any]] = []
        for sr in self.seed_results:
            rows.append(
                {
                    "name": f"seed_{sr.seed}",
                    "seed": sr.seed,
                    "best_epoch": sr.best_epoch,
                    "val_ic_mean": sr.val_metrics["ic_mean"],
                    "val_ic_ir": sr.val_metrics["ic_ir"],
                    "test_ic_mean": sr.test_metrics["ic_mean"],
                    "test_ic_ir": sr.test_metrics["ic_ir"],
                    "test_pred_autocorr": sr.test_metrics["pred_autocorr"],
                    "train_zero_variance_days": sr.train_zero_variance_days,
                    "val_zero_variance_days": sr.val_zero_variance_days,
                    "test_zero_variance_days": sr.test_zero_variance_days,
                }
            )
        rows.append(
            {
                "name": "ensemble_equal_weight",
                "seed": None,
                "best_epoch": None,
                "val_ic_mean": self.ensemble_val_metrics["ic_mean"],
                "val_ic_ir": self.ensemble_val_metrics["ic_ir"],
                "test_ic_mean": self.ensemble_test_metrics["ic_mean"],
                "test_ic_ir": self.ensemble_test_metrics["ic_ir"],
                "test_pred_autocorr": self.ensemble_test_metrics["pred_autocorr"],
                "train_zero_variance_days": sum(
                    sr.train_zero_variance_days for sr in self.seed_results
                ),
                "val_zero_variance_days": int(self.ensemble_val_metrics["zero_variance_days"]),
                "test_zero_variance_days": int(self.ensemble_test_metrics["zero_variance_days"]),
            }
        )
        return rows

    def save_artifacts(self, out_dir: str | Path) -> dict[str, Path]:
        """原子写出审计元数据、逐种子/融合报告表、超参表与预测矩阵。"""
        target_dir = Path(out_dir)
        meta_path = target_dir / "metadata.json"
        report_path = target_dir / "seed_and_ensemble_report.json"
        hp_path = target_dir / "hyperparam_table.json"
        preds_path = target_dir / "predictions.npz"

        write_json_atomic(meta_path, self.metadata.to_dict(), indent=2)
        write_json_atomic(report_path, _sanitize_for_json(self.report_rows()), indent=2)
        write_json_atomic(hp_path, _sanitize_for_json(self.hyperparam_table), indent=2)
        payload: dict[str, np.ndarray] = {
            "ensemble_val_predictions": self.ensemble_val_predictions,
            "ensemble_test_predictions": self.ensemble_test_predictions,
        }
        for sr in self.seed_results:
            payload[f"seed_{sr.seed}_val_predictions"] = sr.val_predictions
            payload[f"seed_{sr.seed}_test_predictions"] = sr.test_predictions
        write_npz_atomic(preds_path, compressed=True, **payload)
        return {
            "metadata": meta_path,
            "report": report_path,
            "hyperparam_table": hp_path,
            "predictions": preds_path,
        }


def fit_predict_residual_mlp_ensemble(
    feature_source: FeatureChunkProvider | np.ndarray,
    target_mat: np.ndarray,
    dates: Sequence[object] | np.ndarray,
    split: ModelSplit,
    *,
    config: ResidualMLPConfig | None = None,
    signal_mask: np.ndarray | None = None,
    feature_names: Sequence[str] | None = None,
    code_version: str | None = None,
) -> ResidualMLPResult:
    """训练 5 个预登记随机种子的 ResidualMLP 并返回逐种子及等权融合结果。"""
    cfg = ResidualMLPConfig() if config is None else config
    horizon = parse_label_horizon(cfg.target_label)
    if horizon != split.horizon:
        raise ConfigError(
            f"ResidualMLPConfig.target_label ({cfg.target_label}, h={horizon}) "
            f"与 ModelSplit.horizon ({split.horizon}) 不一致"
        )
    calendar = validate_trading_dates(dates)
    t_total, n_stocks = target_mat.shape
    if len(calendar) != t_total:
        raise DataAlignmentError(f"dates 长度 {len(calendar)} 与 target_mat 行数 {t_total} 不一致")

    provider = _resolve_chunk_provider(
        feature_source, signal_mask=signal_mask, chunk_days=cfg.chunk_days
    )
    device = _select_device(cfg.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 可选特征标准化: 仅依赖 chunk.signal_mask，严禁接触 target_mat。
    feat_mean: np.ndarray | None = None
    feat_std: np.ndarray | None = None
    if cfg.standardize_features:
        feat_mean, feat_std, n_features = _streaming_feature_stats(
            provider,
            split.train_indices,
            non_finite_fill=cfg.non_finite_fill,
            memory_budget_bytes=memory_budget_in_bytes(cfg.memory_budget_mb),
        )
    else:
        first_chunk = next(_iter_checked_chunks(provider, split.train_indices[:1], n_stocks, None))
        n_features = int(first_chunk.X.shape[2])

    names = (
        tuple(str(n) for n in feature_names)
        if feature_names is not None
        else tuple(f"f{i}" for i in range(n_features))
    )
    if len(names) != n_features:
        raise DataAlignmentError(f"feature_names 长度 {len(names)} 与特征维度 {n_features} 不一致")

    # 仅预处理 train 与 val 目标标签用于训练与早停，绝不触碰 test / holdout 标签。
    mem_budget = memory_budget_in_bytes(cfg.memory_budget_mb)
    batch_est_bytes = min(cfg.batch_days, split.train_indices.size) * n_stocks * n_features * 4 * 2
    if mem_budget is not None and batch_est_bytes > mem_budget:
        raise MemoryError(
            f"ResidualMLP 单批特征工作集估计 {batch_est_bytes / (1024**2):.1f} MiB 超过预算 "
            f"{cfg.memory_budget_mb:.1f} MiB"
        )
    train_target_raw = np.asarray(target_mat[split.train_indices], dtype=np.float64)
    val_target_raw = np.asarray(target_mat[split.val_indices], dtype=np.float64)

    # 单次顺序流式扫描构建标准化/清理后的 train & val 紧凑缓存并同步收集 signal_mask（严禁触碰 test / holdout）。
    train_chunk_days = _bounded_cache_chunk_days(
        cfg.chunk_days,
        cfg.batch_days,
        n_stocks=n_stocks,
        n_features=n_features,
        max_chunk_bytes=_MAX_SPLIT_CACHE_CHUNK_BYTES,
    )
    val_chunk_days = _bounded_cache_chunk_days(
        cfg.chunk_days,
        cfg.batch_days,
        n_stocks=n_stocks,
        n_features=n_features,
        max_chunk_bytes=_MAX_SPLIT_CACHE_CHUNK_BYTES // 2,
    )
    try:
        with (
            _PreparedSplitCache.build(
                provider=provider,
                days=split.train_indices,
                n_stocks=n_stocks,
                n_features=n_features,
                chunk_days=train_chunk_days,
                feat_mean=feat_mean,
                feat_std=feat_std,
                non_finite_fill=cfg.non_finite_fill,
                target_raw=train_target_raw,
                target_transform=cfg.target_transform,
                target_clip=cfg.target_clip,
                target_eps=cfg.target_eps,
                min_names=cfg.min_names_per_day,
                ic_eps=cfg.ic_eps,
            ) as train_cache,
            _PreparedSplitCache.build(
                provider=provider,
                days=split.val_indices,
                n_stocks=n_stocks,
                n_features=n_features,
                chunk_days=val_chunk_days,
                feat_mean=feat_mean,
                feat_std=feat_std,
                non_finite_fill=cfg.non_finite_fill,
                target_raw=None,
                target_transform="none",
                target_clip=None,
                target_eps=None,
                min_names=cfg.min_names_per_day,
                ic_eps=cfg.ic_eps,
            ) as val_cache,
        ):
            if train_cache.total_valid_rows == 0:
                raise DataAlignmentError("训练期 loss_mask 上没有任何有效监督样本")
            val_sig_mask = val_cache.signal_mask
            precomp_val = _PrecomputedValTargets(
                val_target_raw=val_target_raw,
                val_sig_mask=val_sig_mask,
                min_names=cfg.min_names_per_day,
            )

            # 可选超参网格搜索: 严格使用 train/val 平均验证指标，绝不触碰 test。
            base_hp: dict[str, Any] = {
                "hidden_dim": cfg.hidden_dim,
                "n_blocks": cfg.n_blocks,
                "dropout": cfg.dropout,
                "lr": cfg.lr,
                "weight_decay": cfg.weight_decay,
            }
            candidates = _resolve_mlp_hp_candidates(base_hp, cfg.hyperparam_grid)
            hyperparam_table: list[dict[str, Any]] = []
            best_hp = dict(base_hp)
            best_seed_results: list[SeedRunResult] | None = None
            best_test_sig_mask: np.ndarray | None = None
            best_grid_score = -float("inf")

            for cand_idx, hp in enumerate(candidates):
                cand_seeds = cfg.seeds if len(candidates) == 1 else cfg.seeds[:1]
                want_test = len(cand_seeds) == len(cfg.seeds)
                cand_runs, cand_test_sig = _train_mlp_seeds_shared(
                    seeds=cand_seeds,
                    hp=hp,
                    cfg=cfg,
                    provider=provider,
                    train_cache=train_cache,
                    val_cache=val_cache,
                    precomp_val=precomp_val,
                    n_stocks=n_stocks,
                    n_features=n_features,
                    split=split,
                    val_target_raw=val_target_raw,
                    val_sig_mask=val_sig_mask,
                    feat_mean=feat_mean,
                    feat_std=feat_std,
                    device=device,
                    predict_test=want_test,
                )

                mean_val_score = float(np.mean([r.best_val_score for r in cand_runs]))
                hyperparam_table.append(
                    {
                        "candidate_idx": cand_idx,
                        **hp,
                        "evaluated_seeds": list(cand_seeds),
                        "mean_val_score": mean_val_score,
                    }
                )
                if mean_val_score > best_grid_score:
                    best_grid_score = mean_val_score
                    best_hp = dict(hp)
                    if want_test:
                        best_seed_results = cand_runs
                        best_test_sig_mask = cand_test_sig

            # 使用最优超参训练完整 5 种子集合（单配置时不重复训练）。
            if best_seed_results is None:
                seed_results, test_sig_mask_opt = _train_mlp_seeds_shared(
                    seeds=cfg.seeds,
                    hp=best_hp,
                    cfg=cfg,
                    provider=provider,
                    train_cache=train_cache,
                    val_cache=val_cache,
                    precomp_val=precomp_val,
                    n_stocks=n_stocks,
                    n_features=n_features,
                    split=split,
                    val_target_raw=val_target_raw,
                    val_sig_mask=val_sig_mask,
                    feat_mean=feat_mean,
                    feat_std=feat_std,
                    device=device,
                    predict_test=True,
                )
                assert test_sig_mask_opt is not None
                test_sig_mask = test_sig_mask_opt
            else:
                seed_results = best_seed_results
                assert best_test_sig_mask is not None
                test_sig_mask = best_test_sig_mask
    finally:
        _release_device_memory(device)

    # 等权融合: 先保留每个种子的独立预测，再融合。
    ens_val_preds = _fuse_seed_predictions(
        [sr.val_predictions for sr in seed_results],
        val_sig_mask,
        method=cfg.ensemble_method,
        clip=cfg.ensemble_zscore_clip,
        min_names=cfg.min_names_per_day,
    )
    ens_test_preds = _fuse_seed_predictions(
        [sr.test_predictions for sr in seed_results],
        test_sig_mask,
        method=cfg.ensemble_method,
        clip=cfg.ensemble_zscore_clip,
        min_names=cfg.min_names_per_day,
    )

    # 事后读取 test 目标计算测试指标（所有训练、早停、超参与预测均已冻结）。
    test_target_raw = np.asarray(target_mat[split.test_indices], dtype=np.float64)
    final_seed_results: list[SeedRunResult] = []
    for sr in seed_results:
        test_m = compute_cross_sectional_metrics(
            sr.test_predictions,
            test_target_raw,
            test_sig_mask,
            min_names=cfg.min_names_per_day,
        )
        final_seed_results.append(
            SeedRunResult(
                seed=sr.seed,
                best_epoch=sr.best_epoch,
                best_val_score=sr.best_val_score,
                val_predictions=sr.val_predictions,
                test_predictions=sr.test_predictions,
                val_metrics=sr.val_metrics,
                test_metrics=test_m,
                train_zero_variance_days=sr.train_zero_variance_days,
                train_zero_variance_target_days=sr.train_zero_variance_target_days,
                train_zero_variance_pred_days=sr.train_zero_variance_pred_days,
                train_insufficient_sample_days=sr.train_insufficient_sample_days,
                val_zero_variance_days=sr.val_zero_variance_days,
                val_insufficient_sample_days=sr.val_insufficient_sample_days,
                test_zero_variance_days=int(test_m["zero_variance_days"]),
                test_insufficient_sample_days=int(test_m["insufficient_sample_days"]),
                history=sr.history,
            )
        )

    ens_val_metrics = compute_cross_sectional_metrics(
        ens_val_preds,
        val_target_raw,
        val_sig_mask,
        min_names=cfg.min_names_per_day,
    )
    ens_test_metrics = compute_cross_sectional_metrics(
        ens_test_preds,
        test_target_raw,
        test_sig_mask,
        min_names=cfg.min_names_per_day,
    )

    val_dispersion = compute_seed_dispersion(
        [sr.val_predictions for sr in final_seed_results],
        [sr.val_metrics["ic_mean"] for sr in final_seed_results],
        val_sig_mask,
        min_names=cfg.min_names_per_day,
    )
    test_dispersion = compute_seed_dispersion(
        [sr.test_predictions for sr in final_seed_results],
        [sr.test_metrics["ic_mean"] for sr in final_seed_results],
        test_sig_mask,
        min_names=cfg.min_names_per_day,
    )

    vram_mb = _peak_vram_mb(device)
    vram_reserved_mb = _peak_vram_reserved_mb(device)
    metadata = RunAuditMetadata(
        model_name="residual_mlp_ensemble",
        code_version=get_git_sha() if code_version is None else code_version,
        data_fingerprint=cfg.data_fingerprint,
        feature_group=cfg.feature_group,
        target_label=cfg.target_label,
        horizon=split.horizon,
        calendar_start=calendar[0].isoformat(),
        calendar_end=calendar[-1].isoformat(),
        train_date_range=(
            calendar[int(split.train_indices[0])].isoformat(),
            calendar[int(split.train_indices[-1])].isoformat(),
        ),
        val_date_range=(
            calendar[int(split.val_indices[0])].isoformat(),
            calendar[int(split.val_indices[-1])].isoformat(),
        ),
        test_date_range=(
            calendar[int(split.test_indices[0])].isoformat(),
            calendar[int(split.test_indices[-1])].isoformat(),
        ),
        purge_days=split.purge_days,
        random_seeds=cfg.seeds,
        hyperparameters={
            **best_hp,
            "epochs": cfg.epochs,
            "patience": cfg.patience,
            "batch_days": cfg.batch_days,
            "chunk_days": cfg.chunk_days,
            "min_names_per_day": cfg.min_names_per_day,
            "ic_eps": cfg.ic_eps,
            "grad_clip_norm": cfg.grad_clip_norm,
            "standardize_features": cfg.standardize_features,
            "target_transform": cfg.target_transform,
            "target_clip": cfg.target_clip,
            "checkpoint_metric": cfg.checkpoint_metric,
            "ensemble_method": cfg.ensemble_method,
            "deterministic": cfg.deterministic,
        },
        device_used=str(device),
        peak_rss_mb=peak_rss_mb(),
        peak_vram_mb=vram_mb,
        zero_variance_days={
            "train_total": sum(sr.train_zero_variance_days for sr in final_seed_results),
            "train_target_total": sum(
                sr.train_zero_variance_target_days for sr in final_seed_results
            ),
            "train_pred_total": sum(sr.train_zero_variance_pred_days for sr in final_seed_results),
            "val_ensemble": int(ens_val_metrics["zero_variance_days"]),
            "test_ensemble": int(ens_test_metrics["zero_variance_days"]),
        },
        insufficient_sample_days={
            "train_total": sum(sr.train_insufficient_sample_days for sr in final_seed_results),
            "val_ensemble": int(ens_val_metrics["insufficient_sample_days"]),
            "test_ensemble": int(ens_test_metrics["insufficient_sample_days"]),
        },
        exit_status="completed",
        extra={
            "n_features": n_features,
            "n_seeds": len(cfg.seeds),
            "split_name": split.name,
            "peak_vram_reserved_mb": vram_reserved_mb,
            "val_seed_dispersion": val_dispersion,
            "test_seed_dispersion": test_dispersion,
        },
    )

    return ResidualMLPResult(
        seed_results=tuple(final_seed_results),
        ensemble_val_predictions=ens_val_preds,
        ensemble_test_predictions=ens_test_preds,
        ensemble_val_metrics=ens_val_metrics,
        ensemble_test_metrics=ens_test_metrics,
        val_seed_dispersion=val_dispersion,
        test_seed_dispersion=test_dispersion,
        selected_hyperparams=best_hp,
        hyperparam_table=hyperparam_table,
        feature_names=names,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# 评估指标、种子离散度与审计工具
# ---------------------------------------------------------------------------


def compute_cross_sectional_metrics(
    predictions: np.ndarray,
    targets: np.ndarray,
    signal_mask: np.ndarray,
    *,
    min_names: int = 5,
    eps: float = 1e-12,
) -> dict[str, float]:
    """计算逐日截面 RankIC、Pearson IC、预测日间秩自相关及独立缺失/零方差计数。"""
    preds = np.asarray(predictions, dtype=np.float64)
    tgts = np.asarray(targets, dtype=np.float64)
    mask = np.asarray(signal_mask, dtype=bool)
    if preds.shape != tgts.shape or preds.shape != mask.shape or preds.ndim != 2:
        raise DataAlignmentError("predictions / targets / signal_mask 必须是同形二维数组")

    rank_ics: list[float] = []
    pearson_ics: list[float] = []
    autocorrs: list[float] = []
    zero_var_days = 0
    insuff_days = 0

    prev_pred: np.ndarray | None = None
    prev_sig: np.ndarray | None = None

    for t in range(preds.shape[0]):
        sig_row = mask[t] & np.isfinite(preds[t])
        if prev_pred is not None and prev_sig is not None:
            both = prev_sig & sig_row
            if int(np.count_nonzero(both)) >= min_names:
                ac = _spearman_1d(prev_pred[both], preds[t, both], eps=eps)
                if math.isfinite(ac):
                    autocorrs.append(ac)
        prev_pred = preds[t]
        prev_sig = sig_row

        paired = metric_mask(sig_row, tgts[t])
        n_valid = int(np.count_nonzero(paired))
        if n_valid < min_names:
            insuff_days += 1
            continue

        p = preds[t, paired]
        y = tgts[t, paired]
        pc = p - float(np.mean(p))
        yc = y - float(np.mean(y))
        vp = float(np.dot(pc, pc))
        vy = float(np.dot(yc, yc))
        if vp <= eps or vy <= eps:
            zero_var_days += 1
            continue

        pearson_ic = float(np.clip(np.dot(pc, yc) / math.sqrt(vp * vy), -1.0, 1.0))
        rank_ic = _spearman_1d(p, y, eps=eps)
        if math.isfinite(pearson_ic):
            pearson_ics.append(pearson_ic)
        if math.isfinite(rank_ic):
            rank_ics.append(rank_ic)

    def _agg(vals: list[float]) -> tuple[float, float, float, float, float]:
        if not vals:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        arr = np.asarray(vals, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
        ir = mean / std if std > 1e-12 else 0.0
        t_stat = ir * math.sqrt(arr.size)
        win = float(np.mean(arr > 0.0))
        return mean, std, ir, t_stat, win

    r_mean, r_std, r_ir, r_t, r_win = _agg(rank_ics)
    p_mean, p_std, p_ir, _, _ = _agg(pearson_ics)

    return {
        "ic_mean": r_mean,
        "ic_std": r_std,
        "ic_ir": r_ir,
        "ic_t": r_t,
        "ic_win_rate": r_win,
        "pearson_ic_mean": p_mean,
        "pearson_ic_std": p_std,
        "pearson_ic_ir": p_ir,
        "pred_autocorr": float(np.mean(autocorrs)) if autocorrs else 0.0,
        "valid_days": float(len(rank_ics)),
        "zero_variance_days": float(zero_var_days),
        "insufficient_sample_days": float(insuff_days),
    }


def compute_seed_dispersion(
    seed_predictions: Sequence[np.ndarray],
    seed_ic_means: Sequence[float],
    signal_mask: np.ndarray,
    *,
    min_names: int = 5,
    eps: float = 1e-12,
) -> dict[str, float]:
    """统计多种子之间的 IC 离散度、截面预测标准差与两两 Spearman 相关性。"""
    n_seeds = len(seed_predictions)
    if n_seeds == 0:
        return {
            "n_seeds": 0.0,
            "ic_mean": 0.0,
            "ic_std": 0.0,
            "ic_min": 0.0,
            "ic_max": 0.0,
            "pairwise_spearman_mean": 0.0,
            "pred_std_mean": 0.0,
        }

    ics = np.asarray(seed_ic_means, dtype=np.float64)
    ic_std = float(np.std(ics, ddof=1)) if n_seeds > 1 else 0.0

    pairwise_corrs: list[float] = []
    pred_stds: list[float] = []
    if n_seeds > 1:
        stacked = np.stack([np.asarray(p, dtype=np.float64) for p in seed_predictions], axis=0)
        for t in range(signal_mask.shape[0]):
            valid = signal_mask[t] & np.all(np.isfinite(stacked[:, t, :]), axis=0)
            if int(np.count_nonzero(valid)) < min_names:
                continue
            sub = stacked[:, t, valid]  # (S, M)
            pred_stds.append(float(np.mean(np.std(sub, axis=0, ddof=1))))
            for i in range(n_seeds):
                for j in range(i + 1, n_seeds):
                    c = _spearman_1d(sub[i], sub[j], eps=eps)
                    if math.isfinite(c):
                        pairwise_corrs.append(c)

    return {
        "n_seeds": float(n_seeds),
        "ic_mean": float(np.mean(ics)),
        "ic_std": ic_std,
        "ic_min": float(np.min(ics)),
        "ic_max": float(np.max(ics)),
        "pairwise_spearman_mean": float(np.mean(pairwise_corrs)) if pairwise_corrs else 0.0,
        "pred_std_mean": float(np.mean(pred_stds)) if pred_stds else 0.0,
    }


def get_git_sha(cwd: str | Path | None = None) -> str:
    """获取当前工作区 git commit SHA，失败时返回 `"unknown"`。"""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=None if cwd is None else str(cwd),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else "unknown"


# ---------------------------------------------------------------------------
# 内部数值与校验辅助函数
# ---------------------------------------------------------------------------


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ConfigError(f"{name} 必须是正整数，实际 {value!r}")


def _validate_day_indices(
    day_indices: np.ndarray,
    *,
    n_dates: int | None = None,
    name: str = "day_indices",
    allow_empty: bool = True,
) -> np.ndarray:
    arr = np.asarray(day_indices)
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise DataAlignmentError(f"{name} 必须是一维整型数组")
    if not allow_empty and arr.size == 0:
        raise DataAlignmentError(f"{name} 不能为空")
    out = arr.astype(np.int64, copy=False)
    if out.size > 0 and int(out.min()) < 0:
        raise DataAlignmentError(f"{name} 包含负数索引")
    if out.size > 1 and bool(np.any(out[1:] <= out[:-1])):
        raise DataAlignmentError(f"{name} 必须严格单调递增且无重复")
    if n_dates is not None and out.size > 0 and int(out.max()) >= n_dates:
        raise DataAlignmentError(f"{name} 超出交易日历范围 [0, {n_dates})")
    return out


def _resolve_chunk_provider(
    feature_source: FeatureChunkProvider | np.ndarray,
    *,
    signal_mask: np.ndarray | None,
    chunk_days: int,
) -> FeatureChunkProvider:
    if callable(feature_source):
        return feature_source
    if isinstance(feature_source, np.ndarray):
        if signal_mask is None:
            raise ConfigError("传入 numpy 特征立方体时必须显式提供 signal_mask")
        return array_chunk_provider(feature_source, signal_mask, chunk_days=chunk_days)
    raise ConfigError(
        f"feature_source 必须是 callable 或 numpy.ndarray，实际 {type(feature_source)}"
    )


def _iter_checked_chunks(
    provider: FeatureChunkProvider,
    requested_days: np.ndarray,
    expected_n_stocks: int | None,
    expected_n_features: int | None,
) -> Iterator[DateFeatureChunk]:
    cursor = 0
    req_len = requested_days.size
    n_stocks = expected_n_stocks
    n_features = expected_n_features
    for chunk in provider(requested_days):
        if not isinstance(chunk, DateFeatureChunk):
            raise DataAlignmentError("chunk_provider 必须产出 DateFeatureChunk 实例")
        b_size = chunk.day_indices.size
        if b_size == 0:
            continue
        if cursor + b_size > req_len or not bool(
            np.array_equal(chunk.day_indices, requested_days[cursor : cursor + b_size])
        ):
            raise DataAlignmentError("chunk_provider 返回的 day_indices 与请求序列顺序或内容不一致")
        if n_stocks is None:
            n_stocks = int(chunk.X.shape[1])
        elif chunk.X.shape[1] != n_stocks:
            raise DataAlignmentError(f"股票维不一致: 期望 {n_stocks}，实际 {chunk.X.shape[1]}")
        if n_features is None:
            n_features = int(chunk.X.shape[2])
        elif chunk.X.shape[2] != n_features:
            raise DataAlignmentError(f"特征维不一致: 期望 {n_features}，实际 {chunk.X.shape[2]}")
        cursor += b_size
        yield chunk
    if cursor != req_len:
        raise DataAlignmentError(f"chunk_provider 仅覆盖 {cursor}/{req_len} 个请求交易日")


def _collect_signal_mask(
    provider: FeatureChunkProvider,
    days: np.ndarray,
    n_stocks: int,
    n_features: int,
) -> np.ndarray:
    mask_out = np.zeros((days.size, n_stocks), dtype=bool)
    cursor = 0
    for chunk in _iter_checked_chunks(provider, days, n_stocks, n_features):
        b_size = chunk.day_indices.size
        mask_out[cursor : cursor + b_size] = chunk.signal_mask
        cursor += b_size
    return mask_out


def _streaming_feature_stats(
    provider: FeatureChunkProvider,
    train_indices: np.ndarray,
    *,
    non_finite_fill: float,
    memory_budget_bytes: int | None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """严格仅基于训练期 `signal_mask` 流式计算特征均值与标准差（绝不读目标缺失）。"""
    total_n = 0
    mean: np.ndarray | None = None
    m2: np.ndarray | None = None
    n_features = 0

    for chunk in _iter_checked_chunks(provider, train_indices, None, None):
        if mean is None or m2 is None:
            n_features = int(chunk.X.shape[2])
            mean = np.zeros(n_features, dtype=np.float64)
            m2 = np.zeros(n_features, dtype=np.float64)
        sig_m = chunk.signal_mask
        m_chunk = int(np.count_nonzero(sig_m))
        if m_chunk == 0:
            continue
        if memory_budget_bytes is not None and m_chunk * n_features * 8 > memory_budget_bytes:
            # 块级超预算时安全降级为逐日累加，保证严格内存上限。
            for local_i in range(chunk.day_indices.size):
                row_sig = sig_m[local_i]
                m = int(np.count_nonzero(row_sig))
                if m == 0:
                    continue
                if m * n_features * 8 > memory_budget_bytes:
                    raise MemoryError("单日特征标准化工作集超出 memory_budget_mb")
                x_day = np.asarray(chunk.X[local_i, row_sig, :], dtype=np.float64)
                x_day = np.where(np.isfinite(x_day), x_day, non_finite_fill)
                day_mean = np.mean(x_day, axis=0)
                xc = x_day - day_mean
                day_m2 = np.sum(xc * xc, axis=0)
                if total_n == 0:
                    mean = day_mean
                    m2 = day_m2
                    total_n = m
                else:
                    new_n = total_n + m
                    delta = day_mean - mean
                    mean = mean + delta * (m / new_n)
                    m2 = m2 + day_m2 + (delta * delta) * (total_n * m / new_n)
                    total_n = new_n
            continue

        x_valid = np.asarray(chunk.X[sig_m], dtype=np.float64)
        np.nan_to_num(
            x_valid,
            copy=False,
            nan=non_finite_fill,
            posinf=non_finite_fill,
            neginf=non_finite_fill,
        )
        c_mean = np.mean(x_valid, axis=0)
        x_valid -= c_mean
        c_m2 = np.sum(x_valid * x_valid, axis=0)
        if total_n == 0:
            mean = c_mean
            m2 = c_m2
            total_n = m_chunk
        else:
            new_n = total_n + m_chunk
            delta = c_mean - mean
            mean = mean + delta * (m_chunk / new_n)
            m2 = m2 + c_m2 + (delta * delta) * (total_n * m_chunk / new_n)
            total_n = new_n

    if mean is None or m2 is None or total_n == 0:
        raise DataAlignmentError("训练期 signal_mask 上没有任何有效特征样本")
    std = np.sqrt(np.maximum(m2 / total_n, 0.0))
    std = np.where(std > 1e-12, std, 1.0)
    return mean, std, n_features


def _accumulate_ridge_moments(
    provider: FeatureChunkProvider,
    *,
    target_mat: np.ndarray,
    train_indices: np.ndarray,
    config: StreamingRidgeConfig,
    feat_mean: np.ndarray | None,
    feat_std: np.ndarray | None,
) -> tuple[_StreamingMoments, int, int, int]:
    """按日块在 float64 中使用 Chan 并行中心化更新累加 Gram (`X^T X`) 与 RHS (`X^T y`)。"""
    n_stocks = target_mat.shape[1]
    budget = memory_budget_in_bytes(config.memory_budget_mb)
    total_n = 0
    mean_x: np.ndarray | None = None
    mean_y = 0.0
    gram: np.ndarray | None = None
    rhs: np.ndarray | None = None
    yy = 0.0
    n_features = 0
    zero_var_days = 0
    insuff_days = 0

    for chunk in _iter_checked_chunks(
        provider,
        train_indices,
        expected_n_stocks=n_stocks,
        expected_n_features=None if feat_mean is None else int(feat_mean.size),
    ):
        if gram is None or rhs is None or mean_x is None:
            n_features = int(chunk.X.shape[2])
            est_bytes = n_features * n_features * 8 * 2 + chunk.X.shape[1] * n_features * 8
            if budget is not None and est_bytes > budget:
                raise MemoryError(
                    f"流式 Ridge 工作集估计 {est_bytes / (1024**2):.1f} MiB 超过预算 "
                    f"{config.memory_budget_mb:.1f} MiB"
                )
            mean_x = np.zeros(n_features, dtype=np.float64)
            gram = np.zeros((n_features, n_features), dtype=np.float64)
            rhs = np.zeros(n_features, dtype=np.float64)

        y_raw_block = np.asarray(target_mat[chunk.day_indices], dtype=np.float64)
        loss_m_block = loss_mask(chunk.signal_mask, y_raw_block)

        if config.target_transform == "rank_gauss":
            y_block = cs_rank_gauss(
                y_raw_block,
                loss_m_block,
                min_names=config.min_names_per_day,
                clip=config.target_clip,
                eps=config.target_eps,
                chunk_days=chunk.day_indices.size,
                dtype=np.float64,
            )
            loss_m_block = loss_mask(loss_m_block, y_block)
        else:
            y_block = y_raw_block

        for local_i in range(chunk.day_indices.size):
            day_loss = loss_m_block[local_i]
            m = int(np.count_nonzero(day_loss))
            if m < config.min_names_per_day:
                insuff_days += 1
                continue

            y_day = y_block[local_i, day_loss]
            y_raw_day = y_raw_block[local_i, day_loss]
            y_raw_c = y_raw_day - float(np.mean(y_raw_day))
            if float(np.dot(y_raw_c, y_raw_c)) <= 1e-12:
                zero_var_days += 1
                if config.target_transform == "rank_gauss":
                    continue

            x_day = np.asarray(chunk.X[local_i, day_loss, :], dtype=np.float64)
            x_day = np.where(np.isfinite(x_day), x_day, config.non_finite_fill)
            if feat_mean is not None and feat_std is not None:
                x_day = (x_day - feat_mean) / feat_std

            if config.fit_intercept:
                d_mean_x = np.mean(x_day, axis=0)
                d_mean_y = float(np.mean(y_day))
                xc = x_day - d_mean_x
                yc = y_day - d_mean_y
                d_gram = xc.T @ xc
                d_rhs = xc.T @ yc
                d_yy = float(np.dot(yc, yc))
                if total_n == 0:
                    mean_x = d_mean_x
                    mean_y = d_mean_y
                    gram = d_gram
                    rhs = d_rhs
                    yy = d_yy
                    total_n = m
                else:
                    new_n = total_n + m
                    dx = d_mean_x - mean_x
                    dy = d_mean_y - mean_y
                    scale = (float(total_n) * float(m)) / float(new_n)
                    gram += d_gram + scale * np.outer(dx, dx)
                    rhs += d_rhs + scale * dx * dy
                    yy += d_yy + scale * (dy * dy)
                    mean_x += dx * (float(m) / float(new_n))
                    mean_y += dy * (float(m) / float(new_n))
                    total_n = new_n
            else:
                gram += x_day.T @ x_day
                rhs += x_day.T @ y_day
                yy += float(np.dot(y_day, y_day))
                total_n += m

    if gram is None or rhs is None or mean_x is None:
        raise DataAlignmentError("训练期特征流为空")

    gram = 0.5 * (gram + gram.T)
    return (
        _StreamingMoments(
            n_samples=total_n,
            mean_x=mean_x,
            mean_y=mean_y,
            gram=gram,
            rhs=rhs,
            yy=yy,
        ),
        zero_var_days,
        insuff_days,
        n_features,
    )


def _solve_ridge_normal_equations(
    moments: _StreamingMoments,
    *,
    alpha: float,
    fit_intercept: bool,
    cond_threshold: float,
    residual_tol: float,
) -> _RidgeSolveDiagnostics:
    """在 float64 中求解 `(G + alpha * I) w = r`，病态时回退 SVD / lstsq 并检验相对残差。"""
    n_feat = moments.gram.shape[0]
    a_mat = moments.gram.copy()
    a_mat[np.diag_indices(n_feat)] += float(alpha)
    a_mat = 0.5 * (a_mat + a_mat.T)
    b_vec = moments.rhs
    b_norm = max(float(np.linalg.norm(b_vec)), 1e-12)

    try:
        cond_num = float(np.linalg.cond(a_mat))
    except np.linalg.LinAlgError:
        cond_num = float("inf")

    def _rel_residual(w: np.ndarray) -> float:
        return float(np.linalg.norm(a_mat @ w - b_vec)) / b_norm

    w_sol: np.ndarray | None = None
    solver_used = "cholesky"
    rel_res = float("inf")

    if math.isfinite(cond_num) and cond_num <= cond_threshold:
        try:
            cho = scipy.linalg.cho_factor(a_mat, lower=True, check_finite=True)
            w_cand = scipy.linalg.cho_solve(cho, b_vec, check_finite=True)
            if np.all(np.isfinite(w_cand)):
                w_sol = w_cand
                rel_res = _rel_residual(w_cand)
        except (np.linalg.LinAlgError, ValueError):
            w_sol = None

    if w_sol is None or not math.isfinite(rel_res) or rel_res > residual_tol:
        w_alt: np.ndarray | None = None
        alt_name = "svd_fallback"
        try:
            u, s, vt = np.linalg.svd(a_mat, full_matrices=False)
            cutoff = max(1e-15, 1e-12 * float(s[0])) if s.size > 0 else 1e-15
            s_inv = np.where(s > cutoff, 1.0 / np.where(s > cutoff, s, 1.0), 0.0)
            w_cand = vt.T @ (s_inv * (u.T @ b_vec))
            if np.all(np.isfinite(w_cand)):
                w_alt = w_cand
        except np.linalg.LinAlgError:
            w_alt = None

        if w_alt is None:
            alt_name = "lstsq_fallback"
            try:
                w_cand, *_ = np.linalg.lstsq(a_mat, b_vec, rcond=None)
                if np.all(np.isfinite(w_cand)):
                    w_alt = w_cand
            except np.linalg.LinAlgError as exc:
                raise SolverError(f"Ridge 正规方程在 alpha={alpha} 下全部求解器均失败") from exc

        if w_alt is None:
            raise SolverError(f"Ridge 正规方程在 alpha={alpha} 下产生非有限权重")
        alt_res = _rel_residual(w_alt)
        if w_sol is None or alt_res < rel_res:
            w_sol = w_alt
            rel_res = alt_res
            solver_used = alt_name

    intercept = (
        float(moments.mean_y - float(np.dot(moments.mean_x, w_sol))) if fit_intercept else 0.0
    )
    return _RidgeSolveDiagnostics(
        coef=np.asarray(w_sol, dtype=np.float64),
        intercept=intercept,
        solver_used=solver_used,
        condition_number=cond_num,
        relative_residual=rel_res,
    )


def _streaming_ridge_train_metrics(
    model: StreamingRidgeModel,
    provider: FeatureChunkProvider,
    target_mat: np.ndarray,
    train_indices: np.ndarray,
    *,
    min_names: int,
) -> dict[str, float]:
    """分块评估训练集拟合指标，避免一次性物化全部训练预测矩阵。"""
    ic_sum = 0.0
    pic_sum = 0.0
    valid_days = 0
    zero_var = 0
    insuff = 0
    for chunk in _iter_checked_chunks(
        provider,
        train_indices,
        expected_n_stocks=target_mat.shape[1],
        expected_n_features=model.n_features_,
    ):
        preds = model.predict_chunk(chunk.X, chunk.signal_mask)
        tgts = np.asarray(target_mat[chunk.day_indices], dtype=np.float64)
        m = compute_cross_sectional_metrics(preds, tgts, chunk.signal_mask, min_names=min_names)
        zero_var += int(m["zero_variance_days"])
        insuff += int(m["insufficient_sample_days"])
        n_valid = int(m["valid_days"])
        if n_valid > 0:
            ic_sum += m["ic_mean"] * n_valid
            pic_sum += m["pearson_ic_mean"] * n_valid
            valid_days += n_valid
    return {
        "ic_mean": ic_sum / valid_days if valid_days > 0 else 0.0,
        "pearson_ic_mean": pic_sum / valid_days if valid_days > 0 else 0.0,
        "valid_days": float(valid_days),
        "zero_variance_days": float(zero_var),
        "insufficient_sample_days": float(insuff),
    }


def _select_device(pref: str) -> torch.device:
    mode = str(pref or "auto").strip().lower()
    if mode == "cpu":
        return torch.device("cpu")
    if mode.startswith("cuda"):
        if not torch.cuda.is_available():
            raise ConfigError(f"请求设备 {pref!r}，但当前环境 CUDA 不可用")
        return torch.device(mode)
    if mode == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ConfigError(f"不支持的设备选项: {pref!r}")


def _seed_everything(seed: int, *, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _peak_vram_mb(device: torch.device) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)


def _peak_vram_reserved_mb(device: torch.device) -> float:
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0)


def _release_device_memory(device: torch.device) -> None:
    """显式回收 CPU/CUDA 临时缓存，杜绝跨种子或跨单元显存/内存累积。"""
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _assert_purge_gap(prev_max: int, next_min: int, purge_days: int, boundary: str) -> None:
    actual_gap = next_min - prev_max - 1
    if actual_gap < purge_days:
        raise LookaheadViolationError(
            f"{boundary} 实际隔离天数 {actual_gap} 小于声明的 purge_days ({purge_days}) "
            f"({prev_max=}, {next_min=})"
        )


def _resolve_mlp_hp_candidates(
    base_hp: Mapping[str, Any],
    grid: Sequence[Mapping[str, Any]] | None,
) -> list[dict[str, Any]]:
    if not grid:
        return [dict(base_hp)]
    allowed_keys = {"hidden_dim", "n_blocks", "dropout", "lr", "weight_decay"}
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(grid):
        if not isinstance(item, Mapping):
            raise ConfigError(f"hyperparam_grid[{idx}] 必须是映射类型")
        unknown = set(item.keys()) - allowed_keys
        if unknown:
            raise ConfigError(f"hyperparam_grid[{idx}] 含未知超参键: {sorted(unknown)}")
        merged = dict(base_hp)
        merged.update(item)
        _validate_positive_int(f"hyperparam_grid[{idx}].hidden_dim", merged["hidden_dim"])
        _validate_positive_int(f"hyperparam_grid[{idx}].n_blocks", merged["n_blocks"])
        drop = merged["dropout"]
        if isinstance(drop, bool) or not isinstance(drop, (int, float)) or not (0.0 <= drop < 1.0):
            raise ConfigError(f"hyperparam_grid[{idx}].dropout 必须在 [0, 1) 内，实际 {drop!r}")
        lr = merged["lr"]
        if (
            isinstance(lr, bool)
            or not isinstance(lr, (int, float))
            or not math.isfinite(lr)
            or lr <= 0.0
        ):
            raise ConfigError(f"hyperparam_grid[{idx}].lr 必须为有限正数，实际 {lr!r}")
        wd = merged["weight_decay"]
        if (
            isinstance(wd, bool)
            or not isinstance(wd, (int, float))
            or not math.isfinite(wd)
            or wd < 0.0
        ):
            raise ConfigError(f"hyperparam_grid[{idx}].weight_decay 必须为有限非负数，实际 {wd!r}")
        out.append(merged)
    return out


_IN_MEMORY_SPLIT_CACHE_BYTES = 256 * 1024 * 1024
_MAX_SPLIT_CACHE_CHUNK_BYTES = 128 * 1024 * 1024
_DEFAULT_EVAL_BATCH_ROWS = 32_768


def _bounded_cache_chunk_days(
    chunk_days: int,
    batch_days: int,
    *,
    n_stocks: int,
    n_features: int,
    max_chunk_bytes: int = _MAX_SPLIT_CACHE_CHUNK_BYTES,
) -> int:
    """按单块字节上限夹紧缓存分块天数，防止高维特征下双缓冲常驻 RAM 膨胀。"""
    est_day_bytes = max(1, int(n_stocks) * int(n_features) * 4)
    max_days_for_bytes = max(int(batch_days), int(max_chunk_bytes) // est_day_bytes)
    return min(max(int(chunk_days), int(batch_days)), max_days_for_bytes)


def _clean_and_standardize_f32(
    x_block: np.ndarray,
    feat_mean32: np.ndarray | None,
    feat_inv_std32: np.ndarray | None,
    fill32: np.float32,
) -> np.ndarray:
    """向量化 float32 非有限填充与特征标准化，单次原地完成减少中间分配。"""
    arr = np.array(x_block, dtype=np.float32, order="C", copy=True)
    np.nan_to_num(arr, copy=False, nan=float(fill32), posinf=float(fill32), neginf=float(fill32))
    if feat_mean32 is not None and feat_inv_std32 is not None:
        arr -= feat_mean32
        arr *= feat_inv_std32
    return arr


def _transform_np_to_tensor(
    x_block: np.ndarray,
    feat_mean: np.ndarray | None,
    feat_std: np.ndarray | None,
    non_finite_fill: float,
    device: torch.device,
) -> torch.Tensor:
    mean32 = None if feat_mean is None else feat_mean.astype(np.float32, copy=False)
    inv_std32 = (
        None
        if feat_std is None
        else (1.0 / np.where(feat_std > 1e-12, feat_std, 1.0)).astype(np.float32)
    )
    arr = _clean_and_standardize_f32(x_block, mean32, inv_std32, np.float32(non_finite_fill))
    return torch.from_numpy(arr).to(device, non_blocking=(device.type == "cuda"))


@dataclass(frozen=True)
class _CachedChunkSpec:
    local_start: int
    local_stop: int
    n_valid_rows: int
    day_offsets: np.ndarray  # (B + 1,) int64
    valid_cols_flat: np.ndarray  # (M_valid,) int64
    shape: tuple[int, int]  # (M_valid, F)
    byte_offset: int
    nbytes: int
    in_memory: np.ndarray | None
    y_flat: np.ndarray | None  # (M_valid,) float32
    day_ids_flat: np.ndarray  # (M_valid,) int64 in [0, B)
    day_counts: np.ndarray  # (B,) int64
    day_trainable: np.ndarray | None  # (B,) bool


class _PreparedSplitCache:
    """一次性顺序提取、仅保留有效样本行的紧凑分块缓存（支持双缓冲异步磁盘预取，零 memmap RSS 膨胀）。"""

    def __init__(
        self,
        *,
        specs: list[_CachedChunkSpec],
        signal_mask: np.ndarray,
        total_valid_rows: int,
        n_days: int,
        n_stocks: int,
        n_features: int,
        tmp_dir: tempfile.TemporaryDirectory[str] | None,
        bin_path: Path | None,
        max_chunk_nbytes: int,
    ) -> None:
        self.specs = specs
        self.signal_mask = signal_mask
        self.total_valid_rows = int(total_valid_rows)
        self.n_days = n_days
        self.n_stocks = n_stocks
        self.n_features = n_features
        self._tmp_dir = tmp_dir
        self._bin_path = bin_path
        self._fh: Any | None = None
        # 双缓冲支持异步预取下一块，隐藏顺序磁盘读取延迟且严格限制常驻 RAM
        self._bufs: tuple[bytearray, bytearray] | None = (
            (bytearray(max_chunk_nbytes), bytearray(max_chunk_nbytes))
            if bin_path is not None and max_chunk_nbytes > 0
            else None
        )

    @property
    def is_disk_backed(self) -> bool:
        return self._bin_path is not None

    def __enter__(self) -> _PreparedSplitCache:
        if self._bin_path is not None:
            self._fh = self._bin_path.open("rb")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._fh is not None:
            try:
                self._fh.close()
            finally:
                self._fh = None
        self._bufs = None
        self.specs.clear()
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None

    def load_chunk_x(self, idx: int, *, buf_slot: int = 0) -> np.ndarray:
        spec = self.specs[idx]
        if spec.in_memory is not None:
            return spec.in_memory
        if spec.nbytes == 0:
            return np.empty(spec.shape, dtype=np.float32)
        assert self._fh is not None
        assert self._bufs is not None
        buf = self._bufs[buf_slot & 1]
        self._fh.seek(spec.byte_offset)
        mv = memoryview(buf)[: spec.nbytes]
        n_read = self._fh.readinto(mv)
        if n_read != spec.nbytes:
            raise DataAlignmentError(
                f"读取分块缓存字节数不匹配: 实际 {n_read} != 期望 {spec.nbytes}"
            )
        return np.frombuffer(mv, dtype=np.float32).reshape(spec.shape)

    def iter_chunks_prefetched(
        self, order: Sequence[int]
    ) -> Iterator[tuple[int, _CachedChunkSpec, np.ndarray]]:
        """按给定块序迭代；磁盘缓存时用单后台线程双缓冲预取下一块与 GPU 计算重叠。"""
        if not order:
            return
        if not self.is_disk_backed or len(order) == 1:
            for c_idx in order:
                yield c_idx, self.specs[c_idx], self.load_chunk_x(c_idx, buf_slot=0)
            return

        with ThreadPoolExecutor(max_workers=1) as pool:
            slot = 0
            fut: Future[np.ndarray] = pool.submit(self.load_chunk_x, order[0], buf_slot=slot)
            for pos, c_idx in enumerate(order):
                x_np = fut.result()
                next_slot = 1 - slot
                if pos + 1 < len(order):
                    fut = pool.submit(self.load_chunk_x, order[pos + 1], buf_slot=next_slot)
                yield c_idx, self.specs[c_idx], x_np
                slot = next_slot

    @classmethod
    def build(
        cls,
        *,
        provider: FeatureChunkProvider,
        days: np.ndarray,
        n_stocks: int,
        n_features: int,
        chunk_days: int,
        feat_mean: np.ndarray | None,
        feat_std: np.ndarray | None,
        non_finite_fill: float,
        target_raw: np.ndarray | None,
        target_transform: TargetTransformMode,
        target_clip: float | None,
        target_eps: float | None,
        min_names: int,
        ic_eps: float,
    ) -> _PreparedSplitCache:
        mean32 = None if feat_mean is None else feat_mean.astype(np.float32, copy=False)
        inv_std32 = (
            None
            if feat_std is None
            else (1.0 / np.where(feat_std > 1e-12, feat_std, 1.0)).astype(np.float32)
        )
        fill32 = np.float32(non_finite_fill)

        # 按单次顺序流式扫描构建；累计超过内存阈值时自动无缝切换至临时顺序二进制文件。
        tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        bin_path: Path | None = None
        writer: Any | None = None
        mem_bytes_used = 0
        byte_offset = 0
        max_chunk_nbytes = 0
        total_valid_rows = 0
        signal_mask_out = np.zeros((days.size, n_stocks), dtype=bool)
        specs: list[_CachedChunkSpec] = []

        def _spill_existing_to_disk() -> None:
            nonlocal tmp_dir, bin_path, writer, byte_offset
            if writer is not None:
                return
            tmp_dir = tempfile.TemporaryDirectory(prefix="anon400_mlp_cache_")
            bin_path = Path(tmp_dir.name) / "split_x.bin"
            writer = bin_path.open("wb")
            for idx, sp in enumerate(specs):
                arr = sp.in_memory
                if arr is None:
                    continue
                nb = int(arr.nbytes)
                if nb > 0:
                    writer.write(memoryview(arr).cast("B"))
                specs[idx] = _CachedChunkSpec(
                    local_start=sp.local_start,
                    local_stop=sp.local_stop,
                    n_valid_rows=sp.n_valid_rows,
                    day_offsets=sp.day_offsets,
                    valid_cols_flat=sp.valid_cols_flat,
                    shape=sp.shape,
                    byte_offset=byte_offset,
                    nbytes=nb,
                    in_memory=None,
                    y_flat=sp.y_flat,
                    day_ids_flat=sp.day_ids_flat,
                    day_counts=sp.day_counts,
                    day_trainable=sp.day_trainable,
                )
                byte_offset += nb

        try:
            buf_x: list[np.ndarray] = []
            buf_sig: list[np.ndarray] = []
            buf_len = 0
            local_cursor = 0

            def _flush(
                cur_start: int,
                cur_len: int,
                parts: list[np.ndarray],
                sig_parts: list[np.ndarray],
            ) -> None:
                nonlocal byte_offset, max_chunk_nbytes, mem_bytes_used, total_valid_rows
                cur_stop = cur_start + cur_len
                sig_slice = (
                    sig_parts[0] if len(sig_parts) == 1 else np.concatenate(sig_parts, axis=0)
                )
                signal_mask_out[cur_start:cur_stop] = sig_slice

                y_proc_slice: np.ndarray | None = None
                if target_raw is not None:
                    y_raw_slice = target_raw[cur_start:cur_stop]
                    m_slice = loss_mask(sig_slice, y_raw_slice)
                    if target_transform == "rank_gauss":
                        y_proc_slice = cs_rank_gauss(
                            y_raw_slice,
                            m_slice,
                            min_names=min_names,
                            clip=target_clip,
                            eps=target_eps,
                            chunk_days=cur_len,
                            dtype=np.float64,
                        )
                        m_slice = loss_mask(m_slice, y_proc_slice)
                    else:
                        y_proc_slice = y_raw_slice
                else:
                    m_slice = sig_slice

                day_counts = np.sum(m_slice, axis=1, dtype=np.int64)
                day_offsets = np.empty(cur_len + 1, dtype=np.int64)
                day_offsets[0] = 0
                np.cumsum(day_counts, out=day_offsets[1:])
                n_valid_rows = int(day_offsets[-1])
                total_valid_rows += n_valid_rows

                if n_valid_rows == 0:
                    x_clean = np.empty((0, n_features), dtype=np.float32)
                    day_ids_flat = np.empty(0, dtype=np.int64)
                    valid_cols_flat = np.empty(0, dtype=np.int64)
                    y_flat = np.empty(0, dtype=np.float32) if y_proc_slice is not None else None
                    day_trainable = (
                        np.zeros(cur_len, dtype=bool) if y_proc_slice is not None else None
                    )
                else:
                    day_ids_flat, valid_cols_flat = np.nonzero(m_slice)
                    day_ids_flat = np.ascontiguousarray(day_ids_flat, dtype=np.int64)
                    valid_cols_flat = np.ascontiguousarray(valid_cols_flat, dtype=np.int64)
                    if len(parts) == 1:
                        x_packed = parts[0][m_slice]
                    else:
                        x_chunks_valid: list[np.ndarray] = []
                        p_off = 0
                        for p in parts:
                            p_len = int(p.shape[0])
                            x_chunks_valid.append(p[m_slice[p_off : p_off + p_len]])
                            p_off += p_len
                        x_packed = np.concatenate(x_chunks_valid, axis=0)
                    x_clean = _clean_and_standardize_f32(x_packed, mean32, inv_std32, fill32)

                    y_flat = None
                    day_trainable = None
                    if y_proc_slice is not None:
                        y_flat = np.ascontiguousarray(y_proc_slice[m_slice], dtype=np.float32)
                        day_trainable = np.zeros(cur_len, dtype=bool)
                        for bi in range(cur_len):
                            o0 = int(day_offsets[bi])
                            o1 = int(day_offsets[bi + 1])
                            if o1 - o0 < min_names:
                                continue
                            yv = y_flat[o0:o1]
                            fin_v = np.isfinite(yv)
                            if int(np.count_nonzero(fin_v)) < min_names:
                                continue
                            yv64 = yv[fin_v].astype(np.float64, copy=False)
                            yc = yv64 - float(np.mean(yv64))
                            if float(np.dot(yc, yc)) > ic_eps:
                                day_trainable[bi] = True

                nbytes = int(x_clean.nbytes)
                max_chunk_nbytes = max(max_chunk_nbytes, nbytes)
                if writer is None and mem_bytes_used + nbytes > _IN_MEMORY_SPLIT_CACHE_BYTES:
                    _spill_existing_to_disk()

                if writer is not None:
                    if nbytes > 0:
                        writer.write(memoryview(x_clean).cast("B"))
                    specs.append(
                        _CachedChunkSpec(
                            local_start=cur_start,
                            local_stop=cur_stop,
                            n_valid_rows=n_valid_rows,
                            day_offsets=day_offsets,
                            valid_cols_flat=valid_cols_flat,
                            shape=x_clean.shape,
                            byte_offset=byte_offset,
                            nbytes=nbytes,
                            in_memory=None,
                            y_flat=y_flat,
                            day_ids_flat=day_ids_flat,
                            day_counts=day_counts,
                            day_trainable=day_trainable,
                        )
                    )
                    byte_offset += nbytes
                else:
                    mem_bytes_used += nbytes
                    specs.append(
                        _CachedChunkSpec(
                            local_start=cur_start,
                            local_stop=cur_stop,
                            n_valid_rows=n_valid_rows,
                            day_offsets=day_offsets,
                            valid_cols_flat=valid_cols_flat,
                            shape=x_clean.shape,
                            byte_offset=0,
                            nbytes=nbytes,
                            in_memory=x_clean,
                            y_flat=y_flat,
                            day_ids_flat=day_ids_flat,
                            day_counts=day_counts,
                            day_trainable=day_trainable,
                        )
                    )

            for chunk in _iter_checked_chunks(provider, days, n_stocks, n_features):
                b = int(chunk.day_indices.size)
                pos = 0
                while pos < b:
                    need = chunk_days - buf_len
                    take = min(need, b - pos)
                    buf_x.append(chunk.X[pos : pos + take])
                    buf_sig.append(chunk.signal_mask[pos : pos + take])
                    buf_len += take
                    pos += take
                    if buf_len == chunk_days:
                        _flush(local_cursor, buf_len, buf_x, buf_sig)
                        local_cursor += buf_len
                        buf_x = []
                        buf_sig = []
                        buf_len = 0
            if buf_len > 0:
                _flush(local_cursor, buf_len, buf_x, buf_sig)
        except BaseException:
            if writer is not None:
                writer.close()
            if tmp_dir is not None:
                tmp_dir.cleanup()
            raise
        finally:
            if writer is not None:
                writer.close()

        return cls(
            specs=specs,
            signal_mask=signal_mask_out,
            total_valid_rows=total_valid_rows,
            n_days=int(days.size),
            n_stocks=n_stocks,
            n_features=n_features,
            tmp_dir=tmp_dir,
            bin_path=bin_path,
            max_chunk_nbytes=max_chunk_nbytes,
        )


class _PrecomputedValTargets:
    """预计算验证集目标中心化向量与平均秩，消除每轮早停重复对目标调用 rankdata。"""

    def __init__(
        self,
        *,
        val_target_raw: np.ndarray,
        val_sig_mask: np.ndarray,
        min_names: int,
        eps: float = 1e-12,
    ) -> None:
        self.min_names = int(min_names)
        self.eps = float(eps)
        self.n_days = int(val_target_raw.shape[0])
        self._day_idx: list[np.ndarray | None] = []
        self._day_status: list[int] = []  # 0=ok, 1=insuff, 2=zero_var_y
        self._yc: list[np.ndarray | None] = []
        self._vy: list[float] = []
        self._ryc: list[np.ndarray | None] = []
        self._nry: list[float] = []

        for t in range(self.n_days):
            paired = metric_mask(val_sig_mask[t], val_target_raw[t])
            idx = np.flatnonzero(paired)
            if idx.size < self.min_names:
                self._day_idx.append(None)
                self._day_status.append(1)
                self._yc.append(None)
                self._vy.append(0.0)
                self._ryc.append(None)
                self._nry.append(0.0)
                continue
            y = val_target_raw[t, idx]
            yc = y - float(np.mean(y))
            vy = float(np.dot(yc, yc))
            if vy <= self.eps:
                self._day_idx.append(idx)
                self._day_status.append(2)
                self._yc.append(None)
                self._vy.append(0.0)
                self._ryc.append(None)
                self._nry.append(0.0)
                continue
            ry = rankdata(y, method="average")
            ryc = ry - float(np.mean(ry))
            nry = float(np.dot(ryc, ryc))
            self._day_idx.append(idx)
            self._day_status.append(0)
            self._yc.append(yc)
            self._vy.append(vy)
            self._ryc.append(ryc)
            self._nry.append(nry)

    def evaluate(
        self,
        preds: np.ndarray,
        val_target_raw: np.ndarray,
        val_sig_mask: np.ndarray,
    ) -> dict[str, float]:
        rank_ics: list[float] = []
        pearson_ics: list[float] = []
        zero_var_days = 0
        insuff_days = 0

        for t in range(self.n_days):
            st = self._day_status[t]
            if st == 1:
                insuff_days += 1
                continue
            idx = self._day_idx[t]
            assert idx is not None
            p = preds[t, idx]
            if not bool(np.all(np.isfinite(p))):
                # 极少数含 NaN 预测日安全回退至精确逐日掩码分支
                paired = metric_mask(val_sig_mask[t] & np.isfinite(preds[t]), val_target_raw[t])
                if int(np.count_nonzero(paired)) < self.min_names:
                    insuff_days += 1
                    continue
                pf = preds[t, paired]
                yf = val_target_raw[t, paired]
                pc = pf - float(np.mean(pf))
                yc = yf - float(np.mean(yf))
                vp = float(np.dot(pc, pc))
                vy = float(np.dot(yc, yc))
                if vp <= self.eps or vy <= self.eps:
                    zero_var_days += 1
                    continue
                pearson_ics.append(float(np.clip(np.dot(pc, yc) / math.sqrt(vp * vy), -1.0, 1.0)))
                ric = _spearman_1d(pf, yf, eps=self.eps)
                if math.isfinite(ric):
                    rank_ics.append(ric)
                continue

            if st == 2:
                zero_var_days += 1
                continue

            pc = p - float(np.mean(p))
            vp = float(np.dot(pc, pc))
            if vp <= self.eps:
                zero_var_days += 1
                continue

            yc_pre = self._yc[t]
            ryc_pre = self._ryc[t]
            assert yc_pre is not None
            assert ryc_pre is not None
            pic = float(np.clip(np.dot(pc, yc_pre) / math.sqrt(vp * self._vy[t]), -1.0, 1.0))
            if math.isfinite(pic):
                pearson_ics.append(pic)

            if self._nry[t] > self.eps:
                rp = rankdata(p, method="average")
                rpc = rp - float(np.mean(rp))
                nrp = float(np.dot(rpc, rpc))
                if nrp > self.eps:
                    ric = float(
                        np.clip(np.dot(rpc, ryc_pre) / math.sqrt(nrp * self._nry[t]), -1.0, 1.0)
                    )
                    if math.isfinite(ric):
                        rank_ics.append(ric)

        return {
            "ic_mean": float(np.mean(rank_ics)) if rank_ics else 0.0,
            "pearson_ic_mean": float(np.mean(pearson_ics)) if pearson_ics else 0.0,
            "valid_days": float(len(rank_ics)),
            "zero_variance_days": float(zero_var_days),
            "insufficient_sample_days": float(insuff_days),
        }


class _BatchedResidualMLP(nn.Module):
    """等价于 S 个独立 ResidualMLP 的融合批处理模块：共享输入 LayerNorm 与首层矩阵乘，零跨种子耦合。"""

    def __init__(
        self,
        *,
        seeds: Sequence[int],
        n_features: int,
        hidden_dim: int,
        n_blocks: int,
        dropout: float,
        deterministic: bool,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.n_seeds = len(seeds)
        self.n_features = int(n_features)
        self.hidden_dim = int(hidden_dim)
        self.n_blocks = int(n_blocks)
        self.dropout = float(dropout)

        # 用独立 ResidualMLP 按各种子精确初始化权重，确保与单种子模型初始化完全一致。
        in_nw_list: list[torch.Tensor] = []
        in_nb_list: list[torch.Tensor] = []
        in_w_list: list[torch.Tensor] = []
        in_b_list: list[torch.Tensor] = []
        blk_nw_lists: list[list[torch.Tensor]] = [[] for _ in range(n_blocks)]
        blk_nb_lists: list[list[torch.Tensor]] = [[] for _ in range(n_blocks)]
        blk_w1_lists: list[list[torch.Tensor]] = [[] for _ in range(n_blocks)]
        blk_b1_lists: list[list[torch.Tensor]] = [[] for _ in range(n_blocks)]
        blk_w2_lists: list[list[torch.Tensor]] = [[] for _ in range(n_blocks)]
        blk_b2_lists: list[list[torch.Tensor]] = [[] for _ in range(n_blocks)]
        out_nw_list: list[torch.Tensor] = []
        out_nb_list: list[torch.Tensor] = []
        head_w_list: list[torch.Tensor] = []
        head_b_list: list[torch.Tensor] = []

        for seed in seeds:
            _seed_everything(int(seed), deterministic=deterministic)
            single = ResidualMLP(
                n_features=self.n_features,
                hidden_dim=self.hidden_dim,
                n_blocks=self.n_blocks,
                dropout=self.dropout,
            )
            in_nw_list.append(single.in_norm.weight.detach().clone())
            in_nb_list.append(single.in_norm.bias.detach().clone())
            in_w_list.append(single.in_proj.weight.detach().T.clone())
            in_b_list.append(single.in_proj.bias.detach().clone())
            for bi in range(n_blocks):
                blk = single.blocks[bi]
                assert isinstance(blk, _ResidualBlock)
                blk_nw_lists[bi].append(blk.norm.weight.detach().clone())
                blk_nb_lists[bi].append(blk.norm.bias.detach().clone())
                blk_w1_lists[bi].append(blk.fc1.weight.detach().T.clone())
                blk_b1_lists[bi].append(blk.fc1.bias.detach().clone())
                blk_w2_lists[bi].append(blk.fc2.weight.detach().T.clone())
                blk_b2_lists[bi].append(blk.fc2.bias.detach().clone())
            out_nw_list.append(single.out_norm.weight.detach().clone())
            out_nb_list.append(single.out_norm.bias.detach().clone())
            head_w_list.append(single.head.weight.detach().T.clone())
            head_b_list.append(single.head.bias.detach().clone())

        self.in_norm_w = nn.Parameter(torch.stack(in_nw_list, dim=0).unsqueeze(1).to(device))
        self.in_norm_b = nn.Parameter(torch.stack(in_nb_list, dim=0).unsqueeze(1).to(device))
        self.in_w = nn.Parameter(torch.stack(in_w_list, dim=0).to(device))
        self.in_b = nn.Parameter(torch.stack(in_b_list, dim=0).unsqueeze(1).to(device))
        self.blk_nw = nn.ParameterList(
            [nn.Parameter(torch.stack(xs, dim=0).unsqueeze(1).to(device)) for xs in blk_nw_lists]
        )
        self.blk_nb = nn.ParameterList(
            [nn.Parameter(torch.stack(xs, dim=0).unsqueeze(1).to(device)) for xs in blk_nb_lists]
        )
        self.blk_w1 = nn.ParameterList(
            [nn.Parameter(torch.stack(xs, dim=0).to(device)) for xs in blk_w1_lists]
        )
        self.blk_b1 = nn.ParameterList(
            [nn.Parameter(torch.stack(xs, dim=0).unsqueeze(1).to(device)) for xs in blk_b1_lists]
        )
        self.blk_w2 = nn.ParameterList(
            [nn.Parameter(torch.stack(xs, dim=0).to(device)) for xs in blk_w2_lists]
        )
        self.blk_b2 = nn.ParameterList(
            [nn.Parameter(torch.stack(xs, dim=0).unsqueeze(1).to(device)) for xs in blk_b2_lists]
        )
        self.out_nw = nn.Parameter(torch.stack(out_nw_list, dim=0).unsqueeze(1).to(device))
        self.out_nb = nn.Parameter(torch.stack(out_nb_list, dim=0).unsqueeze(1).to(device))
        self.head_w = nn.Parameter(torch.stack(head_w_list, dim=0).to(device))
        self.head_b = nn.Parameter(torch.stack(head_b_list, dim=0).unsqueeze(1).to(device))

    @staticmethod
    def _seeded_dropout(
        h: torch.Tensor,
        p: float,
        generators: Sequence[torch.Generator] | None,
        training: bool,
    ) -> torch.Tensor:
        if not training or p <= 0.0:
            return h
        if generators is None:
            return F.dropout(h, p=p, training=True)
        scale = 1.0 / (1.0 - p)
        row_shape = h.shape[1:]
        masks = [
            (torch.rand(row_shape, generator=gen, device=h.device, dtype=h.dtype) >= p).to(h.dtype)
            for gen in generators
        ]
        return h * torch.stack(masks, dim=0) * scale

    def forward(
        self,
        x_2d: torch.Tensor,
        *,
        generators: Sequence[torch.Generator] | None = None,
    ) -> torch.Tensor:
        """前向传播: `x_2d` 形状 `(M, F)` -> 返回 `(S, M)`。"""
        xn = F.layer_norm(x_2d, (self.n_features,))
        # 精确代数合并: (xn * in_norm_w + in_norm_b) @ in_w + in_b，避免物化 (S, M, F)；
        # 同时避开尺寸为 1 的 aten::bmm 外积，防止 PyTorch 2.15+ CUDA 隐式触发 Triton driver.c 编译
        w_eff = (
            (self.in_norm_w.transpose(1, 2) * self.in_w)
            .permute(1, 0, 2)
            .reshape(self.n_features, self.n_seeds * self.hidden_dim)
        )
        b_eff = (self.in_norm_b.transpose(1, 2) * self.in_w).sum(dim=1, keepdim=True) + self.in_b
        h = torch.matmul(xn, w_eff).view(-1, self.n_seeds, self.hidden_dim).transpose(0, 1) + b_eff
        h = self._seeded_dropout(F.gelu(h), self.dropout, generators, self.training)
        for bi in range(self.n_blocks):
            r = F.layer_norm(h, (self.hidden_dim,)) * self.blk_nw[bi] + self.blk_nb[bi]
            r = self._seeded_dropout(
                F.gelu(torch.bmm(r, self.blk_w1[bi]) + self.blk_b1[bi]),
                self.dropout,
                generators,
                self.training,
            )
            r = self._seeded_dropout(
                torch.bmm(r, self.blk_w2[bi]) + self.blk_b2[bi],
                self.dropout,
                generators,
                self.training,
            )
            h = h + r
        h = F.layer_norm(h, (self.hidden_dim,)) * self.out_nw + self.out_nb
        return (h * self.head_w.transpose(1, 2)).sum(dim=-1) + self.head_b.squeeze(-1)

    def snapshot_seed_state_cpu(self, seed_idx: int) -> dict[str, torch.Tensor]:
        return {
            name: param.detach()[seed_idx].cpu().clone() for name, param in self.named_parameters()
        }

    def load_seed_states(self, states: Sequence[Mapping[str, torch.Tensor]]) -> None:
        with torch.no_grad():
            for name, param in self.named_parameters():
                stacked = torch.stack(
                    [st[name].to(device=param.device, dtype=param.dtype) for st in states], dim=0
                )
                param.copy_(stacked)


def _packed_batched_cs_ic_loss_tensors(
    pred: torch.Tensor,
    target: torch.Tensor,
    day_ids: torch.Tensor,
    n_batch_days: int,
    *,
    min_names: int = 5,
    eps: float = 1e-8,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """压缩有效行上的零同步多-Seed 逐日截面 IC 损失。"""
    n_seeds = pred.shape[0]
    device = pred.device
    dtype = pred.dtype

    valid = torch.isfinite(target)
    pred_valid_fin = torch.isfinite(
        torch.where(valid.unsqueeze(0), pred, torch.zeros_like(pred))
    ).all(dim=1)

    w = valid.to(dtype=dtype)
    counts = torch.zeros(n_batch_days, device=device, dtype=dtype)
    counts.index_add_(0, day_ids, w)
    denom_cnt = counts.clamp(min=1.0)

    y_clean = torch.where(valid, target, torch.zeros_like(target))
    y_sum = torch.zeros(n_batch_days, device=device, dtype=dtype)
    y_sum.index_add_(0, day_ids, y_clean)
    y_mean = y_sum / denom_cnt
    dy = (y_clean - y_mean[day_ids]) * w
    var_y = torch.zeros(n_batch_days, device=device, dtype=dtype)
    var_y.index_add_(0, day_ids, dy * dy)

    p_clean = torch.where(valid.unsqueeze(0), pred, torch.zeros_like(pred))
    p_sum = torch.zeros((n_seeds, n_batch_days), device=device, dtype=dtype)
    p_sum.index_add_(1, day_ids, p_clean)
    p_mean = p_sum / denom_cnt.unsqueeze(0)
    dp = (p_clean - p_mean[:, day_ids]) * w.unsqueeze(0)

    cov = torch.zeros((n_seeds, n_batch_days), device=device, dtype=dtype)
    cov.index_add_(1, day_ids, dp * dy.unsqueeze(0))
    var_p = torch.zeros((n_seeds, n_batch_days), device=device, dtype=dtype)
    var_p.index_add_(1, day_ids, dp * dp)

    insuff_d = counts < float(min_names)
    zv_y_d = (~insuff_d) & (var_y <= eps)
    ok_d = (~insuff_d) & (~zv_y_d)
    zv_p_sd = ok_d.unsqueeze(0) & (var_p <= eps)
    zv_any_sd = zv_y_d.unsqueeze(0) | zv_p_sd

    ok_sd = ok_d.unsqueeze(0).expand(n_seeds, n_batch_days)
    safe_vp = torch.where(ok_sd, var_p, torch.zeros_like(var_p))
    safe_vy = torch.where(ok_d, var_y, torch.ones_like(var_y)).unsqueeze(0)
    safe_cov = torch.where(ok_sd, cov, torch.zeros_like(cov))

    denom = torch.sqrt((safe_vp + eps) * (safe_vy + eps))
    ics = torch.clamp(safe_cov / denom, min=-1.0, max=1.0)

    n_ok_s = ok_sd.sum(dim=1, dtype=torch.int64)
    n_insuff_s = insuff_d.sum(dtype=torch.int64).expand(n_seeds)
    n_zv_y_s = zv_y_d.sum(dtype=torch.int64).expand(n_seeds)
    n_zv_p_s = zv_p_sd.sum(dim=1, dtype=torch.int64)
    n_zv_any_s = zv_any_sd.sum(dim=1, dtype=torch.int64)

    ok_f = ok_d.to(dtype=dtype).unsqueeze(0)
    mean_ic_s = (ics * ok_f).sum(dim=1) / ok_f.sum(dim=1).clamp(min=1.0)
    loss_s = torch.where(n_ok_s > 0, 1.0 - mean_ic_s, pred.sum(dim=1) * 0.0)
    non_finite_s = (~pred_valid_fin) | (~torch.isfinite(loss_s))
    return loss_s, n_ok_s, n_insuff_s, n_zv_y_s, n_zv_p_s, n_zv_any_s, non_finite_s


def _make_adamw(
    params: Any, *, lr: float, weight_decay: float, device: torch.device
) -> torch.optim.AdamW:
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


@torch.inference_mode()
def _predict_batched_on_cache(
    batched_model: _BatchedResidualMLP,
    active_indices: Sequence[int],
    cache: _PreparedSplitCache,
    *,
    device: torch.device,
    max_eval_rows: int = _DEFAULT_EVAL_BATCH_ROWS,
) -> dict[int, np.ndarray]:
    """共享单次压缩有效行顺序读取与有界子批融合推理，严格限制 GPU 推理峰值显存。"""
    _validate_positive_int("max_eval_rows", max_eval_rows)
    preds_map = {
        idx: np.full((cache.n_days, cache.n_stocks), np.nan, dtype=np.float64)
        for idx in active_indices
    }
    if not active_indices:
        return preds_map

    batched_model.eval()
    non_blocking = device.type == "cuda"
    order = list(range(len(cache.specs)))
    for _, spec, x_np in cache.iter_chunks_prefetched(order):
        n_rows = int(spec.n_valid_rows)
        if n_rows == 0:
            continue
        global_rows = spec.day_ids_flat + spec.local_start
        cols = spec.valid_cols_flat
        for row_start in range(0, n_rows, max_eval_rows):
            row_stop = min(row_start + max_eval_rows, n_rows)
            x_t = torch.from_numpy(x_np[row_start:row_stop]).to(device, non_blocking=non_blocking)
            out_all = (
                batched_model(x_t, generators=None)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64, copy=False)
            )
            del x_t
            sub_rows = global_rows[row_start:row_stop]
            sub_cols = cols[row_start:row_stop]
            for idx in active_indices:
                preds_map[idx][sub_rows, sub_cols] = out_all[idx]
    return preds_map


@torch.inference_mode()
def _predict_batched_on_provider(
    batched_model: _BatchedResidualMLP,
    provider: FeatureChunkProvider,
    days: np.ndarray,
    *,
    n_stocks: int,
    n_features: int,
    feat_mean: np.ndarray | None,
    feat_std: np.ndarray | None,
    non_finite_fill: float,
    device: torch.device,
    max_eval_rows: int = _DEFAULT_EVAL_BATCH_ROWS,
) -> tuple[list[np.ndarray], np.ndarray]:
    """共享单次顺序流式读取与有界子批融合推理，同步返回全部种子样本外预测与 signal_mask。"""
    _validate_positive_int("max_eval_rows", max_eval_rows)
    n_seeds = batched_model.n_seeds
    preds_list = [np.full((days.size, n_stocks), np.nan, dtype=np.float64) for _ in range(n_seeds)]
    sig_out = np.zeros((days.size, n_stocks), dtype=bool)
    batched_model.eval()

    mean32 = None if feat_mean is None else feat_mean.astype(np.float32, copy=False)
    inv_std32 = (
        None
        if feat_std is None
        else (1.0 / np.where(feat_std > 1e-12, feat_std, 1.0)).astype(np.float32)
    )
    fill32 = np.float32(non_finite_fill)
    non_blocking = device.type == "cuda"

    cursor = 0
    for chunk in _iter_checked_chunks(provider, days, n_stocks, n_features):
        b_size = int(chunk.day_indices.size)
        sig_out[cursor : cursor + b_size] = chunk.signal_mask
        if np.any(chunk.signal_mask):
            d_loc, c_loc = np.nonzero(chunk.signal_mask)
            n_valid = int(d_loc.size)
            for row_start in range(0, n_valid, max_eval_rows):
                row_stop = min(row_start + max_eval_rows, n_valid)
                sub_d = d_loc[row_start:row_stop]
                sub_c = c_loc[row_start:row_stop]
                x_clean = _clean_and_standardize_f32(
                    chunk.X[sub_d, sub_c, :], mean32, inv_std32, fill32
                )
                x_t = torch.from_numpy(x_clean).to(device, non_blocking=non_blocking)
                out_all = (
                    batched_model(x_t, generators=None)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64, copy=False)
                )
                del x_t
                g_rows = sub_d + cursor
                for s_idx in range(n_seeds):
                    preds_list[s_idx][g_rows, sub_c] = out_all[s_idx]
        cursor += b_size
    return preds_list, sig_out


def _train_mlp_seeds_shared(
    *,
    seeds: Sequence[int],
    hp: Mapping[str, Any],
    cfg: ResidualMLPConfig,
    provider: FeatureChunkProvider,
    train_cache: _PreparedSplitCache,
    val_cache: _PreparedSplitCache,
    precomp_val: _PrecomputedValTargets,
    n_stocks: int,
    n_features: int,
    split: ModelSplit,
    val_target_raw: np.ndarray,
    val_sig_mask: np.ndarray,
    feat_mean: np.ndarray | None,
    feat_std: np.ndarray | None,
    device: torch.device,
    predict_test: bool,
) -> tuple[list[SeedRunResult], np.ndarray | None]:
    """多种子融合批处理训练：共享压缩有效行缓存与双缓冲预取，同时保持每个种子的独立权重、独立 RNG、独立裁剪与独立早停。"""
    n_seeds = len(seeds)
    batched_model: _BatchedResidualMLP | None = None
    params_list: list[nn.Parameter] | None = None
    optimizer: torch.optim.AdamW | None = None
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None
    best_states: list[dict[str, torch.Tensor]] | None = None
    try:
        batched_model = _BatchedResidualMLP(
            seeds=seeds,
            n_features=n_features,
            hidden_dim=int(hp["hidden_dim"]),
            n_blocks=int(hp["n_blocks"]),
            dropout=float(hp["dropout"]),
            deterministic=cfg.deterministic,
            device=device,
        )
        params_list = list(batched_model.parameters())
        optimizer = _make_adamw(
            params_list,
            lr=float(hp["lr"]),
            weight_decay=float(hp["weight_decay"]),
            device=device,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.epochs), eta_min=float(hp["lr"]) * 0.1
        )

        best_scores: list[float] = [-float("inf")] * n_seeds
        best_epochs: list[int] = [0] * n_seeds
        best_states = [batched_model.snapshot_seed_state_cpu(i) for i in range(n_seeds)]
        no_improve: list[int] = [0] * n_seeds
        early_stopped: list[bool] = [False] * n_seeds
        histories: list[list[dict[str, float]]] = [[] for _ in range(n_seeds)]

        total_tr_zv = [0] * n_seeds
        total_tr_zv_y = [0] * n_seeds
        total_tr_zv_p = [0] * n_seeds
        total_tr_insuff = [0] * n_seeds

        n_chunks = len(train_cache.specs)
        non_blocking = device.type == "cuda"

        for epoch in range(1, cfg.epochs + 1):
            active = [i for i in range(n_seeds) if not early_stopped[i]]
            if not active:
                break

            batched_model.train()
            active_mask_t = torch.tensor(
                [0.0 if early_stopped[i] else 1.0 for i in range(n_seeds)],
                dtype=torch.float32,
                device=device,
            )

            # 块序、批序与融合 Dropout RNG 仅由确定性种子与 epoch 决定（各独立种子获得独立 Bernoulli 掩码且全链路可复现）。
            _seed_everything(int(seeds[0]) ^ (epoch * 1_000_003), deterministic=cfg.deterministic)
            ep_rng = np.random.default_rng(epoch)
            chunk_order = ep_rng.permutation(n_chunks).tolist() if n_chunks > 1 else [0]

            ep_loss_sum_t = torch.zeros(n_seeds, dtype=torch.float64, device=device)
            ep_valid_days_t = torch.zeros(n_seeds, dtype=torch.int64, device=device)
            ep_zv_t = torch.zeros(n_seeds, dtype=torch.int64, device=device)
            ep_zv_y_t = torch.zeros(n_seeds, dtype=torch.int64, device=device)
            ep_zv_p_t = torch.zeros(n_seeds, dtype=torch.int64, device=device)
            ep_insuff_t = torch.zeros(n_seeds, dtype=torch.int64, device=device)
            ep_non_finite_t = torch.zeros(n_seeds, dtype=torch.bool, device=device)

            for _, spec, x_np in train_cache.iter_chunks_prefetched(chunk_order):
                b_chunk = spec.local_stop - spec.local_start
                if spec.n_valid_rows == 0:
                    ep_insuff_t += b_chunk
                    continue

                assert spec.y_flat is not None
                assert spec.day_trainable is not None
                # 整块张量严格驻留 CPU，仅将当前 batch_days 小批搬运至 GPU，彻底杜绝大块显存驻留与碎片膨胀。
                y_flat_cpu = spec.y_flat
                day_ids_cpu = spec.day_ids_flat
                offsets = spec.day_offsets
                trainable_cpu = spec.day_trainable

                # 按连续 batch_days 窗口零拷贝切片，完全避免随机索引 gather 复制。
                batch_starts = list(range(0, b_chunk, cfg.batch_days))
                if len(batch_starts) > 1:
                    batch_starts = [batch_starts[k] for k in ep_rng.permutation(len(batch_starts))]

                for b_start in batch_starts:
                    b_stop = min(b_start + cfg.batch_days, b_chunk)
                    n_b_days = b_stop - b_start
                    o0 = int(offsets[b_start])
                    o1 = int(offsets[b_stop])
                    if o1 == o0:
                        ep_insuff_t += n_b_days
                        continue

                    x_b = torch.from_numpy(x_np[o0:o1]).to(device, non_blocking=non_blocking)
                    y_b = torch.from_numpy(y_flat_cpu[o0:o1]).to(device, non_blocking=non_blocking)
                    d_b = torch.from_numpy(day_ids_cpu[o0:o1] - b_start).to(
                        device, non_blocking=non_blocking
                    )
                    has_valid = bool(trainable_cpu[b_start:b_stop].any())

                    if has_valid:
                        optimizer.zero_grad(set_to_none=True)
                        pred_b = batched_model(x_b, generators=None)
                    else:
                        with torch.inference_mode():
                            pred_b = batched_model(x_b, generators=None)

                    loss_s, n_ok_s, n_insuff_s, n_zv_y_s, n_zv_p_s, n_zv_any_s, non_fin_s = (
                        _packed_batched_cs_ic_loss_tensors(
                            pred_b,
                            y_b,
                            d_b,
                            n_b_days,
                            min_names=cfg.min_names_per_day,
                            eps=cfg.ic_eps,
                        )
                    )
                    ep_valid_days_t += n_ok_s
                    ep_insuff_t += n_insuff_s
                    ep_zv_t += n_zv_any_s
                    ep_zv_y_t += n_zv_y_s
                    ep_zv_p_t += n_zv_p_s
                    ep_non_finite_t |= non_fin_s

                    if has_valid:
                        # 仅对未早停的活跃种子反传，各独立种子梯度彼此完全解耦。
                        total_loss = (loss_s * active_mask_t).sum()
                        total_loss.backward()
                        # 精确逐种子 L2 梯度范数裁剪（保持与单种子 clip_grad_norm_ 数学一致）
                        sq_norms = torch.zeros(n_seeds, dtype=torch.float32, device=device)
                        for param in params_list:
                            g = param.grad
                            if g is not None:
                                sq_norms += g.reshape(n_seeds, -1).pow(2).sum(dim=1)
                        scales = (float(cfg.grad_clip_norm) / (sq_norms.sqrt() + 1e-6)).clamp(
                            max=1.0
                        )
                        for param in params_list:
                            g = param.grad
                            if g is not None:
                                g.mul_(scales.view(n_seeds, *([1] * (g.ndim - 1))))
                        optimizer.step()
                        ep_loss_sum_t += loss_s.detach().to(torch.float64) * n_ok_s.to(
                            torch.float64
                        )
                    del x_b, y_b, d_b, pred_b, loss_s

            # 每 epoch 仅同步一次统计计数并共享验证集有界子批融合前向传播。
            val_preds_map = _predict_batched_on_cache(
                batched_model, active, val_cache, device=device
            )
            scheduler.step()

            non_fin_cpu = ep_non_finite_t.cpu().tolist()
            valid_cpu = ep_valid_days_t.cpu().tolist()
            zv_cpu = ep_zv_t.cpu().tolist()
            zv_y_cpu = ep_zv_y_t.cpu().tolist()
            zv_p_cpu = ep_zv_p_t.cpu().tolist()
            insuff_cpu = ep_insuff_t.cpu().tolist()
            loss_sum_cpu = ep_loss_sum_t.cpu().tolist()

            for i in active:
                if non_fin_cpu[i]:
                    raise SolverError(
                        f"ResidualMLP seed={seeds[i]} epoch={epoch} 出现非有限预测或损失"
                    )
                ep_valid = int(valid_cpu[i])
                ep_zv = int(zv_cpu[i])
                ep_zv_y = int(zv_y_cpu[i])
                ep_zv_p = int(zv_p_cpu[i])
                ep_insuff = int(insuff_cpu[i])
                ep_loss = float(loss_sum_cpu[i]) / ep_valid if ep_valid > 0 else 0.0

                total_tr_zv[i] += ep_zv
                total_tr_zv_y[i] += ep_zv_y
                total_tr_zv_p[i] += ep_zv_p
                total_tr_insuff[i] += ep_insuff

                vm = precomp_val.evaluate(val_preds_map[i], val_target_raw, val_sig_mask)
                if cfg.checkpoint_metric == "val_rank_ic":
                    score = vm["ic_mean"] if vm["valid_days"] > 0 else -float("inf")
                elif cfg.checkpoint_metric == "val_pearson_ic":
                    score = vm["pearson_ic_mean"] if vm["valid_days"] > 0 else -float("inf")
                else:
                    score = (vm["pearson_ic_mean"] - 1.0) if vm["valid_days"] > 0 else -float("inf")

                histories[i].append(
                    {
                        "epoch": float(epoch),
                        "train_loss": ep_loss,
                        "train_valid_days": float(ep_valid),
                        "train_zero_variance_days": float(ep_zv),
                        "train_insufficient_sample_days": float(ep_insuff),
                        "val_rank_ic": vm["ic_mean"],
                        "val_pearson_ic": vm["pearson_ic_mean"],
                        "val_valid_days": vm["valid_days"],
                        "val_zero_variance_days": vm["zero_variance_days"],
                        "val_insufficient_sample_days": vm["insufficient_sample_days"],
                    }
                )

                if score > best_scores[i]:
                    best_scores[i] = score
                    best_epochs[i] = epoch
                    best_states[i] = batched_model.snapshot_seed_state_cpu(i)
                    no_improve[i] = 0
                else:
                    no_improve[i] += 1
                    if no_improve[i] >= cfg.patience:
                        early_stopped[i] = True

        # 恢复各独立种子的最优验证检查点并一次性完成验证与样本外推理。
        batched_model.load_seed_states(best_states)
        final_val_map = _predict_batched_on_cache(
            batched_model, list(range(n_seeds)), val_cache, device=device
        )
        test_sig_out: np.ndarray | None = None
        if predict_test:
            final_test_list, test_sig_out = _predict_batched_on_provider(
                batched_model,
                provider,
                split.test_indices,
                n_stocks=n_stocks,
                n_features=n_features,
                feat_mean=feat_mean,
                feat_std=feat_std,
                non_finite_fill=cfg.non_finite_fill,
                device=device,
            )
        else:
            final_test_list = [np.empty((0, n_stocks), dtype=np.float64) for _ in range(n_seeds)]

        results: list[SeedRunResult] = []
        for i, seed in enumerate(seeds):
            final_val_preds = final_val_map[i]
            final_val_metrics = compute_cross_sectional_metrics(
                final_val_preds,
                val_target_raw,
                val_sig_mask,
                min_names=cfg.min_names_per_day,
            )
            results.append(
                SeedRunResult(
                    seed=int(seed),
                    best_epoch=best_epochs[i],
                    best_val_score=0.0
                    if not math.isfinite(best_scores[i])
                    else float(best_scores[i]),
                    val_predictions=final_val_preds,
                    test_predictions=final_test_list[i],
                    val_metrics=final_val_metrics,
                    test_metrics={},
                    train_zero_variance_days=total_tr_zv[i],
                    train_zero_variance_target_days=total_tr_zv_y[i],
                    train_zero_variance_pred_days=total_tr_zv_p[i],
                    train_insufficient_sample_days=total_tr_insuff[i],
                    val_zero_variance_days=int(final_val_metrics["zero_variance_days"]),
                    val_insufficient_sample_days=int(final_val_metrics["insufficient_sample_days"]),
                    test_zero_variance_days=0,
                    test_insufficient_sample_days=0,
                    history=histories[i],
                )
            )
        return results, test_sig_out
    finally:
        del batched_model, params_list, optimizer, scheduler, best_states
        _release_device_memory(device)


def _fuse_seed_predictions(
    seed_preds: Sequence[np.ndarray],
    signal_mask: np.ndarray,
    *,
    method: EnsembleMethod,
    clip: float,
    min_names: int,
) -> np.ndarray:
    if method == "cs_zscore_equal":
        return np.asarray(
            bag_seed_predictions(
                seed_preds,
                signal_mask,
                clip=clip,
                min_names=max(2, min_names),
            ),
            dtype=np.float64,
        )
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in seed_preds], axis=0)
    finite_cnt = np.sum(np.isfinite(stacked), axis=0)
    summed = np.nansum(stacked, axis=0)
    fused = np.where(finite_cnt > 0, summed / np.maximum(finite_cnt, 1), np.nan)
    fused[~signal_mask] = np.nan
    return fused


def _spearman_1d(x: np.ndarray, y: np.ndarray, *, eps: float = 1e-12) -> float:
    rx = rankdata(x, method="average")
    ry = rankdata(y, method="average")
    dx = rx - float(np.mean(rx))
    dy = ry - float(np.mean(ry))
    nx = float(np.dot(dx, dx))
    ny = float(np.dot(dy, dy))
    if nx <= eps or ny <= eps:
        return float("nan")
    return float(np.clip(np.dot(dx, dy) / math.sqrt(nx * ny), -1.0, 1.0))


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist())
    return obj
