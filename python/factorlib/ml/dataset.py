"""机器学习特征工程预处理与数据集构建器 (ml/dataset.py)。

严格遵循白皮书 11.1 节标准预处理流水线：
1. 方向对齐：因子乘以符号标量 sign，使所有特征与标签正向对齐；
2. 截面极值中位数截断 (MAD Winsorization)：
   超出 [med - 5 * 1.4826 MAD, med + 5 * 1.4826 MAD] 的离群点进行截断；
3. 截面排序高斯化 (Rank Gauss Transform)：
   x_tilde = ndtri((rank - 0.5) / N_t)，消除量纲并映射为标准正态分布；
4. 构建纯净二维表格数据集 TabularDataset，支持向 LightGBM / Ridge / 组合引擎无缝传输。
"""

from __future__ import annotations

import resource
import sys
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import DTypeLike

from factorlib.core.labels import parse_label_horizon as _parse_label_horizon
from factorlib.core.labels import require_label_horizon
from factorlib.core.panel import Panel
from factorlib.core.preprocess import (
    build_ex_ante_mask,
    cs_mad_winsorize,
    cs_rank_gauss,
    loss_mask,
    preprocess_feature_matrix,
)
from factorlib.core.registry import FactorRecord
from factorlib.ml.splits import WalkForwardFold


def parse_label_horizon(target_label: str, default: int | None = None) -> int:
    """保留旧调用的 default 参数，非法标签始终报错。"""
    return _parse_label_horizon(target_label)


def peak_rss_mb() -> float:
    """进程生命周期的 RSS 高水位，统一换算为 MiB。"""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def memory_budget_in_bytes(memory_budget_mb: float | None) -> int | None:
    if memory_budget_mb is None:
        return None
    if not np.isfinite(memory_budget_mb) or memory_budget_mb < 0:
        raise ValueError("memory_budget_mb 必须是有限非负数")
    return int(memory_budget_mb * 1024**2)


def check_chunk_days(chunk_days: int) -> None:
    if (
        isinstance(chunk_days, bool)
        or not isinstance(chunk_days, (int, np.integer))
        or chunk_days < 1
    ):
        raise ValueError("chunk_days 必须是正整数")


def _check_budget_bytes(budget: int | None) -> None:
    if budget is not None and (
        isinstance(budget, bool) or not isinstance(budget, (int, np.integer)) or budget < 0
    ):
        raise ValueError("memory_budget_bytes 必须是非负整数")


def mad_winsorize(
    mat: np.ndarray,
    mask: np.ndarray | None = None,
    n_mad: float = 5.0,
    *,
    chunk_days: int | None = None,
    dtype: DTypeLike = np.float64,
) -> np.ndarray:
    return np.asfortranarray(
        cs_mad_winsorize(mat, mask, n_mad=n_mad, chunk_days=chunk_days, dtype=dtype)
    )


def rank_gauss_transform(
    mat: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    chunk_days: int | None = None,
    dtype: DTypeLike = np.float64,
) -> np.ndarray:
    return np.asfortranarray(cs_rank_gauss(mat, mask, chunk_days=chunk_days, dtype=dtype))


def align_directions(
    factor_matrices: dict[str, np.ndarray],
    factor_signs: dict[str, int],
    *,
    chunk_days: int | None = None,
    dtype: DTypeLike = np.float64,
    pre_standardized: bool = False,
    feature_sources: Mapping[str, str] | None = None,
) -> dict[str, np.ndarray]:
    """对独立副本做方向对齐。"""
    return preprocess_factors(
        factor_matrices,
        factor_signs,
        steps=(),
        chunk_days=chunk_days,
        dtype=dtype,
        pre_standardized=pre_standardized,
        feature_sources=feature_sources,
    )


def preprocess_factors(
    factor_matrices: dict[str, np.ndarray],
    factor_signs: dict[str, int] | None = None,
    mask: np.ndarray | None = None,
    n_mad: float = 5.0,
    *,
    chunk_days: int | None = None,
    dtype: DTypeLike = np.float64,
    pre_standardized: bool = False,
    feature_sources: Mapping[str, str] | None = None,
    steps: tuple[str, ...] = ("mad_winsorize", "rank_gauss"),
) -> dict[str, np.ndarray]:
    """默认执行方向对齐、MAD 截断和截面 Rank Gauss。"""
    features = {}
    for name, mat in factor_matrices.items():
        out, _ = preprocess_feature_matrix(
            mat,
            mask,
            steps=steps,
            n_mad=n_mad,
            min_names=1,
            chunk_days=chunk_days,
            dtype=dtype,
            pre_standardized=pre_standardized,
            feature_source=(feature_sources or {}).get(name, "raw"),
        )
        # MAD 和平均秩高斯化均关于符号对称，仅翻转独立输出，避免复制输入面板。
        if factor_signs and factor_signs.get(name) == -1:
            np.negative(out, out=out)
        features[name] = np.asfortranarray(out)
        del out
    return features


@dataclass(frozen=True)
class TabularDataset:
    """平铺格式机器学习训练/评估数据集。"""

    X: np.ndarray  # 形状 (M, K)
    y: np.ndarray  # 形状 (M,)
    date_indices: np.ndarray  # 对应在面板 dates 中的行索引 (M,)
    symbol_indices: np.ndarray  # 对应在面板 symbols 中的列索引 (M,)
    groups: np.ndarray  # 每日有效样本数列表 (按天聚合, 用于 ranking 模型)
    feature_names: list[str]

    @property
    def n_samples(self) -> int:
        return len(self.y)

    @property
    def nbytes(self) -> int:
        return sum(
            a.nbytes for a in (self.X, self.y, self.date_indices, self.symbol_indices, self.groups)
        )

    @property
    def n_features(self) -> int:
        return self.X.shape[1] if self.X.ndim == 2 else 0


class MLDatasetBuilder:
    """多因子机器学习数据集构建与格式编排器。"""

    def __init__(
        self,
        panel: Panel,
        factor_matrices: dict[str, np.ndarray],
        factor_signs: dict[str, int] | None = None,
        target_label: str = "y_5",
        target_matrix: np.ndarray | None = None,
        preprocess: bool = True,
        rank_gauss_target: bool = False,
        min_feature_coverage: float = 0.5,
        *,
        feature_dtype: DTypeLike = np.float32,
        chunk_days: int = 64,
        pre_standardized: bool = False,
        feature_sources: Mapping[str, str] | None = None,
        memory_budget_bytes: int | None = None,
    ) -> None:
        check_chunk_days(chunk_days)
        self.chunk_days = chunk_days
        self.feature_dtype = np.dtype(feature_dtype)
        _check_budget_bytes(memory_budget_bytes)
        self.memory_budget_bytes = memory_budget_bytes
        self.last_slice_bytes = self.peak_slice_bytes = 0
        self.panel = panel
        self.horizon = require_label_horizon(panel.labels, target_label)
        self.target_label = target_label
        self.rank_gauss_target = rank_gauss_target

        # 准备目标标签矩阵 (T, N)
        target = panel.get_label(target_label) if target_matrix is None else target_matrix
        if target.shape != panel.shape:
            raise ValueError("目标标签矩阵与面板形状不一致")
        self.y_matrix = np.asfortranarray(target, dtype=np.float64)

        self.signal_mask = np.empty(panel.shape, dtype=bool)
        for start in range(0, panel.shape[0], chunk_days):
            days = slice(start, start + chunk_days)
            self.signal_mask[days] = build_ex_ante_mask(
                panel.mask[days],
                tuple(mat[days] for mat in factor_matrices.values()),
                min_feature_coverage=min_feature_coverage,
            )

        self.features = preprocess_factors(
            factor_matrices,
            factor_signs if preprocess else None,
            mask=self.signal_mask if preprocess else None,
            steps=("mad_winsorize", "rank_gauss") if preprocess else (),
            chunk_days=chunk_days,
            dtype=feature_dtype,
            pre_standardized=pre_standardized,
            feature_sources=feature_sources,
        )
        self.feature_names = sorted(self.features.keys())

    @classmethod
    def from_registry(
        cls,
        panel: Panel,
        registry_factors: Sequence[FactorRecord],
        target_label: str = "y_5",
        preprocess: bool = True,
        rank_gauss_target: bool = False,
        min_feature_coverage: float = 0.5,
        *,
        feature_dtype: DTypeLike = np.float32,
        chunk_days: int = 64,
        pre_standardized: bool = False,
        feature_sources: Mapping[str, str] | None = None,
        memory_budget_bytes: int | None = None,
    ) -> MLDatasetBuilder:
        """从 Panel 和 FactorRecord 列表直接求值并构建。"""
        require_label_horizon(panel.labels, target_label)
        engine = panel.to_rust_engine()
        factor_matrices: dict[str, np.ndarray] = {}
        factor_signs: dict[str, int] = {}

        for rec in registry_factors:
            name = rec.canon_expr
            mat = np.asarray(engine.eval(rec.canon_expr))
            factor_matrices[name] = mat
            factor_signs[name] = rec.sign

        return cls(
            panel=panel,
            factor_matrices=factor_matrices,
            factor_signs=factor_signs,
            target_label=target_label,
            preprocess=preprocess,
            rank_gauss_target=rank_gauss_target,
            min_feature_coverage=min_feature_coverage,
            feature_dtype=feature_dtype,
            chunk_days=chunk_days,
            pre_standardized=pre_standardized,
            feature_sources=feature_sources,
            memory_budget_bytes=memory_budget_bytes,
        )

    def _blocks(self, rows: np.ndarray, chunk_days: int) -> Iterator[np.ndarray]:
        check_chunk_days(chunk_days)
        if (
            rows.ndim != 1
            or rows.dtype.kind not in "iu"
            or np.any(rows < 0)
            or np.any(rows >= self.panel.shape[0])
        ):
            raise ValueError("row_indices 必须是一维有效交易日索引")
        for start in range(0, len(rows), chunk_days):
            yield rows[start : start + chunk_days]

    def _counts(self, rows: np.ndarray, require_target: bool, chunk_days: int) -> np.ndarray:
        counts = np.empty(rows.size, dtype=np.int32)
        for i, block in enumerate(self._blocks(rows, chunk_days)):
            selected = self.signal_mask[block]
            if require_target:
                selected = loss_mask(selected, self.y_matrix[block])
            counts[i * chunk_days : (i + 1) * chunk_days] = selected.sum(axis=1)
        return counts

    def _slice_bytes(self, counts: np.ndarray) -> int:
        row_bytes = len(self.feature_names) * self.feature_dtype.itemsize + 3 * 8
        return int(counts.sum()) * row_bytes + int(np.count_nonzero(counts)) * counts.itemsize

    def check_train_val_budget(self, fold: WalkForwardFold) -> None:
        if self.memory_budget_bytes is None:
            return
        required = sum(
            self._slice_bytes(self._counts(rows, True, self.chunk_days))
            for rows in (fold.train_indices, fold.val_indices)
        )
        if required > self.memory_budget_bytes:
            raise MemoryError(
                f"train + val 稠密切片需要 {required} 字节，超过内存预算 {self.memory_budget_bytes} 字节，"
                "请缩短训练窗口或按云端规则执行"
            )

    def build_slice(
        self,
        row_indices: np.ndarray,
        *,
        require_target: bool = True,
        chunk_days: int | None = None,
        memory_budget_bytes: int | None = None,
    ) -> TabularDataset:
        """先按天计数并核对预算，再按块填充。推理保留未成熟的原始标签。"""
        rows = np.asarray(row_indices)
        size = self.chunk_days if chunk_days is None else chunk_days
        counts = self._counts(rows, require_target, size)
        required = self._slice_bytes(counts)
        budget = self.memory_budget_bytes if memory_budget_bytes is None else memory_budget_bytes
        _check_budget_bytes(budget)
        if budget is not None and required > budget:
            raise MemoryError(
                f"ML 切片需要 {required} 字节，超过内存预算 {budget} 字节，请缩块或按云端规则执行"
            )

        m = int(counts.sum())
        X = np.empty((m, len(self.feature_names)), dtype=self.feature_dtype)
        y = np.empty(m, dtype=np.float64)
        dates = np.empty(m, dtype=np.int64)
        symbols = np.empty(m, dtype=np.int64)
        groups = counts[counts > 0]
        offset = 0
        for block in self._blocks(rows, size):
            selected = self.signal_mask[block]
            targets = self.y_matrix[block]
            if require_target:
                selected = loss_mask(selected, targets)
                if self.rank_gauss_target:
                    targets = cs_rank_gauss(targets, selected, chunk_days=size, dtype=np.float64)
            day, symbol = np.nonzero(selected)
            dest = slice(offset, offset + len(day))
            dates[dest] = block[day]
            symbols[dest] = symbol
            y[dest] = targets[day, symbol]
            for col, name in enumerate(self.feature_names):
                values = self.features[name][dates[dest], symbol]
                values[~np.isfinite(values)] = 0.0
                X[dest, col] = values
            offset += len(day)

        self.last_slice_bytes = required
        self.peak_slice_bytes = max(self.peak_slice_bytes, required)
        return TabularDataset(X, y, dates, symbols, groups, self.feature_names)

    def iter_slice_chunks(
        self,
        row_indices: np.ndarray,
        *,
        require_target: bool = False,
        chunk_days: int | None = None,
        memory_budget_bytes: int | None = None,
    ) -> Iterator[TabularDataset]:
        size = self.chunk_days if chunk_days is None else chunk_days
        for block in self._blocks(np.asarray(row_indices), size):
            yield self.build_slice(
                block,
                require_target=require_target,
                chunk_days=size,
                memory_budget_bytes=memory_budget_bytes,
            )

    def get_fold_datasets(
        self, fold: WalkForwardFold
    ) -> tuple[TabularDataset, TabularDataset, TabularDataset]:
        """获取某一折的训练集、验证集与测试集。"""
        fold.assert_maturity(self.horizon)
        self.check_train_val_budget(fold)
        train_ds = self.build_slice(fold.train_indices)
        val_ds = self.build_slice(fold.val_indices)
        test_ds = self.build_slice(fold.test_indices, require_target=False)
        return train_ds, val_ds, test_ds

    def reconstruct_panel(
        self,
        predictions: np.ndarray,
        date_indices: np.ndarray,
        symbol_indices: np.ndarray,
        out_matrix: np.ndarray | None = None,
    ) -> np.ndarray:
        """将一维平铺预测结果回填至 (T, N) 宽矩阵。"""
        T, N = self.panel.shape
        if out_matrix is None:
            mat = np.full((T, N), np.nan, dtype=np.float64, order="F")
        else:
            mat = out_matrix

        mat[date_indices, symbol_indices] = predictions
        return mat
