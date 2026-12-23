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

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

from factorlib.core.labels import parse_label_horizon as _parse_label_horizon
from factorlib.core.labels import require_label_horizon
from factorlib.core.panel import Panel
from factorlib.core.preprocess import build_ex_ante_mask, loss_mask
from factorlib.core.registry import FactorRecord
from factorlib.ml.splits import WalkForwardFold


def parse_label_horizon(target_label: str, default: int | None = None) -> int:
    """保留旧调用的 default 参数，非法标签始终报错。"""
    return _parse_label_horizon(target_label)


def mad_winsorize(
    mat: np.ndarray,
    mask: np.ndarray | None = None,
    n_mad: float = 5.0,
) -> np.ndarray:
    """对 (T, N) 宽矩阵按行 (逐交易日) 执行截面中位数极值截断 (MAD Winsorization)。

    Parameters
    ----------
    mat:
        输入二维矩阵，形状 (T, N)
    mask:
        可交易标的掩码矩阵 (T, N)，若提供则仅对有效标的参与统计
    n_mad:
        MAD 倍数阈值 (默认 5.0)

    Returns
    -------
    np.ndarray
        截断后的 (T, N) Fortran 矩阵，非有效位置保留 NaN
    """
    out = np.array(mat, dtype=np.float64, copy=True, order="F")
    T, N = out.shape

    for t in range(T):
        row = out[t, :]
        if mask is not None:
            valid_mask = mask[t, :] & np.isfinite(row)
        else:
            valid_mask = np.isfinite(row)

        if not np.any(valid_mask):
            continue

        valid_vals = row[valid_mask]
        if len(valid_vals) < 3:
            continue

        med = np.median(valid_vals)
        mad = np.median(np.abs(valid_vals - med))

        if mad > 1e-12:
            bound = n_mad * 1.4826 * mad
            lower = med - bound
            upper = med + bound
            out[t, valid_mask] = np.clip(valid_vals, lower, upper)

    return np.asfortranarray(out)


def rank_gauss_transform(
    mat: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """对 (T, N) 宽矩阵按行 (逐交易日) 执行截面排序高斯化 (Rank Gauss Transform)。

    公式:
        tilde_x_{i,t} = Phi^{-1}((rank(x_{i,t}) - 0.5) / N_t)

    Parameters
    ----------
    mat:
        输入二维矩阵，形状 (T, N)
    mask:
        可交易标的掩码矩阵 (T, N)

    Returns
    -------
    np.ndarray
        高斯化后的 (T, N) Fortran 矩阵，非有效标的保持 NaN
    """
    out = np.full(mat.shape, np.nan, dtype=np.float64, order="F")
    T, N = mat.shape

    for t in range(T):
        row = mat[t, :]
        if mask is not None:
            valid_mask = mask[t, :] & np.isfinite(row)
        else:
            valid_mask = np.isfinite(row)

        valid_idx = np.where(valid_mask)[0]
        n_valid = len(valid_idx)
        if n_valid == 0:
            continue
        if n_valid == 1:
            out[t, valid_idx[0]] = 0.0
            continue

        valid_vals = row[valid_idx]
        ranks = rankdata(valid_vals, method="average")
        quantiles = (ranks - 0.5) / n_valid
        out[t, valid_idx] = ndtri(quantiles)

    return np.asfortranarray(out)


def align_directions(
    factor_matrices: dict[str, np.ndarray],
    factor_signs: dict[str, int],
) -> dict[str, np.ndarray]:
    """根据注册符号将所有因子矩阵方向对齐，使其与预测标签预期保持正相关。"""
    aligned: dict[str, np.ndarray] = {}
    for name, mat in factor_matrices.items():
        sign = factor_signs.get(name, 1)
        if sign == -1:
            aligned[name] = np.asfortranarray(-mat)
        else:
            aligned[name] = np.asfortranarray(mat)
    return aligned


def preprocess_factors(
    factor_matrices: dict[str, np.ndarray],
    factor_signs: dict[str, int] | None = None,
    mask: np.ndarray | None = None,
    n_mad: float = 5.0,
) -> dict[str, np.ndarray]:
    """执行完整的因子预处理流：方向对齐 -> MAD 截断 -> Rank Gauss 高斯化。"""
    if factor_signs is not None:
        aligned = align_directions(factor_matrices, factor_signs)
    else:
        aligned = factor_matrices

    preprocessed: dict[str, np.ndarray] = {}
    for name, mat in aligned.items():
        mat_winsor = mad_winsorize(mat, mask=mask, n_mad=n_mad)
        mat_gauss = rank_gauss_transform(mat_winsor, mask=mask)
        preprocessed[name] = mat_gauss
    return preprocessed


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
    ) -> None:
        self.panel = panel
        self.horizon = require_label_horizon(panel.labels, target_label)
        self.target_label = target_label
        self.rank_gauss_target = rank_gauss_target

        # 准备目标标签矩阵 (T, N)
        target = panel.get_label(target_label) if target_matrix is None else target_matrix
        if target.shape != panel.shape:
            raise ValueError("目标标签矩阵与面板形状不一致")
        self.y_matrix = np.asfortranarray(target, dtype=np.float64)

        self.signal_mask = build_ex_ante_mask(
            panel.mask, list(factor_matrices.values()), min_feature_coverage=min_feature_coverage
        )

        # 预处理因子特征
        if preprocess:
            self.features = preprocess_factors(
                factor_matrices, factor_signs=factor_signs, mask=self.signal_mask
            )
        else:
            self.features = {k: np.asfortranarray(v) for k, v in factor_matrices.items()}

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
        )

    def build_slice(
        self, row_indices: np.ndarray, *, require_target: bool = True
    ) -> TabularDataset:
        """默认构造监督切片。推理保留全部事前样本和原始标签供事后评价。"""
        rows = np.asarray(row_indices, dtype=np.int64)
        selected = self.signal_mask[rows]
        targets = self.y_matrix[rows]
        if require_target:
            selected = loss_mask(selected, targets)
            if self.rank_gauss_target:
                targets = rank_gauss_transform(targets, mask=selected)

        days, symbols = np.nonzero(selected)
        dates = rows[days]
        groups = selected.sum(axis=1, dtype=np.int32)
        X = np.empty((len(days), len(self.feature_names)), dtype=np.float64)
        for col, name in enumerate(self.feature_names):
            values = self.features[name][dates, symbols]
            # 达到覆盖门槛后才填补缺失通道，避免填充值参与截面排序。
            X[:, col] = np.where(np.isfinite(values), values, 0.0)

        return TabularDataset(
            X=X,
            y=targets[days, symbols],
            date_indices=dates,
            symbol_indices=symbols,
            groups=groups[groups > 0],
            feature_names=self.feature_names,
        )

    def get_fold_datasets(
        self, fold: WalkForwardFold
    ) -> tuple[TabularDataset, TabularDataset, TabularDataset]:
        """获取某一折的训练集、验证集与测试集。"""
        fold.assert_maturity(self.horizon)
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
