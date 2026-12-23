"""Purged Walk-Forward 多因子机器学习合成流水线 (ml/pipeline.py)。

严格遵循白皮书第 11 章架构：
- 加载并执行因子库特征预处理 (方向对齐、MAD Winsorization、Rank Gauss)；
- 使用 Purged & Embargoed 扩展/滚动切分器按年推进，杜绝任何未来数据穿越；
- 并行拟合 Equal Weight、Rolling ICIR、Ridge 与 LightGBM；
- 记录逐年样本外预测矩阵与特征增益，统计长周期 RankIC / ICIR / 胜率对账；
- 导出样本外综合预测面板 `pred_panel.parquet`。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from factorlib.core.config import MLConfig
from factorlib.core.labels import require_label_horizon
from factorlib.core.panel import Panel
from factorlib.core.preprocess import metric_mask
from factorlib.core.probe import FactorDefinition, evaluate_factor_definition
from factorlib.core.protocols import resolve_panel_market
from factorlib.core.registry import FactorRecord, FactorRegistry, FeatureSetRecord
from factorlib.core.runs import RunTracker
from factorlib.ml.dataset import MLDatasetBuilder
from factorlib.ml.models import (
    EqualWeightModel,
    LightGBMModel,
    RidgeModel,
    RollingICIRModel,
)
from factorlib.ml.splits import PurgedWalkForwardSplitter, WalkForwardFold

logger = logging.getLogger(__name__)


@dataclass
class WalkForwardResult:
    """Walk-Forward 机器学习多因子合成运行结果产物。"""

    predictions: dict[str, np.ndarray]  # 各模型对应的 (T, N) 样本外预测评分矩阵
    metrics: dict[str, dict[str, float]]  # 各模型在全测试时段内的汇总指标 (RankIC, ICIR 等)
    fold_metrics: list[dict[str, Any]]  # 逐年逐折样本外指标追踪明细
    feature_importances: dict[int, dict[str, float]]  # 逐折 LightGBM 特征重要性
    feature_names: list[str]
    dates: np.ndarray
    symbols: list[str]
    mask: np.ndarray
    target_label: str
    target_matrix: np.ndarray

    def to_parquet(self, out_path: str | Path) -> None:
        """向量化保存样本外多模型预测宽表为 parquet 文件。"""
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)

        d_idx, s_idx = np.where(self.mask)
        data_dict: dict[str, Any] = {
            "trading_date": [str(self.dates[t]) for t in d_idx],
            "symbol": [self.symbols[s] for s in s_idx],
        }

        # 写入真实目标标签
        data_dict[self.target_label] = self.target_matrix[d_idx, s_idx]

        # 写入各模型预测列
        for m_name, mat in self.predictions.items():
            data_dict[f"pred_{m_name}"] = mat[d_idx, s_idx]

        df = pl.DataFrame(data_dict)
        df.write_parquet(p)

    def summary_table(self) -> str:
        """生成 Markdown 格式的多模型全样本外绩效对比表格。"""
        lines = [
            "| 模型名称 (Model) | 样本外 RankIC | RankIC Std | ICIR | t-stat | 胜率 (Win Rate) | 评估天数 |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for m_name, m_stats in self.metrics.items():
            lines.append(
                f"| `{m_name}` | {m_stats.get('ic_mean', 0.0):.4f} | "
                f"{m_stats.get('ic_std', 0.0):.4f} | "
                f"{m_stats.get('ic_ir', 0.0):.4f} | "
                f"{m_stats.get('ic_t', 0.0):.2f} | "
                f"{m_stats.get('ic_win_rate', 0.0) * 100:.1f}% | "
                f"{int(m_stats.get('valid_days', 0))} |"
            )
        return "\n".join(lines)


def _fold_rank_ic(pred: np.ndarray, target: np.ndarray) -> float:
    paired = metric_mask(np.isfinite(pred), target)
    if paired.sum() < 2:
        return float("nan")
    return float(spearmanr(pred[paired], target[paired])[0])


def _calc_rank_ic(
    pred: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    min_names: int = 5,
) -> dict[str, float]:
    """计算单个模型预测矩阵 (T, N) 在指定时段内的截面 RankIC 及统计量。"""
    T = pred.shape[0]
    daily_ics: list[float] = []

    for t in range(T):
        valid = metric_mask(mask[t] & np.isfinite(pred[t]), target[t])
        if np.sum(valid) < min_names:
            continue
        corr, _ = spearmanr(pred[t, valid], target[t, valid])
        if not np.isnan(corr):
            daily_ics.append(float(corr))

    arr = np.array(daily_ics)
    n_days = len(arr)
    if n_days == 0:
        return {
            "ic_mean": 0.0,
            "ic_std": 0.0,
            "ic_ir": 0.0,
            "ic_t": 0.0,
            "ic_win_rate": 0.0,
            "valid_days": 0,
        }

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n_days > 1 else 0.0
    ir = mean / std if std > 1e-8 else 0.0
    t_stat = ir * np.sqrt(n_days)
    win_rate = float(np.sum(arr > 0)) / n_days

    return {
        "ic_mean": mean,
        "ic_std": std,
        "ic_ir": ir,
        "ic_t": t_stat,
        "ic_win_rate": win_rate,
        "valid_days": n_days,
    }


class WalkForwardPipeline:
    """Walk-Forward 机器学习多因子合成流水线。"""

    def __init__(
        self,
        panel: Panel,
        config: MLConfig,
        factor_matrices: dict[str, np.ndarray],
        factor_signs: dict[str, int] | None = None,
        feature_names: list[str] | None = None,
    ) -> None:
        require_label_horizon(panel.labels, config.target_label)
        self.panel = panel
        self.config = config
        self.factor_matrices = factor_matrices
        self.factor_signs = factor_signs or {}
        self.feature_names = feature_names or sorted(factor_matrices.keys())

    @classmethod
    def from_registry(
        cls,
        panel: Panel,
        config: MLConfig,
        registry: FactorRegistry,
        *,
        market: str | None = None,
        profile: Any | None = None,
        feature_set: FeatureSetRecord | dict[str, Any] | None = None,
        factor_ids: Sequence[int] | None = None,
    ) -> WalkForwardPipeline:
        """从 SQLite 因子库提取指定市场与状态的因子并构建流水线（兼容 `expression`/`code`/`dl_alpha`）。"""
        require_label_horizon(panel.labels, config.target_label)
        eff_market = (
            str(market).strip().lower()
            if market is not None
            else resolve_panel_market(panel, default="futures")
        )
        all_factors = registry.list_factors(market=eff_market)

        explicit_ids: set[int] = {int(fid) for fid in factor_ids} if factor_ids else set()
        if not explicit_ids and feature_set is not None:
            fs_dict = (
                feature_set.to_snapshot_dict()
                if isinstance(feature_set, FeatureSetRecord)
                else dict(feature_set)
            )
            aux_ids = fs_dict.get("aux_factor_ids") or []
            explicit_ids = {int(fid) for fid in aux_ids}

        if explicit_ids:
            target_factors: list[FactorRecord] = [
                f for f in all_factors if f.id in explicit_ids or f.status in config.features_status
            ]
        else:
            target_factors = [f for f in all_factors if f.status in config.features_status]

        if not target_factors:
            # 若指定状态无因子，退回尝试 candidate 或全部同市场因子
            target_factors = all_factors
            if not target_factors:
                raise ValueError(
                    f"市场 {eff_market!r} 的因子注册库中没有任何因子，无法执行多因子合成"
                )

        engine = panel.to_rust_engine()
        factor_matrices: dict[str, np.ndarray] = {}
        factor_signs: dict[str, int] = {}

        for f in target_factors:
            name = f.canon_expr
            if f.factor_type == "expression":
                mat = np.asarray(engine.eval(f.canon_expr))
            elif f.factor_type in ("dl_alpha", "code"):
                if f.definition_json:
                    import json

                    defn_dict = json.loads(f.definition_json)
                    if f.materialization_path and not defn_dict.get("materialization_path"):
                        defn_dict["materialization_path"] = f.materialization_path
                    defn = FactorDefinition.from_dict(defn_dict)
                    mat, _ = evaluate_factor_definition(defn, panel, engine=engine, profile=profile)
                elif f.materialization_path and f.id is not None:
                    loaded = registry.load_materialized_factor(f.id)
                    if loaded is None:
                        raise FileNotFoundError(
                            f"因子 {f.id} ({f.factor_type}) 缺少可用物化文件: {f.materialization_path}"
                        )
                    mat = loaded[0]
                else:
                    raise ValueError(
                        f"因子 {f.id} ({f.factor_type}) 既无 definition_json 也无 materialization_path"
                    )
            else:
                mat = np.asarray(engine.eval(f.canon_expr))

            factor_matrices[name] = mat
            factor_signs[name] = f.sign

        return cls(
            panel=panel,
            config=config,
            factor_matrices=factor_matrices,
            factor_signs=factor_signs,
            feature_names=sorted(factor_matrices.keys()),
        )

    def run(
        self,
        strict_min_years: bool = True,
        tracker: RunTracker | None = None,
        *,
        min_feature_coverage: float = 0.5,
    ) -> WalkForwardResult:
        """执行全流程 Purged Walk-Forward 滚动重训与合成。"""
        # 1. 因子特征预处理
        ds_builder = MLDatasetBuilder(
            panel=self.panel,
            factor_matrices=self.factor_matrices,
            factor_signs=self.factor_signs,
            target_label=self.config.target_label,
            preprocess=True,
            rank_gauss_target=False,
            min_feature_coverage=min_feature_coverage,
        )

        target_mat = np.asfortranarray(self.panel.get_label(self.config.target_label))
        T, N = self.panel.shape

        splitter = PurgedWalkForwardSplitter.from_config(
            self.config.walk_forward, strict_min_years=strict_min_years, horizon=ds_builder.horizon
        )
        folds: list[WalkForwardFold] = splitter.split(self.panel.dates)

        # 初始化输出矩阵字典 (各模型全样本外预测矩阵)
        pred_matrices: dict[str, np.ndarray] = {
            m: np.full((T, N), np.nan, dtype=np.float64, order="F") for m in self.config.models
        }

        fold_records: list[dict[str, Any]] = []
        feature_importances: dict[int, dict[str, float]] = {}

        # 3. 逐折推进演化与训练
        evaluated_indices: list[np.ndarray] = []
        total_folds = len(folds)
        for fold in folds:
            pred_year = fold.predict_year
            train_ds, val_ds, test_ds = ds_builder.get_fold_datasets(fold)

            if not (train_ds.n_samples and val_ds.n_samples and test_ds.n_samples):
                logger.warning(
                    "跳过 %d 年折，样本不足 train=%d val=%d test=%d",
                    pred_year,
                    train_ds.n_samples,
                    val_ds.n_samples,
                    test_ds.n_samples,
                )
                continue

            if tracker is not None:
                tracker.update_heartbeat(
                    progress={
                        "stage": "walk_forward",
                        "fold_idx": fold.fold_idx,
                        "total_folds": total_folds,
                        "predict_year": pred_year,
                    }
                )

            fold_record: dict[str, Any] = {
                "fold_idx": fold.fold_idx,
                "predict_year": pred_year,
                "n_train": train_ds.n_samples,
                "n_val": val_ds.n_samples,
                "n_test": test_ds.n_samples,
                "models": {},
            }

            # 模型 1: Equal Weight
            if "equal_weight" in self.config.models:
                ew = EqualWeightModel().fit(train_ds.X)
                pred_ew = ew.predict(test_ds.X)
                ds_builder.reconstruct_panel(
                    pred_ew,
                    test_ds.date_indices,
                    test_ds.symbol_indices,
                    out_matrix=pred_matrices["equal_weight"],
                )
                fold_record["models"]["equal_weight"] = _fold_rank_ic(pred_ew, test_ds.y)

            # 模型 2: Rolling ICIR
            if "rolling_icir" in self.config.models:
                icir = RollingICIRModel().fit(
                    train_ds.X, train_ds.y, date_indices=train_ds.date_indices
                )
                pred_icir = icir.predict(test_ds.X)
                ds_builder.reconstruct_panel(
                    pred_icir,
                    test_ds.date_indices,
                    test_ds.symbol_indices,
                    out_matrix=pred_matrices["rolling_icir"],
                )
                fold_record["models"]["rolling_icir"] = _fold_rank_ic(pred_icir, test_ds.y)

            # 模型 3: Ridge
            if "ridge" in self.config.models:
                ridge = RidgeModel().fit(
                    train_ds.X,
                    train_ds.y,
                    date_indices=train_ds.date_indices,
                    X_val=val_ds.X,
                    y_val=val_ds.y,
                )
                pred_ridge = ridge.predict(test_ds.X)
                ds_builder.reconstruct_panel(
                    pred_ridge,
                    test_ds.date_indices,
                    test_ds.symbol_indices,
                    out_matrix=pred_matrices["ridge"],
                )
                fold_record["models"]["ridge"] = _fold_rank_ic(pred_ridge, test_ds.y)

            # 模型 4: LightGBM
            if "lightgbm" in self.config.models:
                lgbm = LightGBMModel.from_config(
                    self.config.lightgbm, feature_names=ds_builder.feature_names
                )
                lgbm.fit(
                    train_ds.X,
                    train_ds.y,
                    date_indices=train_ds.date_indices,
                    X_val=val_ds.X,
                    y_val=val_ds.y,
                    groups=train_ds.groups,
                    groups_val=val_ds.groups,
                )
                pred_lgb = lgbm.predict(test_ds.X)
                ds_builder.reconstruct_panel(
                    pred_lgb,
                    test_ds.date_indices,
                    test_ds.symbol_indices,
                    out_matrix=pred_matrices["lightgbm"],
                )
                fold_record["models"]["lightgbm"] = _fold_rank_ic(pred_lgb, test_ds.y)
                feature_importances[pred_year] = lgbm.get_feature_importances()

            fold_records.append(fold_record)
            evaluated_indices.append(fold.test_indices)

        if not fold_records:
            raise ValueError("所有 Walk-Forward 折均缺少有效样本")

        # 4. 汇总全测试集时段的截面 RankIC 指标
        all_test_dates = np.concatenate(evaluated_indices)
        all_test_mask = np.zeros(self.panel.shape, dtype=bool)
        all_test_mask[all_test_dates, :] = ds_builder.signal_mask[all_test_dates, :]

        metrics_summary: dict[str, dict[str, float]] = {}
        for m in self.config.models:
            m_metrics = _calc_rank_ic(
                pred=pred_matrices[m],
                target=target_mat,
                mask=all_test_mask,
            )
            metrics_summary[m] = m_metrics

        return WalkForwardResult(
            predictions=pred_matrices,
            metrics=metrics_summary,
            fold_metrics=fold_records,
            feature_importances=feature_importances,
            feature_names=ds_builder.feature_names,
            dates=self.panel.dates,
            symbols=self.panel.symbols,
            mask=ds_builder.signal_mask,
            target_label=self.config.target_label,
            target_matrix=target_mat,
        )
