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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
from numpy.typing import DTypeLike
from scipy.stats import spearmanr

from factorlib.core.config import MLConfig
from factorlib.core.io import write_parquet_atomic
from factorlib.core.labels import require_label_horizon
from factorlib.core.panel import Panel
from factorlib.core.preprocess import metric_mask
from factorlib.core.probe import FactorDefinition, evaluate_factor_definition
from factorlib.core.protocols import resolve_panel_market
from factorlib.core.registry import FactorRecord, FactorRegistry, FeatureSetRecord
from factorlib.core.runs import RunTracker
from factorlib.ml.dataset import MLDatasetBuilder, memory_budget_in_bytes, peak_rss_mb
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
    memory_stats: dict[str, Any] = field(default_factory=dict)

    def to_parquet(self, out_path: str | Path) -> None:
        """向量化保存样本外多模型预测宽表为 parquet 文件。"""
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)

        d_idx, s_idx = np.where(self.mask)
        data_dict: dict[str, Any] = {
            "trading_date": pl.Series([str(d) for d in self.dates], dtype=pl.String).gather(d_idx),
            "symbol": pl.Series(self.symbols, dtype=pl.String).gather(s_idx),
        }

        # 写入真实目标标签
        data_dict[self.target_label] = self.target_matrix[d_idx, s_idx]

        # 写入各模型预测列
        for m_name, mat in self.predictions.items():
            data_dict[f"pred_{m_name}"] = mat[d_idx, s_idx]

        df = pl.DataFrame(data_dict)
        write_parquet_atomic(p, df)

    def summary_table(self) -> str:
        """生成 Markdown 格式的多模型全样本外绩效对比表格。"""
        lines = [
            (
                "| 模型名称 (Model) | 样本外 RankIC | RankIC Std "
                "| ICIR | t-stat | 胜率 (Win Rate) | 评估天数 |"
            ),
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
    daily_ics = np.empty(T, dtype=np.float64)
    n_days = 0

    for t in range(T):
        valid = metric_mask(mask[t] & np.isfinite(pred[t]), target[t])
        if np.sum(valid) < min_names:
            continue
        corr = cast(float | np.float64, spearmanr(pred[t, valid], target[t, valid])[0])
        if not np.isnan(corr):
            daily_ics[n_days] = corr
            n_days += 1

    arr = daily_ics[:n_days]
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
        """按市场与状态从 SQLite 因子库构建流水线（兼容 `expression`/`code`/`dl_alpha`）。"""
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
                            f"因子 {f.id} ({f.factor_type}) "
                            f"缺少可用物化文件: {f.materialization_path}"
                        )
                    mat = loaded[0]
                else:
                    raise ValueError(
                        f"因子 {f.id} ({f.factor_type}) "
                        "既无 definition_json 也无 materialization_path"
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
        chunk_days: int = 64,
        feature_dtype: DTypeLike = np.float32,
        pre_standardized: bool = False,
        feature_sources: Mapping[str, str] | None = None,
        memory_budget_mb: float | None = None,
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
            chunk_days=chunk_days,
            feature_dtype=feature_dtype,
            pre_standardized=pre_standardized,
            feature_sources=feature_sources,
            memory_budget_bytes=memory_budget_in_bytes(memory_budget_mb),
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
        peak_bytes = 0
        total_folds = len(folds)
        for fold in folds:
            pred_year = fold.predict_year
            fold.assert_maturity(ds_builder.horizon)
            ds_builder.check_train_val_budget(fold)
            train_ds = ds_builder.build_slice(fold.train_indices)
            val_ds = ds_builder.build_slice(fold.val_indices)
            train_val_bytes = train_ds.nbytes + val_ds.nbytes
            peak_bytes = max(peak_bytes, train_val_bytes)
            if not (train_ds.n_samples and val_ds.n_samples):
                logger.warning("跳过 %d 年折，训练或验证样本不足", pred_year)
                del train_ds, val_ds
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
                "n_test": 0,
                "train_val_bytes": train_val_bytes,
                "models": {},
            }

            fitted: dict[str, EqualWeightModel | RollingICIRModel | RidgeModel | LightGBMModel] = {}
            if "equal_weight" in self.config.models:
                fitted["equal_weight"] = EqualWeightModel().fit(train_ds.X)
            if "rolling_icir" in self.config.models:
                fitted["rolling_icir"] = RollingICIRModel().fit(
                    train_ds.X, train_ds.y, date_indices=train_ds.date_indices
                )
            if "ridge" in self.config.models:
                fitted["ridge"] = RidgeModel().fit(
                    train_ds.X,
                    train_ds.y,
                    date_indices=train_ds.date_indices,
                    X_val=val_ds.X,
                    y_val=val_ds.y,
                )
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
                fitted["lightgbm"] = lgbm
                feature_importances[pred_year] = lgbm.get_feature_importances()
                del lgbm

            del train_ds, val_ds
            test_peak = 0
            for test_ds in ds_builder.iter_slice_chunks(
                fold.test_indices, require_target=False, chunk_days=chunk_days
            ):
                test_peak = max(test_peak, test_ds.nbytes)
                fold_record["n_test"] += test_ds.n_samples
                if test_ds.n_samples:
                    for name in fitted:
                        ds_builder.reconstruct_panel(
                            fitted[name].predict(test_ds.X),
                            test_ds.date_indices,
                            test_ds.symbol_indices,
                            out_matrix=pred_matrices[name],
                        )
                del test_ds

            if not fold_record["n_test"]:
                logger.warning("跳过 %d 年折，测试样本不足", pred_year)
                feature_importances.pop(pred_year, None)
                del fitted
                continue

            # 使用回填结果保留全折秩相关口径，连续交易日直接取视图。
            rows = fold.test_indices
            test_rows = (
                slice(rows[0], rows[-1] + 1) if rows[-1] - rows[0] + 1 == len(rows) else rows
            )
            for name in fitted:
                fold_record["models"][name] = _fold_rank_ic(
                    pred_matrices[name][test_rows], target_mat[test_rows]
                )
            del fitted
            peak_bytes = max(peak_bytes, test_peak)
            fold_record.update(
                test_chunk_peak_bytes=test_peak,
                peak_slice_bytes=max(train_val_bytes, test_peak),
                peak_rss_mb=peak_rss_mb(),
            )
            fold_records.append(fold_record)

        if not fold_records:
            raise ValueError("所有 Walk-Forward 折均缺少有效样本")

        # 4. 汇总全测试集时段的截面 RankIC 指标
        # 未参与测试的行未回填预测，_calc_rank_ic 会过滤这些 NaN。
        metrics_summary: dict[str, dict[str, float]] = {}
        for m in self.config.models:
            m_metrics = _calc_rank_ic(
                pred=pred_matrices[m],
                target=target_mat,
                mask=ds_builder.signal_mask,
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
            memory_stats={
                "peak_slice_bytes": peak_bytes,
                "peak_rss_mb": peak_rss_mb(),
                "feature_dtype": ds_builder.feature_dtype.name,
                "chunk_days": int(chunk_days),
            },
        )
