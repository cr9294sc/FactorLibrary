"""通用 YAML 解析、资金、GP 与 ML配置。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from factorlib.core.errors import ConfigError


def _parse_date(value: Any, name: str) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:  # pragma: no cover - 错误信息路径
        raise ConfigError(f"{name} 不是合法的 ISO 日期: {value!r}") from exc


def _section(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"配置节 {key!r} 必须是映射, 实际为 {type(value).__name__}")
    return value


class _UniqueKeyLoader(yaml.SafeLoader):
    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        if not isinstance(node, yaml.MappingNode):
            raise ConfigError(f"配置需要映射: {node.start_mark}")
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            try:
                if key in result:
                    raise ConfigError(f"重复键 {key!r}: {key_node.start_mark}")
            except TypeError as exc:
                raise ConfigError(f"配置键非法: {key_node.start_mark}") from exc
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def _load_yaml(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"配置文件不存在: {path}")
    with path.open("r", encoding="utf-8") as fh:
        try:
            raw = yaml.load(fh, Loader=_UniqueKeyLoader)
        except yaml.YAMLError as exc:
            raise ConfigError(f"配置文件 {path} YAML 无效: {exc}") from exc
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError(f"配置文件根节点必须是映射: {path}")
    return raw


def _resolve(path_str: str, root: Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (root / p).resolve()


# ==============================================================================
# P4: 强类型遗传规划 (STGP) 配置定义与校验
# ==============================================================================


@dataclass(frozen=True)
class MigrationConfig:
    interval: int = 10
    k_individuals: int = 20

    def __post_init__(self) -> None:
        if self.interval < 1:
            raise ConfigError(f"migration.interval 必须 >= 1, 实际 {self.interval}")
        if self.k_individuals < 0:
            raise ConfigError(f"migration.k_individuals 必须 >= 0, 实际 {self.k_individuals}")


@dataclass(frozen=True)
class TreeLimitsConfig:
    init_min_depth: int = 2
    init_max_depth: int = 5
    max_depth: int = 6
    max_nodes: int = 30

    def __post_init__(self) -> None:
        if self.init_min_depth < 1:
            raise ConfigError(f"limits.init_min_depth 必须 >= 1, 实际 {self.init_min_depth}")
        if self.init_max_depth < self.init_min_depth:
            raise ConfigError(
                f"limits.init_max_depth ({self.init_max_depth}) 必须 >= init_min_depth ({self.init_min_depth})"
            )
        if self.max_depth < self.init_max_depth:
            raise ConfigError(
                f"limits.max_depth ({self.max_depth}) 必须 >= init_max_depth ({self.init_max_depth})"
            )
        if self.max_nodes < 2:
            raise ConfigError(f"limits.max_nodes 必须 >= 2, 实际 {self.max_nodes}")


@dataclass(frozen=True)
class VariationConfig:
    crossover_prob: float = 0.60
    subtree_mut_prob: float = 0.15
    point_mut_prob: float = 0.10
    hoist_mut_prob: float = 0.05
    param_mut_prob: float = 0.10

    def __post_init__(self) -> None:
        probs = (
            self.crossover_prob,
            self.subtree_mut_prob,
            self.point_mut_prob,
            self.hoist_mut_prob,
            self.param_mut_prob,
        )
        if any(p < 0.0 for p in probs):
            raise ConfigError("variation 各项概率必须 >= 0")
        total = sum(probs)
        if total <= 0.0:
            raise ConfigError("variation 各项概率之和必须 > 0")


@dataclass(frozen=True)
class FitnessConfig:
    metric: str = "ic_ir"
    parsimony_penalty: float = 0.002
    min_coverage: float = 0.70
    corr_penalty_threshold: float = 0.60
    corr_penalty_factor: float = 0.50

    def __post_init__(self) -> None:
        if self.metric not in ("ic_ir", "ic_mean"):
            raise ConfigError(f"fitness.metric 必须为 'ic_ir' 或 'ic_mean', 实际 {self.metric!r}")
        if self.parsimony_penalty < 0.0:
            raise ConfigError("fitness.parsimony_penalty 必须 >= 0")
        if not (0.0 <= self.min_coverage <= 1.0):
            raise ConfigError("fitness.min_coverage 必须在 [0.0, 1.0] 内")
        if not (0.0 <= self.corr_penalty_threshold <= 1.0):
            raise ConfigError("fitness.corr_penalty_threshold 必须在 [0.0, 1.0] 内")
        if not (0.0 <= self.corr_penalty_factor <= 1.0):
            raise ConfigError("fitness.corr_penalty_factor 必须在 [0.0, 1.0] 内")


@dataclass(frozen=True)
class AdmissionConfig:
    min_valid_ic_ir: float = 0.30
    require_sign_consistency: bool = True
    max_library_corr: float = 0.60
    max_turnover: float = 0.85
    top_k_candidates: int = 200

    def __post_init__(self) -> None:
        if self.min_valid_ic_ir < 0.0:
            raise ConfigError("admission.min_valid_ic_ir 必须 >= 0")
        if not (0.0 <= self.max_library_corr <= 1.0):
            raise ConfigError("admission.max_library_corr 必须在 [0.0, 1.0] 内")
        if not (0.0 <= self.max_turnover <= 2.0):
            raise ConfigError("admission.max_turnover 必须在 [0.0, 2.0] 内")
        if self.top_k_candidates < 1:
            raise ConfigError("admission.top_k_candidates 必须 >= 1")


def _default_gp_splits() -> dict[str, tuple[str, str]]:
    return {
        "train": ("2011-01-01", "2018-12-31"),
        "valid": ("2019-01-01", "2021-12-31"),
        "test": ("2022-01-01", "2026-08-31"),
    }


@dataclass(frozen=True)
class GPConfig:
    seed: int = 42
    mode: str = "cs"
    label: str = "y_5"
    splits: dict[str, tuple[str, str]] = field(default_factory=_default_gp_splits)
    population: int = 1000
    generations: int = 50
    islands: int = 4
    tournament_size: int = 7
    elitism: int = 5
    hall_of_fame_size: int = 200
    min_names: int = 5
    migration: MigrationConfig = field(default_factory=MigrationConfig)
    limits: TreeLimitsConfig = field(default_factory=TreeLimitsConfig)
    variation: VariationConfig = field(default_factory=VariationConfig)
    fitness: FitnessConfig = field(default_factory=FitnessConfig)
    admission: AdmissionConfig = field(default_factory=AdmissionConfig)

    def __post_init__(self) -> None:
        if self.mode not in ("cs", "ts"):
            raise ConfigError(f"gp.mode 必须为 'cs' 或 'ts', 实际 {self.mode!r}")
        if self.population < 4:
            raise ConfigError(f"gp.population 必须 >= 4, 实际 {self.population}")
        if self.generations < 1:
            raise ConfigError(f"gp.generations 必须 >= 1, 实际 {self.generations}")
        if self.islands < 1 or self.islands > self.population:
            raise ConfigError(f"gp.islands 必须在 [1, {self.population}] 内, 实际 {self.islands}")
        if self.tournament_size < 1:
            raise ConfigError("gp.tournament_size 必须 >= 1")
        if self.elitism < 0:
            raise ConfigError("gp.elitism 必须 >= 0")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["splits"] = {k: list(v) for k, v in self.splits.items()}
        return out

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)


def gp_config_from_dict(raw: dict[str, Any]) -> GPConfig:
    """从字典构建并强校验 `GPConfig`（供 YAML 与 Recipe 快照共用）。"""
    mig = _section(raw, "migration")
    lim = _section(raw, "limits")
    var = _section(raw, "variation")
    fit = _section(raw, "fitness")
    adm = _section(raw, "admission")
    raw_splits = _section(raw, "splits")

    splits = _default_gp_splits()
    for split_key, val in raw_splits.items():
        if not isinstance(val, (list, tuple)) or len(val) != 2:
            raise ConfigError(f"splits.{split_key} 必须为长度为 2 的起止日期列表")
        d0 = _parse_date(val[0], f"splits.{split_key}[0]")
        d1 = _parse_date(val[1], f"splits.{split_key}[1]")
        if d0 > d1:
            raise ConfigError(f"splits.{split_key} 起始日期不得晚于结束日期")
        splits[str(split_key)] = (d0.isoformat(), d1.isoformat())

    return GPConfig(
        seed=int(raw.get("seed", 42)),
        mode=str(raw.get("mode", "cs")),
        label=str(raw.get("label", "y_5")),
        splits=splits,
        population=int(raw.get("population", 1000)),
        generations=int(raw.get("generations", 50)),
        islands=int(raw.get("islands", 4)),
        tournament_size=int(raw.get("tournament_size", 7)),
        elitism=int(raw.get("elitism", 5)),
        hall_of_fame_size=int(raw.get("hall_of_fame_size", adm.get("top_k_candidates", 200))),
        min_names=int(raw.get("min_names", 5)),
        migration=MigrationConfig(**mig),
        limits=TreeLimitsConfig(**lim),
        variation=VariationConfig(**var),
        fitness=FitnessConfig(**fit),
        admission=AdmissionConfig(**adm),
    )


def load_gp_config(path: Path) -> GPConfig:
    """加载并强校验 ``gp_default.yaml``。"""
    return gp_config_from_dict(_load_yaml(path))


@dataclass(frozen=True)
class WalkForwardConfig:
    """Purged & Embargoed 滚动扩展/滚动窗口配置。"""

    start_predict_year: int = 2022
    end_predict_year: int = 2026
    train_window: str = "expanding"  # expanding | rolling
    min_train_years: int = 5
    purge_window: int = 5
    validation_size_days: int = 252
    embargo_window: int = 0

    def __post_init__(self) -> None:
        if self.train_window not in ("expanding", "rolling"):
            raise ConfigError(
                f"walk_forward.train_window 必须为 'expanding' 或 'rolling', 实际 {self.train_window!r}"
            )
        if self.start_predict_year > self.end_predict_year:
            raise ConfigError("walk_forward.start_predict_year 不得晚于 end_predict_year")
        if self.min_train_years < 1:
            raise ConfigError("walk_forward.min_train_years 必须 >= 1")
        if self.purge_window < 0:
            raise ConfigError("walk_forward.purge_window 必须 >= 0")
        if self.validation_size_days < 1:
            raise ConfigError("walk_forward.validation_size_days 必须 >= 1")
        if self.embargo_window < 0:
            raise ConfigError("walk_forward.embargo_window 必须 >= 0")


@dataclass(frozen=True)
class LightGBMConfig:
    """LightGBM 截面排序回归超参数配置 (防过拟合强约束)。"""

    objective: str = "regression_l2"
    metric: str = "rmse"
    boosting_type: str = "gbdt"
    max_depth: int = 4
    num_leaves: int = 15
    learning_rate: float = 0.03
    n_estimators: int = 1000
    min_child_samples: int = 200
    feature_fraction: float = 0.70
    bagging_fraction: float = 0.80
    bagging_freq: int = 1
    early_stopping_rounds: int = 50
    seed: int = 42

    def __post_init__(self) -> None:
        if self.max_depth < 1:
            raise ConfigError("lightgbm.max_depth 必须 >= 1")
        if self.num_leaves < 2:
            raise ConfigError("lightgbm.num_leaves 必须 >= 2")
        if self.learning_rate <= 0:
            raise ConfigError("lightgbm.learning_rate 必须 > 0")
        if self.n_estimators < 1:
            raise ConfigError("lightgbm.n_estimators 必须 >= 1")
        if self.min_child_samples < 1:
            raise ConfigError("lightgbm.min_child_samples 必须 >= 1")
        if not (0 < self.feature_fraction <= 1.0):
            raise ConfigError("lightgbm.feature_fraction 必须在 (0, 1] 之间")
        if not (0 < self.bagging_fraction <= 1.0):
            raise ConfigError("lightgbm.bagging_fraction 必须在 (0, 1] 之间")


@dataclass(frozen=True)
class MLConfig:
    """机器学习多因子合成整体配置。"""

    target_label: str = "y_5"
    features_status: tuple[str, ...] = ("accepted", "active")
    walk_forward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    lightgbm: LightGBMConfig = field(default_factory=LightGBMConfig)
    models: tuple[str, ...] = ("equal_weight", "rolling_icir", "ridge", "lightgbm")

    def __post_init__(self) -> None:
        if not self.target_label:
            raise ConfigError("ml.target_label 不能为空")
        for s in self.features_status:
            if s not in ("candidate", "accepted", "active", "deprecated"):
                raise ConfigError(f"无效的 features_status: {s!r}")
        valid_models = {"equal_weight", "rolling_icir", "ridge", "lightgbm"}
        for m in self.models:
            if m not in valid_models:
                raise ConfigError(f"无效的 model: {m!r}, 必须在 {valid_models} 中")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["features_status"] = list(self.features_status)
        out["models"] = list(self.models)
        return out

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)


def ml_config_from_dict(raw: dict[str, Any]) -> MLConfig:
    """从字典构建并强校验 `MLConfig`（供 YAML 与 Recipe 快照共用）。"""
    wf_sec = _section(raw, "walk_forward")
    lgb_sec = _section(raw, "lightgbm")

    status_raw = raw.get("features_status", ["accepted", "active"])
    if isinstance(status_raw, str):
        status_tuple = (status_raw,)
    else:
        status_tuple = tuple(status_raw)

    models_raw = raw.get("models", ["equal_weight", "rolling_icir", "ridge", "lightgbm"])
    if isinstance(models_raw, str):
        models_tuple = (models_raw,)
    else:
        models_tuple = tuple(models_raw)

    return MLConfig(
        target_label=str(raw.get("target_label", "y_5")),
        features_status=status_tuple,
        walk_forward=WalkForwardConfig(**wf_sec),
        lightgbm=LightGBMConfig(**lgb_sec),
        models=models_tuple,
    )


def load_ml_config(path: Path) -> MLConfig:
    """加载并强校验 ``ml_default.yaml``。"""
    return ml_config_from_dict(_load_yaml(path))


@dataclass(frozen=True)
class CapitalConfig:
    """回测本金配置。"""

    init_cash: float = 10_000_000.0

    def __post_init__(self) -> None:
        if self.init_cash <= 0:
            raise ConfigError("capital.init_cash 必须 > 0")
