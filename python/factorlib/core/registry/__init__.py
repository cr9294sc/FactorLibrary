"""SQLite 因子注册表 ORM 与混合投研控制面。

严格遵循白皮书 10.1/10.2 节与混合投研架构设计 §3.1 规范：
- 强制开启 SQLite WAL 并发模式 (`journal_mode=WAL`, `busy_timeout=5000`, `foreign_keys=ON`)；
- 多市场域严格隔离 (`market`: `futures` | `stocks`)，`factor` 唯一键为 `(market, canon_hash)`；
- Schema 包含：
  - `factor` / `factor_metrics` / `factor_version`（支持 `expression` / `code` / `dl_alpha` 契约）；
  - `feature_set`（命名特征池：`1d` 基础字段 + `1m` 扩展包 + 算子/窗口白名单 + 辅助因子 + 后处理 Preset）；
  - `research_recipe`（不可变实验配方快照，深拷贝冻结 `feature_set` 与超参，生成内容哈希 `recipe_id`）；
  - `experiment_run`（实验追踪、OS `pid`、进度快照与日志尾行心跳）；
- 兼容旧版单市场 SQLite 文件的幂等原子迁移。
"""

from .factors import FactorMixin as _FactorMixin
from .models import (
    VALID_FACTOR_TYPES,
    VALID_MARKETS,
    VALID_MODES,
    VALID_RECIPE_KINDS,
    VALID_RUN_KINDS,
    VALID_RUN_STATUSES,
    VALID_SOURCES,
    VALID_SPLITS,
    VALID_STATUSES,
    ExperimentRunRecord,
    FactorMetricsRecord,
    FactorRecord,
    FactorVersionRecord,
    FeatureSetRecord,
    ResearchRecipeRecord,
)
from .recipes import RecipeMixin as _RecipeMixin
from .runs import RunMixin as _RunMixin
from .schema import SCHEMA_SQL, SCHEMA_VERSION

__all__ = [
    "ExperimentRunRecord",
    "FactorMetricsRecord",
    "FactorRecord",
    "FactorRegistry",
    "FactorVersionRecord",
    "FeatureSetRecord",
    "ResearchRecipeRecord",
    "SCHEMA_SQL",
    "SCHEMA_VERSION",
    "VALID_FACTOR_TYPES",
    "VALID_MARKETS",
    "VALID_MODES",
    "VALID_RECIPE_KINDS",
    "VALID_RUN_KINDS",
    "VALID_RUN_STATUSES",
    "VALID_SOURCES",
    "VALID_SPLITS",
    "VALID_STATUSES",
]


class FactorRegistry(_FactorMixin, _RecipeMixin, _RunMixin):
    """生产级 SQLite 因子注册表与控制面管理器（强制 WAL）。"""
