"""注册记录、字段校验与规范化序列化。"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

VALID_MARKETS = {"futures", "stocks"}
VALID_STATUSES = {"candidate", "accepted", "active", "deprecated"}
VALID_SOURCES = {"gp", "manual", "seed", "dl_alpha"}
VALID_MODES = {"cs", "ts"}
VALID_SPLITS = {"train", "valid", "test", "full"}
VALID_RUN_KINDS = {"gp", "ml", "dl", "backtest", "eval"}
VALID_RUN_STATUSES = {"queued", "running", "completed", "failed", "cancelled"}
VALID_FACTOR_TYPES = {"expression", "code", "dl_alpha"}
VALID_RECIPE_KINDS = {"gp", "dl", "ml", "backtest"}


def _normalize_market(market: str) -> str:
    m = str(market).strip().lower()
    if m not in VALID_MARKETS:
        raise ValueError(f"无效的市场域: {market!r}, 必须在 {sorted(VALID_MARKETS)} 中")
    return m


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


@dataclass
class FactorMetricsRecord:
    """因子在特定时段切片与预测窗口下的评估指标明细。"""

    factor_id: int | None = None
    split: str = "train"  # train | valid | test | full
    horizon: int = 5  # 预测窗口天数 (如 1, 3, 5, 10, 20)
    ic_mean: float = 0.0
    ic_std: float = 0.0
    ic_ir: float = 0.0
    ic_t: float = 0.0
    ic_win_rate: float = 0.0
    coverage: float = 0.0
    turnover: float = 0.0
    ls_sharpe: float = 0.0
    ls_annual_ret: float = 0.0
    ls_max_dd: float = 0.0
    top_turnover: float = 0.0
    rank_autocorr_turnover: float = 0.0
    computed_at: str | None = None

    def __post_init__(self) -> None:
        if self.split not in VALID_SPLITS:
            raise ValueError(f"无效的切片类型: {self.split!r}, 必须在 {VALID_SPLITS} 中")
        if self.top_turnover == 0.0 and self.turnover != 0.0:
            self.top_turnover = self.turnover
        if self.turnover == 0.0 and self.top_turnover != 0.0:
            self.turnover = self.top_turnover
        if self.computed_at is None:
            self.computed_at = dt.datetime.now(dt.UTC).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FactorVersionRecord:
    """因子不可变历史版本锁定记录 (对标 FactorLab Stage 4/5 Version Snapshot)。"""

    factor_id: int
    version: int
    canon_expr: str
    canon_hash: str
    definition_json: str = "{}"
    materialization_path: str | None = None
    probe_json: str | None = None
    eval_summary_json: str | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        if self.created_at is None:
            self.created_at = dt.datetime.now(dt.UTC).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FactorRecord:
    """因子元数据主表记录（支持多市场隔离与 `dl_alpha` 因子类型）。"""

    canon_expr: str
    canon_hash: str
    mode: str = "cs"  # cs: 截面, ts: 时序 CTA
    sign: int = 1  # 推荐方向: 1 为正向, -1 为反向
    n_nodes: int = 1
    depth: int = 1
    source: str = "manual"  # gp | manual | seed | dl_alpha
    source_run: str | None = None
    data_version: str = "v1"
    status: str = "candidate"  # candidate | accepted | active | deprecated
    id: int | None = None
    created_at: str | None = None
    updated_at: str | None = None
    metrics: list[FactorMetricsRecord] = field(default_factory=list)
    name: str | None = None
    factor_type: str = "expression"  # expression | code | dl_alpha
    definition_json: str | None = None
    draft_revision: int = 1
    materialization_path: str | None = None
    market: str = "futures"
    recipe_id: str | None = None

    def __post_init__(self) -> None:
        self.market = _normalize_market(self.market)
        if self.status not in VALID_STATUSES:
            raise ValueError(f"无效的因子状态: {self.status!r}, 必须在 {VALID_STATUSES} 中")
        if self.source not in VALID_SOURCES:
            raise ValueError(f"无效的来源: {self.source!r}, 必须在 {VALID_SOURCES} 中")
        if self.mode not in VALID_MODES:
            raise ValueError(f"无效的模式: {self.mode!r}, 必须在 {VALID_MODES} 中")
        if self.sign not in (-1, 1):
            raise ValueError(f"无效的方向: {self.sign}, 必须为 1 或 -1")
        if self.factor_type not in VALID_FACTOR_TYPES:
            raise ValueError(
                f"无效的因子类型: {self.factor_type!r}, 必须在 {VALID_FACTOR_TYPES} 中"
            )
        now_str = dt.datetime.now(dt.UTC).isoformat()
        if self.created_at is None:
            self.created_at = now_str
        if self.updated_at is None:
            self.updated_at = now_str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["metrics"] = [m.to_dict() for m in self.metrics]
        return d


@dataclass
class FeatureSetRecord:
    """命名特征池记录（Web 编排与 CLI 冻结的数据源头）。"""

    name: str
    market: str = "futures"
    description: str = ""
    base_fields: list[str] = field(default_factory=list)
    extensions: list[str] = field(default_factory=list)
    operators: list[str] | None = None
    windows: list[int] | None = None
    constants: list[float] | None = None
    aux_factor_ids: list[int] = field(default_factory=list)
    default_postprocess: list[dict[str, Any]] = field(default_factory=list)
    version: int = 1
    id: int | None = None
    created_at: str | None = None
    updated_at: str | None = None

    def __post_init__(self) -> None:
        self.market = _normalize_market(self.market)
        if not str(self.name).strip():
            raise ValueError("FeatureSetRecord.name 不能为空")
        self.name = str(self.name).strip()
        self.base_fields = [str(f) for f in self.base_fields]
        self.extensions = [str(e) for e in self.extensions]
        if self.operators is not None:
            self.operators = [str(op) for op in self.operators]
        if self.windows is not None:
            self.windows = [int(w) for w in self.windows]
        if self.constants is not None:
            self.constants = [float(c) for c in self.constants]
        self.aux_factor_ids = [int(fid) for fid in self.aux_factor_ids]
        now_str = dt.datetime.now(dt.UTC).isoformat()
        if self.created_at is None:
            self.created_at = now_str
        if self.updated_at is None:
            self.updated_at = now_str

    def to_snapshot_dict(self) -> dict[str, Any]:
        """导出用于 Recipe 深拷贝冻结的特征池内容字典。"""
        return copy.deepcopy(
            {
                "id": self.id,
                "name": self.name,
                "market": self.market,
                "version": self.version,
                "description": self.description,
                "base_fields": list(self.base_fields),
                "extensions": list(self.extensions),
                "operators": list(self.operators) if self.operators is not None else None,
                "windows": list(self.windows) if self.windows is not None else None,
                "constants": list(self.constants) if self.constants is not None else None,
                "aux_factor_ids": list(self.aux_factor_ids),
                "default_postprocess": copy.deepcopy(self.default_postprocess),
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResearchRecipeRecord:
    """不可变实验配方快照记录（锁定 FeatureSet、标签、切分、超参、指纹与种子）。"""

    market: str
    kind: str  # gp | dl | ml | backtest
    feature_set: dict[str, Any] = field(default_factory=dict)
    target_label: str = "y_5"
    splits: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    extensions: list[str] = field(default_factory=list)
    data_version: str = "v1"
    seed: int = 42
    name: str = ""
    feature_set_id: int | None = None
    recipe_id: str | None = None
    content_hash: str | None = None
    created_at: str | None = None

    def __post_init__(self) -> None:
        self.market = _normalize_market(self.market)
        self.kind = str(self.kind).strip().lower()
        if self.kind not in VALID_RECIPE_KINDS:
            raise ValueError(
                f"无效的配方类型 kind={self.kind!r}, 必须在 {sorted(VALID_RECIPE_KINDS)} 中"
            )
        if not str(self.target_label).strip():
            raise ValueError("ResearchRecipeRecord.target_label 不能为空")

        # 深拷贝冻结所有可变集合，彻底隔离后续外部或 FeatureSet 修改
        self.feature_set = copy.deepcopy(self.feature_set)
        self.splits = copy.deepcopy(self.splits)
        self.params = copy.deepcopy(self.params)
        self.extensions = list(self.extensions)
        if not self.extensions and isinstance(self.feature_set.get("extensions"), list):
            self.extensions = [str(x) for x in self.feature_set["extensions"]]
        self.seed = int(self.seed)

        if not self.content_hash:
            canonical_payload = {
                "market": self.market,
                "kind": self.kind,
                "feature_set": self.feature_set,
                "target_label": self.target_label,
                "splits": self.splits,
                "params": self.params,
                "extensions": self.extensions,
                "data_version": self.data_version,
                "seed": self.seed,
            }
            self.content_hash = hashlib.sha256(
                _canonical_json(canonical_payload).encode("utf-8")
            ).hexdigest()
        if not self.recipe_id:
            self.recipe_id = f"rcp_{self.content_hash[:12]}"
        if self.created_at is None:
            self.created_at = dt.datetime.now(dt.UTC).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(asdict(self))


@dataclass
class ExperimentRunRecord:
    """实验运行元数据与心跳追踪记录。"""

    run_id: str
    kind: str  # gp | ml | dl | backtest | eval
    config_yaml: str
    data_version: str
    git_sha: str
    n_evaluated: int = 0
    started_at: str | None = None
    finished_at: str | None = None
    status: str = "running"  # queued | running | completed | failed | cancelled
    market: str = "futures"
    recipe_id: str | None = None
    pid: int | None = None
    progress_json: str | None = None
    heartbeat_at: str | None = None
    run_dir: str | None = None
    log_tail: str | None = None

    def __post_init__(self) -> None:
        self.market = _normalize_market(self.market)
        if self.kind not in VALID_RUN_KINDS:
            raise ValueError(f"无效的实验类型: {self.kind!r}, 必须在 {VALID_RUN_KINDS} 中")
        if self.status not in VALID_RUN_STATUSES:
            raise ValueError(f"无效的运行状态: {self.status!r}, 必须在 {VALID_RUN_STATUSES} 中")
        if self.started_at is None:
            self.started_at = dt.datetime.now(dt.UTC).isoformat()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
