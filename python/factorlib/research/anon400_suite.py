"""anon400 匿名因子实证研究编排套件 (research/anon400_suite.py)。

严格遵循 QuantENV × FactorLibrary v3.1 融合计划第 1、2、9、10.1–10.6 与 11 节契约：
- R-Exp1: 固定事前信号与账本上的 2×2 测量偏差对照（基准时钟 × 掩码）+ Barra XRay 剖析；
- R-Exp2: 3 组特征 (whitebox / anon / fused) × 2 标签 (y_5 / y_idio_5) × 2 模型 (Ridge / 5-seed MLP)，
  统一日历/事前池/成本/风险预算，单列自然覆盖率，经 ``SignalBridge.project(..., input_signal_alignment="T_close")``
  投递至执行面板（严禁重复移位），缺真实指数数据时保留信号指标并暂停组合判定；
- R-Exp3: 3a 真实指数收益 (000905.XSHG / 000852.XSHG，不填零缺口)、3b 五阶摩擦阶梯与 2024-01..02
  危机归因（严禁代理权重/等权回退）、3c 容量模拟（1%/3%/5%/10% × 10M–300M AUM；缺真实早盘 30m
  成交额时必须以 ``paused_insufficient_data`` 干净暂停，严禁由 VWAP 或全日成交额比例推算）；
- R-Exp4: 纯 ``rq``（禁用 RiskView）一级白盒字典匹配（>= 250 规范去重候选）、开发期全试验可比
  策略收益矩阵（含失败/淘汰记录）、DSR 敏感性（实际 vs 有效试验数）+ CSCV/PBO（不可估计时显式标注）、
  冻结后一次性历史留出检验（严格 T14 留出隔离），以及非默认可选的 ``candidate`` 去重入库。

默认诊断模式绝不写入正式 ``FactorRegistry``；每次执行均原子落盘完整运行清单 ``manifest.json``。
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import logging
import math
import mmap
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import factorlib_core
import numpy as np
import polars as pl

from factorlib.core.config import CapitalConfig
from factorlib.core.errors import ConfigError, DataAlignmentError, FactorLibError
from factorlib.core.evaluate import calc_active_performance_metrics
from factorlib.core.io import write_json_atomic
from factorlib.core.labels import (
    STOCK_LABEL_HORIZONS,
    label_maturity_idx,
    parse_label_horizon,
    validate_trading_dates,
)
from factorlib.core.overfitting_audit import (
    compute_cscv_pbo,
    compute_dsr_from_matrix,
    estimate_effective_trials,
)
from factorlib.core.panel import Panel
from factorlib.core.preprocess import quantile_members
from factorlib.core.probe import PostprocessStep, apply_postprocess_pipeline
from factorlib.core.registry import FactorMetricsRecord, FactorRecord, FactorRegistry
from factorlib.markets.profile import PanelSpec
from factorlib.markets.stocks.anon400.cube import (
    DEFAULT_MAX_CHUNK_BYTES,
    Anon400Cube,
    open_anon400_cube,
)
from factorlib.markets.stocks.anon400.decoder import (
    PURE_RQ_CAUSAL_FIELDS,
    DecoderConfig,
    WhiteboxDictionary,
    assert_pure_rq_fields,
    build_whitebox_dictionary,
    deduplicate_numerical_near_duplicates,
    load_pure_rq_panel,
    run_whitebox_decoder,
)
from factorlib.markets.stocks.anon400.xray import (
    Anon400CubeLike,
    BarraXRayConfig,
    _clamp_chunk_size,
    run_barra_xray,
)
from factorlib.markets.stocks.ares_bridge import BARRA_FACTOR_ORDER, BARRA_STYLE_FACTORS
from factorlib.markets.stocks.backtest import (
    run_stock_backtest_pipeline,
    run_stock_closed_loop_backtest,
)
from factorlib.markets.stocks.barra import (
    BarraRiskModelStore,
    attribute_stock_backtest_result,
)
from factorlib.markets.stocks.bridge import SignalBridge
from factorlib.markets.stocks.config import (
    StockBacktestConfig,
    StockExecutionConfig,
    StockFeesConfig,
    StockPortfolioConfig,
)
from factorlib.markets.stocks.optimizer import (
    BarraOptimizerConfig,
    BarraPortfolioOptimizer,
)
from factorlib.markets.stocks.panel_loader import benchmark_returns
from factorlib.markets.stocks.portfolio import build_stocks_portfolio_weights
from factorlib.markets.stocks.profile import StocksProfile
from factorlib.ml.dataset import peak_rss_mb

if TYPE_CHECKING:
    from factorlib.markets.stocks.anon400.models import (
        ModelSplit,
        ResidualMLPConfig,
        StreamingRidgeConfig,
    )

_LOGGER = logging.getLogger(__name__)

SubtaskStatus = Literal["completed", "paused_insufficient_data", "unestimable", "failed"]
ExpSelector = Literal["1", "2", "3", "4", "all"]

DEFAULT_OUT_DIR = Path("runs/anon400_research")
DEFAULT_INDEX_BAR_PATH = Path("data/raw/stocks/rq/benchmark/index_bar_1d.parquet")
DEFAULT_RAW_ANON_DIR = Path("data/raw/stocks/anon400")
DEFAULT_WHITEBOX_SNAPSHOT_REL = Path("runs/phase5b/whitebox_pool_snapshot.json")
DEFAULT_RQ_PANEL_PREFERRED = Path("data/derived/stocks/rq_v2")
DEFAULT_RQ_PANEL_FALLBACK = Path("data/derived/stocks/rq")
DEFAULT_BARRA_PANEL_PREFERRED = Path("data/derived/stocks/barra_v2")
DEFAULT_BARRA_PANEL_FALLBACK = Path("data/derived/stocks/barra")
FROZEN_DEV_END_DATE = "2021-12-31"
FROZEN_HOLDOUT_START_DATE = "2025-01-02"
ANON400_SUBWINDOW: tuple[str, str] = ("2017-01-03", "2024-12-31")
OFFICIAL_INDEX_IDS: tuple[str, str] = ("000905.XSHG", "000852.XSHG")
FALLBACK_WHITEBOX_EXPRS: tuple[tuple[str, str], ...] = (
    ("c2c_ret", "c2c_ret"),
    ("daily_derived_returns_intra", "daily_derived_returns_intra"),
    ("log_amount", "log_amount"),
    ("turnover_rate", "turnover_rate"),
    ("neg_ret_vol_20", "neg(ts_std(c2c_ret, 20))"),
    ("neg_pv_corr_20", "neg(ts_corr(close_hfq, log_amount, 20))"),
)
_IDENT_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PIPE_CALL_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\((.*)\)$")
CAPACITY_PARTICIPATION_RATES: tuple[float, ...] = (0.01, 0.03, 0.05, 0.10)
CAPACITY_AUM_LEVELS: tuple[float, ...] = (1e7, 5e7, 1e8, 3e8)
MORNING_30M_AMOUNT_FIELDS: tuple[str, ...] = (
    "vwap_open_30m_amount",
    "morning_30m_amount",
    "open_30m_amount",
    "vwap_open_30m_volume",
    "morning_30m_volume",
)
RESEARCH_BOUNDARY_NOTICES: dict[str, str] = {
    "anon_2017_2024": "上游已筛选择偏差说明，仅作相对对照",
    "holdout_2025_2026": "历史留出检验（非前瞻样本外，已存在历史研究使用记录）",
    "upstream_trials": "上游匿名因子筛选试验次数未知，禁止宣称已消除选择偏差",
}

__all__ = [
    "CAPACITY_AUM_LEVELS",
    "CAPACITY_PARTICIPATION_RATES",
    "DEFAULT_OUT_DIR",
    "MORNING_30M_AMOUNT_FIELDS",
    "OFFICIAL_INDEX_IDS",
    "RESEARCH_BOUNDARY_NOTICES",
    "Anon400RunManifest",
    "SubtaskOutcome",
    "SubtaskStatus",
    "SyntheticAnon400Workspace",
    "align_cube_and_barra_panel",
    "build_parser",
    "build_synthetic_anon400_workspace",
    "get_git_sha_lightweight",
    "run_anon400_exp1",
    "run_anon400_exp2",
    "run_anon400_exp3",
    "run_anon400_exp4",
    "run_anon400_suite",
    "run_anon400_suite_cli",
]


@dataclass(frozen=True)
class SubtaskOutcome:
    """单个研究子任务的状态、重启条件、缺失清单与结果。"""

    name: str
    status: SubtaskStatus
    reason: str | None = None
    restart_conditions: tuple[str, ...] = ()
    missing_data: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_manifest_entry(self) -> dict[str, Any]:
        return _sanitize_json(
            {
                "status": self.status,
                "reason": self.reason,
                "restart_conditions": list(self.restart_conditions),
                "missing_data": self.missing_data,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json(
            {
                "name": self.name,
                "status": self.status,
                "reason": self.reason,
                "restart_conditions": list(self.restart_conditions),
                "missing_data": self.missing_data,
                "metrics": self.metrics,
            }
        )


@dataclass(frozen=True)
class Anon400RunManifest:
    """单次 anon400 研究执行的完整审计清单（支持原子 JSON 落盘）。"""

    experiment: str
    code_version: str
    data_fingerprint: str
    calendar: dict[str, Any]
    seeds: tuple[int, ...]
    params: dict[str, Any]
    actual_device: str
    peak_ram_mb: float
    peak_vram_mb: float
    exit_status: SubtaskStatus
    subtasks: dict[str, dict[str, Any]]
    wrote_formal_registry: bool = False
    research_notices: dict[str, str] = field(
        default_factory=lambda: dict(RESEARCH_BOUNDARY_NOTICES)
    )
    artifacts: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _sanitize_json(asdict(self))


@dataclass(frozen=True)
class SyntheticAnon400Workspace:
    """轻量合成研究夹具，供快速单元测试与 CLI `--synthetic` 端到端冒烟使用。"""

    dates: tuple[str, ...]
    symbols: tuple[str, ...]
    factor_names: tuple[str, ...]
    anon_cube: np.ndarray  # (F, T, N) float32
    whitebox_features: np.ndarray  # (T, N, F_wb) float32
    whitebox_feature_names: tuple[str, ...]
    rq_panel: Panel  # 纯 rq 因果面板（无 Barra 字段）
    barra_panel: Panel  # Barra 执行面板（含 vwap_open_30m_adj, bench_c2c 等）
    style_exposures: dict[str, np.ndarray]
    industry: np.ndarray  # (T, N) int/float 行业编码
    mkt_cap: np.ndarray  # (T, N)
    labels: dict[str, np.ndarray]  # y_1/2/5/10/20, y_idio_1/2/5/10/20
    course_label: np.ndarray  # (T, N) 模拟课程标签（含额外缺失）
    course_label_valid_mask: np.ndarray  # (T, N) bool
    legacy_misaligned_bench: np.ndarray  # (T,) 错位 1 日基准（仅诊断）
    index_closes: dict[str, np.ndarray]  # 000905.XSHG / 000852.XSHG
    constituent_weights: dict[str, np.ndarray]  # 000905.XSHG / 000852.XSHG (T, N)
    morning_30m_amount: np.ndarray  # (T, N) 可选早盘 30m 成交额
    risk_store: BarraRiskModelStore
    _split_bounds: tuple[int, int, int, int, int, int, int]
    dev_end_date: str
    holdout_start_date: str
    data_fingerprint: str

    @property
    def split(self) -> ModelSplit:
        """按需构造 `ModelSplit`（避免纯 CPU 诊断命令提前加载 PyTorch）。"""
        from factorlib.markets.stocks.anon400.models import ModelSplit

        t_tr_end, t_va_start, t_va_end, t_te_start, t_te_end, t_ho_start, n_days = (
            self._split_bounds
        )
        return ModelSplit(
            name="synthetic_frozen_split",
            train_indices=np.arange(0, t_tr_end + 1, dtype=np.int64),
            val_indices=np.arange(t_va_start, t_va_end + 1, dtype=np.int64),
            test_indices=np.arange(t_te_start, t_te_end + 1, dtype=np.int64),
            horizon=5,
            purge_days=6,
            holdout_indices=np.arange(t_ho_start, n_days, dtype=np.int64),
        )


def _sanitize_json(obj: Any) -> Any:
    """递归转换为严格符合 JSON (allow_nan=False) 规范的对象。"""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def get_git_sha_lightweight() -> str:
    """不依赖 torch 的轻量 git SHA 获取器（供纯 CPU CLI 与清单使用）。"""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else "unknown"


_get_git_sha = get_git_sha_lightweight


def _norm_sym6(sym: Any) -> str:
    s = str(sym).strip().upper()
    if "." in s:
        s = s.split(".", 1)[0]
    if s.startswith(("SH", "SZ", "BJ")) and s[2:].isdigit():
        s = s[2:]
    return s.zfill(6) if s.isdigit() and len(s) < 6 else s


def _resolve_default_panel_dir(
    base: Path,
    preferred_rel: Path,
    fallback_rel: Path,
    explicit: str | Path | None,
) -> Path:
    """解析默认面板路径：显式参数优先，否则若 v2 存在自动优先 v2，回退 legacy 目录。"""
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_absolute() else (base / p)
    preferred = base / preferred_rel
    if preferred.is_dir():
        return preferred
    return base / fallback_rel


def _resolve_default_snapshot_path(
    base: Path,
    explicit: str | Path | None,
) -> Path | None:
    if explicit is not None:
        p = Path(explicit)
        return p if p.is_absolute() else (base / p)
    candidate = base / DEFAULT_WHITEBOX_SNAPSHOT_REL
    return candidate if candidate.is_file() else None


def _resolve_frozen_dev_end_date(
    dates: Sequence[str],
    explicit_dev_end: str | None,
    *,
    allow_proportional_fallback: bool,
) -> str | None:
    """2017–2024+ 长日历默认冻结开发截止日为 2021-12-31；严禁对长日历静默回退 75% (~2024-01)。"""
    if explicit_dev_end is not None:
        return str(explicit_dev_end).strip()[:10]
    if not dates:
        return None
    d_strs = [str(d)[:10] for d in dates]
    if d_strs[0] <= FROZEN_DEV_END_DATE and d_strs[-1] >= "2022-01-01":
        n_before = sum(1 for d in d_strs if d <= FROZEN_DEV_END_DATE)
        if n_before >= 10:
            return FROZEN_DEV_END_DATE
    if allow_proportional_fallback:
        idx = max(10, int(len(d_strs) * 0.75))
        return d_strs[min(idx, len(d_strs) - 1)]
    return None


def _resolve_frozen_holdout_start_date(
    dates: Sequence[str],
    dev_end_date: str,
    explicit_holdout_start: str | None,
) -> str | None:
    """2017–2026 长日历默认历史留出起点为 2025-01-02（首可用交易日 >= 2025-01-02）。"""
    if explicit_holdout_start is not None:
        return str(explicit_holdout_start).strip()[:10]
    d_strs = [str(d)[:10] for d in dates]
    if dev_end_date <= "2024-12-31":
        ho_2025 = [d for d in d_strs if d >= FROZEN_HOLDOUT_START_DATE]
        if ho_2025:
            return ho_2025[0]
    after_dev = [d for d in d_strs if d > dev_end_date]
    return after_dev[0] if after_dev else None


def _parse_piped_whitebox_expr(raw_expr: str) -> tuple[str, list[PostprocessStep]]:
    """无前视解析白盒快照中的 `core_expr |> step1(...) |> step2(...)` 管线语法。"""
    parts = [p.strip() for p in str(raw_expr).split("|>") if p.strip()]
    if not parts:
        raise ConfigError(f"白盒因子表达式为空: {raw_expr!r}")
    core_expr = parts[0]
    steps: list[PostprocessStep] = []
    for raw_step in parts[1:]:
        match = _PIPE_CALL_RE.match(raw_step)
        if not match:
            steps.append(PostprocessStep.from_any(raw_step))
            continue
        op = match.group(1)
        arg = match.group(2).strip()
        if not arg:
            steps.append(PostprocessStep(op=op))
        elif op in ("MAD", "winsor"):
            steps.append(PostprocessStep(op=op, param=float(arg)))
        elif op in ("dropNewStock", "decay", "emadecay"):
            steps.append(PostprocessStep(op=op, window=int(float(arg))))
        elif op == "indNeut":
            steps.append(PostprocessStep(op=op, group_by=arg))
        elif op == "riskNeut":
            steps.append(PostprocessStep(op=op, field=arg))
        elif op == "riskNeutMulti":
            fields = [x.strip(" []'\"") for x in arg.split(",") if x.strip(" []'\"")]
            steps.append(PostprocessStep(op=op, fields=fields))
        else:
            steps.append(PostprocessStep(op=op))
    return core_expr, steps


def _load_whitebox_specs(
    snapshot_path: Path | None,
) -> tuple[list[tuple[str, str, list[PostprocessStep]]], dict[str, Any]]:
    """读取冻结白盒因子池快照（仅取 accepted 条目，绝不使用快照 sign 防止后视泄漏）。"""
    if snapshot_path is not None and snapshot_path.is_file():
        raw_bytes = snapshot_path.read_bytes()
        doc = json.loads(raw_bytes.decode("utf-8"))
        factors_raw = doc.get("factors", []) if isinstance(doc, dict) else []
        specs: list[tuple[str, str, list[PostprocessStep]]] = []
        seen_hashes: set[str] = set()
        for entry in factors_raw:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("status", "")).strip().lower() != "accepted":
                continue
            expr = str(entry.get("canon_expr") or entry.get("expression") or "").strip()
            if not expr:
                continue
            chash = str(
                entry.get("canon_hash") or hashlib.sha256(expr.encode("utf-8")).hexdigest()[:16]
            )
            if chash in seen_hashes:
                continue
            seen_hashes.add(chash)
            name = str(entry.get("name") or f"wb_{len(specs):02d}")
            core_expr, steps = _parse_piped_whitebox_expr(expr)
            specs.append((name, core_expr, steps))
        if specs:
            return specs, {
                "source": "whitebox_pool_snapshot",
                "snapshot_path": str(snapshot_path),
                "snapshot_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                "n_factors": len(specs),
                "factor_names": [s[0] for s in specs],
                "uses_snapshot_sign": False,
            }

    fallback_specs = [(name, expr, []) for name, expr in FALLBACK_WHITEBOX_EXPRS]
    return fallback_specs, {
        "source": "pure_rq_causal_fallback",
        "snapshot_path": str(snapshot_path) if snapshot_path is not None else None,
        "snapshot_sha256": None,
        "n_factors": len(fallback_specs),
        "factor_names": [s[0] for s in fallback_specs],
        "uses_snapshot_sign": False,
    }


def _collect_required_pure_rq_fields(
    specs: Sequence[tuple[str, str, list[PostprocessStep]]],
) -> list[str]:
    """仅提取白盒表达式与因果后处理实际引用的纯 rq 字段子集，显著降低面板内存峰值。"""
    pure_set = set(PURE_RQ_CAUSAL_FIELDS)
    needed: set[str] = set()
    for _, core_expr, steps in specs:
        for tok in _IDENT_TOKEN_RE.findall(core_expr):
            if tok in pure_set:
                needed.add(tok)
        for step in steps:
            if step.op == "dropNewStock":
                needed.add("stock_listed_days")
            elif step.op == "indNeut":
                needed.add("industry_code")
            elif step.op == "trdMask":
                needed.add("volume")
    if not needed:
        needed.update(("c2c_ret", "daily_derived_returns_intra", "log_amount", "turnover_rate"))
    ordered = [f for f in PURE_RQ_CAUSAL_FIELDS if f in needed]
    assert_pure_rq_fields(ordered)
    return ordered


def _evaluate_whitebox_pool_compact(
    *,
    rq_panel_dir: Path,
    target_dates: Sequence[str],
    target_symbols: Sequence[str],
    snapshot_path: Path | None,
    root: Path | None,
    cache_mb: int = 256,
) -> tuple[np.ndarray, tuple[str, ...], tuple[str, ...], tuple[str, ...], dict[str, Any]]:
    """在纯 rq 面板上求值白盒因子池，仅保留对齐后的紧凑 float32 张量并立即释放 rq_panel。"""
    specs, wb_meta = _load_whitebox_specs(snapshot_path)
    req_fields = _collect_required_pure_rq_fields(specs)
    rq_panel = load_pure_rq_panel(
        root=root,
        panel_dir=rq_panel_dir,
        fields_subset=req_fields,
    )
    engine: Any | None = None
    try:
        # 补齐纯 rq 后处理常用别名视图（共享底层数组，零额外拷贝）。
        if "stock_listed_days" in rq_panel.fields and "listed_days" not in rq_panel.fields:
            rq_panel.fields["listed_days"] = rq_panel.fields["stock_listed_days"]
        if "industry_code" in rq_panel.fields and "sector" not in rq_panel.fields:
            rq_panel.fields["sector"] = rq_panel.fields["industry_code"]

        r_dmap = {str(d)[:10]: i for i, d in enumerate(rq_panel.dates)}
        r_smap: dict[str, int] = {}
        for j, sym in enumerate(rq_panel.symbols):
            r_smap.setdefault(_norm_sym6(sym), j)

        common_dates = [d for d in (str(x)[:10] for x in target_dates) if d in r_dmap]
        common_syms = [s for s in (_norm_sym6(x) for x in target_symbols) if s in r_smap]
        if not common_dates or not common_syms:
            raise DataAlignmentError("纯 rq 面板与目标网格没有共同交易日或共同 6 位股票代码")

        r_di = np.array([r_dmap[d] for d in common_dates], dtype=np.int64)
        r_si = np.array([r_smap[s] for s in common_syms], dtype=np.int64)
        r_ix = np.ix_(r_di, r_si)

        engine = rq_panel.to_rust_engine(cache_mb=cache_mb)
        assert engine is not None
        wb_cube = np.empty((len(common_dates), len(common_syms), len(specs)), dtype=np.float32)
        eval_names: list[str] = []
        skipped: list[dict[str, str]] = []
        col_out = 0

        for name, core_expr, steps in specs:
            try:
                raw_mat = np.asarray(
                    engine.eval(core_expr, use_cache=True, canonicalize=False),
                    dtype=np.float64,
                )
                if steps:
                    # 仅保留纯 rq 因果后处理步骤（跳过依赖 Barra 风格的 riskNeut）。
                    causal_steps = [
                        st for st in steps if st.op not in ("riskNeut", "riskNeutMulti")
                    ]
                    if causal_steps:
                        raw_mat = apply_postprocess_pipeline(raw_mat, causal_steps, rq_panel)
                wb_cube[:, :, col_out] = raw_mat[r_ix].astype(np.float32, copy=False)
                eval_names.append(name)
                col_out += 1
            except (FactorLibError, KeyError, ValueError, RuntimeError) as exc:
                _LOGGER.warning("白盒因子 %s 求值跳过: %s", name, exc)
                skipped.append({"name": name, "error": str(exc)})

        if col_out == 0:
            raise DataAlignmentError(f"白盒因子池全部求值失败: {skipped}")
        if col_out < len(specs):
            wb_cube = np.ascontiguousarray(wb_cube[:, :, :col_out])

        meta_out = {
            **wb_meta,
            "n_factors": col_out,
            "factor_names": eval_names,
            "skipped_factors": skipped,
            "rq_fields_loaded": req_fields,
            "compact_shape": list(wb_cube.shape),
            "compact_mb": round(float(wb_cube.nbytes) / (1024.0 * 1024.0), 2),
        }
        return wb_cube, tuple(common_dates), tuple(common_syms), tuple(eval_names), meta_out
    finally:
        if engine is not None:
            engine.clear_cache()
            del engine
        del rq_panel
        gc.collect()


def _load_course_label_aligned(
    raw_anon_dir: Path,
    target_dates: Sequence[str],
    target_symbols: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """按显式 (date, stock) 键对齐加载课程包 label/label.parquet 与其有限掩码。"""
    label_path = raw_anon_dir / "label" / "label.parquet"
    if not label_path.is_file():
        return None

    df = pl.read_parquet(label_path, columns=["date", "stock", "label"])
    date_dtype = df.schema["date"]
    if date_dtype.is_integer():
        date_expr = (
            pl.col("date")
            .cast(pl.Utf8)
            .str.strptime(pl.Date, "%Y%m%d", strict=False)
            .dt.strftime("%Y-%m-%d")
        )
    elif date_dtype in (pl.Date, pl.Datetime):
        date_expr = pl.col("date").dt.strftime("%Y-%m-%d")
    else:
        date_expr = pl.col("date").cast(pl.Utf8).str.slice(0, 10)

    df_norm = df.select(
        date_iso=date_expr,
        stock6=pl.col("stock")
        .cast(pl.Utf8)
        .str.strip_chars()
        .str.split(".")
        .list.first()
        .str.zfill(6),
        label=pl.col("label").cast(pl.Float64),
    )

    t_dates = [str(d)[:10] for d in target_dates]
    t_syms = [_norm_sym6(s) for s in target_symbols]
    d_map_df = pl.DataFrame({"date_iso": t_dates, "_r": np.arange(len(t_dates), dtype=np.int32)})
    s_map_df = pl.DataFrame({"stock6": t_syms, "_c": np.arange(len(t_syms), dtype=np.int32)})

    joined = df_norm.join(d_map_df, on="date_iso", how="inner").join(
        s_map_df, on="stock6", how="inner"
    )
    if joined.height == 0:
        raise DataAlignmentError(f"课程包标签 {label_path} 与目标网格没有任何重叠 (date, stock) 键")
    n_unique = joined.select(["_r", "_c"]).unique().height
    if n_unique != joined.height:
        raise DataAlignmentError(
            f"课程包标签 {label_path} 存在重复 (date, stock) 键: rows={joined.height}, unique={n_unique}"
        )

    course_label = np.full((len(t_dates), len(t_syms)), np.nan, dtype=np.float64)
    r_idx = joined["_r"].to_numpy()
    c_idx = joined["_c"].to_numpy()
    vals = joined["label"].to_numpy()
    course_label[r_idx, c_idx] = vals
    valid_mask = np.isfinite(course_label)
    meta = {
        "source": "course_label_parquet",
        "path": str(label_path),
        "raw_rows": int(df.height),
        "matched_cells": int(joined.height),
        "valid_finite_cells": int(np.count_nonzero(valid_mask)),
        "valid_finite_ratio": float(np.mean(valid_mask)),
    }
    return course_label, valid_mask, meta


def _build_ex_ante_composite_signal(
    cube: Anon400CubeLike,
    ex_ante_mask: np.ndarray,
    *,
    clip: float = 4.0,
    chunk_size: int | None = 16,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
) -> tuple[np.ndarray, dict[str, Any]]:
    """流式构造严格因果（仅用 T 日截面）的 anon400 等权截面 Z-score 复合信号。"""
    n_f, n_t, n_n = cube.shape
    src = getattr(cube, "_source", None)
    src_shape = getattr(src, "shape", None)
    if src_shape is not None and len(src_shape) == 3:
        slice_bytes = max(1, int(src_shape[1]) * int(src_shape[2]) * 4)
    else:
        slice_bytes = max(1, n_t * n_n * 4)
    eff_chunk_size = _clamp_chunk_size(
        chunk_size,
        slice_bytes=slice_bytes,
        max_chunk_bytes=max_chunk_bytes,
    )
    mask = np.asarray(ex_ante_mask, dtype=bool)
    sum_z = np.zeros((n_t, n_n), dtype=np.float64)
    cnt_z = np.zeros((n_t, n_n), dtype=np.int32)
    n_used = 0

    for raw_chunk in cube.iter_factor_chunks(eff_chunk_size):
        raw_vals = raw_chunk.values if hasattr(raw_chunk, "values") else raw_chunk[2]
        for li in range(int(raw_vals.shape[0])):
            mat = np.asarray(raw_vals[li], dtype=np.float64)
            valid = mask & np.isfinite(mat)
            cnt_row = np.sum(valid, axis=1, keepdims=True)
            safe_mat = np.where(valid, mat, 0.0)
            mean_row = np.sum(safe_mat, axis=1, keepdims=True) / np.maximum(cnt_row, 1)
            diff = np.where(valid, mat - mean_row, 0.0)
            var_row = np.sum(diff * diff, axis=1, keepdims=True) / np.maximum(cnt_row, 1)
            std_row = np.sqrt(var_row)
            ok_row = (cnt_row >= 2) & (std_row > 1e-12)
            z = np.where(
                valid & ok_row,
                np.clip(diff / np.where(ok_row, std_row, 1.0), -clip, clip),
                0.0,
            )
            z_valid = valid & ok_row
            sum_z += z
            cnt_z += z_valid.astype(np.int32)
            n_used += 1

    signal = np.where(mask & (cnt_z > 0), sum_z / np.maximum(cnt_z, 1), np.nan)
    meta = {
        "signal_source": "ex_ante_cs_zscore_equal_composite",
        "n_factors_composited": int(n_used),
        "n_factors_total": int(n_f),
        "zscore_clip": float(clip),
        "causal_ex_ante_only": True,
        "uses_label_or_sign_fitting": False,
    }
    return signal, meta


def _slice_panel_grid(panel: Panel, row_idx: np.ndarray, col_idx: np.ndarray) -> Panel:
    """按显式 ``(row_idx, col_idx)`` 索引将面板对齐切出，不修改原面板。"""
    ix = np.ix_(row_idx, col_idx)
    return Panel(
        dates=panel.dates[row_idx].copy(),
        symbols=[panel.symbols[int(j)] for j in col_idx.tolist()],
        fields={k: np.asfortranarray(v[ix]) for k, v in panel.fields.items()},
        mask=np.asfortranarray(panel.mask[ix], dtype=bool),
        labels={k: np.asfortranarray(v[ix]) for k, v in panel.labels.items()},
        aux_fields={k: np.asfortranarray(v[ix]) for k, v in panel.aux_fields.items()},
        meta=dict(panel.meta),
    )


class _KeyAlignedCubeAdapter:
    """按共同 ``(date_idx, stock_idx)`` 惰性分块切片的只读 `Anon400CubeLike` 适配器。"""

    def __init__(
        self,
        source: Anon400CubeLike | np.ndarray,
        *,
        date_indices: np.ndarray,
        stock_indices: np.ndarray,
        dates: Sequence[str],
        stocks: Sequence[str],
        factor_names: Sequence[str],
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    ) -> None:
        self._source = source
        self._d_idx = np.asarray(date_indices, dtype=np.int64)
        self._s_idx = np.asarray(stock_indices, dtype=np.int64)
        self._dates = tuple(str(d)[:10] for d in dates)
        self._stocks = tuple(str(s) for s in stocks)
        self._factor_names = tuple(str(n) for n in factor_names)
        self._max_chunk_bytes = int(max_chunk_bytes)

    def _source_factor_slice_bytes(self) -> int:
        if isinstance(self._source, np.ndarray):
            return max(
                1,
                int(self._source.shape[1])
                * int(self._source.shape[2])
                * int(self._source.dtype.itemsize),
            )
        src_shape = self._source.shape
        return max(1, int(src_shape[1]) * int(src_shape[2]) * 4)

    @property
    def dates(self) -> tuple[str, ...]:
        return self._dates

    @property
    def stocks(self) -> tuple[str, ...]:
        return self._stocks

    @property
    def factor_names(self) -> tuple[str, ...]:
        return self._factor_names

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self._factor_names), len(self._dates), len(self._stocks))

    def read_date_slice(self, start: int, stop: int) -> np.ndarray:
        sub_d = self._d_idx[start:stop]
        if sub_d.size == 0:
            return np.empty((len(self._factor_names), 0, len(self._stocks)), dtype=np.float32)
        if isinstance(self._source, np.ndarray):
            return self._source[:, sub_d, :][:, :, self._s_idx]
        read_fn = getattr(self._source, "read_date_slice", None)
        if callable(read_fn):
            if int(sub_d[-1] - sub_d[0]) == sub_d.size - 1:
                sl = np.asarray(read_fn(int(sub_d[0]), int(sub_d[-1]) + 1))
                return sl[:, :, self._s_idx]
            parts = [
                np.asarray(read_fn(int(d), int(d) + 1))[:, 0, self._s_idx] for d in sub_d.tolist()
            ]
            return np.stack(parts, axis=1)
        out = np.empty((len(self._factor_names), sub_d.size, len(self._stocks)), dtype=np.float32)
        fallback_step = _clamp_chunk_size(
            16,
            slice_bytes=self._source_factor_slice_bytes(),
            max_chunk_bytes=self._max_chunk_bytes,
        )
        for raw_chunk in self._source.iter_factor_chunks(fallback_step):
            if hasattr(raw_chunk, "values"):
                c_start, c_stop, vals = int(raw_chunk.start), int(raw_chunk.stop), raw_chunk.values
            else:
                c_start, c_stop, vals = raw_chunk
            out[int(c_start) : int(c_stop)] = np.asarray(vals)[:, sub_d, :][:, :, self._s_idx]
        return out

    def iter_factor_chunks(self, chunk_size: int | None = None) -> Any:
        step = _clamp_chunk_size(
            16 if chunk_size is None else chunk_size,
            slice_bytes=self._source_factor_slice_bytes(),
            max_chunk_bytes=self._max_chunk_bytes,
        )
        if isinstance(self._source, np.ndarray):
            n_f = int(self._source.shape[0])
            for start in range(0, n_f, step):
                end = min(start + step, n_f)
                sub = self._source[start:end][:, self._d_idx, :][:, :, self._s_idx]
                yield start, end, sub
            return
        for raw_chunk in self._source.iter_factor_chunks(step):
            if hasattr(raw_chunk, "values"):
                start, stop, vals = int(raw_chunk.start), int(raw_chunk.stop), raw_chunk.values
            else:
                start, stop, vals = raw_chunk
            sub = np.asarray(vals)[:, self._d_idx, :][:, :, self._s_idx]
            yield int(start), int(stop), sub


def align_cube_and_barra_panel(
    cube: Anon400CubeLike | np.ndarray,
    barra_panel: Panel,
    *,
    dates: Sequence[str] | None = None,
    symbols: Sequence[str] | None = None,
    factor_names: Sequence[str] | None = None,
) -> tuple[Anon400CubeLike, Panel, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """按共同 ``(ISO date, 6-digit stock)`` 键严格对齐 `cube` 与 `barra_panel`。"""
    if isinstance(cube, np.ndarray):
        if dates is None or symbols is None:
            raise ConfigError("传入 ndarray cube 时必须同时提供 dates 与 symbols")
        c_dates = [str(d)[:10] for d in dates]
        c_stocks = [_norm_sym6(s) for s in symbols]
        c_fnames = (
            tuple(str(n) for n in factor_names)
            if factor_names is not None
            else tuple(f"factor{i + 1:03d}" for i in range(int(cube.shape[0])))
        )
    else:
        c_dates = [str(d)[:10] for d in cube.dates]
        raw_stocks = getattr(cube, "stocks", None) or getattr(cube, "symbols", ())
        c_stocks = [_norm_sym6(s) for s in raw_stocks]
        c_fnames = tuple(str(n) for n in cube.factor_names)

    b_dates = [str(d)[:10] for d in barra_panel.dates]
    b_stocks = [_norm_sym6(s) for s in barra_panel.symbols]

    b_dmap = {d: i for i, d in enumerate(b_dates)}
    c_dmap = {d: i for i, d in enumerate(c_dates)}
    common_dates = sorted(set(c_dmap) & set(b_dmap))
    if not common_dates:
        raise DataAlignmentError("cube 与 barra_panel 没有任何重叠交易日")

    b_smap: dict[str, int] = {}
    for j, s in enumerate(b_stocks):
        b_smap.setdefault(s, j)
    c_smap: dict[str, int] = {}
    for j, s in enumerate(c_stocks):
        c_smap.setdefault(s, j)
    common_syms = sorted(set(c_smap) & set(b_smap))
    if not common_syms:
        raise DataAlignmentError("cube 与 barra_panel 没有任何重叠 6 位股票代码")

    c_di = np.array([c_dmap[d] for d in common_dates], dtype=np.int64)
    b_di = np.array([b_dmap[d] for d in common_dates], dtype=np.int64)
    c_si = np.array([c_smap[s] for s in common_syms], dtype=np.int64)
    b_si = np.array([b_smap[s] for s in common_syms], dtype=np.int64)

    barra_exact = (
        len(common_dates) == len(b_dates)
        and len(common_syms) == len(b_stocks)
        and bool(np.array_equal(b_di, np.arange(len(b_dates))))
        and bool(np.array_equal(b_si, np.arange(len(b_stocks))))
    )
    aligned_barra = barra_panel if barra_exact else _slice_panel_grid(barra_panel, b_di, b_si)

    cube_exact = (
        not isinstance(cube, np.ndarray)
        and len(common_dates) == len(c_dates)
        and len(common_syms) == len(c_stocks)
        and bool(np.array_equal(c_di, np.arange(len(c_dates))))
        and bool(np.array_equal(c_si, np.arange(len(c_stocks))))
    )
    aligned_cube: Anon400CubeLike = (
        cube
        if cube_exact and not isinstance(cube, np.ndarray)
        else _KeyAlignedCubeAdapter(
            cube,
            date_indices=c_di,
            stock_indices=c_si,
            dates=common_dates,
            stocks=common_syms,
            factor_names=c_fnames,
        )
    )
    return aligned_cube, aligned_barra, c_di, c_si, b_di, b_si


def _peak_vram_mb(device_name: str = "cpu") -> float:
    if not str(device_name).startswith("cuda"):
        return 0.0
    import torch

    if not torch.cuda.is_available():
        return 0.0
    try:
        return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except RuntimeError:
        return 0.0


def _release_cuda_cache(device_name: str) -> None:
    """在 CUDA 单元结束后释放缓存块，防止跨单元显存碎片累积。"""
    if not str(device_name).startswith("cuda"):
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _release_cube_mmap_pages(cube: Any, *, drop_os_cache: bool = False) -> None:
    """提示操作系统回收只读 memmap 进程页表映射，并在需要时同步释放内核页缓存以杜绝 Swap。"""
    values = getattr(cube, "_values", None)
    mm = getattr(values, "_mmap", None)
    if mm is not None and hasattr(mm, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        with contextlib.suppress(OSError):
            mm.madvise(mmap.MADV_DONTNEED)
    if not drop_os_cache:
        return
    filename = getattr(values, "filename", None)
    posix_fadvise = getattr(os, "posix_fadvise", None)
    fadv_dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if filename is not None and posix_fadvise is not None and fadv_dontneed is not None:
        with contextlib.suppress(OSError):
            fd = os.open(os.fspath(filename), os.O_RDONLY)
            try:
                posix_fadvise(fd, 0, 0, fadv_dontneed)
            finally:
                os.close(fd)


def _resolve_device_name(device: str) -> str:
    mode = str(device or "auto").strip().lower()
    if mode == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return mode


def _aggregate_exit_status(outcomes: Mapping[str, SubtaskOutcome]) -> SubtaskStatus:
    statuses = {o.status for o in outcomes.values()}
    if not statuses:
        return "unestimable"
    if "failed" in statuses:
        return "failed"
    if "paused_insufficient_data" in statuses:
        return "paused_insufficient_data"
    if statuses == {"unestimable"}:
        return "unestimable"
    return "completed"


def _compute_fingerprint(parts: Mapping[str, Any]) -> str:
    payload = json.dumps(_sanitize_json(parts), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _slice_panel_rows(panel: Panel, start: int, stop: int) -> Panel:
    """按日期行范围 ``[start, stop)`` 无副作用切出轻量只读视图面板。"""
    return Panel(
        dates=panel.dates[start:stop].copy(),
        symbols=list(panel.symbols),
        fields={k: np.asfortranarray(v[start:stop]) for k, v in panel.fields.items()},
        mask=np.asfortranarray(panel.mask[start:stop], dtype=bool),
        labels={k: np.asfortranarray(v[start:stop]) for k, v in panel.labels.items()},
        aux_fields={k: np.asfortranarray(v[start:stop]) for k, v in panel.aux_fields.items()},
        meta=dict(panel.meta),
    )


def _make_business_dates(start: date, n_days: int) -> list[str]:
    out: list[str] = []
    cur = start
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def build_synthetic_anon400_workspace(
    *,
    n_days: int = 90,
    n_stocks: int = 48,
    n_anon_factors: int = 8,
    n_whitebox_features: int = 4,
    seed: int = 42,
    start_date: date = date(2024, 1, 2),
    include_morning_30m_amount: bool = False,
    include_constituent_weights: bool = True,
) -> SyntheticAnon400Workspace:
    """构造确定性小型合成工作空间，用于单元测试与 CLI 轻量端到端验证。"""
    rng = np.random.default_rng(seed)
    dates_list = _make_business_dates(start_date, n_days)
    dates_arr = np.array(dates_list, dtype=object)
    symbols = tuple(f"{i + 1:06d}" for i in range(n_stocks))
    rq_symbols = [f"{s}.XSHE" if i % 2 == 0 else f"{s}.XSHG" for i, s in enumerate(symbols)]
    factor_names = tuple(f"factor{i + 1:03d}" for i in range(n_anon_factors))

    # 构造 10 个 Barra 风格暴露与 6 个行业编码（覆盖多行业，无空行业）
    n_ind = 6
    ind_codes = np.broadcast_to(
        (np.arange(n_stocks) % n_ind + 1).astype(np.float64), (n_days, n_stocks)
    ).copy()
    style_exposures: dict[str, np.ndarray] = {}
    for s_name in BARRA_STYLE_FACTORS:
        raw_s = rng.normal(0.0, 1.0, (n_days, n_stocks))
        style_exposures[s_name] = np.asfortranarray(raw_s, dtype=np.float64)
    mkt_cap = np.asfortranarray(
        np.exp(22.0 + 0.6 * style_exposures["SIZE"] + rng.normal(0.0, 0.2, (n_days, n_stocks))),
        dtype=np.float64,
    )
    circ_mv = mkt_cap * 0.85

    # 构造真实特质收益与 Barra 因子收益，生成价格时钟
    latent_alpha = rng.normal(0.0, 1.0, (n_days, n_stocks))
    spec_ret = np.asfortranarray(
        0.0025 * latent_alpha + rng.normal(0.0, 0.012, (n_days, n_stocks)),
        dtype=np.float64,
    )
    n_barra_factors = len(BARRA_FACTOR_ORDER)
    factor_rets = rng.normal(0.0, 0.004, (n_days, n_barra_factors))
    # 在前 30 天内给 SIZE 构造轻度负收益模拟危机窗口
    factor_rets[: min(25, n_days), 1] -= 0.002

    total_ret = np.zeros((n_days, n_stocks), dtype=np.float64)
    for t in range(n_days):
        r_t = factor_rets[t, 0] + spec_ret[t]
        for s_i, s_name in enumerate(BARRA_STYLE_FACTORS):
            r_t = r_t + style_exposures[s_name][t] * factor_rets[t, 1 + s_i]
        for ind_k in range(n_ind):
            r_t = r_t + (ind_codes[t] == (ind_k + 1)) * factor_rets[t, 11 + ind_k]
        total_ret[t] = np.clip(r_t, -0.095, 0.095)

    close_hfq = np.asfortranarray(20.0 * np.cumprod(1.0 + total_ret, axis=0), dtype=np.float64)
    open_adj = np.asfortranarray(
        close_hfq / np.maximum(1.0 + total_ret * 0.5, 0.2), dtype=np.float64
    )
    vwap_open_30m = np.asfortranarray(
        open_adj * (1.0 + rng.normal(0.0, 0.002, (n_days, n_stocks))), dtype=np.float64
    )
    high_adj = np.asfortranarray(
        np.maximum(close_hfq, open_adj)
        * (1.0 + np.abs(rng.normal(0.0, 0.008, (n_days, n_stocks)))),
        dtype=np.float64,
    )
    low_adj = np.asfortranarray(
        np.minimum(close_hfq, open_adj)
        * (1.0 - np.abs(rng.normal(0.0, 0.008, (n_days, n_stocks)))),
        dtype=np.float64,
    )
    vwap_adj = np.asfortranarray(0.5 * (open_adj + close_hfq), dtype=np.float64)
    amount = np.asfortranarray(rng.lognormal(17.0, 0.7, (n_days, n_stocks)), dtype=np.float64)
    volume = np.asfortranarray(amount / np.maximum(vwap_adj, 1e-6), dtype=np.float64)
    num_trades = np.asfortranarray(np.maximum(100.0, amount / 25000.0), dtype=np.float64)
    avg_trade_size = np.asfortranarray(amount / num_trades, dtype=np.float64)
    pre_close = np.asfortranarray(
        np.vstack([close_hfq[:1] / (1.0 + total_ret[:1]), close_hfq[:-1]]), dtype=np.float64
    )
    close_change = np.asfortranarray(close_hfq - pre_close, dtype=np.float64)
    intra_ret = np.asfortranarray(close_hfq / np.maximum(open_adj, 1e-6) - 1.0, dtype=np.float64)
    turnover_rate = np.asfortranarray(amount / np.maximum(circ_mv, 1.0), dtype=np.float64)
    pe_ttm = np.asfortranarray(rng.lognormal(3.0, 0.4, (n_days, n_stocks)), dtype=np.float64)
    pb_lf = np.asfortranarray(rng.lognormal(0.8, 0.35, (n_days, n_stocks)), dtype=np.float64)
    ps_ttm = np.asfortranarray(rng.lognormal(1.2, 0.4, (n_days, n_stocks)), dtype=np.float64)

    # 严格按 §2.1 构造 y_h[T] = P[T+1+h]/P[T+1] - 1 与 y_idio_h[T] = prod_{k=2}^{h+1}(1 + spec_ret[T+k]) - 1
    labels: dict[str, np.ndarray] = {}
    for h in STOCK_LABEL_HORIZONS:
        y_tot = np.full((n_days, n_stocks), np.nan, dtype=np.float64, order="F")
        if n_days > h + 1:
            y_tot[: -(h + 1)] = vwap_open_30m[h + 1 :] / vwap_open_30m[1:-h] - 1.0
        labels[f"y_{h}"] = y_tot

        y_id = np.full((n_days, n_stocks), np.nan, dtype=np.float64, order="F")
        if n_days > h + 1:
            prod = np.ones((n_days - (h + 1), n_stocks), dtype=np.float64)
            for k in range(2, h + 2):
                end_slice = n_days - (h + 1) + k
                prod *= 1.0 + spec_ret[k:end_slice]
            y_id[: -(h + 1)] = prod - 1.0
        labels[f"y_idio_{h}"] = y_id

    # 匿名因子立方体 (F, T, N):
    # factor001 与 c2c_ret 强相关（便于 R-Exp4 白盒解码恢复）；
    # factor002 与 SIZE/MOMENTUM 线性暴露相关；
    # factor003 与未来 latent_alpha 相关（带预测信号）；其余含噪声与缺失。
    anon_cube = np.empty((n_anon_factors, n_days, n_stocks), dtype=np.float32)
    for fi in range(n_anon_factors):
        if fi == 0:
            mat = total_ret + rng.normal(0.0, 0.001, (n_days, n_stocks))
        elif fi == 1:
            mat = (
                0.8 * style_exposures["SIZE"]
                - 0.5 * style_exposures["MOMENTUM"]
                + rng.normal(0.0, 0.15, (n_days, n_stocks))
            )
        elif fi == 2:
            # 滞后 2 日对齐 latent_alpha，使 f[T] 预测 y_idio_1[T] / y_5[T]（无前视，因 latent_alpha 为生成源）
            shifted_alpha = np.zeros_like(latent_alpha)
            shifted_alpha[:-2] = latent_alpha[2:]
            mat = 0.7 * shifted_alpha + rng.normal(0.0, 0.6, (n_days, n_stocks))
        elif fi == 3:
            mat = -intra_ret + rng.normal(0.0, 0.002, (n_days, n_stocks))
        else:
            mat = rng.normal(0.0, 1.0, (n_days, n_stocks))
        anon_cube[fi] = mat.astype(np.float32)

    # 注入可控缺失，保持高有效覆盖
    drop_mask = rng.random((n_anon_factors, n_days, n_stocks)) < 0.03
    anon_cube[drop_mask] = np.nan

    # 纯 rq 面板（严格只含 PURE_RQ_CAUSAL_FIELDS，绝不含 Barra 字段）
    rq_fields: dict[str, np.ndarray] = {
        "close_hfq": close_hfq,
        "open_adj": open_adj,
        "high_adj": high_adj,
        "low_adj": low_adj,
        "vwap_adj": vwap_adj,
        "amount": amount,
        "volume": volume,
        "log_amount": np.asfortranarray(np.log(np.maximum(amount, 1.0)), dtype=np.float64),
        "c2c_ret": np.asfortranarray(total_ret, dtype=np.float64),
        "mkt_cap": mkt_cap,
        "circ_mv": circ_mv,
        "pe_ratio_ttm": pe_ttm,
        "pb_ratio_lf": pb_lf,
        "ps_ratio_ttm": ps_ttm,
        "turnover_rate": turnover_rate,
        "log_mkt_cap": np.asfortranarray(np.log(np.maximum(mkt_cap, 1.0)), dtype=np.float64),
        "log_circ_mv": np.asfortranarray(np.log(np.maximum(circ_mv, 1.0)), dtype=np.float64),
        "num_trades": num_trades,
        "avg_trade_size": avg_trade_size,
        "log_num_trades": np.asfortranarray(np.log(np.maximum(num_trades, 1.0)), dtype=np.float64),
        "pre_close": pre_close,
        "close_change": close_change,
        "daily_derived_returns_intra": intra_ret,
        "industry_code": np.asfortranarray(ind_codes, dtype=np.float64),
        "stock_listed_days": np.asfortranarray(
            np.full((n_days, n_stocks), 500.0, dtype=np.float64), dtype=np.float64
        ),
    }
    assert_pure_rq_fields(list(rq_fields.keys()))

    base_mask = np.ones((n_days, n_stocks), dtype=bool, order="F")
    rq_panel = Panel(
        dates=dates_arr,
        symbols=rq_symbols,
        fields=rq_fields,
        mask=base_mask,
        labels={f"y_{h}": labels[f"y_{h}"].copy() for h in STOCK_LABEL_HORIZONS},
        aux_fields={},
        meta={
            "market": "stocks",
            "dataset_id": "rq_synthetic",
            "panel_version": "rq_synthetic",
            "labels_clock": "open_adj",
        },
    )

    # 真实指数收盘价序列（非周期、两条不同指数）
    idx_ret_500 = np.clip(
        factor_rets[:, 0] + 0.25 * factor_rets[:, 1] + rng.normal(0.0, 0.004, n_days), -0.09, 0.09
    )
    idx_ret_1000 = np.clip(
        factor_rets[:, 0] - 0.35 * factor_rets[:, 1] + rng.normal(0.0, 0.005, n_days), -0.09, 0.09
    )
    idx_close_500 = 5000.0 * np.cumprod(1.0 + idx_ret_500)
    idx_close_1000 = 6000.0 * np.cumprod(1.0 + idx_ret_1000)
    _, _bench_c2c_500 = benchmark_returns(idx_close_500)
    _, bench_c2c_1000 = benchmark_returns(idx_close_1000)
    # 显式错位 1 日基准（仅用于 R-Exp1 2×2 隔离诊断）
    legacy_misaligned_bench = np.full(n_days, np.nan, dtype=np.float64)
    legacy_misaligned_bench[:-1] = bench_c2c_1000[1:]
    legacy_misaligned_bench[-1] = bench_c2c_1000[-1]

    # 成分权重（两条指数分布不同，严格正权重）
    w500_raw = np.where(np.arange(n_stocks)[None, :] < n_stocks // 2, mkt_cap, 0.0)
    w1000_raw = np.where(np.arange(n_stocks)[None, :] >= n_stocks // 3, np.sqrt(mkt_cap), 0.0)
    w500 = np.asfortranarray(w500_raw / np.sum(w500_raw, axis=1, keepdims=True), dtype=np.float64)
    w1000 = np.asfortranarray(
        w1000_raw / np.sum(w1000_raw, axis=1, keepdims=True), dtype=np.float64
    )

    morning_30m_amount = np.asfortranarray(amount * 0.22, dtype=np.float64)
    barra_fields: dict[str, np.ndarray] = {
        "close_adj": close_hfq,
        "close_hfq": close_hfq,
        "open_adj": open_adj,
        "vwap_open_30m_adj": vwap_open_30m,
        "mkt_cap": mkt_cap,
        "barra_industry": np.asfortranarray(ind_codes, dtype=np.float64),
        "c2c_ret": np.asfortranarray(total_ret, dtype=np.float64),
        **{f"barra_{s.lower()}": style_exposures[s] for s in BARRA_STYLE_FACTORS},
    }
    barra_aux: dict[str, np.ndarray] = {
        "bench_c2c": np.asfortranarray(
            np.broadcast_to(bench_c2c_1000[:, None], (n_days, n_stocks)).copy(), dtype=np.float64
        ),
        "can_buy_mask": np.ones((n_days, n_stocks), dtype=np.float64, order="F"),
        "can_sell_mask": np.ones((n_days, n_stocks), dtype=np.float64, order="F"),
        "is_suspended": np.zeros((n_days, n_stocks), dtype=np.float64, order="F"),
    }
    if include_morning_30m_amount:
        barra_aux["morning_30m_amount"] = morning_30m_amount

    barra_panel = Panel(
        dates=dates_arr,
        symbols=list(symbols),
        fields=barra_fields,
        mask=base_mask,
        labels={k: v.copy() for k, v in labels.items()},
        aux_fields=barra_aux,
        meta={
            "market": "stocks",
            "dataset_id": "barra_synthetic",
            "panel_version": "barra_synthetic",
            "benchmark_id": "000852.XSHG",
            "labels_clock": "vwap_open_30m",
            "capabilities": {"return_clock": "vwap_open_30m", "has_directional_limit": True},
        },
    )

    # 模拟课程标签（含额外尾部/随机缺失）供 R-Exp1 2×2 隔离诊断
    course_label = labels["y_1"].copy()
    course_drop = rng.random((n_days, n_stocks)) < 0.15
    course_label[course_drop] = np.nan
    course_label_valid_mask = np.isfinite(course_label)

    # 构造白盒特征矩阵 (T, N, F_wb)
    wb_mats = [
        total_ret,
        intra_ret,
        np.log(np.maximum(amount, 1.0)),
        turnover_rate,
    ][:n_whitebox_features]
    wb_names = ("c2c_ret", "intra_ret", "log_amount", "turnover_rate")[:n_whitebox_features]
    whitebox_features = np.stack([m.astype(np.float32) for m in wb_mats], axis=-1)

    # 构造内存 BarraRiskModelStore（含日频 PSD 协方差阵）
    cov_base = np.eye(n_barra_factors, dtype=np.float64) * 2e-4
    cov_tensor = np.broadcast_to(
        cov_base[None, :, :], (n_days, n_barra_factors, n_barra_factors)
    ).copy()
    risk_store = BarraRiskModelStore(
        store_dir=Path("synthetic_risk_store"),
        meta={"synthetic": True},
        factors=BARRA_FACTOR_ORDER,
        style_factors=BARRA_STYLE_FACTORS,
        factor_ret_dates=np.array(dates_list, dtype=str),
        factor_returns=factor_rets,
        cov_dates=np.array(dates_list, dtype=str),
        factor_cov=cov_tensor,
    )

    # 切分 train / val / test / holdout（满足 horizon=5, purge=6，三处隔离带各 6 日）
    purge_gap = 6
    if n_days < 48:
        raise ConfigError(f"合成工作空间 n_days 须 >= 48，实际 {n_days}")
    avail = n_days - 3 * purge_gap
    n_va = max(6, int(avail * 0.20))
    n_te = max(6, int(avail * 0.20))
    n_ho = max(8, int(avail * 0.20))
    n_tr = avail - n_va - n_te - n_ho
    if n_tr < 10:
        raise ConfigError(f"合成工作空间 n_days={n_days} 不足以分配 train/val/test/holdout")
    t_tr_end = n_tr - 1
    t_va_start = t_tr_end + purge_gap + 1
    t_va_end = t_va_start + n_va - 1
    t_te_start = t_va_end + purge_gap + 1
    t_te_end = t_te_start + n_te - 1
    t_ho_start = t_te_end + purge_gap + 1
    split_bounds = (t_tr_end, t_va_start, t_va_end, t_te_start, t_te_end, t_ho_start, n_days)

    fingerprint = _compute_fingerprint(
        {
            "synthetic": True,
            "seed": seed,
            "n_days": n_days,
            "n_stocks": n_stocks,
            "n_anon_factors": n_anon_factors,
            "start_date": dates_list[0],
            "end_date": dates_list[-1],
        }
    )

    constituent_weights: dict[str, np.ndarray] = (
        {"000905.XSHG": w500, "000852.XSHG": w1000} if include_constituent_weights else {}
    )

    return SyntheticAnon400Workspace(
        dates=tuple(dates_list),
        symbols=symbols,
        factor_names=factor_names,
        anon_cube=anon_cube,
        whitebox_features=whitebox_features,
        whitebox_feature_names=wb_names,
        rq_panel=rq_panel,
        barra_panel=barra_panel,
        style_exposures=style_exposures,
        industry=ind_codes,
        mkt_cap=mkt_cap,
        labels=labels,
        course_label=course_label,
        course_label_valid_mask=course_label_valid_mask,
        legacy_misaligned_bench=legacy_misaligned_bench,
        index_closes={"000905.XSHG": idx_close_500, "000852.XSHG": idx_close_1000},
        constituent_weights=constituent_weights,
        morning_30m_amount=morning_30m_amount,
        risk_store=risk_store,
        _split_bounds=split_bounds,
        dev_end_date=dates_list[t_te_end],
        holdout_start_date=dates_list[t_ho_start],
        data_fingerprint=fingerprint,
    )


# ---------------------------------------------------------------------------
# R-Exp1: 2×2 测量偏差诊断 + Barra XRay 画像
# ---------------------------------------------------------------------------


def _eval_bias_cell(
    *,
    cell_name: str,
    signal: np.ndarray,
    mask: np.ndarray,
    baseline_top_members: list[set[int]],
    barra_panel: Panel,
    bench_rets: np.ndarray,
    forward_ret_for_dist: np.ndarray | None,
    top_quantile: float,
    fees: StockFeesConfig,
    bt_cfg: StockBacktestConfig,
    is_legacy_clock: bool,
    is_label_valid_mask: bool,
) -> dict[str, Any]:
    """在固定信号与给定 (mask, benchmark_clock) 下评估 2×2 单格指标。"""
    t_len, n_stocks = signal.shape
    n_q = max(2, round(1.0 / max(top_quantile, 1e-3)))

    daily_cov: list[float] = []
    membership_diffs: list[float] = []
    missing_ret_count = 0
    selected_count = 0
    realized_top_rets: list[float] = []

    for t in range(t_len):
        valid_t = mask[t] & np.isfinite(signal[t])
        daily_cov.append(float(np.mean(valid_t)))
        groups = quantile_members(signal[t], valid_t, n_quantiles=n_q, min_names=2)
        top_idx = groups[-1] if groups else np.empty(0, dtype=np.int64)
        top_set = set(top_idx.tolist())
        base_set = baseline_top_members[t]
        union_sz = len(top_set | base_set)
        if union_sz > 0:
            membership_diffs.append(1.0 - float(len(top_set & base_set)) / float(union_sz))

        if forward_ret_for_dist is not None and top_idx.size > 0:
            sel_rets = forward_ret_for_dist[t, top_idx]
            fin = np.isfinite(sel_rets)
            selected_count += int(top_idx.size)
            missing_ret_count += int(top_idx.size - np.count_nonzero(fin))
            if np.any(fin):
                realized_top_rets.extend(sel_rets[fin].tolist())

    to_res = factorlib_core.calc_top_quantile_turnover(
        np.asfortranarray(signal, dtype=np.float64),
        np.asfortranarray(mask, dtype=bool),
        n_quantiles=n_q,
        min_names=2,
        sign=1,
    )

    weights = build_stocks_portfolio_weights(
        scores=np.asfortranarray(signal, dtype=np.float64),
        returns=np.zeros((t_len, n_stocks), dtype=np.float64),
        mask=np.asfortranarray(mask, dtype=bool),
        cfg=StockPortfolioConfig(
            mode="quantile",
            top_quantile=top_quantile,
            max_single_weight=min(0.20, max(0.05, 2.0 / max(n_stocks * top_quantile, 1.0))),
            max_gross_leverage=1.0,
            rebalance_buffer=0.0,
        ),
    )
    # 绝对模式运行 Rust 账本（避免错位诊断基准被正式超额校验拦截），再显式用指定基准算 active_v1
    bt_res = run_stock_backtest_pipeline(
        panel=barra_panel,
        weights=weights,
        config=bt_cfg,
        fees=fees,
        benchmark_returns=None,
        benchmark_mode="absolute",
    )
    stat_start = int(bt_res.metrics.get("stat_start", 0))
    # 确保统计窗口内基准有效（首日可能为 NaN，窗口起点至少跳过 benchmark NaN）
    eff_start = stat_start
    while eff_start < t_len and not math.isfinite(float(bench_rets[eff_start])):
        eff_start += 1
    if eff_start < t_len and np.all(np.isfinite(bench_rets[eff_start:])):
        active = calc_active_performance_metrics(
            bt_res.returns, bench_rets, bt_res.dates, stat_start=eff_start
        )
    else:
        active = {
            "n_active_days": 0,
            "annualized_active_return": float("nan"),
            "annualized_relative_return": float("nan"),
            "tracking_error": float("nan"),
            "information_ratio": float("nan"),
            "active_max_drawdown": float("nan"),
            "additive_max_drawdown": float("nan"),
            "total_return": float("nan"),
        }

    ext_dist: dict[str, float | None]
    if realized_top_rets:
        arr = np.asarray(realized_top_rets, dtype=np.float64)
        ext_dist = {
            "count": float(arr.size),
            "min": float(np.min(arr)),
            "p01": float(np.percentile(arr, 1)),
            "p05": float(np.percentile(arr, 5)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": float(np.max(arr)),
        }
    else:
        ext_dist = {
            "count": 0.0,
            "min": None,
            "p01": None,
            "p05": None,
            "p95": None,
            "p99": None,
            "max": None,
        }

    final_nav = (
        float(bt_res.equity[-1] / max(bt_res.equity[0], 1e-12)) if t_len > 0 else float("nan")
    )
    return {
        "cell": cell_name,
        "diagnostic_only": bool(is_legacy_clock or is_label_valid_mask),
        "legacy_misaligned_clock_diagnostic_only": bool(is_legacy_clock),
        "course_label_valid_mask_diagnostic_only": bool(is_label_valid_mask),
        "formal_backtest_forbidden": bool(is_legacy_clock or is_label_valid_mask),
        "daily_coverage_mean": float(np.mean(daily_cov)) if daily_cov else 0.0,
        "daily_coverage_min": float(np.min(daily_cov)) if daily_cov else 0.0,
        "missing_return_ratio": (
            float(missing_ret_count / selected_count) if selected_count > 0 else float("nan")
        ),
        "extreme_return_distribution": ext_dist,
        "group_membership_change_rate": (
            float(np.mean(membership_diffs)) if membership_diffs else 0.0
        ),
        "top_quantile_turnover": float(to_res.get("turnover", float("nan"))),
        "final_nav": final_nav,
        "n_active_days": int(active.get("n_active_days", 0)),
        "annualized_active_return": active.get("annualized_active_return"),
        "annualized_relative_return": active.get("annualized_relative_return"),
        "tracking_error": active.get("tracking_error"),
        "information_ratio": active.get("information_ratio"),
        "active_max_drawdown": active.get("active_max_drawdown"),
        "additive_max_drawdown": active.get("additive_max_drawdown"),
    }


def run_anon400_exp1(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR / "exp1",
    barra_panel: Panel | None = None,
    cube: Anon400CubeLike | np.ndarray | None = None,
    style_exposures: Mapping[str, np.ndarray] | np.ndarray | None = None,
    industry: np.ndarray | None = None,
    mkt_cap: np.ndarray | None = None,
    labels: Mapping[str, np.ndarray] | None = None,
    benchmark_factors: Sequence[np.ndarray] | None = None,
    signal_matrix: np.ndarray | None = None,
    ex_ante_mask: np.ndarray | None = None,
    course_label_valid_mask: np.ndarray | None = None,
    course_label: np.ndarray | None = None,
    formal_bench_c2c: np.ndarray | None = None,
    legacy_misaligned_bench: np.ndarray | None = None,
    dates: Sequence[str] | None = None,
    symbols: Sequence[str] | None = None,
    factor_names: Sequence[str] | None = None,
    dev_end_date: str | None = None,
    xray_config: BarraXRayConfig | None = None,
    top_quantile: float = 0.20,
    data_fingerprint: str = "unspecified",
    cube_dir: str | Path | None = None,
    barra_panel_dir: str | Path | None = None,
    root: Path | None = None,
    synthetic: bool = False,
    signal_meta: dict[str, Any] | None = None,
    whitebox_meta: dict[str, Any] | None = None,
    course_label_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """运行 R-Exp1：2×2 测量偏差对照诊断 + Barra XRay 因子剖析。"""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    opened_cube: Anon400Cube | None = None

    try:
        if synthetic:
            ws = build_synthetic_anon400_workspace()
            barra_panel = ws.barra_panel if barra_panel is None else barra_panel
            cube = ws.anon_cube if cube is None else cube
            style_exposures = ws.style_exposures if style_exposures is None else style_exposures
            industry = ws.industry if industry is None else industry
            mkt_cap = ws.mkt_cap if mkt_cap is None else mkt_cap
            labels = ws.labels if labels is None else labels
            signal_matrix = (
                np.asarray(ws.anon_cube[2], dtype=np.float64)
                if signal_matrix is None
                else signal_matrix
            )
            ex_ante_mask = ws.barra_panel.mask if ex_ante_mask is None else ex_ante_mask
            course_label = ws.course_label if course_label is None else course_label
            course_label_valid_mask = (
                ws.course_label_valid_mask
                if course_label_valid_mask is None
                else course_label_valid_mask
            )
            legacy_misaligned_bench = (
                ws.legacy_misaligned_bench
                if legacy_misaligned_bench is None
                else legacy_misaligned_bench
            )
            dates = ws.dates if dates is None else dates
            symbols = ws.symbols if symbols is None else symbols
            factor_names = ws.factor_names if factor_names is None else factor_names
            dev_end_date = ws.dev_end_date if dev_end_date is None else dev_end_date
            data_fingerprint = (
                ws.data_fingerprint if data_fingerprint == "unspecified" else data_fingerprint
            )
            if xray_config is None:
                xray_config = BarraXRayConfig(
                    min_obs=12,
                    min_ic_names=5,
                    min_valid_days=5,
                    max_lag=8,
                    dev_end_date=dev_end_date,
                )
        else:
            if cube is None and cube_dir is not None:
                opened_cube = open_anon400_cube(cube_dir)
                cube = opened_cube
                if data_fingerprint == "unspecified":
                    data_fingerprint = opened_cube.manifest_fingerprint
            if barra_panel is None and barra_panel_dir is not None:
                profile = StocksProfile(root=root)
                barra_panel = profile.load_panel(
                    PanelSpec(version="barra", panel_dir=Path(barra_panel_dir))
                )

        if barra_panel is None or cube is None:
            raise ConfigError(
                "R-Exp1 需要提供 barra_panel 与 cube（或传入 synthetic=True / 目录路径）"
            )

        # 严格按共同 (date, 6-digit stock) 对齐 cube 与 barra_panel（处理真实 barra 2628d vs cube 1943d）
        aligned_cube, aligned_barra, c_di, c_si, b_di, b_si = align_cube_and_barra_panel(
            cube,
            barra_panel,
            dates=dates,
            symbols=symbols,
            factor_names=factor_names,
        )
        b_ix = np.ix_(b_di, b_si)
        c_ix = np.ix_(c_di, c_si)
        orig_barra_shape = barra_panel.shape
        orig_cube_tn = (int(cube.shape[1]), int(cube.shape[2]))

        def _align_mat(mat: np.ndarray) -> np.ndarray:
            arr = np.asarray(mat)
            if arr.shape == aligned_barra.shape:
                return arr
            if arr.shape == orig_barra_shape:
                return arr[b_ix]
            if arr.shape == orig_cube_tn:
                return arr[c_ix]
            raise DataAlignmentError(
                f"矩阵形状 {arr.shape} 与对齐网格 {aligned_barra.shape}、barra {orig_barra_shape} "
                f"或 cube {orig_cube_tn} 均不匹配"
            )

        def _align_vec(vec: np.ndarray) -> np.ndarray:
            arr = np.asarray(vec, dtype=np.float64)
            if arr.shape == (aligned_barra.T,):
                return arr
            if arr.shape == (orig_barra_shape[0],):
                return arr[b_di]
            if arr.shape == (orig_cube_tn[0],):
                return arr[c_di]
            raise DataAlignmentError(
                f"向量形状 {arr.shape} 与对齐交易日数 {aligned_barra.T} 不匹配"
            )

        barra_panel = aligned_barra
        cube = aligned_cube
        dates = aligned_cube.dates
        symbols = aligned_cube.stocks
        factor_names = aligned_cube.factor_names
        resolved_dev_end = _resolve_frozen_dev_end_date(
            dates, dev_end_date, allow_proportional_fallback=False
        )

        if style_exposures is None:
            style_exposures = {
                s: barra_panel.fields[f"barra_{s.lower()}"]
                for s in BARRA_STYLE_FACTORS
                if f"barra_{s.lower()}" in barra_panel.fields
            }
        elif isinstance(style_exposures, Mapping):
            style_exposures = {k: _align_mat(v) for k, v in style_exposures.items()}
        else:
            s_arr = np.asarray(style_exposures)
            if s_arr.shape[:2] == orig_barra_shape:
                style_exposures = s_arr[b_di, :, :][:, b_si, :]
            elif s_arr.shape[:2] == orig_cube_tn:
                style_exposures = s_arr[c_di, :, :][:, c_si, :]

        if industry is None:
            if "barra_industry" not in barra_panel.fields:
                raise DataAlignmentError("barra_panel 缺少 barra_industry 字段")
            industry = barra_panel.fields["barra_industry"]
        else:
            ind_arr = np.asarray(industry)
            if ind_arr.ndim == 2:
                industry = _align_mat(ind_arr)
            elif ind_arr.ndim == 3:
                if ind_arr.shape[:2] == orig_barra_shape:
                    industry = ind_arr[b_di, :, :][:, b_si, :]
                elif ind_arr.shape[:2] == orig_cube_tn:
                    industry = ind_arr[c_di, :, :][:, c_si, :]

        if mkt_cap is None and "mkt_cap" in barra_panel.fields:
            mkt_cap = barra_panel.fields["mkt_cap"]
        elif mkt_cap is not None:
            mkt_cap = _align_mat(mkt_cap)

        if labels is None:
            labels = dict(barra_panel.labels)
        else:
            labels = {k: _align_mat(v) for k, v in labels.items()}

        if ex_ante_mask is None:
            ex_ante_mask = np.asarray(barra_panel.mask, dtype=bool)
        else:
            ex_ante_mask = np.asarray(_align_mat(ex_ante_mask), dtype=bool)

        if course_label is not None:
            course_label = _align_mat(course_label)
        if course_label_valid_mask is not None:
            course_label_valid_mask = np.asarray(_align_mat(course_label_valid_mask), dtype=bool)
        if formal_bench_c2c is not None:
            formal_bench_c2c = _align_vec(formal_bench_c2c)
        if legacy_misaligned_bench is not None:
            legacy_misaligned_bench = _align_vec(legacy_misaligned_bench)
        if benchmark_factors is not None:
            benchmark_factors = [_align_mat(b) for b in benchmark_factors]

        if signal_matrix is None:
            signal_matrix, built_sig_meta = _build_ex_ante_composite_signal(
                aligned_cube, ex_ante_mask
            )
            eff_signal_meta = dict(built_sig_meta)
        else:
            signal_matrix = np.asarray(_align_mat(signal_matrix), dtype=np.float64)
            eff_signal_meta = (
                dict(signal_meta)
                if signal_meta is not None
                else {
                    "signal_source": "synthetic_factor003"
                    if synthetic
                    else "explicit_signal_matrix",
                    "causal_ex_ante_only": True,
                }
            )

        subtasks: dict[str, SubtaskOutcome] = {}

        # ---- 1) 2×2 测量偏差诊断 ----
        if formal_bench_c2c is None:
            if "bench_c2c" in barra_panel.aux_fields and barra_panel.N > 0:
                formal_bench_c2c = np.asarray(
                    barra_panel.aux_fields["bench_c2c"][:, 0], dtype=np.float64
                )
            else:
                formal_bench_c2c = None

        bias_cells: dict[str, Any] = {}
        bias_deltas: dict[str, float | None] = {}
        if formal_bench_c2c is None or not np.any(np.isfinite(formal_bench_c2c)):
            subtasks["measurement_bias_2x2"] = SubtaskOutcome(
                name="measurement_bias_2x2",
                status="paused_insufficient_data",
                reason="缺少正式同日基准序列 bench_c2c，无法执行 2×2 基准时钟对照",
                restart_conditions=("提供对齐交易日历的真实 bench_c2c 基准收益序列",),
                missing_data={"required_fields": ["bench_c2c"]},
            )
        else:
            if legacy_misaligned_bench is None:
                if "bench_fwd_close_1" in barra_panel.aux_fields and barra_panel.N > 0:
                    legacy_misaligned_bench = np.asarray(
                        barra_panel.aux_fields["bench_fwd_close_1"][:, 0], dtype=np.float64
                    )
                else:
                    # 显式构造错位 +1 日诊断序列（严格隔离于正式回测之外）
                    legacy_misaligned_bench = np.full_like(formal_bench_c2c, np.nan)
                    legacy_misaligned_bench[:-1] = formal_bench_c2c[1:]
                    legacy_misaligned_bench[-1] = formal_bench_c2c[-1]

            eff_label_mask: np.ndarray | None = None
            if course_label_valid_mask is not None:
                eff_label_mask = np.asarray(ex_ante_mask, dtype=bool) & np.asarray(
                    course_label_valid_mask, dtype=bool
                )
            elif course_label is not None:
                eff_label_mask = np.asarray(ex_ante_mask, dtype=bool) & np.isfinite(course_label)

            t_len = signal_matrix.shape[0]
            n_q = max(2, round(1.0 / max(top_quantile, 1e-3)))
            baseline_top: list[set[int]] = []
            for t in range(t_len):
                valid_t = ex_ante_mask[t] & np.isfinite(signal_matrix[t])
                grps = quantile_members(signal_matrix[t], valid_t, n_quantiles=n_q, min_names=2)
                baseline_top.append(set(grps[-1].tolist()) if grps else set())

            fwd_ret = labels.get("y_1") if labels else None
            bt_cfg = StockBacktestConfig(
                capital=CapitalConfig(init_cash=1e7),
                execution=StockExecutionConfig(entry_window="vwap_open_30m", reserve_cash=1.0),
            )
            fees = StockFeesConfig()

            bias_cells["ex_ante__formal_c2c"] = _eval_bias_cell(
                cell_name="ex_ante__formal_c2c",
                signal=signal_matrix,
                mask=ex_ante_mask,
                baseline_top_members=baseline_top,
                barra_panel=barra_panel,
                bench_rets=formal_bench_c2c,
                forward_ret_for_dist=fwd_ret,
                top_quantile=top_quantile,
                fees=fees,
                bt_cfg=bt_cfg,
                is_legacy_clock=False,
                is_label_valid_mask=False,
            )
            bias_cells["ex_ante__legacy_misaligned"] = _eval_bias_cell(
                cell_name="ex_ante__legacy_misaligned",
                signal=signal_matrix,
                mask=ex_ante_mask,
                baseline_top_members=baseline_top,
                barra_panel=barra_panel,
                bench_rets=legacy_misaligned_bench,
                forward_ret_for_dist=fwd_ret,
                top_quantile=top_quantile,
                fees=fees,
                bt_cfg=bt_cfg,
                is_legacy_clock=True,
                is_label_valid_mask=False,
            )

            if eff_label_mask is not None:
                bias_cells["label_valid__formal_c2c"] = _eval_bias_cell(
                    cell_name="label_valid__formal_c2c",
                    signal=signal_matrix,
                    mask=eff_label_mask,
                    baseline_top_members=baseline_top,
                    barra_panel=barra_panel,
                    bench_rets=formal_bench_c2c,
                    forward_ret_for_dist=fwd_ret,
                    top_quantile=top_quantile,
                    fees=fees,
                    bt_cfg=bt_cfg,
                    is_legacy_clock=False,
                    is_label_valid_mask=True,
                )
                bias_cells["label_valid__legacy_misaligned"] = _eval_bias_cell(
                    cell_name="label_valid__legacy_misaligned",
                    signal=signal_matrix,
                    mask=eff_label_mask,
                    baseline_top_members=baseline_top,
                    barra_panel=barra_panel,
                    bench_rets=legacy_misaligned_bench,
                    forward_ret_for_dist=fwd_ret,
                    top_quantile=top_quantile,
                    fees=fees,
                    bt_cfg=bt_cfg,
                    is_legacy_clock=True,
                    is_label_valid_mask=True,
                )

                def _ir(cell_key: str) -> float | None:
                    v = bias_cells[cell_key].get("information_ratio")
                    return float(v) if v is not None and math.isfinite(float(v)) else None

                ir_ef = _ir("ex_ante__formal_c2c")
                ir_el = _ir("ex_ante__legacy_misaligned")
                ir_lf = _ir("label_valid__formal_c2c")
                ir_ll = _ir("label_valid__legacy_misaligned")
                bias_deltas = {
                    "clock_bias_ir": (ir_el - ir_ef)
                    if (ir_el is not None and ir_ef is not None)
                    else None,
                    "mask_bias_ir": (ir_lf - ir_ef)
                    if (ir_lf is not None and ir_ef is not None)
                    else None,
                    "combined_bias_ir": (ir_ll - ir_ef)
                    if (ir_ll is not None and ir_ef is not None)
                    else None,
                }
                subtasks["measurement_bias_2x2"] = SubtaskOutcome(
                    name="measurement_bias_2x2",
                    status="completed",
                    metrics={"cells": bias_cells, "deltas": bias_deltas},
                )
            else:
                subtasks["measurement_bias_2x2"] = SubtaskOutcome(
                    name="measurement_bias_2x2",
                    status="paused_insufficient_data",
                    reason="缺少课程包 label_valid_mask，仅完成了 ex_ante 行的基准时钟对照",
                    restart_conditions=(
                        "提供课程包 label/label.parquet 或 course_label_valid_mask",
                    ),
                    missing_data={"required_fields": ["course_label_valid_mask"]},
                    metrics={"cells": bias_cells},
                )

        # ---- 2) Barra XRay 剖析 ----
        if xray_config is not None:
            eff_xray_cfg = (
                xray_config
                if xray_config.dev_end_date is not None or resolved_dev_end is None
                else BarraXRayConfig(
                    weight_scheme=xray_config.weight_scheme,
                    min_obs=xray_config.min_obs,
                    min_ic_names=xray_config.min_ic_names,
                    min_valid_days=xray_config.min_valid_days,
                    ridge_eps=xray_config.ridge_eps,
                    cond_threshold=xray_config.cond_threshold,
                    standardize_factor_cs=xray_config.standardize_factor_cs,
                    factor_chunk_size=xray_config.factor_chunk_size,
                    date_chunk_size=xray_config.date_chunk_size,
                    horizons=xray_config.horizons,
                    max_lag=xray_config.max_lag,
                    dev_end_date=resolved_dev_end,
                    primary_horizon=xray_config.primary_horizon,
                    spanning_label=xray_config.spanning_label,
                    half_life_min_initial_ic=xray_config.half_life_min_initial_ic,
                    half_life_min_points=xray_config.half_life_min_points,
                    half_life_min_r2=xray_config.half_life_min_r2,
                    half_life_max_ratio=xray_config.half_life_max_ratio,
                    newey_west_max_lags=xray_config.newey_west_max_lags,
                )
            )
        else:
            eff_xray_cfg = BarraXRayConfig(dev_end_date=resolved_dev_end)
        xray_parquet = out_path / "anon400_xray.parquet"
        xray_report = run_barra_xray(
            cube=cube,
            style_exposures=style_exposures,
            industry=industry,
            mkt_cap=mkt_cap,
            base_mask=ex_ante_mask,
            labels=labels,
            benchmark_factors=benchmark_factors,
            dates=dates,
            symbols=symbols,
            factor_names=factor_names,
            config=eff_xray_cfg,
            output_path=xray_parquet,
        )
        hl_total_statuses: dict[str, int] = {}
        hl_idio_statuses: dict[str, int] = {}
        for rec in xray_report.records:
            hl_total_statuses[rec.lag_total_half_life_status] = (
                hl_total_statuses.get(rec.lag_total_half_life_status, 0) + 1
            )
            hl_idio_statuses[rec.lag_idio_half_life_status] = (
                hl_idio_statuses.get(rec.lag_idio_half_life_status, 0) + 1
            )

        xray_summary = {
            **xray_report.summary,
            "dev_direction_frozen_separately": eff_xray_cfg.dev_end_date is not None,
            "full_history_descriptive_only": True,
            "spanning_benchmark_count": len(benchmark_factors) if benchmark_factors else 0,
            "lag_total_half_life_status_counts": hl_total_statuses,
            "lag_idio_half_life_status_counts": hl_idio_statuses,
            "xray_parquet": str(xray_parquet),
        }
        subtasks["barra_xray"] = SubtaskOutcome(
            name="barra_xray",
            status="completed",
            metrics=xray_summary,
        )

        exit_status = _aggregate_exit_status(subtasks)
        result_path = out_path / "exp1_result.json"
        manifest_path = out_path / "manifest.json"

        payload = _sanitize_json(
            {
                "experiment": "exp1",
                "exit_status": exit_status,
                "research_notices": dict(RESEARCH_BOUNDARY_NOTICES),
                "signal_config": eff_signal_meta,
                "course_label_source": course_label_meta,
                "whitebox_benchmark_pool": whitebox_meta,
                "measurement_bias_2x2": {
                    "status": subtasks["measurement_bias_2x2"].status,
                    "cells": bias_cells,
                    "deltas": bias_deltas,
                },
                "barra_xray": xray_summary,
                "subtasks": {k: v.to_dict() for k, v in subtasks.items()},
            }
        )
        write_json_atomic(result_path, payload, indent=2)

        date_list = [str(d)[:10] for d in dates]
        manifest = Anon400RunManifest(
            experiment="exp1",
            code_version=_get_git_sha(),
            data_fingerprint=data_fingerprint,
            calendar={
                "start": date_list[0] if date_list else None,
                "end": date_list[-1] if date_list else None,
                "n_days": len(date_list),
                "dev_end_date": eff_xray_cfg.dev_end_date,
            },
            seeds=(),
            params={
                "top_quantile": float(top_quantile),
                "weight_scheme": eff_xray_cfg.weight_scheme,
                "primary_horizon": eff_xray_cfg.primary_horizon,
                "max_lag": eff_xray_cfg.max_lag,
                "horizons": list(eff_xray_cfg.horizons),
                "signal_config": eff_signal_meta,
                "course_label_source": course_label_meta,
                "whitebox_benchmark_pool": whitebox_meta,
            },
            actual_device="cpu",
            peak_ram_mb=peak_rss_mb(),
            peak_vram_mb=0.0,
            exit_status=exit_status,
            subtasks={k: v.to_manifest_entry() for k, v in subtasks.items()},
            wrote_formal_registry=False,
            artifacts={
                "result_json": str(result_path),
                "xray_parquet": str(xray_parquet),
                "manifest_json": str(manifest_path),
            },
        )
        write_json_atomic(manifest_path, manifest.to_dict(), indent=2)
        return {**payload, "manifest": manifest.to_dict(), "manifest_path": str(manifest_path)}
    finally:
        if opened_cube is not None:
            opened_cube.close()


# ---------------------------------------------------------------------------
# R-Exp2: 3 特征组 × 2 标签 × 2 模型（统一成本与风险预算 + SignalBridge T_close）
# ---------------------------------------------------------------------------


def _make_streaming_group_provider(
    *,
    group_name: str,
    whitebox: np.ndarray,
    anon_array: np.ndarray | None,
    anon_cube: Anon400Cube | None,
    cube_date_indices: np.ndarray | None,
    cube_stock_indices: np.ndarray | None,
    signal_mask: np.ndarray,
    chunk_days: int,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
) -> Any:
    """按交易日分块惰性生成 `DateFeatureChunk`，绝不一次性物化完整 `(T, N, F)` 或 `fused` 数组。"""
    from factorlib.markets.stocks.anon400.models import DateFeatureChunk, array_chunk_provider

    if group_name == "whitebox":
        return array_chunk_provider(whitebox, signal_mask, chunk_days=chunk_days)

    if anon_cube is not None:
        c_di = (
            np.asarray(cube_date_indices, dtype=np.int64)
            if cube_date_indices is not None
            else np.arange(anon_cube.n_dates, dtype=np.int64)
        )
        c_si = (
            np.asarray(cube_stock_indices, dtype=np.int64)
            if cube_stock_indices is not None
            else np.arange(anon_cube.n_stocks, dtype=np.int64)
        )
        n_syms = int(c_si.size)
        n_anon = anon_cube.n_factors
        eff_chunk_days = _clamp_chunk_size(
            chunk_days,
            slice_bytes=max(1, n_anon * int(anon_cube.n_stocks) * 4),
            max_chunk_bytes=max_chunk_bytes,
        )

        def _cube_provider(day_indices: np.ndarray) -> Any:
            days = np.asarray(day_indices, dtype=np.int64)
            is_full_stocks = bool(
                n_syms == anon_cube.n_stocks and np.array_equal(c_si, np.arange(n_syms))
            )
            n_wb_cols = int(whitebox.shape[-1]) if group_name == "fused" else 0
            n_out_cols = n_wb_cols + n_anon
            days_since_os_drop = 0
            try:
                for start in range(0, days.size, eff_chunk_days):
                    sub = days[start : start + eff_chunk_days]
                    raw_dates = c_di[sub]
                    x_blk = np.empty((sub.size, n_syms, n_out_cols), dtype=np.float32)
                    if n_wb_cols > 0:
                        x_blk[:, :, :n_wb_cols] = whitebox[sub]
                    if (
                        raw_dates.size > 0
                        and int(raw_dates[-1] - raw_dates[0]) == raw_dates.size - 1
                    ):
                        raw_slice = anon_cube.read_date_slice(
                            int(raw_dates[0]), int(raw_dates[-1]) + 1
                        )
                        # 按单日二维切片转置（~8 MiB，常驻 L3 缓存），较整块三维花式索引快 ~8x 且零额外拷贝
                        for loc_i in range(sub.size):
                            day_2d = (
                                raw_slice[:, loc_i, :]
                                if is_full_stocks
                                else raw_slice[:, loc_i, c_si]
                            )
                            x_blk[loc_i, :, n_wb_cols:] = day_2d.T
                        del raw_slice
                    else:
                        for loc_i, raw_t in enumerate(raw_dates.tolist()):
                            day_view = anon_cube.read_date(raw_t)
                            x_blk[loc_i, :, n_wb_cols:] = (
                                day_view if is_full_stocks else day_view[:, c_si]
                            ).T
                    days_since_os_drop += int(sub.size)
                    should_drop_os = days_since_os_drop >= 256
                    _release_cube_mmap_pages(anon_cube, drop_os_cache=should_drop_os)
                    if should_drop_os:
                        days_since_os_drop = 0
                    yield DateFeatureChunk(
                        day_indices=sub,
                        X=x_blk,
                        signal_mask=signal_mask[sub],
                    )
            finally:
                if days_since_os_drop > 0:
                    _release_cube_mmap_pages(anon_cube, drop_os_cache=True)

        return _cube_provider

    assert anon_array is not None
    if group_name == "anon":
        return array_chunk_provider(anon_array, signal_mask, chunk_days=chunk_days)

    def _fused_array_provider(day_indices: np.ndarray) -> Any:
        days = np.asarray(day_indices, dtype=np.int64)
        for start in range(0, days.size, chunk_days):
            sub = days[start : start + chunk_days]
            x_blk = np.concatenate(
                [
                    np.asarray(whitebox[sub], dtype=np.float32),
                    np.asarray(anon_array[sub], dtype=np.float32),
                ],
                axis=-1,
            )
            yield DateFeatureChunk(
                day_indices=sub,
                X=x_blk,
                signal_mask=signal_mask[sub],
            )

    return _fused_array_provider


def _resolve_exp2_calendar_split(
    date_strs: Sequence[str],
    *,
    horizon: int = 5,
) -> ModelSplit:
    """按 §10.1 冻结区间 (2017–2021 / 2022 / 2023–2024) 切分；仅短合成日历回退比例切分。"""
    from factorlib.markets.stocks.anon400.models import build_calendar_split

    dates = [str(d)[:10] for d in date_strs]
    if not dates:
        raise DataAlignmentError("交易日历为空，无法切分 R-Exp2")
    min_purge = label_maturity_idx(0, horizon)
    has_frozen_span = (
        dates[0] <= "2021-12-31"
        and any("2022-01-01" <= d <= "2022-12-31" for d in dates)
        and dates[-1] >= "2023-01-01"
    )
    if has_frozen_span:
        tr_cnt = sum(1 for d in dates if d <= "2021-12-31")
        va_cnt = sum(1 for d in dates if "2022-01-01" <= d <= "2022-12-31")
        te_end = min("2024-12-31", dates[-1])
        te_cnt = sum(1 for d in dates if "2023-01-01" <= d <= te_end)
        if tr_cnt > min_purge + 1 and va_cnt > min_purge + 1 and te_cnt >= 2:
            return build_calendar_split(
                dates,
                train_end="2021-12-31",
                val_start="2022-01-01",
                val_end="2022-12-31",
                test_start="2023-01-01",
                test_end=te_end,
                horizon=horizon,
                name="frozen_2017_2021__2022__2023_2024",
            )

    n = len(dates)
    tr_end_idx = max(min_purge + 2, int(n * 0.45))
    va_start_idx = tr_end_idx + 1
    va_end_idx = max(va_start_idx + min_purge + 2, int(n * 0.70))
    te_start_idx = min(n - 2, va_end_idx + 1)
    return build_calendar_split(
        dates,
        train_end=dates[tr_end_idx],
        val_start=dates[va_start_idx],
        val_end=dates[va_end_idx],
        test_start=dates[te_start_idx],
        test_end=dates[-1],
        horizon=horizon,
        name="proportional_short_split",
    )


def run_anon400_exp2(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR / "exp2",
    whitebox_features: np.ndarray | None = None,
    anon_features: np.ndarray | None = None,
    anon_cube: Anon400Cube | None = None,
    cube_date_indices: np.ndarray | None = None,
    cube_stock_indices: np.ndarray | None = None,
    whitebox_feature_names: Sequence[str] | None = None,
    anon_feature_names: Sequence[str] | None = None,
    labels: Mapping[str, np.ndarray] | None = None,
    dates: Sequence[str] | None = None,
    symbols: Sequence[str] | None = None,
    base_mask: np.ndarray | None = None,
    barra_panel: Panel | None = None,
    split: ModelSplit | None = None,
    feature_groups: Sequence[str] = ("whitebox", "anon", "fused"),
    targets: Sequence[str] = ("y_5", "y_idio_5"),
    models: Sequence[str] = ("ridge", "mlp"),
    ridge_config: StreamingRidgeConfig | None = None,
    mlp_config: ResidualMLPConfig | None = None,
    benchmark_returns_vec: np.ndarray | None = None,
    constituent_weights: np.ndarray | None = None,
    require_constituent_weights: bool = False,
    min_feature_coverage: float = 0.5,
    top_quantile: float = 0.20,
    device: str = "cpu",
    data_fingerprint: str = "unspecified",
    synthetic: bool = False,
    whitebox_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """运行 R-Exp2：3 特征组 × 2 标签 × 2 模型（统一成本与风险预算 + 严格 T_close 桥接）。"""
    from factorlib.markets.stocks.anon400.models import (
        DEFAULT_MLP_SEEDS,
        DEFAULT_RIDGE_ALPHAS,
        ResidualMLPConfig,
        StreamingRidgeConfig,
        fit_predict_residual_mlp_ensemble,
        fit_predict_streaming_ridge,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if synthetic:
        ws = build_synthetic_anon400_workspace()
        whitebox_features = ws.whitebox_features if whitebox_features is None else whitebox_features
        whitebox_feature_names = (
            ws.whitebox_feature_names if whitebox_feature_names is None else whitebox_feature_names
        )
        if anon_features is None and anon_cube is None:
            anon_features = np.transpose(ws.anon_cube, (1, 2, 0))
        anon_feature_names = ws.factor_names if anon_feature_names is None else anon_feature_names
        labels = ws.labels if labels is None else labels
        dates = ws.dates if dates is None else dates
        symbols = ws.symbols if symbols is None else symbols
        base_mask = ws.barra_panel.mask if base_mask is None else base_mask
        barra_panel = ws.barra_panel if barra_panel is None else barra_panel
        split = ws.split if split is None else split
        data_fingerprint = (
            ws.data_fingerprint if data_fingerprint == "unspecified" else data_fingerprint
        )
        if ridge_config is None:
            ridge_config = StreamingRidgeConfig(
                alphas=(1.0, 10.0, 100.0),
                chunk_days=16,
                min_names_per_day=5,
                data_fingerprint=data_fingerprint,
            )
        if mlp_config is None:
            mlp_config = ResidualMLPConfig(
                seeds=DEFAULT_MLP_SEEDS,
                hidden_dim=16,
                n_blocks=1,
                dropout=0.1,
                epochs=3,
                patience=2,
                batch_days=8,
                chunk_days=16,
                min_names_per_day=5,
                device=_resolve_device_name(device),
                data_fingerprint=data_fingerprint,
            )

    if (
        whitebox_features is None
        or (anon_features is None and anon_cube is None)
        or labels is None
        or dates is None
        or symbols is None
        or split is None
    ):
        raise ConfigError(
            "R-Exp2 需要提供 whitebox_features、anon_features/anon_cube、labels、dates、symbols 与 split（或传入 synthetic=True）"
        )

    for g in feature_groups:
        if g not in ("whitebox", "anon", "fused"):
            raise ConfigError(f"不支持的特征组 {g!r}，期望 'whitebox' | 'anon' | 'fused'")

    calendar = validate_trading_dates(dates)
    date_strs = tuple(d.isoformat() for d in calendar)
    wb_arr = np.asarray(whitebox_features, dtype=np.float32)
    t_total, n_stocks, n_wb = wb_arr.shape
    if base_mask is None:
        base_mask = np.ones((t_total, n_stocks), dtype=bool)
    else:
        base_mask = np.asarray(base_mask, dtype=bool)

    wb_names = (
        tuple(str(n) for n in whitebox_feature_names)
        if whitebox_feature_names is not None
        else tuple(f"wb_{i:02d}" for i in range(n_wb))
    )
    if anon_cube is not None:
        an_names = (
            tuple(str(n) for n in anon_feature_names)
            if anon_feature_names is not None
            else anon_cube.factor_names
        )
        c_di = (
            np.asarray(cube_date_indices, dtype=np.int64)
            if cube_date_indices is not None
            else np.arange(anon_cube.n_dates, dtype=np.int64)
        )
        c_si = (
            np.asarray(cube_stock_indices, dtype=np.int64)
            if cube_stock_indices is not None
            else np.arange(anon_cube.n_stocks, dtype=np.int64)
        )
        if (c_di.size, c_si.size) != (t_total, n_stocks):
            raise DataAlignmentError(
                f"anon_cube 对齐索引形状 {(c_di.size, c_si.size)} 与 whitebox {(t_total, n_stocks)} 不一致"
            )
        anon_valid_cnt = np.asarray(anon_cube.valid_counts[np.ix_(c_di, c_si)], dtype=np.int32)
        n_anon_f = anon_cube.n_factors
        anon_arr_opt: np.ndarray | None = None
    else:
        assert anon_features is not None
        anon_arr_opt = np.asarray(anon_features, dtype=np.float32)
        if anon_arr_opt.ndim != 3 or anon_arr_opt.shape[:2] != (t_total, n_stocks):
            raise DataAlignmentError(
                f"whitebox {wb_arr.shape} 与 anon {anon_arr_opt.shape} 的 (T, N) 维度必须严格一致"
            )
        an_names = (
            tuple(str(n) for n in anon_feature_names)
            if anon_feature_names is not None
            else tuple(f"anon_{i:03d}" for i in range(anon_arr_opt.shape[-1]))
        )
        anon_valid_cnt = np.sum(np.isfinite(anon_arr_opt), axis=-1, dtype=np.int32)
        n_anon_f = int(anon_arr_opt.shape[-1])
        c_di = None
        c_si = None

    wb_valid_cnt = np.sum(np.isfinite(wb_arr), axis=-1, dtype=np.int32)
    group_feat_names: dict[str, tuple[str, ...]] = {
        "whitebox": wb_names,
        "anon": an_names,
        "fused": wb_names + an_names,
    }

    # 直接由有效计数计算各自自然覆盖率（零整立方体物化），并构造统一共同事前 signal_mask
    natural_masks: dict[str, np.ndarray] = {}
    natural_coverage_report: dict[str, dict[str, float]] = {}
    for g_name in feature_groups:
        if g_name == "whitebox":
            cnt, denom = wb_valid_cnt, max(1, n_wb)
        elif g_name == "anon":
            cnt, denom = anon_valid_cnt, max(1, n_anon_f)
        else:
            cnt, denom = wb_valid_cnt + anon_valid_cnt, max(1, n_wb + n_anon_f)
        nat_m = base_mask & (cnt > 0) & ((cnt / denom) >= min_feature_coverage)
        natural_masks[g_name] = nat_m
        natural_coverage_report[g_name] = {
            "full_cell_coverage": float(np.mean(nat_m)),
            "test_cell_coverage": float(np.mean(nat_m[split.test_indices])),
            "test_daily_mean_stocks": float(np.mean(np.sum(nat_m[split.test_indices], axis=1))),
        }

    unified_signal_mask = base_mask.copy()
    for nat_m in natural_masks.values():
        unified_signal_mask &= nat_m
    unified_coverage_report = {
        "full_cell_coverage": float(np.mean(unified_signal_mask)),
        "test_cell_coverage": float(np.mean(unified_signal_mask[split.test_indices])),
        "test_daily_mean_stocks": float(
            np.mean(np.sum(unified_signal_mask[split.test_indices], axis=1))
        ),
    }

    # 校验所有请求目标标签均存在
    for tgt in targets:
        if tgt not in labels:
            raise KeyError(f"R-Exp2 缺少请求目标标签 {tgt!r}")
        if parse_label_horizon(tgt) != split.horizon:
            raise ConfigError(f"目标标签 {tgt!r} 期限与 split.horizon={split.horizon} 不一致")

    eff_device = _resolve_device_name(device)
    base_ridge_cfg = ridge_config or StreamingRidgeConfig(
        alphas=DEFAULT_RIDGE_ALPHAS,
        data_fingerprint=data_fingerprint,
    )
    base_mlp_cfg = mlp_config or ResidualMLPConfig(
        seeds=DEFAULT_MLP_SEEDS,
        device=eff_device,
        data_fingerprint=data_fingerprint,
    )

    # 判断真实指数数据是否满足组合评价条件
    missing_portfolio_reqs: list[str] = []
    resolved_bench: np.ndarray | None = None
    if barra_panel is None:
        missing_portfolio_reqs.append("barra_panel")
    else:
        if benchmark_returns_vec is not None:
            resolved_bench = np.asarray(benchmark_returns_vec, dtype=np.float64)
        elif "bench_c2c" in barra_panel.aux_fields and barra_panel.N > 0:
            resolved_bench = np.asarray(barra_panel.aux_fields["bench_c2c"][:, 0], dtype=np.float64)
        if resolved_bench is None or not np.any(np.isfinite(resolved_bench)):
            missing_portfolio_reqs.append("real_benchmark_returns_bench_c2c")
        if require_constituent_weights and constituent_weights is None:
            missing_portfolio_reqs.append("real_constituent_weights")

    portfolio_ready = len(missing_portfolio_reqs) == 0
    cells: list[dict[str, Any]] = []
    projected_signals: dict[str, np.ndarray] = {}
    bridge_audits: dict[str, dict[str, Any]] = {}
    seeds_used: set[int] = set()
    overall_peak_vram_mb = 0.0
    total_units = len(feature_groups) * len(targets) * len(models)
    unit_idx = 0

    for g_name in feature_groups:
        g_feat_names = group_feat_names[g_name]
        ridge_provider = _make_streaming_group_provider(
            group_name=g_name,
            whitebox=wb_arr,
            anon_array=anon_arr_opt,
            anon_cube=anon_cube,
            cube_date_indices=c_di,
            cube_stock_indices=c_si,
            signal_mask=unified_signal_mask,
            chunk_days=base_ridge_cfg.chunk_days,
        )
        mlp_provider = (
            ridge_provider
            if base_mlp_cfg.chunk_days == base_ridge_cfg.chunk_days
            else _make_streaming_group_provider(
                group_name=g_name,
                whitebox=wb_arr,
                anon_array=anon_arr_opt,
                anon_cube=anon_cube,
                cube_date_indices=c_di,
                cube_stock_indices=c_si,
                signal_mask=unified_signal_mask,
                chunk_days=base_mlp_cfg.chunk_days,
            )
        )
        for tgt in targets:
            tgt_mat = np.asarray(labels[tgt], dtype=np.float64)
            for m_name in models:
                unit_idx += 1
                cell_id = f"{g_name}__{tgt}__{m_name}"
                unit_device = "cpu" if m_name == "ridge" else eff_device
                unit_t0 = time.perf_counter()
                _LOGGER.info(
                    "[R-Exp2 %d/%d] start unit=%s device=%s",
                    unit_idx,
                    total_units,
                    cell_id,
                    unit_device,
                )
                unit_peak_vram_mb = 0.0
                unit_val_rank_ic = float("nan")
                if m_name == "ridge":
                    r_cfg = StreamingRidgeConfig(
                        alphas=base_ridge_cfg.alphas,
                        fit_intercept=base_ridge_cfg.fit_intercept,
                        target_transform=base_ridge_cfg.target_transform,
                        target_clip=base_ridge_cfg.target_clip,
                        target_eps=base_ridge_cfg.target_eps,
                        standardize_features=base_ridge_cfg.standardize_features,
                        min_names_per_day=base_ridge_cfg.min_names_per_day,
                        chunk_days=base_ridge_cfg.chunk_days,
                        condition_number_threshold=base_ridge_cfg.condition_number_threshold,
                        residual_tol=base_ridge_cfg.residual_tol,
                        selection_metric=base_ridge_cfg.selection_metric,
                        memory_budget_mb=base_ridge_cfg.memory_budget_mb,
                        non_finite_fill=base_ridge_cfg.non_finite_fill,
                        feature_group=g_name,
                        target_label=tgt,
                        data_fingerprint=data_fingerprint,
                        random_seed=base_ridge_cfg.random_seed,
                    )
                    seeds_used.add(r_cfg.random_seed)
                    res = fit_predict_streaming_ridge(
                        ridge_provider,
                        tgt_mat,
                        date_strs,
                        split,
                        config=r_cfg,
                        feature_names=g_feat_names,
                        compute_train_metrics=False,
                    )
                    test_pred = res.test_predictions
                    unit_val_rank_ic = float(res.val_metrics.get("ic_mean", float("nan")))
                    cell_rec: dict[str, Any] = {
                        "cell_id": cell_id,
                        "feature_group": g_name,
                        "target_label": tgt,
                        "model": "ridge",
                        "best_alpha": res.best_alpha,
                        "solver_used": res.solver_used,
                        "condition_number": res.condition_number,
                        "val_metrics": res.val_metrics,
                        "test_metrics": res.test_metrics,
                        "seed_report": None,
                        "seed_dispersion": None,
                        "natural_coverage": natural_coverage_report[g_name],
                        "unified_coverage": unified_coverage_report,
                    }
                    del res
                elif m_name == "mlp":
                    m_cfg = ResidualMLPConfig(
                        seeds=base_mlp_cfg.seeds,
                        hidden_dim=base_mlp_cfg.hidden_dim,
                        n_blocks=base_mlp_cfg.n_blocks,
                        dropout=base_mlp_cfg.dropout,
                        lr=base_mlp_cfg.lr,
                        weight_decay=base_mlp_cfg.weight_decay,
                        epochs=base_mlp_cfg.epochs,
                        patience=base_mlp_cfg.patience,
                        batch_days=base_mlp_cfg.batch_days,
                        chunk_days=base_mlp_cfg.chunk_days,
                        min_names_per_day=base_mlp_cfg.min_names_per_day,
                        ic_eps=base_mlp_cfg.ic_eps,
                        grad_clip_norm=base_mlp_cfg.grad_clip_norm,
                        standardize_features=base_mlp_cfg.standardize_features,
                        target_transform=base_mlp_cfg.target_transform,
                        target_clip=base_mlp_cfg.target_clip,
                        target_eps=base_mlp_cfg.target_eps,
                        device=base_mlp_cfg.device,
                        deterministic=base_mlp_cfg.deterministic,
                        checkpoint_metric=base_mlp_cfg.checkpoint_metric,
                        ensemble_method=base_mlp_cfg.ensemble_method,
                        ensemble_zscore_clip=base_mlp_cfg.ensemble_zscore_clip,
                        non_finite_fill=base_mlp_cfg.non_finite_fill,
                        feature_group=g_name,
                        target_label=tgt,
                        data_fingerprint=data_fingerprint,
                        hyperparam_grid=base_mlp_cfg.hyperparam_grid,
                        memory_budget_mb=base_mlp_cfg.memory_budget_mb,
                        max_vram_mb=base_mlp_cfg.max_vram_mb,
                    )
                    seeds_used.update(m_cfg.seeds)
                    m_res = fit_predict_residual_mlp_ensemble(
                        mlp_provider,
                        tgt_mat,
                        date_strs,
                        split,
                        config=m_cfg,
                        feature_names=g_feat_names,
                    )
                    test_pred = m_res.ensemble_test_predictions
                    unit_peak_vram_mb = float(m_res.metadata.peak_vram_mb)
                    overall_peak_vram_mb = max(overall_peak_vram_mb, unit_peak_vram_mb)
                    unit_val_rank_ic = float(
                        m_res.ensemble_val_metrics.get("ic_mean", float("nan"))
                    )
                    cell_rec = {
                        "cell_id": cell_id,
                        "feature_group": g_name,
                        "target_label": tgt,
                        "model": "mlp",
                        "selected_hyperparams": m_res.selected_hyperparams,
                        "val_metrics": m_res.ensemble_val_metrics,
                        "test_metrics": m_res.ensemble_test_metrics,
                        "seed_report": m_res.report_rows(),
                        "seed_dispersion": {
                            "val": m_res.val_seed_dispersion,
                            "test": m_res.test_seed_dispersion,
                        },
                        "natural_coverage": natural_coverage_report[g_name],
                        "unified_coverage": unified_coverage_report,
                    }
                    del m_res
                else:
                    raise ConfigError(f"不支持的模型 {m_name!r}，期望 'ridge' 或 'mlp'")

                # 严格通过 SignalBridge(..., input_signal_alignment="T_close") 投影至 barra_panel，绝不二次移位
                if barra_panel is not None:
                    test_dates = [date_strs[int(i)] for i in split.test_indices]
                    proj, audit = SignalBridge.project(
                        scores_src=test_pred,
                        source_dates=test_dates,
                        source_symbols=symbols,
                        target_panel=barra_panel,
                        input_signal_alignment="T_close",
                        source_dataset=f"anon400_exp2:{cell_id}",
                        min_symbol_match_ratio=0.50,
                    )
                    projected_signals[cell_id] = proj
                    bridge_audits[cell_id] = audit.to_dict()
                    cell_rec["bridge_audit"] = audit.to_dict()

                cells.append(cell_rec)
                del test_pred
                gc.collect()
                if m_name == "mlp":
                    _release_cuda_cache(eff_device)
                _LOGGER.info(
                    "[R-Exp2 %d/%d] done unit=%s elapsed=%.2fs peak_vram_mb=%.1f rss_mb=%.1f val_rank_ic=%.5f",
                    unit_idx,
                    total_units,
                    cell_id,
                    time.perf_counter() - unit_t0,
                    unit_peak_vram_mb,
                    peak_rss_mb(),
                    unit_val_rank_ic,
                )
            del tgt_mat
        if anon_cube is not None:
            _release_cube_mmap_pages(anon_cube, drop_os_cache=True)
        del ridge_provider, mlp_provider
        gc.collect()

    subtasks: dict[str, SubtaskOutcome] = {
        "signal_evaluation": SubtaskOutcome(
            name="signal_evaluation",
            status="completed",
            metrics={
                "n_cells": len(cells),
                "natural_coverage": natural_coverage_report,
                "unified_coverage": unified_coverage_report,
            },
        )
    }

    portfolio_results: dict[str, Any] = {}
    if not portfolio_ready:
        subtasks["portfolio_evaluation"] = SubtaskOutcome(
            name="portfolio_evaluation",
            status="paused_insufficient_data",
            reason="缺少真实指数基准或权重数据，已完整保留信号侧评估指标并暂停组合判定",
            restart_conditions=(
                "提供完整对齐的 Barra 执行面板、真实指数日收益 (bench_c2c) 及所需真实成分权重",
            ),
            missing_data={"missing_requirements": missing_portfolio_reqs},
        )
    else:
        assert barra_panel is not None
        assert resolved_bench is not None
        bt_cfg = StockBacktestConfig(
            capital=CapitalConfig(init_cash=1e7),
            execution=StockExecutionConfig(entry_window="vwap_open_30m", reserve_cash=1.0),
        )
        fees = StockFeesConfig()
        # 仅在测试段切片上统一回测，保证跨单元使用相同有效窗口
        test_date_set = {date_strs[int(i)] for i in split.test_indices}
        bt_rows = np.array(
            [i for i, d in enumerate(barra_panel.dates) if str(d)[:10] in test_date_set],
            dtype=np.int64,
        )
        if bt_rows.size < 3:
            subtasks["portfolio_evaluation"] = SubtaskOutcome(
                name="portfolio_evaluation",
                status="unestimable",
                reason=f"Barra 面板与测试日历重叠天数 ({bt_rows.size}) 不足 3 日",
            )
        else:
            bt_panel = _slice_panel_rows(barra_panel, int(bt_rows[0]), int(bt_rows[-1]) + 1)
            bench_slice = resolved_bench[int(bt_rows[0]) : int(bt_rows[-1]) + 1]
            # 确认全部单元共享同一统计起点
            raw_bts: dict[str, Any] = {}
            common_stat_start = 0
            for cell in cells:
                cid = cell["cell_id"]
                proj_full = projected_signals[cid]
                proj_sub = proj_full[int(bt_rows[0]) : int(bt_rows[-1]) + 1]
                w = build_stocks_portfolio_weights(
                    scores=np.asfortranarray(proj_sub, dtype=np.float64),
                    returns=np.zeros(bt_panel.shape, dtype=np.float64),
                    mask=np.asfortranarray(bt_panel.mask, dtype=bool),
                    cfg=StockPortfolioConfig(
                        mode="quantile",
                        top_quantile=top_quantile,
                        max_single_weight=min(
                            0.20, max(0.05, 2.0 / max(bt_panel.N * top_quantile, 1.0))
                        ),
                        max_gross_leverage=1.0,
                        rebalance_buffer=0.0,
                    ),
                )
                bt_res = run_stock_backtest_pipeline(
                    panel=bt_panel,
                    weights=w,
                    config=bt_cfg,
                    fees=fees,
                    benchmark_returns=None,
                    benchmark_mode="absolute",
                )
                raw_bts[cid] = bt_res
                common_stat_start = max(common_stat_start, int(bt_res.metrics.get("stat_start", 0)))

            while common_stat_start < bt_panel.T and not math.isfinite(
                float(bench_slice[common_stat_start])
            ):
                common_stat_start += 1

            if common_stat_start >= bt_panel.T or not np.all(
                np.isfinite(bench_slice[common_stat_start:])
            ):
                subtasks["portfolio_evaluation"] = SubtaskOutcome(
                    name="portfolio_evaluation",
                    status="paused_insufficient_data",
                    reason="共同测试统计窗口内基准收益存在缺失断档，禁止零填充",
                    restart_conditions=("补齐测试统计窗口内连续无缺口的真实指数收盘收益",),
                    missing_data={
                        "benchmark_gap_window": [str(bt_panel.dates[0]), str(bt_panel.dates[-1])]
                    },
                )
            else:
                for cell in cells:
                    cid = cell["cell_id"]
                    bt_res = raw_bts[cid]
                    ex = calc_active_performance_metrics(
                        bt_res.returns, bench_slice, bt_res.dates, stat_start=common_stat_start
                    )
                    p_metrics = {
                        **ex,
                        "annual_turnover": float(bt_res.metrics.get("annual_turnover", 0.0)),
                        "daily_turnover_mean": float(
                            bt_res.metrics.get("daily_turnover_mean", 0.0)
                        ),
                        "total_fee": float(np.sum(bt_res.fee[common_stat_start:])),
                        "total_tax": float(np.sum(bt_res.extras["tax"][common_stat_start:])),
                        "total_slippage": float(np.sum(bt_res.slippage[common_stat_start:])),
                        "blocked_orders_sum": int(
                            np.sum(bt_res.extras.get("blocked_orders", 0)[common_stat_start:])
                        ),
                    }
                    portfolio_results[cid] = p_metrics
                    cell["portfolio_metrics"] = p_metrics

                subtasks["portfolio_evaluation"] = SubtaskOutcome(
                    name="portfolio_evaluation",
                    status="completed",
                    metrics={
                        "portfolio_mode": "quantile_top20_ex_ante",
                        "top_quantile": float(top_quantile),
                        "barra_qp_constituent_status": "paused_with_exp3b_monthly_weights_only",
                        "barra_qp_constituent_note": (
                            "Barra QP 指数增强组合因仅存在月度指数成分权重快照而随 R-Exp3b 一并暂停；"
                            "本处组合评价为事前 Top-20% 分位组合（Rust StockLedger + 真实 bench_c2c）"
                        ),
                        "common_window_start": str(bt_panel.dates[common_stat_start])[:10],
                        "common_window_end": str(bt_panel.dates[-1])[:10],
                        "common_n_days": int(bt_panel.T - common_stat_start),
                    },
                )

    exit_status = _aggregate_exit_status(subtasks)
    result_path = out_path / "exp2_result.json"
    manifest_path = out_path / "manifest.json"
    payload = _sanitize_json(
        {
            "experiment": "exp2",
            "exit_status": exit_status,
            "research_notices": dict(RESEARCH_BOUNDARY_NOTICES),
            "whitebox_pool": whitebox_meta,
            "natural_coverage": natural_coverage_report,
            "unified_coverage": unified_coverage_report,
            "cells": cells,
            "bridge_audits": bridge_audits,
            "portfolio_results": portfolio_results,
            "subtasks": {k: v.to_dict() for k, v in subtasks.items()},
        }
    )
    write_json_atomic(result_path, payload, indent=2)

    manifest = Anon400RunManifest(
        experiment="exp2",
        code_version=_get_git_sha(),
        data_fingerprint=data_fingerprint,
        calendar={
            "start": date_strs[0],
            "end": date_strs[-1],
            "n_days": len(date_strs),
            "train": [
                date_strs[int(split.train_indices[0])],
                date_strs[int(split.train_indices[-1])],
            ],
            "val": [date_strs[int(split.val_indices[0])], date_strs[int(split.val_indices[-1])]],
            "test": [date_strs[int(split.test_indices[0])], date_strs[int(split.test_indices[-1])]],
            "purge_days": split.purge_days,
        },
        seeds=tuple(sorted(seeds_used)),
        params={
            "feature_groups": list(feature_groups),
            "targets": list(targets),
            "models": list(models),
            "min_feature_coverage": float(min_feature_coverage),
            "bridge_alignment": "T_close",
            "whitebox_pool": whitebox_meta,
        },
        actual_device=eff_device,
        peak_ram_mb=peak_rss_mb(),
        peak_vram_mb=max(overall_peak_vram_mb, _peak_vram_mb(eff_device)),
        exit_status=exit_status,
        subtasks={k: v.to_manifest_entry() for k, v in subtasks.items()},
        wrote_formal_registry=False,
        artifacts={
            "result_json": str(result_path),
            "manifest_json": str(manifest_path),
        },
    )
    write_json_atomic(manifest_path, manifest.to_dict(), indent=2)
    return {**payload, "manifest": manifest.to_dict(), "manifest_path": str(manifest_path)}


# ---------------------------------------------------------------------------
# R-Exp3: 真实指数 (3a)、五阶摩擦与 2024-01..02 危机归因 (3b)、容量模拟 (3c)
# ---------------------------------------------------------------------------


def _load_real_index_closes_from_parquet(
    index_bar_path: Path,
    target_dates: Sequence[str],
    index_ids: Sequence[str] = OFFICIAL_INDEX_IDS,
) -> tuple[dict[str, np.ndarray], list[str], dict[str, str]]:
    if not index_bar_path.is_file():
        return {}, [f"index_bar_parquet_missing:{index_bar_path}"], {}
    df = pl.read_parquet(index_bar_path)
    required_cols = {"order_book_id", "trading_date", "close"}
    if not required_cols.issubset(set(df.columns)):
        return {}, [f"index_bar_missing_columns:{sorted(required_cols - set(df.columns))}"], {}

    out: dict[str, np.ndarray] = {}
    missing: list[str] = []
    max_dates: dict[str, str] = {}
    for idx_id in index_ids:
        sub = df.filter(pl.col("order_book_id") == idx_id).sort("trading_date")
        if sub.is_empty():
            missing.append(f"missing_index_series:{idx_id}")
            continue
        close_map: dict[str, float] = {}
        for td, close_v in sub.select(["trading_date", "close"]).iter_rows():
            iso = str(td)[:10]
            if len(iso) == 8 and iso.isdigit():
                iso = f"{iso[:4]}-{iso[4:6]}-{iso[6:8]}"
            close_map[iso] = float(close_v) if close_v is not None else float("nan")
        if close_map:
            max_dates[idx_id] = max(close_map.keys())
        vec = np.array([close_map.get(d, float("nan")) for d in target_dates], dtype=np.float64)
        out[idx_id] = vec
    return out, missing, max_dates


def _summarize_index_return_slice(
    rets: np.ndarray,
    dates: Sequence[str],
) -> dict[str, Any]:
    fin = np.flatnonzero(np.isfinite(rets))
    if fin.size == 0:
        return {
            "valid_return_days": 0,
            "start_date": None,
            "end_date": None,
            "total_return": None,
            "annualized_return": None,
            "annualized_vol": None,
        }
    vals = rets[fin]
    total_ret = float(np.prod(1.0 + vals) - 1.0)
    ann_ret = float(252.0 * np.mean(vals))
    ann_vol = float(math.sqrt(252.0) * np.std(vals, ddof=1)) if vals.size > 1 else 0.0
    return {
        "valid_return_days": int(fin.size),
        "start_date": str(dates[int(fin[0])])[:10],
        "end_date": str(dates[int(fin[-1])])[:10],
        "total_return": total_ret,
        "annualized_return": ann_ret,
        "annualized_vol": ann_vol,
    }


def _simulate_capacity_cell(
    *,
    panel: Panel,
    target_weights: np.ndarray,
    morning_30m_amount: np.ndarray,
    bench_rets: np.ndarray,
    fees: StockFeesConfig,
    aum: float,
    participation_rate: float,
    lookback_days: int = 5,
) -> dict[str, Any]:
    """因果容量模拟：仅用 <= T 历史早盘成交额预算，T+1 实际早盘成交额作为事后成交上限并反馈账本。"""
    t_len, n_stocks = panel.shape
    exec_p = np.asfortranarray(panel.get_any_field("vwap_open_30m_adj"), dtype=np.float64)
    close_p = np.asfortranarray(
        panel.get_any_field("close_hfq")
        if panel.has_any_field("close_hfq")
        else panel.get_any_field("close_adj"),
        dtype=np.float64,
    )
    can_buy = (
        np.asfortranarray(panel.get_any_field("can_buy_mask") > 0.5, dtype=bool)
        if panel.has_any_field("can_buy_mask")
        else np.ones((t_len, n_stocks), dtype=bool, order="F")
    )
    can_sell = (
        np.asfortranarray(panel.get_any_field("can_sell_mask") > 0.5, dtype=bool)
        if panel.has_any_field("can_sell_mask")
        else np.ones((t_len, n_stocks), dtype=bool, order="F")
    )
    is_susp = (
        np.asfortranarray(panel.get_any_field("is_suspended") > 0.5, dtype=bool)
        if panel.has_any_field("is_suspended")
        else np.zeros((t_len, n_stocks), dtype=bool, order="F")
    )

    ledger = factorlib_core.StockLedger(
        close_p[0],
        exec_p[0],
        is_susp[0],
        init_cash=float(aum),
        lot_size=100,
        t_plus_one=True,
        allow_short=False,
        commission_rate=float(fees.commission_rate),
        min_commission=float(fees.min_commission),
        stamp_duty_rate=float(fees.stamp_duty_rate),
        transfer_fee_rate=float(fees.transfer_fee_rate),
        slip_ticks=float(fees.slip_ticks),
        tick_size=float(fees.tick_size),
        slip_bps=float(fees.slip_bps),
        flat_fee_rate=float(fees.effective_flat_fee_rate),
    )

    requested_notional = 0.0
    filled_notional = 0.0
    clipped_orders = 0

    for t in range(t_len - 1):
        cur_w = np.asarray(ledger.actual_weights, dtype=np.float64)
        cur_eq = float(ledger.equity)
        raw_target = np.asarray(target_weights[t], dtype=np.float64)

        # 1) 事前预算：仅使用截至 T 日的历史早盘 30m 成交额均值
        lb_start = max(0, t - lookback_days + 1)
        hist_amt = np.nanmean(morning_30m_amount[lb_start : t + 1], axis=0)
        hist_cap_w = np.where(
            np.isfinite(hist_amt) & (hist_amt > 0.0),
            (participation_rate * hist_amt) / max(cur_eq, 1.0),
            0.0,
        )
        planned_delta = np.clip(raw_target - cur_w, -hist_cap_w, hist_cap_w)

        # 2) T+1 事后实际早盘 30m 成交额上限约束
        realized_amt = morning_30m_amount[t + 1]
        realized_cap_w = np.where(
            np.isfinite(realized_amt) & (realized_amt > 0.0),
            (participation_rate * realized_amt) / max(cur_eq, 1.0),
            0.0,
        )
        exec_delta = np.clip(planned_delta, -realized_cap_w, realized_cap_w)

        req_abs = np.abs(raw_target - cur_w) * cur_eq
        fill_abs = np.abs(exec_delta) * cur_eq
        requested_notional += float(np.sum(req_abs))
        filled_notional += float(np.sum(fill_abs))
        clipped_orders += int(np.sum((req_abs > 1e-6) & (fill_abs + 1e-6 < req_abs)))

        exec_target = np.clip(cur_w + exec_delta, 0.0, 1.0)
        w_sum = float(np.sum(exec_target))
        if w_sum > 1.0:
            exec_target = exec_target / w_sum

        ledger.step(
            exec_target,
            exec_p[t + 1],
            close_p[t + 1],
            can_buy[t + 1],
            can_sell[t + 1],
            is_susp[t + 1],
        )

    raw_res = ledger.finalize(benchmark_returns=None)
    rets = np.asarray(raw_res["returns"], dtype=np.float64)
    stat_start = int(raw_res["metrics"].get("stat_start", 0))
    eff_start = stat_start
    while eff_start < t_len and not math.isfinite(float(bench_rets[eff_start])):
        eff_start += 1
    if eff_start < t_len and np.all(np.isfinite(bench_rets[eff_start:])):
        active = calc_active_performance_metrics(
            rets, bench_rets, panel.dates, stat_start=eff_start
        )
    else:
        active = {"information_ratio": float("nan"), "annualized_active_return": float("nan")}

    fill_rate = float(filled_notional / requested_notional) if requested_notional > 1e-12 else 1.0
    return {
        "aum": float(aum),
        "participation_rate": float(participation_rate),
        "fill_rate": fill_rate,
        "clipped_orders": clipped_orders,
        "blocked_orders_sum": int(np.sum(raw_res["blocked_orders"])),
        "net_ir": active.get("information_ratio"),
        "annualized_active_return": active.get("annualized_active_return"),
        "impact_model_disclaimer": "无冲击成本标定证据，本表为显式参与率截断情景假设，不构成确定性容量上限",
    }


def _find_morning_30m_amount(
    barra_panel: Panel | None,
    explicit_amount: np.ndarray | None,
) -> tuple[np.ndarray | None, str | None]:
    if explicit_amount is not None:
        arr = np.asarray(explicit_amount, dtype=np.float64)
        if np.any(np.isfinite(arr) & (arr > 0.0)):
            return arr, "explicit_argument"
        return None, None
    if barra_panel is None:
        return None, None
    for fld in MORNING_30M_AMOUNT_FIELDS:
        if barra_panel.has_any_field(fld):
            arr = np.asarray(barra_panel.get_any_field(fld), dtype=np.float64)
            if np.any(np.isfinite(arr) & (arr > 0.0)):
                return arr, f"barra_panel:{fld}"
    return None, None


def run_anon400_exp3(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR / "exp3",
    barra_panel: Panel | None = None,
    signal_matrix: np.ndarray | None = None,
    index_closes: Mapping[str, np.ndarray] | None = None,
    index_bar_path: str | Path | None = None,
    constituent_weights: Mapping[str, np.ndarray] | None = None,
    risk_store: BarraRiskModelStore | None = None,
    morning_30m_amount: np.ndarray | None = None,
    participation_rates: Sequence[float] = CAPACITY_PARTICIPATION_RATES,
    aum_levels: Sequence[float] = CAPACITY_AUM_LEVELS,
    crisis_window: tuple[str, str] = ("2024-01-01", "2024-02-29"),
    data_fingerprint: str = "unspecified",
    synthetic: bool = False,
    synthetic_include_morning_30m_amount: bool = False,
    synthetic_include_constituent_weights: bool = True,
) -> dict[str, Any]:
    """运行 R-Exp3：3a 真实指数收益、3b 五阶摩擦阶梯与危机归因、3c 容量模拟。"""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if synthetic:
        ws = build_synthetic_anon400_workspace(
            include_morning_30m_amount=synthetic_include_morning_30m_amount,
            include_constituent_weights=synthetic_include_constituent_weights,
        )
        barra_panel = ws.barra_panel if barra_panel is None else barra_panel
        signal_matrix = (
            np.asarray(ws.anon_cube[2], dtype=np.float64)
            if signal_matrix is None
            else signal_matrix
        )
        index_closes = ws.index_closes if index_closes is None else index_closes
        constituent_weights = (
            ws.constituent_weights if constituent_weights is None else constituent_weights
        )
        risk_store = ws.risk_store if risk_store is None else risk_store
        data_fingerprint = (
            ws.data_fingerprint if data_fingerprint == "unspecified" else data_fingerprint
        )

    if barra_panel is None:
        raise ConfigError("R-Exp3 需要提供 barra_panel（或传入 synthetic=True）")

    date_strs = [str(d)[:10] for d in barra_panel.dates]
    validate_trading_dates(date_strs)
    t_len, n_stocks = barra_panel.shape
    subtasks: dict[str, SubtaskOutcome] = {}

    # ---- 3a: 真实指数收益（000905.XSHG 与 000852.XSHG，绝不零填充缺口；尾部对齐截断至共同日历）----
    resolved_closes: dict[str, np.ndarray] = {}
    missing_3a: list[str] = []
    index_bar_max_dates: dict[str, str] = {}
    if index_closes is not None:
        for idx_id in OFFICIAL_INDEX_IDS:
            if idx_id not in index_closes:
                missing_3a.append(f"missing_index:{idx_id}")
            else:
                vec = np.asarray(index_closes[idx_id], dtype=np.float64)
                if vec.shape != (t_len,):
                    raise DataAlignmentError(
                        f"{idx_id} 指数收盘序列形状 {vec.shape} 与面板交易日数 ({t_len},) 不一致"
                    )
                resolved_closes[idx_id] = vec
                good_pos = np.flatnonzero(np.isfinite(vec) & (vec > 0.0))
                if good_pos.size > 0:
                    index_bar_max_dates[idx_id] = date_strs[int(good_pos[-1])]
    elif index_bar_path is not None:
        resolved_closes, missing_3a, index_bar_max_dates = _load_real_index_closes_from_parquet(
            Path(index_bar_path), date_strs, OFFICIAL_INDEX_IDS
        )
    else:
        missing_3a.append("index_closes_and_index_bar_path_both_absent")

    index_daily_returns: dict[str, np.ndarray] = {}
    index_summary: dict[str, Any] = {}
    gap_details: dict[str, list[str]] = {}
    trailing_unaligned_by_index: dict[str, list[str]] = {}
    common_end_idx = t_len - 1

    if not missing_3a:
        last_valid_per_idx: dict[str, int] = {}
        for idx_id in OFFICIAL_INDEX_IDS:
            prices = resolved_closes[idx_id]
            good_mask = np.isfinite(prices) & (prices > 0.0)
            good_pos = np.flatnonzero(good_mask)
            if good_pos.size == 0:
                gap_details[idx_id] = date_strs[:10]
                last_valid_per_idx[idx_id] = -1
                continue
            last_valid = int(good_pos[-1])
            last_valid_per_idx[idx_id] = last_valid
            max_pub = index_bar_max_dates.get(idx_id)
            if max_pub is not None:
                # 仅 date > index_bar_max_dates[idx_id] 的面板尾部记为未对齐尾部；
                # 落在指数源已发布日历内 (date <= max_pub) 的任何非有限/非正收盘均视为真实缺口！
                in_pub_bad = [
                    date_strs[i]
                    for i in range(t_len)
                    if date_strs[i] <= max_pub and not good_mask[i]
                ]
                if in_pub_bad:
                    gap_details[idx_id] = in_pub_bad[:10]
                trailing = [date_strs[i] for i in range(t_len) if date_strs[i] > max_pub]
            else:
                internal_bad = np.flatnonzero(~good_mask[: last_valid + 1])
                if internal_bad.size > 0:
                    gap_details[idx_id] = [date_strs[int(i)] for i in internal_bad[:10]]
                trailing = [date_strs[i] for i in range(last_valid + 1, t_len)]
            if trailing:
                trailing_unaligned_by_index[idx_id] = trailing

        if not gap_details:
            common_end_idx = min(last_valid_per_idx.values())
            for idx_id in OFFICIAL_INDEX_IDS:
                prices = resolved_closes[idx_id]
                common_bad = np.flatnonzero(
                    ~(
                        np.isfinite(prices[: common_end_idx + 1])
                        & (prices[: common_end_idx + 1] > 0.0)
                    )
                )
                if common_bad.size > 0:
                    gap_details[idx_id] = [date_strs[int(i)] for i in common_bad[:10]]

        for idx_id in OFFICIAL_INDEX_IDS:
            prices = resolved_closes[idx_id]
            eff_len = max(0, min(common_end_idx + 1, t_len))
            rets = np.full(t_len, np.nan, dtype=np.float64)
            if eff_len > 0:
                _, rets_sub = benchmark_returns(prices[:eff_len])
                rets[:eff_len] = rets_sub
            index_daily_returns[idx_id] = rets
            stats_full = _summarize_index_return_slice(rets[:eff_len], date_strs[:eff_len])
            bad_all = np.flatnonzero(~np.isfinite(prices) | (prices <= 0.0))
            internal_cnt = len(gap_details.get(idx_id, []))
            trailing_cnt = len(trailing_unaligned_by_index.get(idx_id, []))
            index_summary[idx_id] = {
                **stats_full,
                "missing_close_days": int(bad_all.size),
                "internal_gap_days": int(internal_cnt),
                "trailing_unaligned_days": int(trailing_cnt),
                "index_bar_max_date": index_bar_max_dates.get(idx_id),
            }

    trailing_unaligned_dates = (
        date_strs[common_end_idx + 1 :]
        if (not missing_3a and not gap_details and common_end_idx < t_len - 1)
        else []
    )

    if missing_3a or gap_details:
        subtasks["3a_real_index_returns"] = SubtaskOutcome(
            name="3a_real_index_returns",
            status="paused_insufficient_data",
            reason="真实指数收盘数据缺失或存在内部断档（严禁零填充缺口）",
            restart_conditions=(
                "提供 000905.XSHG 与 000852.XSHG 在共同可用交易日历上无内部缺口的真实日收盘价",
            ),
            missing_data={
                "missing": missing_3a,
                "gap_dates_sample": gap_details,
                "trailing_unaligned_dates": trailing_unaligned_by_index,
            },
            metrics=index_summary,
        )
    else:
        common_slice = slice(0, common_end_idx + 1)
        common_valid = np.ones(common_end_idx + 1, dtype=bool)
        for idx_id in OFFICIAL_INDEX_IDS:
            common_valid &= np.isfinite(index_daily_returns[idx_id][common_slice])
        valid_pos = np.flatnonzero(common_valid)

        # 同时报告 anon400 子窗口 (2017-01-03..2024-12-31) 的真实指数收益统计
        sub_start, sub_end = ANON400_SUBWINDOW
        anon_rows = [i for i in range(common_end_idx + 1) if sub_start <= date_strs[i] <= sub_end]
        anon_subwindow_report: dict[str, Any] | None = None
        if anon_rows:
            a_arr = np.asarray(anon_rows, dtype=np.int64)
            a_dates = [date_strs[int(i)] for i in a_arr]
            anon_subwindow_report = {
                "requested_window": [sub_start, sub_end],
                "start_date": a_dates[0],
                "end_date": a_dates[-1],
                "n_calendar_days": len(a_dates),
                "indices": {
                    idx_id: _summarize_index_return_slice(
                        index_daily_returns[idx_id][a_arr], a_dates
                    )
                    for idx_id in OFFICIAL_INDEX_IDS
                },
            }

        subtasks["3a_real_index_returns"] = SubtaskOutcome(
            name="3a_real_index_returns",
            status="completed" if valid_pos.size >= 2 else "unestimable",
            reason=None if valid_pos.size >= 2 else "两条指数共同有效收益天数不足 2 日",
            metrics={
                "indices": index_summary,
                "common_window": {
                    "close_start_date": date_strs[0] if common_end_idx >= 0 else None,
                    "close_end_date": date_strs[common_end_idx] if common_end_idx >= 0 else None,
                    "start_date": date_strs[int(valid_pos[0])] if valid_pos.size > 0 else None,
                    "end_date": date_strs[int(valid_pos[-1])] if valid_pos.size > 0 else None,
                    "n_days": int(valid_pos.size),
                },
                "trailing_unaligned_dates": list(trailing_unaligned_dates),
                "trailing_unaligned_by_index": trailing_unaligned_by_index,
                "index_bar_max_dates": index_bar_max_dates,
                "anon400_subwindow": anon_subwindow_report,
            },
        )

    # ---- 3b: 五阶摩擦阶梯 + 2024-01..02 危机归因 ----
    missing_3b: list[str] = []
    if signal_matrix is None:
        missing_3b.append("signal_matrix")
    if subtasks["3a_real_index_returns"].status != "completed":
        missing_3b.append("3a_real_index_returns_incomplete")
    if risk_store is None:
        missing_3b.append("barra_risk_store")
    if not constituent_weights:
        missing_3b.append("real_constituent_weights_for_000905_and_000852")
    else:
        for idx_id in OFFICIAL_INDEX_IDS:
            if idx_id not in constituent_weights:
                missing_3b.append(f"missing_constituent_weights:{idx_id}")
            else:
                cw = np.asarray(constituent_weights[idx_id], dtype=np.float64)
                if cw.shape != (t_len, n_stocks):
                    missing_3b.append(f"shape_mismatch_constituent_weights:{idx_id}")
                elif (
                    not np.all(np.isfinite(cw))
                    or np.any(cw < 0.0)
                    or np.any(np.sum(cw, axis=1) <= 1e-9)
                ):
                    missing_3b.append(f"invalid_or_incomplete_daily_weights:{idx_id}")

    ladder_outputs: dict[str, Any] = {}
    crisis_outputs: dict[str, Any] = {}
    step5_weights_for_capacity: np.ndarray | None = None
    step5_bench_for_capacity: np.ndarray | None = None

    if missing_3b:
        subtasks["3b_friction_and_crisis"] = SubtaskOutcome(
            name="3b_friction_and_crisis",
            status="paused_insufficient_data",
            reason="缺少逐日真实指数成分权重、风险库或完整指数收益；严禁使用代理权重或等权回退",
            restart_conditions=(
                "补齐 000905.XSHG 与 000852.XSHG 的逐日真实历史成分权重、Barra 风险库与早盘执行价",
            ),
            missing_data={"missing_requirements": missing_3b},
        )
    else:
        assert signal_matrix is not None
        assert risk_store is not None
        assert constituent_weights is not None
        zero_fees = StockFeesConfig(
            commission_rate=0.0,
            min_commission=0.0,
            stamp_duty_rate=0.0,
            transfer_fee_rate=0.0,
            slip_ticks=0.0,
            slip_bps=0.0,
        )
        real_fees = StockFeesConfig()
        bt_cont_cfg = StockBacktestConfig(
            capital=CapitalConfig(init_cash=1e8),
            execution=StockExecutionConfig(
                entry_window="vwap_open_30m", t_plus_one=False, reserve_cash=1.0
            ),
        )
        bt_real_cfg = StockBacktestConfig(
            capital=CapitalConfig(init_cash=1e8),
            execution=StockExecutionConfig(
                entry_window="vwap_open_30m", t_plus_one=True, reserve_cash=1.0
            ),
        )
        eff_t_3b = common_end_idx + 1
        panel_3b = barra_panel if eff_t_3b == t_len else _slice_panel_rows(barra_panel, 0, eff_t_3b)
        signal_3b = signal_matrix[:eff_t_3b]
        dates_3b = date_strs[:eff_t_3b]
        aligned_fr = risk_store.align_factor_returns(panel_3b.dates.tolist())

        for idx_id in OFFICIAL_INDEX_IDS:
            b_rets = index_daily_returns[idx_id][:eff_t_3b]
            cw = np.asfortranarray(constituent_weights[idx_id][:eff_t_3b], dtype=np.float64)

            # Step 1: 连续权重无费用参考（仅信号分位，无风控/换手/整手/费用）
            w_step1 = build_stocks_portfolio_weights(
                scores=np.asfortranarray(signal_3b, dtype=np.float64),
                returns=np.zeros((eff_t_3b, n_stocks), dtype=np.float64),
                mask=np.asfortranarray(panel_3b.mask, dtype=bool),
                cfg=StockPortfolioConfig(
                    mode="quantile",
                    top_quantile=0.20,
                    max_single_weight=min(0.20, max(0.05, 2.0 / max(n_stocks * 0.20, 1.0))),
                    max_gross_leverage=1.0,
                    rebalance_buffer=0.0,
                ),
            )
            bt1 = run_stock_backtest_pipeline(
                panel=panel_3b,
                weights=w_step1,
                config=bt_cont_cfg,
                fees=zero_fees,
                benchmark_returns=None,
                benchmark_mode="absolute",
                respect_lot_size=False,
                block_suspended=False,
                block_limit=False,
            )

            # Step 2: 行业、风格与风险约束（放开换手上限，连续无费用）
            # 确保单票上限不低于最大真实成分权重，避免小截面合成池出现无解冲突
            eff_max_single = min(0.50, max(0.03, float(np.max(cw)) + 0.05))
            eff_max_active = min(0.25, max(0.015, 2.5 / max(n_stocks, 1)))
            opt_cfg2 = BarraOptimizerConfig(
                benchmark_weight_mode="constituent",
                max_daily_turnover=1.0,
                cash_buffer_max=0.05,
                max_single_weight=eff_max_single,
                max_active_weight=eff_max_active,
                style_deviation_default=0.50,
                industry_deviation=0.10,
                solver_priority=("CLARABEL", "MOSEK"),
                allow_slack_fallback=True,
            )
            opt2 = BarraPortfolioOptimizer(
                cfg=opt_cfg2, risk_store=risk_store, benchmark_weights=cw
            )
            bt2 = run_stock_closed_loop_backtest(
                panel=panel_3b,
                scores=signal_3b,
                optimizer=opt2,
                config=bt_cont_cfg,
                fees=zero_fees,
                benchmark_returns=None,
                factor_returns=aligned_fr,
                dates=dates_3b,
                benchmark_mode="absolute",
                respect_lot_size=False,
                block_suspended=False,
                block_limit=False,
            )

            # Step 3: 加入换手与现金约束（仍连续无费用）
            opt_cfg3 = BarraOptimizerConfig(
                benchmark_weight_mode="constituent",
                max_daily_turnover=0.15,
                cash_buffer_max=0.02,
                max_single_weight=eff_max_single,
                max_active_weight=eff_max_active,
                style_deviation_default=0.50,
                industry_deviation=0.10,
                solver_priority=("CLARABEL", "MOSEK"),
                allow_slack_fallback=True,
            )
            opt3 = BarraPortfolioOptimizer(
                cfg=opt_cfg3, risk_store=risk_store, benchmark_weights=cw
            )
            bt3 = run_stock_closed_loop_backtest(
                panel=panel_3b,
                scores=signal_3b,
                optimizer=opt3,
                config=bt_cont_cfg,
                fees=zero_fees,
                benchmark_returns=None,
                factor_returns=aligned_fr,
                dates=dates_3b,
                benchmark_mode="absolute",
                respect_lot_size=False,
                block_suspended=False,
                block_limit=False,
            )

            # Step 4: 加入整手 (100)、T+1 锁仓与停牌/涨跌停阻断（仍零费用）
            opt4 = BarraPortfolioOptimizer(
                cfg=opt_cfg3, risk_store=risk_store, benchmark_weights=cw
            )
            bt4 = run_stock_closed_loop_backtest(
                panel=panel_3b,
                scores=signal_3b,
                optimizer=opt4,
                config=bt_real_cfg,
                fees=zero_fees,
                benchmark_returns=None,
                factor_returns=aligned_fr,
                dates=dates_3b,
                benchmark_mode="absolute",
                respect_lot_size=True,
                block_suspended=True,
                block_limit=True,
            )

            # Step 5: 加入 A 股真实非对称费用与滑点（正式净绩效）
            opt5 = BarraPortfolioOptimizer(
                cfg=opt_cfg3, risk_store=risk_store, benchmark_weights=cw
            )
            bt5 = run_stock_closed_loop_backtest(
                panel=panel_3b,
                scores=signal_3b,
                optimizer=opt5,
                config=bt_real_cfg,
                fees=real_fees,
                benchmark_returns=None,
                factor_returns=aligned_fr,
                dates=dates_3b,
                benchmark_mode="absolute",
                respect_lot_size=True,
                block_suspended=True,
                block_limit=True,
            )
            if idx_id == "000852.XSHG":
                step5_weights_for_capacity = np.asarray(
                    bt5.extras["target_weights"], dtype=np.float64
                )
                step5_bench_for_capacity = b_rets

            bts = (
                ("step1_continuous_frictionless", bt1, False),
                ("step2_risk_industry_style", bt2, False),
                ("step3_turnover_and_cash", bt3, False),
                ("step4_lot_t1_blocking", bt4, False),
                ("step5_asymmetric_fees_slippage", bt5, True),
            )
            eff_start = max(int(bt.metrics.get("stat_start", 0)) for _, bt, _ in bts)
            while eff_start < eff_t_3b and not math.isfinite(float(b_rets[eff_start])):
                eff_start += 1

            step_rows: list[dict[str, Any]] = []
            prev_ir: float | None = None
            for s_name, bt_obj, is_formal_net in bts:
                ex = calc_active_performance_metrics(
                    bt_obj.returns, b_rets, bt_obj.dates, stat_start=eff_start
                )
                cur_ir = ex.get("information_ratio")
                cur_ir_f = (
                    float(cur_ir) if cur_ir is not None and math.isfinite(float(cur_ir)) else None
                )
                diag = bt_obj.extras.get("optimizer_diagnostics", {})
                step_rows.append(
                    {
                        "step": s_name,
                        "formal_net_performance": is_formal_net,
                        "n_active_days": int(ex["n_active_days"]),
                        "annualized_active_return": ex["annualized_active_return"],
                        "tracking_error": ex["tracking_error"],
                        "information_ratio": cur_ir_f,
                        "delta_ir_vs_prev": (
                            cur_ir_f - prev_ir
                            if (cur_ir_f is not None and prev_ir is not None)
                            else None
                        ),
                        "active_max_drawdown": ex["active_max_drawdown"],
                        "daily_turnover_mean": float(
                            bt_obj.metrics.get("daily_turnover_mean", 0.0)
                        ),
                        "blocked_orders_sum": int(np.sum(bt_obj.extras.get("blocked_orders", 0))),
                        "infeasible_days": int(diag.get("infeasible_days", 0))
                        if isinstance(diag, dict)
                        else 0,
                        "total_cost": float(
                            np.sum(bt_obj.fee[eff_start:])
                            + np.sum(bt_obj.extras["tax"][eff_start:])
                            + np.sum(bt_obj.slippage[eff_start:])
                        ),
                    }
                )
                prev_ir = cur_ir_f
            ladder_outputs[idx_id] = step_rows

            # 2024-01..02 危机窗口 Barra 归因
            c_start, c_end = crisis_window
            c_idx = [i for i, d in enumerate(dates_3b) if c_start <= d <= c_end]
            if len(c_idx) >= 2:
                attr = attribute_stock_backtest_result(
                    result=bt5,
                    benchmark_weights=cw,
                    barra_panel=panel_3b,
                    risk_store=risk_store,
                    benchmark_returns=b_rets,
                )
                c_arr = np.asarray(c_idx, dtype=np.int64)
                style_win = {
                    s_name: float(np.sum(attr.daily_style_contrib[s_name][c_arr]))
                    for s_name in attr.style_factors
                }
                crisis_outputs[idx_id] = {
                    "status": "completed",
                    "window": [c_start, c_end],
                    "n_days": len(c_idx),
                    "total_active_return": float(np.sum(attr.daily_active_return[c_arr])),
                    "country_contrib": float(np.sum(attr.daily_country_contrib[c_arr])),
                    "style_contrib_total": float(sum(style_win.values())),
                    "style_contrib": style_win,
                    "industry_contrib": float(np.sum(attr.daily_industry_contrib[c_arr])),
                    "specific_contrib": float(np.sum(attr.daily_specific_alpha[c_arr])),
                    "cost_drag": float(np.sum(attr.daily_cost_drag[c_arr])),
                    "timing_gap": float(np.sum(attr.daily_trading_timing_gap[c_arr])),
                    "residual_error": float(np.sum(attr.daily_residual[c_arr])),
                }
            else:
                crisis_outputs[idx_id] = {
                    "status": "unestimable",
                    "window": [c_start, c_end],
                    "reason": f"面板与危机窗口 [{c_start}, {c_end}] 重叠天数 ({len(c_idx)}) 不足 2 日",
                }

        subtasks["3b_friction_and_crisis"] = SubtaskOutcome(
            name="3b_friction_and_crisis",
            status="completed",
            metrics={"friction_ladder": ladder_outputs, "crisis_attribution": crisis_outputs},
        )

    # ---- 3c: 容量模拟（缺真实早盘 30m 成交额必须干净暂停，严禁推算！）----
    amt_mat, amt_source = _find_morning_30m_amount(barra_panel, morning_30m_amount)
    capacity_grid: list[dict[str, Any]] = []
    if amt_mat is None:
        subtasks["3c_capacity"] = SubtaskOutcome(
            name="3c_capacity",
            status="paused_insufficient_data",
            reason=(
                "缺少真实早盘 30 分钟成交额/成交量数据；严禁由 VWAP 价格或全日成交额比例推算，"
                "已暂停容量实验"
            ),
            restart_conditions=(
                "提供经核验交易时段（09:30–10:00）、单位、公司行动与缺失情况的真实早盘 30 分钟成交额数据",
            ),
            missing_data={
                "required_fields": ["morning_30m_amount"],
                "checked_fields": list(MORNING_30M_AMOUNT_FIELDS),
                "forbidden_fallbacks": ["infer_from_vwap_price", "daily_volume_ratio_proxy"],
            },
        )
    elif signal_matrix is None or (
        step5_bench_for_capacity is None and "bench_c2c" not in barra_panel.aux_fields
    ):
        subtasks["3c_capacity"] = SubtaskOutcome(
            name="3c_capacity",
            status="paused_insufficient_data",
            reason="缺少容量实验所需的目标权重信号或真实基准收益",
            restart_conditions=("提供对齐的目标权重矩阵与真实基准收益",),
            missing_data={"required_fields": ["target_weights_or_signal", "benchmark_returns"]},
        )
    else:
        if step5_weights_for_capacity is None:
            cap_weights = build_stocks_portfolio_weights(
                scores=np.asfortranarray(signal_matrix, dtype=np.float64),
                returns=np.zeros((t_len, n_stocks), dtype=np.float64),
                mask=np.asfortranarray(barra_panel.mask, dtype=bool),
                cfg=StockPortfolioConfig(mode="quantile", top_quantile=0.20),
            )
        else:
            cap_weights = step5_weights_for_capacity
        cap_bench = (
            step5_bench_for_capacity
            if step5_bench_for_capacity is not None
            else np.asarray(barra_panel.aux_fields["bench_c2c"][:, 0], dtype=np.float64)
        )
        real_fees = StockFeesConfig()
        for aum in aum_levels:
            for pr in participation_rates:
                capacity_grid.append(
                    _simulate_capacity_cell(
                        panel=barra_panel,
                        target_weights=cap_weights,
                        morning_30m_amount=amt_mat,
                        bench_rets=cap_bench,
                        fees=real_fees,
                        aum=float(aum),
                        participation_rate=float(pr),
                    )
                )
        subtasks["3c_capacity"] = SubtaskOutcome(
            name="3c_capacity",
            status="completed",
            metrics={
                "amount_source": amt_source,
                "n_grid_cells": len(capacity_grid),
                "grid": capacity_grid,
            },
        )

    exit_status = _aggregate_exit_status(subtasks)
    result_path = out_path / "exp3_result.json"
    manifest_path = out_path / "manifest.json"
    payload = _sanitize_json(
        {
            "experiment": "exp3",
            "exit_status": exit_status,
            "research_notices": dict(RESEARCH_BOUNDARY_NOTICES),
            "3a_real_index_returns": subtasks["3a_real_index_returns"].to_dict(),
            "3b_friction_and_crisis": subtasks["3b_friction_and_crisis"].to_dict(),
            "3c_capacity": subtasks["3c_capacity"].to_dict(),
            "subtasks": {k: v.to_dict() for k, v in subtasks.items()},
        }
    )
    write_json_atomic(result_path, payload, indent=2)

    manifest = Anon400RunManifest(
        experiment="exp3",
        code_version=_get_git_sha(),
        data_fingerprint=data_fingerprint,
        calendar={"start": date_strs[0], "end": date_strs[-1], "n_days": len(date_strs)},
        seeds=(),
        params={
            "indices": list(OFFICIAL_INDEX_IDS),
            "participation_rates": [float(x) for x in participation_rates],
            "aum_levels": [float(x) for x in aum_levels],
            "crisis_window": list(crisis_window),
        },
        actual_device="cpu",
        peak_ram_mb=peak_rss_mb(),
        peak_vram_mb=0.0,
        exit_status=exit_status,
        subtasks={k: v.to_manifest_entry() for k, v in subtasks.items()},
        wrote_formal_registry=False,
        artifacts={
            "result_json": str(result_path),
            "manifest_json": str(manifest_path),
        },
    )
    write_json_atomic(manifest_path, manifest.to_dict(), indent=2)
    return {**payload, "manifest": manifest.to_dict(), "manifest_path": str(manifest_path)}


# ---------------------------------------------------------------------------
# R-Exp4: 纯 rq 一级白盒解码 + 全试验收益矩阵 + DSR/CSCV + T14 冻结留出检验
# ---------------------------------------------------------------------------


def _slice_pure_rq_dev_panel(panel: Panel, dev_end_date: str, horizon: int) -> tuple[Panel, int]:
    """严格切片至 ``dates <= dev_end_date`` 并对未成熟开发标签置 NaN，确保 T14 零留出泄漏。"""
    assert_pure_rq_fields(list(panel.fields.keys()))
    d_strs = [str(d)[:10] for d in panel.dates]
    dev_rows = [i for i, d in enumerate(d_strs) if d <= dev_end_date]
    if not dev_rows:
        raise DataAlignmentError(f"开发期 <= {dev_end_date} 内没有任何交易日")
    end_excl = dev_rows[-1] + 1
    dev_panel = _slice_panel_rows(panel, 0, end_excl)

    # 严格屏蔽成熟日超过 dev_end_date 的尾部标签，确保开发期决策完全不触碰留出期收益！
    min_purge = label_maturity_idx(0, horizon)
    matured_end = max(0, dev_panel.T - min_purge)
    masked_labels: dict[str, np.ndarray] = {}
    for lname, lmat in dev_panel.labels.items():
        arr = np.asarray(lmat, dtype=np.float64).copy(order="F")
        lh = parse_label_horizon(lname)
        l_matured = max(0, dev_panel.T - label_maturity_idx(0, lh))
        arr[l_matured:, :] = np.nan
        masked_labels[lname] = arr

    clean_dev_panel = Panel(
        dates=dev_panel.dates,
        symbols=list(dev_panel.symbols),
        fields=dict(dev_panel.fields),
        mask=dev_panel.mask.copy(),
        labels=masked_labels,
        aux_fields={},
        meta=dict(dev_panel.meta),
    )
    return clean_dev_panel, matured_end


def _compute_long_short_daily_returns(
    factor_mat: np.ndarray,
    next_ret: np.ndarray,
    mask: np.ndarray,
    *,
    sign: int = 1,
    n_quantiles: int = 5,
    min_names: int = 5,
) -> np.ndarray:
    """严格使用事前分组成员计算日度多空策略收益（用于开发期全试验矩阵与 CSCV/DSR）。"""
    t_len = factor_mat.shape[0]
    out = np.full(t_len, np.nan, dtype=np.float64)
    for t in range(t_len):
        sig_row = mask[t] & np.isfinite(factor_mat[t])
        grps = quantile_members(
            factor_mat[t] * float(sign), sig_row, n_quantiles=n_quantiles, min_names=min_names
        )
        if not grps:
            continue
        long_idx = grps[-1]
        short_idx = grps[0]
        r_long = next_ret[t, long_idx]
        r_short = next_ret[t, short_idx]
        fl = r_long[np.isfinite(r_long)]
        fs = r_short[np.isfinite(r_short)]
        if fl.size == 0 or fs.size == 0:
            continue
        out[t] = float(np.mean(fl) - np.mean(fs))
    return out


def _register_shortlisted_candidates(
    *,
    db_path: Path,
    shortlisted: Sequence[dict[str, Any]],
    run_id: str,
    data_fingerprint: str,
    dictionary_hash: str,
    audit_fingerprint: str,
    data_version: str,
) -> dict[str, Any]:
    """非默认候选登记：仅登记可复现白盒公式为 candidate，按 (market, canon_hash) 去重且不覆盖已有状态。"""
    registry = FactorRegistry(db_path=db_path)
    registered: list[dict[str, Any]] = []
    skipped_existing: list[dict[str, Any]] = []

    for item in shortlisted:
        canon_hash = str(item["canon_hash"])
        canon_expr = str(item["canon_expr"])
        existing = registry.get_factor_by_hash(canon_hash, include_metrics=False, market="stocks")
        if existing is not None:
            skipped_existing.append(
                {
                    "canon_hash": canon_hash,
                    "existing_id": existing.id,
                    "preserved_status": existing.status,
                }
            )
            continue

        def_payload = {
            "name": item["name"],
            "expression": canon_expr,
            "canon_hash": canon_hash,
            "origin": "anon400_level1_whitebox_proxy",
            "matched_anon_factor": item["matched_anon_factor"],
            "run_id": run_id,
            "data_fingerprint": data_fingerprint,
            "dictionary_hash": dictionary_hash,
            "audit_fingerprint": audit_fingerprint,
        }
        metrics: list[FactorMetricsRecord] = []
        dev_ic = item.get("dev_ic_mean")
        dev_icir = item.get("dev_ic_ir")
        if dev_ic is not None and math.isfinite(float(dev_ic)):
            metrics.append(
                FactorMetricsRecord(
                    split="train",
                    horizon=int(item.get("eval_horizon", 5)),
                    ic_mean=float(dev_ic),
                    ic_ir=float(dev_icir)
                    if dev_icir is not None and math.isfinite(float(dev_icir))
                    else 0.0,
                )
            )
        rec = FactorRecord(
            market="stocks",
            canon_expr=canon_expr,
            canon_hash=canon_hash,
            mode="cs",
            sign=int(item["frozen_sign"]),
            n_nodes=int(item.get("n_nodes", 1)),
            depth=int(item.get("depth", 1)),
            source="manual",
            source_run=run_id,
            data_version=data_version,
            status="candidate",
            name=str(item["name"]),
            factor_type="expression",
            definition_json=json.dumps(def_payload, ensure_ascii=False, sort_keys=True),
            metrics=metrics,
        )
        fid = registry.register_factor(rec, run_id=run_id, upsert=False)
        registered.append({"factor_id": fid, "canon_hash": canon_hash, "status": "candidate"})

    return {
        "db_path": str(db_path),
        "registered_count": len(registered),
        "skipped_existing_count": len(skipped_existing),
        "registered": registered,
        "skipped_existing": skipped_existing,
    }


def run_anon400_exp4(
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR / "exp4",
    cube: Anon400CubeLike | np.ndarray | None = None,
    rq_panel: Panel | None = None,
    dictionary: WhiteboxDictionary | None = None,
    dates: Sequence[str] | None = None,
    symbols: Sequence[str] | None = None,
    factor_names: Sequence[str] | None = None,
    dev_end_date: str | None = None,
    holdout_start_date: str | None = None,
    eval_label: str = "y_5",
    daily_return_label: str = "y_1",
    decoder_config: DecoderConfig | None = None,
    min_candidates: int = 250,
    dedup_near_duplicates: bool = False,
    cscv_n_splits: int = 4,
    max_strategy_trials: int = 40,
    register_candidates: bool = False,
    registry_db_path: str | Path | None = None,
    data_fingerprint: str = "unspecified",
    cube_dir: str | Path | None = None,
    rq_panel_dir: str | Path | None = None,
    root: Path | None = None,
    synthetic: bool = False,
) -> dict[str, Any]:
    """运行 R-Exp4：纯 rq 一级白盒解码、开发期全试验矩阵 DSR/CSCV、T14 冻结留出检验与可选候选入库。"""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    opened_cube: Anon400Cube | None = None

    try:
        if synthetic:
            ws = build_synthetic_anon400_workspace()
            cube = ws.anon_cube if cube is None else cube
            rq_panel = ws.rq_panel if rq_panel is None else rq_panel
            dates = ws.dates if dates is None else dates
            symbols = ws.symbols if symbols is None else symbols
            factor_names = ws.factor_names if factor_names is None else factor_names
            dev_end_date = ws.dev_end_date if dev_end_date is None else dev_end_date
            holdout_start_date = (
                ws.holdout_start_date if holdout_start_date is None else holdout_start_date
            )
            data_fingerprint = (
                ws.data_fingerprint if data_fingerprint == "unspecified" else data_fingerprint
            )
            if decoder_config is None:
                decoder_config = DecoderConfig(
                    min_names=5,
                    min_valid_days=10,
                    date_chunk_size=32,
                    candidate_batch_size=32,
                    factor_chunk_size=8,
                    dev_end_date=dev_end_date,
                    high_fidelity_threshold=0.70,
                    partial_threshold=0.30,
                )
        else:
            if cube is None and cube_dir is not None:
                opened_cube = open_anon400_cube(cube_dir)
                cube = opened_cube
                if data_fingerprint == "unspecified":
                    data_fingerprint = opened_cube.manifest_fingerprint
            if rq_panel is None and rq_panel_dir is not None:
                # 严格关闭 RiskView 自动挂载，仅加载纯 rq labels.parquet 收益标签
                rq_panel = load_pure_rq_panel(
                    root=root, panel_dir=Path(rq_panel_dir), load_labels=True
                )

        if cube is None or rq_panel is None:
            raise ConfigError(
                "R-Exp4 需要提供 cube 与纯 rq_panel（或传入 synthetic=True / 目录路径）"
            )

        # 严格校验纯 rq 因果字段（禁止任何 Barra/特质收益/标签/未来字段泄漏）
        assert_pure_rq_fields(list(rq_panel.fields.keys()))
        eval_horizon = parse_label_horizon(eval_label)
        daily_horizon = parse_label_horizon(daily_return_label)
        if eval_label not in rq_panel.labels or daily_return_label not in rq_panel.labels:
            raise KeyError(
                f"rq_panel 必须包含评价标签 {eval_label!r} 与日频收益标签 {daily_return_label!r}"
            )

        rq_dates = [str(d)[:10] for d in rq_panel.dates]
        validate_trading_dates(rq_dates)
        resolved_dev_end = _resolve_frozen_dev_end_date(
            rq_dates, dev_end_date, allow_proportional_fallback=True
        )
        assert resolved_dev_end is not None
        dev_end_date = resolved_dev_end
        holdout_start_date = _resolve_frozen_holdout_start_date(
            rq_dates, dev_end_date, holdout_start_date
        )

        # ---- 1) T14 严格隔离：切片开发期纯 rq 面板并屏蔽未成熟尾部标签 ----
        dev_panel, dev_matured_end = _slice_pure_rq_dev_panel(
            rq_panel, dev_end_date=dev_end_date, horizon=eval_horizon
        )

        # 构建冻结白盒字典（>= 250 规范去重候选），绝不接触留出期
        if dictionary is None:
            avail_fields = [f for f in PURE_RQ_CAUSAL_FIELDS if f in dev_panel.fields]
            dictionary = build_whitebox_dictionary(
                allowed_fields=avail_fields,
                min_candidates=min_candidates,
            )
            if dedup_near_duplicates and dictionary.size > 1:
                dictionary = deduplicate_numerical_near_duplicates(
                    dictionary,
                    dev_panel,
                    sample_dates=min(60, dev_panel.T),
                )

        dict_manifest_path = out_path / "dictionary_manifest.json"
        write_json_atomic(dict_manifest_path, _sanitize_json(dictionary.to_manifest()), indent=2)

        # ---- 2) 开发期一级白盒解码（严格限定 dev_end_date）----
        base_dec_cfg = decoder_config or DecoderConfig(dev_end_date=dev_end_date)
        eff_dec_cfg = DecoderConfig(
            min_names=base_dec_cfg.min_names,
            min_valid_days=base_dec_cfg.min_valid_days,
            date_chunk_size=base_dec_cfg.date_chunk_size,
            candidate_batch_size=base_dec_cfg.candidate_batch_size,
            factor_chunk_size=base_dec_cfg.factor_chunk_size,
            cache_mb=base_dec_cfg.cache_mb,
            dev_end_date=dev_end_date,
            fdr_alpha=base_dec_cfg.fdr_alpha,
            high_fidelity_threshold=base_dec_cfg.high_fidelity_threshold,
            partial_threshold=base_dec_cfg.partial_threshold,
            min_sign_consistency=base_dec_cfg.min_sign_consistency,
            n_time_blocks=base_dec_cfg.n_time_blocks,
            newey_west_max_lags=base_dec_cfg.newey_west_max_lags,
            top_k_per_factor=base_dec_cfg.top_k_per_factor,
        )
        decode_report = run_whitebox_decoder(
            cube=cube,
            panel=dev_panel,
            dictionary=dictionary,
            dates=dates,
            symbols=symbols,
            factor_names=factor_names,
            config=eff_dec_cfg,
            output_dir=out_path,
        )
        subtasks: dict[str, SubtaskOutcome] = {
            "level1_whitebox_decode": SubtaskOutcome(
                name="level1_whitebox_decode",
                status="completed",
                metrics={
                    "dictionary_raw_count": dictionary.stats.raw_count,
                    "dictionary_effective_count": dictionary.stats.effective_count,
                    "dictionary_hash": dictionary.stats.dictionary_hash,
                    "n_matching_comparisons": decode_report.family_size,
                    "n_high_fidelity": len(decode_report.high_fidelity),
                    "n_partial": len(decode_report.partial),
                    "n_unmatched": len(decode_report.unmatched),
                },
            )
        }

        # ---- 3) 开发期可比策略收益矩阵（含全部失败/淘汰试验）与入围公式冻结 ----
        cand_by_hash = {c.canon_hash: c for c in dictionary.candidates}
        # 收集所有被解码命中过的唯一候选 + 额外字典候选作为开发期完整策略试验池
        trial_hashes: list[str] = []
        matched_info_by_hash: dict[str, dict[str, Any]] = {}
        for m in decode_report.matches:
            if (
                m.best_canon_hash
                and m.best_canon_hash in cand_by_hash
                and m.best_canon_hash not in matched_info_by_hash
            ):
                matched_info_by_hash[m.best_canon_hash] = {
                    "tier": m.tier,
                    "matched_anon_factor": m.factor_name,
                    "match_sign": m.match_sign,
                    "signed_mean_corr": m.signed_mean_corr,
                    "q_value": m.q_value,
                    "sign_consistency": m.sign_consistency,
                }
                trial_hashes.append(m.best_canon_hash)
        # 补充未入围字典候选纳入开发期试验矩阵，真实反映淘汰试验数
        for c in dictionary.candidates:
            if len(trial_hashes) >= max(len(matched_info_by_hash), max_strategy_trials):
                break
            if c.canon_hash not in matched_info_by_hash:
                trial_hashes.append(c.canon_hash)

        from factorlib.markets.stocks.anon400.models import compute_cross_sectional_metrics

        dev_engine = dev_panel.to_rust_engine(cache_mb=eff_dec_cfg.cache_mb)
        dev_eval_y = np.asarray(dev_panel.get_label(eval_label), dtype=np.float64)
        dev_daily_y = np.asarray(dev_panel.get_label(daily_return_label), dtype=np.float64)
        dev_daily_matured = max(0, dev_panel.T - label_maturity_idx(0, daily_horizon))

        trial_returns_cols: list[np.ndarray] = []
        trial_records: list[dict[str, Any]] = []
        shortlisted_frozen: list[dict[str, Any]] = []

        try:
            for chash in trial_hashes:
                cand = cand_by_hash[chash]
                match_meta = matched_info_by_hash.get(chash)
                mat_dev = np.asarray(
                    dev_engine.eval(cand.canon_expr, use_cache=True, canonicalize=False),
                    dtype=np.float64,
                )
                # 仅在已成熟开发期标签上计算开发期 IC 与方向
                dev_m = compute_cross_sectional_metrics(
                    mat_dev[:dev_matured_end],
                    dev_eval_y[:dev_matured_end],
                    dev_panel.mask[:dev_matured_end],
                    min_names=eff_dec_cfg.min_names,
                )
                dev_ic_mean = float(dev_m["ic_mean"])
                frozen_sign = 1 if dev_ic_mean >= 0.0 else -1
                strat_ret = _compute_long_short_daily_returns(
                    mat_dev[:dev_daily_matured],
                    dev_daily_y[:dev_daily_matured],
                    dev_panel.mask[:dev_daily_matured],
                    sign=frozen_sign,
                    min_names=eff_dec_cfg.min_names,
                )
                fin_cnt = int(np.count_nonzero(np.isfinite(strat_ret)))
                is_shortlisted = bool(
                    match_meta is not None
                    and match_meta["tier"] in ("high_fidelity", "partial")
                    and fin_cnt >= eff_dec_cfg.min_valid_days
                )
                trial_status = (
                    "shortlisted"
                    if is_shortlisted
                    else (
                        "eliminated_unmatched"
                        if match_meta is None
                        else f"eliminated_{match_meta['tier']}"
                    )
                )
                trial_returns_cols.append(strat_ret)
                rec_entry = {
                    "canon_hash": cand.canon_hash,
                    "canon_expr": cand.canon_expr,
                    "family": cand.family,
                    "n_nodes": cand.n_nodes,
                    "depth": cand.depth,
                    "frozen_sign": frozen_sign,
                    "dev_ic_mean": dev_ic_mean,
                    "dev_ic_ir": float(dev_m["ic_ir"]),
                    "dev_valid_days": int(dev_m["valid_days"]),
                    "strategy_valid_days": fin_cnt,
                    "trial_status": trial_status,
                    "match_tier": match_meta["tier"] if match_meta else "not_matched",
                    "matched_anon_factor": match_meta["matched_anon_factor"]
                    if match_meta
                    else None,
                }
                trial_records.append(rec_entry)
                if is_shortlisted:
                    shortlisted_frozen.append(
                        {
                            **rec_entry,
                            "name": f"anon_proxy_{cand.canon_hash[:8]}",
                            "eval_horizon": eval_horizon,
                        }
                    )
        finally:
            dev_engine.clear_cache()

        # ---- 4) DSR 敏感性（实际 vs 有效试验数）+ CSCV/PBO ----
        n_strategy_trials = len(trial_returns_cols)
        dsr_section: dict[str, Any] = {}
        cscv_section: dict[str, Any] = {}

        if n_strategy_trials == 0 or dev_daily_matured < 3:
            subtasks["multiple_testing_dsr_cscv"] = SubtaskOutcome(
                name="multiple_testing_dsr_cscv",
                status="unestimable",
                reason="开发期可比策略收益矩阵为空或样本天数不足 3 日",
            )
            dsr_section = {"status": "unestimable"}
            cscv_section = {"status": "unestimable", "reason": "insufficient_trials_or_days"}
        else:
            ret_matrix = np.column_stack(trial_returns_cols)
            # 找到有效试验列，选最优开发期入围（若 0 入围仍按完整矩阵审计，但标注 0 命中）
            eff_trials = estimate_effective_trials(ret_matrix)
            short_indices = [
                i for i, tr in enumerate(trial_records) if tr["trial_status"] == "shortlisted"
            ]
            sel_idx = short_indices[0] if short_indices else None
            dsr_actual = compute_dsr_from_matrix(
                ret_matrix, selected_index=sel_idx, use_effective_trials=False
            )
            dsr_effective = compute_dsr_from_matrix(
                ret_matrix, selected_index=sel_idx, use_effective_trials=True
            )
            dsr_section = {
                "status": "completed",
                "n_dictionary_candidates": dictionary.stats.effective_count,
                "n_matching_comparisons": decode_report.family_size,
                "n_strategy_trials": n_strategy_trials,
                "n_shortlisted": len(shortlisted_frozen),
                "effective_trials": eff_trials,
                "actual_trials_dsr": dsr_actual.to_dict(),
                "effective_trials_dsr": dsr_effective.to_dict(),
                "upstream_selection_caveat": RESEARCH_BOUNDARY_NOTICES["upstream_trials"],
            }

            # CSCV / PBO：0 入围、有效列 <= 1 或时间样本不足时显式标记 unestimable
            valid_col_mask = np.array(
                [
                    int(np.count_nonzero(np.isfinite(ret_matrix[:, j]))) >= 2 * cscv_n_splits
                    for j in range(ret_matrix.shape[1])
                ],
                dtype=bool,
            )
            n_valid_cols = int(np.count_nonzero(valid_col_mask))
            if len(shortlisted_frozen) == 0:
                cscv_section = {
                    "status": "unestimable",
                    "reason": "zero_shortlisted_hits",
                }
            elif n_valid_cols <= 1:
                cscv_section = {
                    "status": "unestimable",
                    "reason": f"insufficient_valid_strategies:{n_valid_cols}",
                }
            elif ret_matrix.shape[0] < 2 * cscv_n_splits:
                cscv_section = {
                    "status": "unestimable",
                    "reason": f"insufficient_time_samples:{ret_matrix.shape[0]}<{2 * cscv_n_splits}",
                }
            else:
                try:
                    cscv_res = compute_cscv_pbo(
                        ret_matrix[:, valid_col_mask],
                        n_splits=cscv_n_splits,
                        metric="sharpe",
                        seed=42,
                    )
                    cscv_section = {
                        "status": "completed",
                        **cscv_res.to_dict(include_series=False),
                    }
                except ValueError as exc:
                    cscv_section = {
                        "status": "unestimable",
                        "reason": str(exc),
                    }

            subtasks["multiple_testing_dsr_cscv"] = SubtaskOutcome(
                name="multiple_testing_dsr_cscv",
                status="completed" if cscv_section["status"] == "completed" else "unestimable",
                reason=cscv_section.get("reason"),
                metrics={"dsr": dsr_section, "cscv": cscv_section},
            )

        # ---- 5) 一次性冻结历史留出检验（仅在全部开发期候选/符号冻结之后才读取留出期！）----
        holdout_rows = (
            [i for i, d in enumerate(rq_dates) if d >= holdout_start_date]
            if holdout_start_date is not None
            else []
        )
        holdout_eval_records: list[dict[str, Any]] = []
        if not shortlisted_frozen:
            subtasks["frozen_holdout_evaluation"] = SubtaskOutcome(
                name="frozen_holdout_evaluation",
                status="unestimable",
                reason="开发期零入围候选公式，不强行生成留出通过率",
            )
        elif len(holdout_rows) < 2:
            subtasks["frozen_holdout_evaluation"] = SubtaskOutcome(
                name="frozen_holdout_evaluation",
                status="unestimable",
                reason=f"历史留出窗口样本天数不足 ({len(holdout_rows)} 日)",
            )
        else:
            # 用完整历史作预热求值（因果），仅切取 holdout_rows 评价已冻结公式与冻结方向
            full_engine = rq_panel.to_rust_engine(cache_mb=eff_dec_cfg.cache_mb)
            ho_slice = slice(holdout_rows[0], holdout_rows[-1] + 1)
            ho_eval_y = np.asarray(rq_panel.get_label(eval_label)[ho_slice], dtype=np.float64)
            ho_daily_y = np.asarray(
                rq_panel.get_label(daily_return_label)[ho_slice], dtype=np.float64
            )
            ho_mask = np.asarray(rq_panel.mask[ho_slice], dtype=bool)
            try:
                for item in shortlisted_frozen:
                    mat_full = np.asarray(
                        full_engine.eval(item["canon_expr"], use_cache=True, canonicalize=False),
                        dtype=np.float64,
                    )
                    mat_ho = mat_full[ho_slice] * float(item["frozen_sign"])
                    ho_m = compute_cross_sectional_metrics(
                        mat_ho, ho_eval_y, ho_mask, min_names=eff_dec_cfg.min_names
                    )
                    ho_ls = _compute_long_short_daily_returns(
                        mat_full[ho_slice],
                        ho_daily_y,
                        ho_mask,
                        sign=int(item["frozen_sign"]),
                        min_names=eff_dec_cfg.min_names,
                    )
                    fin_ls = ho_ls[np.isfinite(ho_ls)]
                    ls_mean = float(np.mean(fin_ls)) if fin_ls.size > 0 else float("nan")
                    ls_std = float(np.std(fin_ls, ddof=1)) if fin_ls.size > 1 else float("nan")
                    ls_sharpe = (
                        float(ls_mean / ls_std * math.sqrt(252.0))
                        if math.isfinite(ls_std) and ls_std > 1e-12
                        else float("nan")
                    )
                    holdout_eval_records.append(
                        {
                            "canon_hash": item["canon_hash"],
                            "canon_expr": item["canon_expr"],
                            "frozen_sign": item["frozen_sign"],
                            "holdout_ic_mean": ho_m["ic_mean"],
                            "holdout_ic_ir": ho_m["ic_ir"],
                            "holdout_valid_days": int(ho_m["valid_days"]),
                            "holdout_ls_sharpe": ls_sharpe,
                            "holdout_ls_days": int(fin_ls.size),
                        }
                    )
            finally:
                full_engine.clear_cache()

            subtasks["frozen_holdout_evaluation"] = SubtaskOutcome(
                name="frozen_holdout_evaluation",
                status="completed",
                metrics={
                    "holdout_start": rq_dates[holdout_rows[0]],
                    "holdout_end": rq_dates[holdout_rows[-1]],
                    "n_holdout_days": len(holdout_rows),
                    "candidates": holdout_eval_records,
                },
            )

        # ---- 6) 可选非默认 candidate 入库（默认绝不写正式 FactorRegistry）----
        audit_fingerprint = _compute_fingerprint(
            {
                "dictionary_hash": dictionary.stats.dictionary_hash,
                "dev_end_date": dev_end_date,
                "n_strategy_trials": n_strategy_trials,
                "shortlisted_hashes": [x["canon_hash"] for x in shortlisted_frozen],
            }
        )
        registration_report: dict[str, Any] | None = None
        wrote_registry = False
        if register_candidates:
            if registry_db_path is None:
                raise ConfigError("开启 register_candidates=True 时必须显式指定 registry_db_path")
            registration_report = _register_shortlisted_candidates(
                db_path=Path(registry_db_path),
                shortlisted=shortlisted_frozen,
                run_id=f"anon400_exp4_{audit_fingerprint[:8]}",
                data_fingerprint=data_fingerprint,
                dictionary_hash=dictionary.stats.dictionary_hash,
                audit_fingerprint=audit_fingerprint,
                data_version=str(rq_panel.meta.get("panel_version", "rq")),
            )
            wrote_registry = registration_report["registered_count"] > 0

        exit_status = _aggregate_exit_status(subtasks)
        result_path = out_path / "exp4_result.json"
        manifest_path = out_path / "manifest.json"
        payload = _sanitize_json(
            {
                "experiment": "exp4",
                "exit_status": exit_status,
                "research_notices": dict(RESEARCH_BOUNDARY_NOTICES),
                "dictionary_stats": asdict(dictionary.stats),
                "decode_summary": decode_report.summary,
                "dev_frozen_shortlist": shortlisted_frozen,
                "dev_trial_records": trial_records,
                "dsr_sensitivity": dsr_section,
                "cscv_pbo": cscv_section,
                "holdout_evaluation": holdout_eval_records,
                "registration": registration_report,
                "wrote_formal_registry": wrote_registry,
                "subtasks": {k: v.to_dict() for k, v in subtasks.items()},
            }
        )
        write_json_atomic(result_path, payload, indent=2)

        manifest = Anon400RunManifest(
            experiment="exp4",
            code_version=_get_git_sha(),
            data_fingerprint=data_fingerprint,
            calendar={
                "start": rq_dates[0],
                "end": rq_dates[-1],
                "n_days": len(rq_dates),
                "dev_end_date": dev_end_date,
                "dev_matured_days": dev_matured_end,
                "holdout_start_date": holdout_start_date,
            },
            seeds=(42,),
            params={
                "eval_label": eval_label,
                "daily_return_label": daily_return_label,
                "min_candidates": min_candidates,
                "cscv_n_splits": cscv_n_splits,
                "register_candidates": bool(register_candidates),
            },
            actual_device="cpu",
            peak_ram_mb=peak_rss_mb(),
            peak_vram_mb=0.0,
            exit_status=exit_status,
            subtasks={k: v.to_manifest_entry() for k, v in subtasks.items()},
            wrote_formal_registry=wrote_registry,
            artifacts={
                "result_json": str(result_path),
                "dictionary_manifest_json": str(dict_manifest_path),
                "decode_parquet": str(out_path / "anon400_decode.parquet"),
                "decode_summary_json": str(out_path / "anon400_decode_summary.json"),
                "manifest_json": str(manifest_path),
            },
        )
        write_json_atomic(manifest_path, manifest.to_dict(), indent=2)
        return {**payload, "manifest": manifest.to_dict(), "manifest_path": str(manifest_path)}
    finally:
        if opened_cube is not None:
            opened_cube.close()


# ---------------------------------------------------------------------------
# 统一调度器与 CLI 入口
# ---------------------------------------------------------------------------


def run_anon400_suite(
    exp: ExpSelector | int,
    *,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    root: Path | None = None,
    cube_dir: str | Path | None = None,
    rq_panel_dir: str | Path | None = None,
    barra_panel_dir: str | Path | None = None,
    index_bar_path: str | Path | None = None,
    raw_anon_dir: str | Path | None = None,
    whitebox_snapshot_path: str | Path | None = None,
    dev_end_date: str | None = None,
    holdout_start_date: str | None = None,
    device: str = "auto",
    register_candidates: bool = False,
    registry_db_path: str | Path | None = None,
    synthetic: bool = False,
) -> dict[str, Any]:
    """按 ``exp`` (1 | 2 | 3 | 4 | all) 统一调度 anon400 实证研究套件。"""
    exp_str = str(exp).strip().lower()
    if exp_str not in ("1", "2", "3", "4", "all"):
        raise ConfigError(f"无效的 --exp 参数: {exp!r}，必须为 1 | 2 | 3 | 4 | all")

    base = (root or Path.cwd()).resolve()
    base_out = Path(out_dir)

    eff_rq_dir: Path | None = (
        None
        if synthetic
        else _resolve_default_panel_dir(
            base, DEFAULT_RQ_PANEL_PREFERRED, DEFAULT_RQ_PANEL_FALLBACK, rq_panel_dir
        )
    )
    eff_barra_dir: Path | None = (
        None
        if synthetic
        else _resolve_default_panel_dir(
            base, DEFAULT_BARRA_PANEL_PREFERRED, DEFAULT_BARRA_PANEL_FALLBACK, barra_panel_dir
        )
    )
    eff_raw_anon_dir: Path | None = (
        None
        if synthetic
        else (
            Path(raw_anon_dir)
            if raw_anon_dir is not None and Path(raw_anon_dir).is_absolute()
            else (base / (raw_anon_dir or DEFAULT_RAW_ANON_DIR))
        )
    )
    eff_wb_snapshot: Path | None = (
        None if synthetic else _resolve_default_snapshot_path(base, whitebox_snapshot_path)
    )
    eff_index_bar: Path | None = (
        None
        if synthetic
        else (
            Path(index_bar_path)
            if index_bar_path is not None and Path(index_bar_path).is_absolute()
            else (base / (index_bar_path or DEFAULT_INDEX_BAR_PATH))
        )
    )

    if exp_str == "1":
        if not synthetic:
            return _run_exp1_from_workspace(
                out_dir=base_out / "exp1",
                cube_dir=cube_dir,
                rq_panel_dir=eff_rq_dir,
                barra_panel_dir=eff_barra_dir,
                raw_anon_dir=eff_raw_anon_dir,
                whitebox_snapshot_path=eff_wb_snapshot,
                dev_end_date=dev_end_date,
                root=base,
            )
        return run_anon400_exp1(
            out_dir=base_out / "exp1",
            dev_end_date=dev_end_date,
            root=base,
            synthetic=True,
        )
    if exp_str == "2":
        if not synthetic:
            return _run_exp2_from_workspace(
                out_dir=base_out / "exp2",
                cube_dir=cube_dir,
                rq_panel_dir=eff_rq_dir,
                barra_panel_dir=eff_barra_dir,
                whitebox_snapshot_path=eff_wb_snapshot,
                root=base,
                device=device,
            )
        return run_anon400_exp2(out_dir=base_out / "exp2", device=device, synthetic=True)
    if exp_str == "3":
        if not synthetic:
            return _run_exp3_from_workspace(
                out_dir=base_out / "exp3",
                barra_panel_dir=eff_barra_dir,
                index_bar_path=eff_index_bar,
                root=base,
            )
        return run_anon400_exp3(out_dir=base_out / "exp3", synthetic=True)
    if exp_str == "4":
        return run_anon400_exp4(
            out_dir=base_out / "exp4",
            cube_dir=cube_dir,
            rq_panel_dir=eff_rq_dir,
            dev_end_date=dev_end_date,
            holdout_start_date=holdout_start_date,
            root=base,
            register_candidates=register_candidates,
            registry_db_path=registry_db_path,
            synthetic=synthetic,
        )

    # exp_str == "all"
    results = {
        "exp1": run_anon400_suite(
            "1",
            out_dir=base_out,
            root=base,
            cube_dir=cube_dir,
            rq_panel_dir=rq_panel_dir,
            barra_panel_dir=barra_panel_dir,
            index_bar_path=index_bar_path,
            raw_anon_dir=raw_anon_dir,
            whitebox_snapshot_path=whitebox_snapshot_path,
            dev_end_date=dev_end_date,
            holdout_start_date=holdout_start_date,
            device=device,
            synthetic=synthetic,
        ),
        "exp2": run_anon400_suite(
            "2",
            out_dir=base_out,
            root=base,
            cube_dir=cube_dir,
            rq_panel_dir=rq_panel_dir,
            barra_panel_dir=barra_panel_dir,
            index_bar_path=index_bar_path,
            raw_anon_dir=raw_anon_dir,
            whitebox_snapshot_path=whitebox_snapshot_path,
            dev_end_date=dev_end_date,
            holdout_start_date=holdout_start_date,
            device=device,
            synthetic=synthetic,
        ),
        "exp3": run_anon400_suite(
            "3",
            out_dir=base_out,
            root=base,
            cube_dir=cube_dir,
            rq_panel_dir=rq_panel_dir,
            barra_panel_dir=barra_panel_dir,
            index_bar_path=index_bar_path,
            raw_anon_dir=raw_anon_dir,
            whitebox_snapshot_path=whitebox_snapshot_path,
            dev_end_date=dev_end_date,
            holdout_start_date=holdout_start_date,
            device=device,
            synthetic=synthetic,
        ),
        "exp4": run_anon400_suite(
            "4",
            out_dir=base_out,
            root=base,
            cube_dir=cube_dir,
            rq_panel_dir=rq_panel_dir,
            barra_panel_dir=barra_panel_dir,
            index_bar_path=index_bar_path,
            raw_anon_dir=raw_anon_dir,
            whitebox_snapshot_path=whitebox_snapshot_path,
            dev_end_date=dev_end_date,
            holdout_start_date=holdout_start_date,
            device=device,
            register_candidates=register_candidates,
            registry_db_path=registry_db_path,
            synthetic=synthetic,
        ),
    }
    summary_manifest = base_out / "suite_manifest.json"
    overall_subtasks = {
        k: {"status": v["exit_status"], "manifest_path": v["manifest_path"]}
        for k, v in results.items()
    }
    statuses = {v["exit_status"] for v in results.values()}
    overall_status: SubtaskStatus = (
        "failed"
        if "failed" in statuses
        else "paused_insufficient_data"
        if "paused_insufficient_data" in statuses
        else "unestimable"
        if statuses == {"unestimable"}
        else "completed"
    )
    suite_doc = _sanitize_json(
        {
            "experiment": "all",
            "exit_status": overall_status,
            "code_version": _get_git_sha(),
            "subtasks": overall_subtasks,
            "research_notices": dict(RESEARCH_BOUNDARY_NOTICES),
        }
    )
    write_json_atomic(summary_manifest, suite_doc, indent=2)
    return {**suite_doc, "results": results, "manifest_path": str(summary_manifest)}


def _run_exp1_from_workspace(
    *,
    out_dir: Path,
    cube_dir: str | Path | None,
    rq_panel_dir: Path | None,
    barra_panel_dir: Path | None,
    raw_anon_dir: Path | None,
    whitebox_snapshot_path: Path | None,
    dev_end_date: str | None,
    root: Path | None,
) -> dict[str, Any]:
    """真实工作区 R-Exp1：严格串行释放 rq_panel 后再加载 barra_panel，完整接线课程标签与白盒 Spanning 基准。"""
    if cube_dir is None or barra_panel_dir is None:
        raise ConfigError("非合成模式 R-Exp1 需要提供 --cube-dir 与 --barra-panel")
    cube = open_anon400_cube(cube_dir)
    try:
        # 1) 若存在纯 rq 面板，先求值白盒基准池并立即释放 rq_panel（绝不与 barra 同时驻留内存）
        benchmark_factors: list[np.ndarray] | None = None
        wb_meta: dict[str, Any] | None = None
        if rq_panel_dir is not None and rq_panel_dir.is_dir():
            wb_cube, wb_dates, wb_syms, _, wb_meta = _evaluate_whitebox_pool_compact(
                rq_panel_dir=rq_panel_dir,
                target_dates=cube.dates,
                target_symbols=cube.stocks,
                snapshot_path=whitebox_snapshot_path,
                root=root,
            )
            # 投影到 cube (T, N) 网格（不在 rq 中的如北交所股票保留 NaN）
            c_dmap = {d: i for i, d in enumerate(cube.dates)}
            c_smap = {s: j for j, s in enumerate(cube.stocks)}
            dst_r = np.array([c_dmap[d] for d in wb_dates], dtype=np.int64)
            dst_c = np.array([c_smap[s] for s in wb_syms], dtype=np.int64)
            dst_ix = np.ix_(dst_r, dst_c)
            benchmark_factors = []
            for fi in range(wb_cube.shape[2]):
                mat = np.full((cube.n_dates, cube.n_stocks), np.nan, dtype=np.float32)
                mat[dst_ix] = wb_cube[:, :, fi]
                benchmark_factors.append(mat)
            del wb_cube
            gc.collect()

        # 2) 按显式 (date, stock) 键加载课程包 label/label.parquet 及其有限掩码
        course_label: np.ndarray | None = None
        course_label_valid_mask: np.ndarray | None = None
        course_label_meta: dict[str, Any] | None = None
        if raw_anon_dir is not None:
            loaded_cl = _load_course_label_aligned(raw_anon_dir, cube.dates, cube.stocks)
            if loaded_cl is not None:
                course_label, course_label_valid_mask, course_label_meta = loaded_cl

        # 3) 仅在 rq_panel 完全释放后加载 barra 执行面板（仅加载 Exp1 所需字段子集降低峰值 RAM）
        exp1_barra_fields = (
            "close_adj",
            "vwap_open_30m_adj",
            "mkt_cap",
            "barra_industry",
            *(f"barra_{s.lower()}" for s in BARRA_STYLE_FACTORS),
            "bench_c2c",
            "bench_fwd_close_1",
            "can_buy_mask",
            "can_sell_mask",
            "is_suspended",
        )
        profile = StocksProfile(root=root)
        raw_barra = profile.load_panel(
            PanelSpec(
                version="barra",
                panel_dir=barra_panel_dir,
                fields_subset=exp1_barra_fields,
                load_labels=True,
            )
        )
        # 立即对齐裁切到 cube 日期区间并释放全长 raw_barra，腾出 RAM
        aligned_cube, aligned_barra, c_di, c_si, _, _ = align_cube_and_barra_panel(cube, raw_barra)
        del raw_barra
        gc.collect()

        c_ix = np.ix_(c_di, c_si)
        if course_label is not None:
            course_label = course_label[c_ix]
        if course_label_valid_mask is not None:
            course_label_valid_mask = course_label_valid_mask[c_ix]
        if benchmark_factors is not None:
            benchmark_factors = [b[c_ix] for b in benchmark_factors]

        return run_anon400_exp1(
            out_dir=out_dir,
            barra_panel=aligned_barra,
            cube=aligned_cube,
            benchmark_factors=benchmark_factors,
            course_label=course_label,
            course_label_valid_mask=course_label_valid_mask,
            dev_end_date=dev_end_date,
            data_fingerprint=cube.manifest_fingerprint,
            whitebox_meta=wb_meta,
            course_label_meta=course_label_meta,
        )
    finally:
        cube.close()


def _run_exp2_from_workspace(
    *,
    out_dir: Path,
    cube_dir: str | Path | None,
    rq_panel_dir: Path | None,
    barra_panel_dir: Path | None,
    whitebox_snapshot_path: Path | None,
    root: Path | None,
    device: str,
) -> dict[str, Any]:
    """真实工作区 R-Exp2：先求值并释放 rq_v2 白盒池，再仅加载 barra_v2 最小字段，严控峰值 RAM < 13 GB。"""
    if cube_dir is None or barra_panel_dir is None or rq_panel_dir is None:
        raise ConfigError("非合成模式 R-Exp2 需要提供 --cube-dir、--rq-panel 与 --barra-panel")
    cube = open_anon400_cube(cube_dir)
    try:
        # 1) 先在纯 rq_v2 上求值冻结白盒因子池并立即释放 rq_panel（严禁与 barra_v2 并发驻留）
        wb_raw, wb_dates, wb_syms, wb_names, wb_meta = _evaluate_whitebox_pool_compact(
            rq_panel_dir=rq_panel_dir,
            target_dates=cube.dates,
            target_symbols=cube.stocks,
            snapshot_path=whitebox_snapshot_path,
            root=root,
        )

        # 2) 仅在 rq_panel 释放后加载 barra_v2 最小必要字段与标签
        exp2_barra_fields = (
            "close_adj",
            "vwap_open_30m_adj",
            "bench_c2c",
            "can_buy_mask",
            "can_sell_mask",
            "is_suspended",
        )
        profile = StocksProfile(root=root)
        barra_panel = profile.load_panel(
            PanelSpec(
                version="barra",
                panel_dir=barra_panel_dir,
                fields_subset=exp2_barra_fields,
                load_labels=True,
            )
        )

        # 3) 对齐三源共同交易日与共同 6 位股票代码
        b_dmap = {str(d)[:10]: i for i, d in enumerate(barra_panel.dates)}
        w_dmap = {d: i for i, d in enumerate(wb_dates)}
        c_dmap = {d: i for i, d in enumerate(cube.dates)}
        date_set = sorted(set(c_dmap) & set(b_dmap) & set(w_dmap))
        if len(date_set) < 40:
            raise DataAlignmentError(f"三源共同交易日不足 ({len(date_set)})")

        b_smap: dict[str, int] = {}
        for j, s in enumerate(barra_panel.symbols):
            b_smap.setdefault(_norm_sym6(s), j)
        w_smap = {s: j for j, s in enumerate(wb_syms)}
        c_smap = {s: j for j, s in enumerate(cube.stocks)}
        common_syms = sorted(set(c_smap) & set(b_smap) & set(w_smap))
        if not common_syms:
            raise DataAlignmentError("三源无共同 6 位股票代码")

        c_di = np.array([c_dmap[d] for d in date_set], dtype=np.int64)
        b_di = np.array([b_dmap[d] for d in date_set], dtype=np.int64)
        w_di = np.array([w_dmap[d] for d in date_set], dtype=np.int64)
        c_si = np.array([c_smap[s] for s in common_syms], dtype=np.int64)
        b_si = np.array([b_smap[s] for s in common_syms], dtype=np.int64)
        w_si = np.array([w_smap[s] for s in common_syms], dtype=np.int64)

        wb_cube = np.ascontiguousarray(wb_raw[np.ix_(w_di, w_si)], dtype=np.float32)
        del wb_raw
        b_ix = np.ix_(b_di, b_si)
        labels_sub = {
            k: np.asarray(barra_panel.labels[k][b_ix], dtype=np.float64)
            for k in ("y_5", "y_idio_5")
            if k in barra_panel.labels
        }
        base_mask = np.asarray(barra_panel.mask[b_ix], dtype=bool)
        split = _resolve_exp2_calendar_split(date_set, horizon=5)

        # 仅保留对齐后测试回测所需的紧凑 barra 面板，立即释放全量 barra_panel（11 个多余标签等）
        test_start_row = int(split.test_indices[0])
        test_end_row = int(split.test_indices[-1]) + 1
        bt_b_di = b_di[test_start_row:test_end_row]
        bt_ix = np.ix_(bt_b_di, b_si)
        bt_barra_panel = Panel(
            dates=barra_panel.dates[bt_b_di].copy(),
            symbols=[barra_panel.symbols[int(j)] for j in b_si.tolist()],
            fields={k: np.asfortranarray(v[bt_ix]) for k, v in barra_panel.fields.items()},
            mask=np.asfortranarray(barra_panel.mask[bt_ix], dtype=bool),
            labels={},
            aux_fields={k: np.asfortranarray(v[bt_ix]) for k, v in barra_panel.aux_fields.items()},
            meta=dict(barra_panel.meta),
        )
        del barra_panel
        gc.collect()
        _LOGGER.info(
            "[R-Exp2] workspace ready dates=%d stocks=%d train=%d val=%d test=%d wb=%d anon=%d rss_mb=%.1f",
            len(date_set),
            len(common_syms),
            int(split.train_indices.size),
            int(split.val_indices.size),
            int(split.test_indices.size),
            len(wb_names),
            cube.n_factors,
            peak_rss_mb(),
        )

        return run_anon400_exp2(
            out_dir=out_dir,
            whitebox_features=wb_cube,
            anon_cube=cube,
            cube_date_indices=c_di,
            cube_stock_indices=c_si,
            whitebox_feature_names=wb_names,
            anon_feature_names=cube.factor_names,
            labels=labels_sub,
            dates=date_set,
            symbols=common_syms,
            base_mask=base_mask,
            barra_panel=bt_barra_panel,
            split=split,
            device=device,
            data_fingerprint=cube.manifest_fingerprint,
            whitebox_meta=wb_meta,
        )
    finally:
        cube.close()


def _run_exp3_from_workspace(
    *,
    out_dir: Path,
    barra_panel_dir: Path | None,
    index_bar_path: Path | None,
    root: Path | None,
) -> dict[str, Any]:
    if barra_panel_dir is None:
        raise ConfigError("非合成模式 R-Exp3 需要提供 --barra-panel")
    profile = StocksProfile(root=root)
    exp3_barra_fields = (
        "close_adj",
        "vwap_open_30m_adj",
        "bench_c2c",
        "can_buy_mask",
        "can_sell_mask",
        "is_suspended",
    )
    barra_panel = profile.load_panel(
        PanelSpec(
            version="barra",
            panel_dir=barra_panel_dir,
            fields_subset=exp3_barra_fields,
            load_labels=False,
        )
    )
    risk_dir = barra_panel_dir / "risk_store"
    risk_store = BarraRiskModelStore.load(risk_dir) if (risk_dir / "store.json").is_file() else None
    return run_anon400_exp3(
        out_dir=out_dir,
        barra_panel=barra_panel,
        signal_matrix=None,
        index_bar_path=index_bar_path,
        constituent_weights=None,
        risk_store=risk_store,
        data_fingerprint=str(barra_panel.meta.get("config_hash", "unspecified")),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="anon400 匿名因子实证研究套件 (R-Exp1 / R-Exp2 / R-Exp3 / R-Exp4)"
    )
    parser.add_argument(
        "--exp",
        required=True,
        choices=["1", "2", "3", "4", "all"],
        help="要运行的实证实验编号 (1 | 2 | 3 | 4 | all)",
    )
    parser.add_argument(
        "--cube-dir",
        type=Path,
        default=Path("data/derived/stocks/anon400"),
        help="anon400 派生立方体目录",
    )
    parser.add_argument(
        "--rq-panel",
        type=Path,
        default=None,
        help="纯 rq 派生面板目录（默认自动优先 data/derived/stocks/rq_v2，否则回退 data/derived/stocks/rq）",
    )
    parser.add_argument(
        "--barra-panel",
        type=Path,
        default=None,
        help="Barra 执行面板目录（默认自动优先 data/derived/stocks/barra_v2，否则回退 data/derived/stocks/barra）",
    )
    parser.add_argument(
        "--index-bar",
        type=Path,
        default=DEFAULT_INDEX_BAR_PATH,
        help="真实指数日线行情 Parquet 路径（用于 R-Exp3a，默认 data/raw/stocks/rq/benchmark/index_bar_1d.parquet）",
    )
    parser.add_argument(
        "--raw-anon-dir",
        type=Path,
        default=DEFAULT_RAW_ANON_DIR,
        help="anon400 原始目录（用于 R-Exp1 加载 label/label.parquet 课程标签与有效掩码）",
    )
    parser.add_argument(
        "--whitebox-snapshot",
        type=Path,
        default=None,
        help="冻结白盒因子池快照 JSON 路径（默认若 runs/phase5b/whitebox_pool_snapshot.json 存在则自动加载）",
    )
    parser.add_argument(
        "--dev-end-date",
        type=str,
        default=None,
        help="开发期截止日期 YYYY-MM-DD（2017–2024+ 长日历默认冻结为 2021-12-31，供 R-Exp1 方向冻结与 R-Exp4 使用）",
    )
    parser.add_argument(
        "--holdout-start-date",
        type=str,
        default=None,
        help="历史留出检验起始日期 YYYY-MM-DD（2017–2026 长日历默认 2025-01-02，供 R-Exp4 使用）",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="研究结果与 manifest.json 输出目录",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="模型训练设备 (auto | cpu | cuda)",
    )
    parser.add_argument(
        "--register-candidates",
        action="store_true",
        help="非默认：仅在 --exp 4 下将入围白盒代理公式登记为 candidate（不覆盖已有状态）",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="SQLite 因子注册库路径（仅与 --register-candidates 配合使用）",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="使用轻量合成小网格运行端到端验证（绝不启动全量 5B 任务）",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别（输出至 stderr）",
    )
    return parser


def run_anon400_suite_cli(argv: Sequence[str] | None = None, *, root: Path | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=args.log_level, stream=sys.stderr)
    base = (root or Path.cwd()).resolve()

    def _resolve(p: Path | None) -> Path | None:
        if p is None:
            return None
        return p if p.is_absolute() else (base / p)

    result = run_anon400_suite(
        exp=args.exp,
        out_dir=_resolve(args.out_dir) or (base / DEFAULT_OUT_DIR),
        root=base,
        cube_dir=_resolve(args.cube_dir),
        rq_panel_dir=_resolve(args.rq_panel),
        barra_panel_dir=_resolve(args.barra_panel),
        index_bar_path=_resolve(args.index_bar),
        raw_anon_dir=_resolve(args.raw_anon_dir),
        whitebox_snapshot_path=_resolve(args.whitebox_snapshot),
        dev_end_date=args.dev_end_date,
        holdout_start_date=args.holdout_start_date,
        device=args.device,
        register_candidates=bool(args.register_candidates),
        registry_db_path=_resolve(args.db),
        synthetic=bool(args.synthetic),
    )
    summary = _sanitize_json(
        {
            "experiment": result["experiment"],
            "exit_status": result["exit_status"],
            "manifest_path": result["manifest_path"],
            "subtasks": result["subtasks"],
        }
    )
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))
    return 1 if result["exit_status"] == "failed" else 0
