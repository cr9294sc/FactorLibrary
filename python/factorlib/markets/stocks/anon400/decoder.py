"""匿名因子库 (anon400) 一级白盒字典匹配解码器 (markets/stocks/anon400/decoder.py)。

严格遵循 QuantENV × FactorLibrary v3.1 计划 §1, §2, §9, §10.5, §11：
1. **仅一级白盒字典匹配**：无 STGP 教师拟合；高相关仅支持“代理公式”结论；
2. **纯 `rq` 因果字段隔离**：`load_pure_rq_panel` 显式关闭 `RiskView` 自动挂载，
   `assert_pure_rq_fields` 严格拦截任何 Barra / 特质收益 / 标签 / 辅助未来字段；
3. **冻结可计算去重字典 (>= 250)**：经 Rust `Engine` 解析器、类型检查与代数规范化校验，
   记录原始数、别名归一数、非法数、退化数、完全重复数、数值近似重复数与有效候选数；
4. **分块 `eval_batch` + 预热 + 清缓存**：按日期块与候选批次调用 `Engine.eval_batch`，
   每次严格前置表达式所需的最大回看预热窗（`ts_full_history` 算子则从第 0 日起算），
   批次结束立即调用 `engine.clear_cache()`；
5. **精确平均秩 Spearman 与加速路径对账**：共同有效股票上精确处理并列秩；
   按有效掩码分组使用 BLAS 加速，并与 `scipy.stats.rankdata` 参照实现保持 < 1e-12 一致；
6. **匹配检验族多重检验校正与稳定性分层**：在完整 ``F * C`` 匹配检验族上执行 BH-FDR，
   报告时间分块符号一致性、正负号感知代理匹配，并严格区分高保真匹配 / 部分解释 / 未匹配。
"""

from __future__ import annotations

import hashlib
import math
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import factorlib_core
import numpy as np
import polars as pl
from scipy import stats

from factorlib.core.errors import ConfigError, DataAlignmentError, LookaheadViolationError
from factorlib.core.io import write_json_atomic, write_parquet_atomic
from factorlib.core.labels import validate_trading_dates
from factorlib.core.panel import Panel
from factorlib.core.variable_aliases import RQ_VARIABLE_ALIASES, resolve_expression_aliases
from factorlib.markets.profile import PanelSpec
from factorlib.markets.stocks.anon400.cube import DEFAULT_MAX_CHUNK_BYTES
from factorlib.markets.stocks.anon400.xray import (
    Anon400CubeLike,
    _average_rank_1d_zscore,
    _clamp_chunk_size,
    _cross_sectional_spearman_batch_day,
    _ensure_cube_interface,
    _get_cube_stocks,
    _limit_blas_threads,
    _unpack_factor_chunk,
)
from factorlib.markets.stocks.profile import StocksProfile

_EPS = 1e-12
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# 严格经因果审查的纯 rq 原生 DSL 字段集合（不含 index_weight/trade_universe/aux/barra）
PURE_RQ_CAUSAL_FIELDS: tuple[str, ...] = (
    "close_hfq",
    "open_adj",
    "high_adj",
    "low_adj",
    "vwap_adj",
    "amount",
    "volume",
    "log_amount",
    "c2c_ret",
    "mkt_cap",
    "circ_mv",
    "pe_ratio_ttm",
    "pb_ratio_lf",
    "ps_ratio_ttm",
    "turnover_rate",
    "log_mkt_cap",
    "log_circ_mv",
    "num_trades",
    "avg_trade_size",
    "log_num_trades",
    "pre_close",
    "close_change",
    "daily_derived_returns_intra",
    "industry_code",
    "stock_listed_days",
)

# 全历史算子无法用有限预热窗截断，冻结字典禁用；自定义表达式出现时强制 warmup_start=0
_FULL_HISTORY_OPS: frozenset[str] = frozenset(
    {
        "rank_ts",
        "pct_rank_ts",
        "dense_rank_ts",
        "pct_dense_rank_ts",
        "ts_cumprod",
        "ts_cumsum",
        "ts_ffill",
        "ts_dense_rank",
        "ts_pct_dense_rank",
    }
)

# 严禁进入一级纯 rq 白盒字典的跨域 / 风险 / 标签 / 前视字段前缀与名称
_FORBIDDEN_FIELD_PREFIXES: tuple[str, ...] = (
    "barra_",
    "spec_ret",
    "vwap_open_30m",
    "y_idio_",
    "bench_",
    "sub_barra_",
    "can_buy_",
    "can_sell_",
    "limit_up",
    "limit_down",
)
_FORBIDDEN_EXACT_FIELDS: frozenset[str] = frozenset(
    {
        "BETA",
        "BTOP",
        "EARNYILD",
        "GROWTH",
        "LEVERAGE",
        "LIQUIDTY",
        "LIQUIDITY",
        "MOMENTUM",
        "RESVOL",
        "SIZE",
        "SIZENL",
        "country",
        "r_exec_next",
        "y_1",
        "y_2",
        "y_5",
        "y_10",
        "y_20",
        "is_suspended",
        "is_st",
        "ex_cum_factor",
        "open_raw",
        "close_raw",
        "high_raw",
        "low_raw",
        "pre_close_raw",
    }
)

MatchTier = Literal["high_fidelity", "partial", "unmatched"]


def _is_forbidden_field(name: str) -> bool:
    if name in _FORBIDDEN_EXACT_FIELDS:
        return True
    if name.startswith(_FORBIDDEN_FIELD_PREFIXES):
        return True
    return bool(re.fullmatch(r"y_(?:idio_)?[0-9]+", name))


def assert_pure_rq_fields(fields: Sequence[str] | set[str]) -> None:
    """校验字段集合中不含任何 Barra、特质收益、标签或辅助执行字段。"""
    bad = sorted({str(f) for f in fields if _is_forbidden_field(str(f))})
    if bad:
        raise LookaheadViolationError(
            f"一级白盒字典严禁引用非纯 rq 因果字段（如 Barra/标签/未来辅助字段）: {bad}"
        )


def load_pure_rq_panel(
    *,
    root: Path | None = None,
    version: str = "rq",
    fields_subset: Sequence[str] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    panel_dir: Path | None = None,
    validate_cache: bool = True,
    load_labels: bool = False,
) -> Panel:
    """加载纯 `rq` 面板并显式禁用 `RiskView` 自动挂载，防止 Barra 字段泄漏。"""
    profile = StocksProfile(root=root)
    req_fields = list(fields_subset) if fields_subset is not None else list(PURE_RQ_CAUSAL_FIELDS)
    assert_pure_rq_fields(req_fields)
    spec = PanelSpec(
        version=version,
        fields_subset=req_fields,
        load_labels=load_labels,
        start_date=start_date,
        end_date=end_date,
        panel_dir=panel_dir,
        extra={"attach_risk_view": False, "validate_cache": validate_cache},
    )
    panel = profile.load_panel(spec)
    assert_pure_rq_fields(list(panel.fields.keys()))
    return panel


@dataclass(frozen=True)
class CandidateExpr:
    """冻结、规范化且通过 Rust 静态校验的单条白盒候选表达式。"""

    candidate_id: int
    raw_expr: str
    resolved_expr: str
    canon_expr: str
    canon_hash: str
    family: str
    lookback: int
    field_windows: dict[str, int]
    operators: tuple[str, ...]
    n_nodes: int
    depth: int
    requires_full_history: bool = False


@dataclass(frozen=True)
class DictionaryAuditStats:
    """白盒字典构造与去重审计统计。"""

    raw_count: int
    alias_count: int
    invalid_count: int
    degenerate_count: int
    full_history_rejected_count: int
    exact_duplicate_count: int
    near_duplicate_count: int
    effective_count: int
    dictionary_hash: str
    rejected_reasons: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class WhiteboxDictionary:
    """冻结的一级纯 `rq` 白盒候选表达式字典。"""

    candidates: tuple[CandidateExpr, ...]
    allowed_fields: tuple[str, ...]
    stats: DictionaryAuditStats

    @property
    def size(self) -> int:
        return len(self.candidates)

    def to_manifest(self) -> dict[str, Any]:
        return {
            "dictionary_hash": self.stats.dictionary_hash,
            "allowed_fields": list(self.allowed_fields),
            "stats": {
                "raw_count": self.stats.raw_count,
                "alias_count": self.stats.alias_count,
                "invalid_count": self.stats.invalid_count,
                "degenerate_count": self.stats.degenerate_count,
                "full_history_rejected_count": self.stats.full_history_rejected_count,
                "exact_duplicate_count": self.stats.exact_duplicate_count,
                "near_duplicate_count": self.stats.near_duplicate_count,
                "effective_count": self.stats.effective_count,
            },
            "candidates": [
                {
                    "candidate_id": c.candidate_id,
                    "canon_expr": c.canon_expr,
                    "canon_hash": c.canon_hash,
                    "family": c.family,
                    "lookback": c.lookback,
                    "n_nodes": c.n_nodes,
                    "depth": c.depth,
                    "fields": sorted(c.field_windows.keys()),
                }
                for c in self.candidates
            ],
        }


def _generate_default_whitebox_specs() -> list[tuple[str, str]]:
    """生成覆盖 9 大经典量价/估值/换手/微观结构/行业中性家族的纯 `rq` 候选表达式。

    目标产出 > 300 条经 Rust 校验、代数规范化且非退化的独立白盒公式。
    """
    specs: list[tuple[str, str]] = []

    # 1. 动量与多周期收益 (momentum)
    for w in (1, 2, 3, 5, 10, 15, 20, 30, 40, 60, 90, 120):
        specs.append(("momentum", f"pct_change(close_hfq, {w})"))
        if w >= 2:
            specs.append(("momentum", f"log_return(close_hfq, {w})"))
    for w in (3, 5, 10, 20, 40, 60):
        specs.append(("momentum", f"ts_mean(c2c_ret, {w})"))
        specs.append(("momentum", f"ts_ema(c2c_ret, {w})"))
        specs.append(("momentum", f"ts_decay_linear(c2c_ret, {w})"))
    for w in (5, 10, 20, 60):
        specs.append(("momentum", f"ts_median(c2c_ret, {w})"))
        specs.append(("momentum", f"ts_mean(sign(c2c_ret), {w})"))
        specs.append(
            ("momentum", f"sub(pct_change(close_hfq, {w}), pct_change(close_hfq, {w * 2}))")
        )
    # 加速度 / 均线交叉
    for s_w, l_w in ((5, 20), (5, 60), (10, 30), (10, 60), (20, 60), (20, 120)):
        specs.append(
            ("momentum", f"subc(div(ts_mean(close_hfq, {s_w}), ts_mean(close_hfq, {l_w})), 1.0)")
        )
        specs.append(
            ("momentum", f"subc(div(ts_ema(close_hfq, {s_w}), ts_ema(close_hfq, {l_w})), 1.0)")
        )

    # 2. 日内结构、隔夜跳空与反转 (reversal_intraday)
    specs.append(("reversal_intraday", "daily_derived_returns_intra"))
    specs.append(("reversal_intraday", "subc(div(open_adj, delay(close_hfq, 1)), 1.0)"))
    specs.append(("reversal_intraday", "subc(div(close_hfq, vwap_adj), 1.0)"))
    specs.append(("reversal_intraday", "subc(div(open_adj, vwap_adj), 1.0)"))
    specs.append(
        ("reversal_intraday", "div(sub(close_hfq, low_adj), addc(sub(high_adj, low_adj), 1e-8))")
    )
    specs.append(
        ("reversal_intraday", "div(sub(high_adj, close_hfq), addc(sub(high_adj, low_adj), 1e-8))")
    )
    specs.append(
        ("reversal_intraday", "div(sub(close_hfq, open_adj), addc(sub(high_adj, low_adj), 1e-8))")
    )
    specs.append(
        (
            "reversal_intraday",
            "div(sub(high_adj, max2(open_adj, close_hfq)), addc(close_hfq, 1e-8))",
        )
    )
    specs.append(
        ("reversal_intraday", "div(sub(min2(open_adj, close_hfq), low_adj), addc(close_hfq, 1e-8))")
    )
    specs.append(("reversal_intraday", "div(close_change, addc(pre_close, 1e-8))"))
    for w in (3, 5, 10, 20, 40, 60):
        specs.append(("reversal_intraday", f"ts_mean(daily_derived_returns_intra, {w})"))
        specs.append(
            ("reversal_intraday", f"ts_mean(subc(div(open_adj, delay(close_hfq, 1)), 1.0), {w})")
        )
        specs.append(("reversal_intraday", f"ts_mean(subc(div(close_hfq, vwap_adj), 1.0), {w})"))
        specs.append(
            (
                "reversal_intraday",
                f"ts_mean(div(sub(close_hfq, low_adj), addc(sub(high_adj, low_adj), 1e-8)), {w})",
            )
        )
        specs.append(("reversal_intraday", f"ts_decay_linear(daily_derived_returns_intra, {w})"))
        specs.append(("reversal_intraday", f"ts_std(daily_derived_returns_intra, {w})"))
    for w in (5, 10, 20):
        specs.append(
            (
                "reversal_intraday",
                f"sub(ts_mean(daily_derived_returns_intra, {w}), ts_mean(subc(div(open_adj, delay(close_hfq, 1)), 1.0), {w}))",
            )
        )
        specs.append(
            (
                "reversal_intraday",
                f"ts_sum(abs(subc(div(open_adj, delay(close_hfq, 1)), 1.0)), {w})",
            )
        )

    # 3. 波动率、振幅与高阶矩 (volatility)
    for w in (5, 10, 15, 20, 30, 40, 60, 120):
        specs.append(("volatility", f"ts_std(c2c_ret, {w})"))
    for w in (5, 10, 20, 40, 60):
        specs.append(("volatility", f"ts_mad(c2c_ret, {w})"))
        specs.append(("volatility", f"ts_skew(c2c_ret, {w})"))
        specs.append(("volatility", f"ts_kurt(c2c_ret, {w})"))
        specs.append(
            ("volatility", f"ts_mean(div(sub(high_adj, low_adj), addc(close_hfq, 1e-8)), {w})")
        )
        specs.append(
            ("volatility", f"ts_std(div(sub(high_adj, low_adj), addc(close_hfq, 1e-8)), {w})")
        )
        specs.append(("volatility", f"ts_max(abs(c2c_ret), {w})"))
        specs.append(("volatility", f"ts_mean(square(relu(neg(c2c_ret))), {w})"))
        specs.append(("volatility", f"ts_mean(square(relu(c2c_ret)), {w})"))
    for s_w, l_w in ((5, 20), (5, 60), (10, 40), (10, 60), (20, 60), (20, 120)):
        specs.append(
            ("volatility", f"div(ts_std(c2c_ret, {s_w}), addc(ts_std(c2c_ret, {l_w}), 1e-8))")
        )
    for w in (10, 20, 60):
        specs.append(
            (
                "volatility",
                f"div(sub(ts_max(high_adj, {w}), ts_min(low_adj, {w})), addc(ts_mean(close_hfq, {w}), 1e-8))",
            )
        )
        specs.append(
            ("volatility", f"ts_mean(div(sub(high_adj, low_adj), addc(vwap_adj, 1e-8)), {w})")
        )

    # 4. 流动性、成交额与换手率 (liquidity)
    specs.append(("liquidity", "log_amount"))
    specs.append(("liquidity", "turnover_rate"))
    for w in (3, 5, 10, 20, 40, 60, 120):
        specs.append(("liquidity", f"ts_mean(log_amount, {w})"))
        specs.append(("liquidity", f"ts_mean(turnover_rate, {w})"))
    for w in (5, 10, 20, 40, 60):
        specs.append(("liquidity", f"ts_std(turnover_rate, {w})"))
        specs.append(("liquidity", f"ts_std(log_amount, {w})"))
        specs.append(("liquidity", f"div(volume, addc(ts_mean(volume, {w}), 1e-8))"))
        specs.append(("liquidity", f"div(amount, addc(ts_mean(amount, {w}), 1e-8))"))
        specs.append(("liquidity", f"div(turnover_rate, addc(ts_mean(turnover_rate, {w}), 1e-8))"))
        specs.append(("liquidity", f"ts_mean(div(abs(c2c_ret), addc(amount, 1e-6)), {w})"))
        specs.append(("liquidity", f"ts_zscore(log_amount, {w})"))
        specs.append(("liquidity", f"ts_zscore(turnover_rate, {w})"))
        specs.append(("liquidity", f"ts_rank(turnover_rate, {w})"))
        specs.append(("liquidity", f"ts_rank(log_amount, {w})"))
    for s_w, l_w in ((5, 20), (5, 60), (10, 60), (20, 60)):
        specs.append(
            (
                "liquidity",
                f"div(ts_mean(turnover_rate, {s_w}), addc(ts_mean(turnover_rate, {l_w}), 1e-8))",
            )
        )
        specs.append(
            ("liquidity", f"div(ts_mean(amount, {s_w}), addc(ts_mean(amount, {l_w}), 1e-8))")
        )

    # 5. 量价相关性与成交微观结构 (price_volume_micro)
    specs.append(("price_volume_micro", "avg_trade_size"))
    specs.append(("price_volume_micro", "log_num_trades"))
    for w in (5, 10, 15, 20, 30, 60):
        specs.append(("price_volume_micro", f"ts_corr(close_hfq, volume, {w})"))
        specs.append(("price_volume_micro", f"ts_corr(c2c_ret, turnover_rate, {w})"))
        specs.append(("price_volume_micro", f"ts_corr(c2c_ret, log_amount, {w})"))
        specs.append(
            ("price_volume_micro", f"ts_corr(daily_derived_returns_intra, turnover_rate, {w})")
        )
        specs.append(("price_volume_micro", f"ts_mean(log_num_trades, {w})"))
        specs.append(("price_volume_micro", f"ts_mean(slog(avg_trade_size), {w})"))
        specs.append(
            ("price_volume_micro", f"div(num_trades, addc(ts_mean(num_trades, {w}), 1e-8))")
        )
        specs.append(
            ("price_volume_micro", f"div(avg_trade_size, addc(ts_mean(avg_trade_size, {w}), 1e-8))")
        )
    for w in (5, 10, 20, 40):
        specs.append(("price_volume_micro", f"ts_cov(c2c_ret, log_amount, {w})"))
        specs.append(("price_volume_micro", f"ts_corr(close_hfq, log_num_trades, {w})"))
        specs.append(("price_volume_micro", f"ts_corr(high_adj, volume, {w})"))
        specs.append(("price_volume_micro", f"ts_corr(low_adj, volume, {w})"))
        specs.append(
            (
                "price_volume_micro",
                f"ts_mean(mul(c2c_ret, div(volume, addc(ts_mean(volume, {w}), 1e-8))), {w})",
            )
        )
        specs.append(("price_volume_micro", f"ts_std(slog(avg_trade_size), {w})"))
        specs.append(("price_volume_micro", f"ts_zscore(log_num_trades, {w})"))
        specs.append(
            ("price_volume_micro", f"ts_corr(pct_change(close_hfq, 1), pct_change(volume, 1), {w})")
        )

    # 6. 价格位置、通道与极值时间 (price_position)
    for w in (5, 10, 20, 40, 60, 120):
        specs.append(("price_position", f"ts_rank(close_hfq, {w})"))
        specs.append(("price_position", f"ts_zscore(close_hfq, {w})"))
        specs.append(
            ("price_position", f"subc(div(close_hfq, addc(ts_mean(close_hfq, {w}), 1e-8)), 1.0)")
        )
        specs.append(("price_position", f"div(close_hfq, addc(ts_max(high_adj, {w}), 1e-8))"))
        specs.append(("price_position", f"div(close_hfq, addc(ts_min(low_adj, {w}), 1e-8))"))
        specs.append(
            (
                "price_position",
                f"div(sub(close_hfq, ts_min(low_adj, {w})), addc(sub(ts_max(high_adj, {w}), ts_min(low_adj, {w})), 1e-8))",
            )
        )
        specs.append(("price_position", f"divc(ts_argmax(high_adj, {w}), {float(w)})"))
        specs.append(("price_position", f"divc(ts_argmin(low_adj, {w}), {float(w)})"))
    for w in (10, 20, 60):
        specs.append(
            (
                "price_position",
                f"div(sub(close_hfq, ts_mean(close_hfq, {w})), addc(ts_std(close_hfq, {w}), 1e-8))",
            )
        )
        specs.append(
            ("price_position", f"subc(div(vwap_adj, addc(ts_mean(vwap_adj, {w}), 1e-8)), 1.0)")
        )

    # 7. 估值与市值因子 (valuation_size)
    specs.extend(
        [
            ("valuation_size", "log_mkt_cap"),
            ("valuation_size", "log_circ_mv"),
            ("valuation_size", "square(cs_zscore(log_mkt_cap))"),
            ("valuation_size", "cube(cs_zscore(log_mkt_cap))"),
            ("valuation_size", "inv(pe_ratio_ttm)"),
            ("valuation_size", "inv(pb_ratio_lf)"),
            ("valuation_size", "inv(ps_ratio_ttm)"),
            ("valuation_size", "div(circ_mv, addc(mkt_cap, 1e-8))"),
            ("valuation_size", "div(amount, addc(circ_mv, 1e-8))"),
            ("valuation_size", "div(amount, addc(mkt_cap, 1e-8))"),
            ("valuation_size", "cs_rank(inv(pe_ratio_ttm))"),
            ("valuation_size", "cs_rank(inv(pb_ratio_lf))"),
            ("valuation_size", "cs_rank(inv(ps_ratio_ttm))"),
            ("valuation_size", "slog(pe_ratio_ttm)"),
            ("valuation_size", "slog(pb_ratio_lf)"),
            ("valuation_size", "slog(ps_ratio_ttm)"),
            ("valuation_size", "mul(inv(pe_ratio_ttm), inv(pb_ratio_lf))"),
            ("valuation_size", "div(pb_ratio_lf, addc(pe_ratio_ttm, 1e-8))"),
        ]
    )
    for w in (5, 20, 60):
        specs.append(("valuation_size", f"ts_mean(div(amount, addc(circ_mv, 1e-8)), {w})"))
        specs.append(("valuation_size", f"ts_zscore(inv(pb_ratio_lf), {w})"))
        specs.append(("valuation_size", f"ts_zscore(inv(pe_ratio_ttm), {w})"))
        specs.append(("valuation_size", f"pct_change(mkt_cap, {w})"))

    # 8. 行业内相对因子 (industry_relative)
    ind_base_exprs = (
        "c2c_ret",
        "pct_change(close_hfq, 5)",
        "pct_change(close_hfq, 20)",
        "pct_change(close_hfq, 60)",
        "daily_derived_returns_intra",
        "ts_std(c2c_ret, 20)",
        "ts_mean(turnover_rate, 20)",
        "ts_mean(log_amount, 20)",
        "ts_mean(div(abs(c2c_ret), addc(amount, 1e-6)), 20)",
        "log_mkt_cap",
        "inv(pe_ratio_ttm)",
        "inv(pb_ratio_lf)",
        "inv(ps_ratio_ttm)",
        "subc(div(close_hfq, vwap_adj), 1.0)",
        "ts_corr(close_hfq, volume, 20)",
        "ts_rank(close_hfq, 20)",
    )
    for expr in ind_base_exprs:
        specs.append(("industry_relative", f"group_demean({expr}, industry_code)"))
        specs.append(("industry_relative", f"group_zscore({expr}, industry_code)"))
        specs.append(("industry_relative", f"group_rank({expr}, industry_code)"))

    # 9. 技术与复合量价因子 (composite_technical)
    for w in (5, 10, 20, 60):
        # 波动率调整动量 (Sharpe-like)
        specs.append(
            (
                "composite_technical",
                f"div(pct_change(close_hfq, {w}), addc(ts_std(c2c_ret, {w}), 1e-8))",
            )
        )
        specs.append(
            ("composite_technical", f"div(ts_mean(c2c_ret, {w}), addc(ts_std(c2c_ret, {w}), 1e-8))")
        )
        # RSI 近似: 上涨均值 / 总绝对收益均值
        specs.append(
            (
                "composite_technical",
                f"div(ts_mean(relu(c2c_ret), {w}), addc(ts_mean(abs(c2c_ret), {w}), 1e-8))",
            )
        )
        # 趋势效率比 (Kaufman Efficiency Ratio)
        specs.append(
            (
                "composite_technical",
                f"div(abs(delta(close_hfq, {w})), addc(ts_sum(abs(delta(close_hfq, 1)), {w}), 1e-8))",
            )
        )
        # 成交额加权收益率近似
        specs.append(
            (
                "composite_technical",
                f"div(ts_sum(mul(c2c_ret, amount), {w}), addc(ts_sum(amount, {w}), 1e-6))",
            )
        )
        # 换手调整反转
        specs.append(
            ("composite_technical", f"mul(pct_change(close_hfq, {w}), ts_mean(turnover_rate, {w}))")
        )
        # 波动率与偏度交互
        specs.append(("composite_technical", f"mul(ts_std(c2c_ret, {w}), ts_skew(c2c_ret, {w}))"))
        # 成交笔数驱动的收益加权
        specs.append(
            (
                "composite_technical",
                f"div(ts_sum(mul(c2c_ret, num_trades), {w}), addc(ts_sum(num_trades, {w}), 1e-6))",
            )
        )

    return specs


def build_whitebox_dictionary(
    *,
    candidates: Sequence[str | tuple[str, str]] | None = None,
    allowed_fields: Sequence[str] | None = None,
    aliases: Mapping[str, str] | None = None,
    min_candidates: int = 250,
    max_lookback_cap: int | None = None,
) -> WhiteboxDictionary:
    """构建并经 Rust `Engine` 解析器/类型检查/规范化验证的冻结白盒字典。

    Args:
        candidates: 自定义候选列表（字符串或 ``(family, expr)``）；缺省使用内置纯 `rq` 字典（>300 条）。
        allowed_fields: 允许引用的纯 `rq` 字段集合；缺省为 `PURE_RQ_CAUSAL_FIELDS`。
        aliases: 表达式变量别名表；缺省为 `RQ_VARIABLE_ALIASES`。
        min_candidates: 默认字典最低有效去重数要求（自定义子集测试可显式传 0 或 1）。
        max_lookback_cap: 可选最大回看期上限，超限表达式会被拒绝。
    """
    fields_tuple = (
        tuple(str(f) for f in allowed_fields)
        if allowed_fields is not None
        else PURE_RQ_CAUSAL_FIELDS
    )
    assert_pure_rq_fields(fields_tuple)
    fields_set = set(fields_tuple)
    alias_table = dict(aliases) if aliases is not None else dict(RQ_VARIABLE_ALIASES)
    # 严禁别名表把标识符重写到非纯 rq 字段
    alias_table = {k: v for k, v in alias_table.items() if not _is_forbidden_field(v)}

    raw_specs: list[tuple[str, str]]
    if candidates is None:
        raw_specs = _generate_default_whitebox_specs()
    else:
        raw_specs = []
        for item in candidates:
            if isinstance(item, tuple):
                raw_specs.append((str(item[0]), str(item[1])))
            else:
                raw_specs.append(("custom", str(item)))

    raw_count = len(raw_specs)
    alias_count = 0
    invalid_count = 0
    degenerate_count = 0
    full_hist_rejected = 0
    exact_dup_count = 0
    rejected_reasons: dict[str, str] = {}
    seen_hashes: set[str] = set()
    accepted: list[CandidateExpr] = []

    for family, raw_expr in raw_specs:
        raw_s = raw_expr.strip()
        if not raw_s:
            invalid_count += 1
            rejected_reasons[raw_expr] = "empty_expr"
            continue

        # 拦截表达式中直接出现的禁止字段
        tokens = set(_IDENT_RE.findall(raw_s))
        forbidden_tokens = sorted(t for t in tokens if _is_forbidden_field(t))
        if forbidden_tokens:
            invalid_count += 1
            rejected_reasons[raw_s] = f"forbidden_fields:{','.join(forbidden_tokens)}"
            continue

        resolved_expr, alias_rep = resolve_expression_aliases(
            raw_s, fields_set, aliases=alias_table
        )
        if alias_rep.applied_count > 0:
            alias_count += 1

        check = factorlib_core.check_expr(
            resolved_expr, list(fields_tuple), require_series_root=True
        )
        if not check["valid"]:
            invalid_count += 1
            rejected_reasons[raw_s] = f"invalid:{check['error']}"
            continue
        valid_check = cast("dict[str, Any]", check)

        if bool(valid_check["is_degenerate"]):
            degenerate_count += 1
            rejected_reasons[raw_s] = "degenerate"
            continue

        ops_tuple = tuple(str(op) for op in valid_check["operators"])
        req_full = any(op in _FULL_HISTORY_OPS for op in ops_tuple)
        if req_full and candidates is None:
            full_hist_rejected += 1
            rejected_reasons[raw_s] = "full_history_operator_disallowed"
            continue

        lookback = int(valid_check["lookback"])
        if max_lookback_cap is not None and lookback > max_lookback_cap:
            invalid_count += 1
            rejected_reasons[raw_s] = f"lookback_exceeds_cap:{lookback}>{max_lookback_cap}"
            continue

        canon_hash = str(valid_check["canon_hash"])
        canon_expr = str(valid_check["canon_expr"])
        if canon_hash in seen_hashes:
            exact_dup_count += 1
            continue
        seen_hashes.add(canon_hash)

        accepted.append(
            CandidateExpr(
                candidate_id=len(accepted),
                raw_expr=raw_s,
                resolved_expr=resolved_expr,
                canon_expr=canon_expr,
                canon_hash=canon_hash,
                family=family,
                lookback=lookback,
                field_windows={str(k): int(v) for k, v in valid_check["field_windows"].items()},
                operators=ops_tuple,
                n_nodes=int(valid_check["n_nodes"]),
                depth=int(valid_check["depth"]),
                requires_full_history=req_full,
            )
        )

    if len(accepted) < min_candidates:
        raise ConfigError(f"有效去重白盒候选数 ({len(accepted)}) 低于最低要求 ({min_candidates})")

    hash_payload = "\n".join(
        f"{c.canon_hash}:{c.canon_expr}" for c in sorted(accepted, key=lambda x: x.canon_hash)
    )
    dict_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()[:16]

    stats_obj = DictionaryAuditStats(
        raw_count=raw_count,
        alias_count=alias_count,
        invalid_count=invalid_count,
        degenerate_count=degenerate_count,
        full_history_rejected_count=full_hist_rejected,
        exact_duplicate_count=exact_dup_count,
        near_duplicate_count=0,
        effective_count=len(accepted),
        dictionary_hash=dict_hash,
        rejected_reasons=rejected_reasons,
    )
    return WhiteboxDictionary(
        candidates=tuple(accepted),
        allowed_fields=fields_tuple,
        stats=stats_obj,
    )


def deduplicate_numerical_near_duplicates(
    dictionary: WhiteboxDictionary,
    panel: Panel,
    *,
    threshold: float = 0.999,
    sample_dates: int = 60,
    date_chunk_size: int = 60,
    candidate_batch_size: int = 32,
    min_names: int = 10,
    cache_mb: int = 256,
) -> WhiteboxDictionary:
    """在样本前缀上执行数值近似重复去重（``|Spearman| >= threshold``），更新审计计数。"""
    if dictionary.size <= 1:
        return dictionary
    assert_pure_rq_fields(list(panel.fields.keys()))
    n_t = min(int(panel.T), max(1, int(sample_dates)))
    start_t = max(0, n_t - min(n_t, int(date_chunk_size)))
    end_t = n_t

    cands = list(dictionary.candidates)
    mats: list[np.ndarray | None] = [None] * len(cands)
    for orig_indices, _batch_cands, batch_mats in _iter_evaluated_candidate_batches(
        panel=panel,
        candidates=cands,
        chunk_start=start_t,
        chunk_end=end_t,
        batch_size=candidate_batch_size,
        cache_mb=cache_mb,
    ):
        for orig_i, mat in zip(orig_indices, batch_mats, strict=True):
            # 紧凑保存采样窗口用于近似去重比较
            mats[orig_i] = np.asarray(mat, dtype=np.float32)

    keep: list[CandidateExpr] = []
    keep_mats: list[np.ndarray] = []
    mask_sub = np.asarray(panel.mask[start_t:end_t], dtype=bool)
    near_dup = 0
    for cand, mat in zip(cands, mats, strict=True):
        assert mat is not None
        is_dup = False
        mat64 = np.asarray(mat, dtype=np.float64)
        for prev_mat in keep_mats:
            daily_rho = daily_spearman_accelerated(
                mat64, np.asarray(prev_mat, dtype=np.float64), mask_sub, min_names=min_names
            )
            fin = daily_rho[np.isfinite(daily_rho)]
            if fin.size > 0 and abs(float(np.mean(fin))) >= threshold:
                is_dup = True
                break
        if is_dup:
            near_dup += 1
        else:
            keep.append(
                CandidateExpr(
                    candidate_id=len(keep),
                    raw_expr=cand.raw_expr,
                    resolved_expr=cand.resolved_expr,
                    canon_expr=cand.canon_expr,
                    canon_hash=cand.canon_hash,
                    family=cand.family,
                    lookback=cand.lookback,
                    field_windows=cand.field_windows,
                    operators=cand.operators,
                    n_nodes=cand.n_nodes,
                    depth=cand.depth,
                    requires_full_history=cand.requires_full_history,
                )
            )
            keep_mats.append(mat)

    hash_payload = "\n".join(
        f"{c.canon_hash}:{c.canon_expr}" for c in sorted(keep, key=lambda x: x.canon_hash)
    )
    dict_hash = hashlib.sha256(hash_payload.encode("utf-8")).hexdigest()[:16]
    old = dictionary.stats
    new_stats = DictionaryAuditStats(
        raw_count=old.raw_count,
        alias_count=old.alias_count,
        invalid_count=old.invalid_count,
        degenerate_count=old.degenerate_count,
        full_history_rejected_count=old.full_history_rejected_count,
        exact_duplicate_count=old.exact_duplicate_count,
        near_duplicate_count=old.near_duplicate_count + near_dup,
        effective_count=len(keep),
        dictionary_hash=dict_hash,
        rejected_reasons=dict(old.rejected_reasons),
    )
    return WhiteboxDictionary(
        candidates=tuple(keep),
        allowed_fields=dictionary.allowed_fields,
        stats=new_stats,
    )


# 递推 IIR 算子（如 ts_ema）具有无限脉冲响应，有限窗口截断会产生边界偏差，
# 保留在冻结字典中，但分块求值时强制从第 0 日起算以保证与全历史严格一致。
_RECURSIVE_IIR_OPS: frozenset[str] = frozenset({"ts_ema"})


def _requires_full_warmup(cand: CandidateExpr) -> bool:
    return cand.requires_full_history or any(op in _RECURSIVE_IIR_OPS for op in cand.operators)


def _iter_evaluated_candidate_batches(
    *,
    panel: Panel,
    candidates: Sequence[CandidateExpr],
    chunk_start: int,
    chunk_end: int,
    batch_size: int,
    cache_mb: int,
    extra_warmup: int = 0,
) -> Iterator[tuple[list[int], list[CandidateExpr], list[np.ndarray]]]:
    """按候选批次调用 Rust `Engine.eval_batch`，严格前置回看预热并批次清缓存。

    将有限回看期候选与全历史/递推 IIR 候选分桶批处理，避免少量 `ts_ema` 候选迫使
    整个批次从第 0 日重算；同时仅加载本批次所需纯 `rq` 字段并在 `finally` 中清空缓存。
    """
    step = max(1, int(batch_size))
    finite_idx: list[int] = []
    full_idx: list[int] = []
    for i, cand in enumerate(candidates):
        if _requires_full_warmup(cand):
            full_idx.append(i)
        else:
            finite_idx.append(i)

    # 有限回看候选按 lookback 升序分桶，最小化每批切片预热长度
    finite_idx.sort(key=lambda i: (candidates[i].lookback, i))

    batches: list[list[int]] = []
    for start in range(0, len(finite_idx), step):
        batches.append(finite_idx[start : start + step])
    for start in range(0, len(full_idx), step):
        batches.append(full_idx[start : start + step])

    for orig_indices in batches:
        batch_cands = [candidates[i] for i in orig_indices]
        if any(_requires_full_warmup(c) for c in batch_cands):
            warmup_start = 0
        else:
            max_lb = max((c.lookback for c in batch_cands), default=0) + max(0, int(extra_warmup))
            warmup_start = max(0, int(chunk_start) - max_lb)

        needed_fields: set[str] = set()
        for c in batch_cands:
            needed_fields.update(c.field_windows.keys())
        missing = sorted(f for f in needed_fields if f not in panel.fields)
        if missing:
            raise DataAlignmentError(f"纯 rq 面板缺少白盒候选所需字段: {missing}")
        assert_pure_rq_fields(list(needed_fields))

        slice_fields = {
            name: np.asfortranarray(panel.fields[name][warmup_start:chunk_end], dtype=np.float64)
            for name in sorted(needed_fields)
        }
        slice_mask = np.asfortranarray(panel.mask[warmup_start:chunk_end], dtype=bool)
        slice_dates = [str(d)[:10] for d in panel.dates[warmup_start:chunk_end]]

        engine = factorlib_core.Engine(
            slice_fields,
            slice_mask,
            labels=None,
            dates=slice_dates,
            symbols=list(panel.symbols),
            cache_mb=max(16, int(cache_mb)),
            n_threads=0,
        )
        exprs = [c.canon_expr for c in batch_cands]
        offset = int(chunk_start) - warmup_start
        chunk_len = int(chunk_end) - int(chunk_start)
        try:
            raw_mats = engine.eval_batch(exprs, use_cache=True, canonicalize=False)
            sliced = [
                np.asarray(m[offset : offset + chunk_len], dtype=np.float64) for m in raw_mats
            ]
        finally:
            engine.clear_cache()

        yield orig_indices, batch_cands, sliced


def _exact_spearman_1d(x: np.ndarray, y: np.ndarray, min_names: int) -> float:
    if x.size < min_names:
        return float("nan")
    rx = np.asarray(stats.rankdata(x, method="average"), dtype=np.float64)
    ry = np.asarray(stats.rankdata(y, method="average"), dtype=np.float64)
    cx = rx - float(np.mean(rx))
    cy = ry - float(np.mean(ry))
    nx = float(np.linalg.norm(cx))
    ny = float(np.linalg.norm(cy))
    if nx <= _EPS or ny <= _EPS:
        return float("nan")
    val = float(np.dot(cx, cy) / (nx * ny))
    return float(min(max(val, -1.0), 1.0))


def daily_spearman_exact(
    a: np.ndarray,
    b: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    min_names: int = 5,
) -> np.ndarray:
    """参照实现：基于 `scipy.stats.rankdata(method='average')` 逐日计算共同有效样本 Spearman。"""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape or a_arr.ndim != 2:
        raise DataAlignmentError(f"输入形状必须为一致二维矩阵，实际 {a_arr.shape} vs {b_arr.shape}")
    n_t, n_n = a_arr.shape
    m_arr = np.ones((n_t, n_n), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    out = np.full(n_t, np.nan, dtype=np.float64)
    for t in range(n_t):
        ok = np.isfinite(a_arr[t]) & np.isfinite(b_arr[t]) & m_arr[t]
        if int(np.count_nonzero(ok)) < min_names:
            continue
        out[t] = _exact_spearman_1d(a_arr[t, ok], b_arr[t, ok], min_names)
    return out


def daily_spearman_accelerated(
    a: np.ndarray,
    b: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    min_names: int = 5,
) -> np.ndarray:
    """加速实现：使用精确并列平均秩单位化 + 共同有效掩码分组快速点积。"""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if a_arr.shape != b_arr.shape or a_arr.ndim != 2:
        raise DataAlignmentError(f"输入形状必须为一致二维矩阵，实际 {a_arr.shape} vs {b_arr.shape}")
    n_t, n_n = a_arr.shape
    m_arr = np.ones((n_t, n_n), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    out = np.full(n_t, np.nan, dtype=np.float64)
    for t in range(n_t):
        ok = np.isfinite(a_arr[t]) & np.isfinite(b_arr[t]) & m_arr[t]
        if int(np.count_nonzero(ok)) < min_names:
            continue
        zx = _average_rank_1d_zscore(a_arr[t, ok])
        zy = _average_rank_1d_zscore(b_arr[t, ok])
        if zx is None or zy is None:
            continue
        out[t] = float(min(max(float(np.dot(zx, zy)), -1.0), 1.0))
    return out


def cross_sectional_spearman_batch_day(
    anon_day: np.ndarray,
    cand_day: np.ndarray,
    mask_day: np.ndarray,
    *,
    min_names: int = 5,
) -> np.ndarray:
    """单日批量计算 `(F, N)` 与 `(C, N)` 之间的精确共同有效样本 Spearman 矩阵 `(F, C)`。

    对具有完全相同有效掩码签名的匿名因子与候选分别聚合为矩阵，对同掩码组执行 BLAS
    矩阵乘 ``Z_f @ Z_c.T``；不同掩码签名配对通过预排序索引上的 O(F*M) 精确前缀和
    更新并列平均秩后再行 BLAS 矩阵乘，保证与 `scipy.stats.rankdata` 保持 `< 1e-12` 一致。
    """
    return _cross_sectional_spearman_batch_day(anon_day, cand_day, mask_day, min_names=min_names)


def bh_fdr_adjust(p_values: np.ndarray, *, family_size: int | None = None) -> np.ndarray:
    """Benjamini-Hochberg FDR q-value 校正，支持显式指定完整检验族大小 ``m``。"""
    p = np.asarray(p_values, dtype=np.float64).ravel()
    n = int(p.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    m = max(int(family_size) if family_size is not None else n, n)
    q = np.full(n, 1.0, dtype=np.float64)
    fin_idx = np.flatnonzero(np.isfinite(p))
    if fin_idx.size == 0:
        return np.full(n, np.nan, dtype=np.float64)
    order = fin_idx[np.argsort(p[fin_idx], kind="mergesort")]
    p_sorted = np.clip(p[order], 0.0, 1.0)
    ranks = np.arange(1, p_sorted.size + 1, dtype=np.float64)
    raw_q = p_sorted * (float(m) / ranks)
    # 从后向前取累积最小值确保单调性
    monotone_q = np.minimum.accumulate(raw_q[::-1])[::-1]
    q[order] = np.clip(monotone_q, 0.0, 1.0)
    q[~np.isfinite(p)] = np.nan
    return q


def _corr_series_stats(
    series: np.ndarray,
    *,
    n_time_blocks: int = 4,
    nw_max_lags: int | None = None,
) -> tuple[float, float, float, float, float, int, float, float, float, float]:
    """计算日相关序列的均值、std、NW 调整 t/p、有效样本量与时间分块稳定性。"""
    clean = series[np.isfinite(series)]
    n = int(clean.size)
    if n == 0:
        return (
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            0,
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
        )
    mean = float(np.mean(clean))
    if n < 2:
        return (
            mean,
            float("nan"),
            float("nan"),
            float("nan"),
            1.0,
            n,
            1.0 if mean != 0.0 else 0.0,
            mean,
            mean,
            0.0,
        )
    std = float(np.std(clean, ddof=1))
    if std <= _EPS:
        # 完美恒定相关（如精确合成公式恢复 rho == 1.0 或 -1.0）
        if abs(mean) > _EPS:
            t_adj = math.copysign(1e6, mean)
            p_val = 0.0
            n_eff = float(n)
            sign_cons = 1.0
        else:
            t_adj = 0.0
            p_val = 1.0
            n_eff = float(n)
            sign_cons = 0.0
        return mean, std, t_adj, p_val, n_eff, n, sign_cons, mean, mean, 0.0

    centered = clean - mean
    gamma0 = float(np.dot(centered, centered)) / float(n)
    if nw_max_lags is None:
        lags = max(1, min(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))), n - 1))
    else:
        lags = max(0, min(int(nw_max_lags), n - 1))
    lrv = gamma0
    for lag in range(1, lags + 1):
        weight = 1.0 - float(lag) / float(lags + 1)
        cov = float(np.dot(centered[lag:], centered[:-lag])) / float(n)
        lrv += 2.0 * weight * cov
    lrv = max(lrv, 0.25 * gamma0)
    n_eff = float(min(max(float(n) * (gamma0 / lrv), 1.0), float(n)))
    se = math.sqrt(lrv / float(n))
    t_adj = mean / se if se > _EPS else float("nan")
    df = max(n_eff - 1.0, 1.0)
    p_val = float(2.0 * stats.t.sf(abs(t_adj), df=df)) if math.isfinite(t_adj) else float("nan")

    k_blocks = max(1, min(int(n_time_blocks), n))
    splits = np.array_split(clean, k_blocks)
    block_means = [float(np.mean(blk)) for blk in splits if blk.size > 0]
    overall_sign = 1.0 if mean >= 0.0 else -1.0
    if block_means:
        sign_cons = float(
            sum(1 for bm in block_means if bm * overall_sign > 0.0) / len(block_means)
        )
        b_min = float(min(block_means))
        b_max = float(max(block_means))
        b_std = float(np.std(block_means, ddof=1)) if len(block_means) > 1 else 0.0
    else:
        sign_cons = 0.0
        b_min = float("nan")
        b_max = float("nan")
        b_std = float("nan")

    return mean, std, t_adj, p_val, n_eff, n, sign_cons, b_min, b_max, b_std


def _corr_series_stats_batch(
    rho_2d: np.ndarray,
    *,
    n_time_blocks: int = 4,
    nw_max_lags: int | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """按有效日期掩码分组向量化计算 `(P, T)` 相关序列统计量，与 `_corr_series_stats` 精确等价。"""
    n_pairs, _n_t = rho_2d.shape
    mean_out = np.full(n_pairs, np.nan, dtype=np.float64)
    std_out = np.full(n_pairs, np.nan, dtype=np.float64)
    t_out = np.full(n_pairs, np.nan, dtype=np.float64)
    p_out = np.full(n_pairs, np.nan, dtype=np.float64)
    neff_out = np.full(n_pairs, np.nan, dtype=np.float64)
    ndays_out = np.zeros(n_pairs, dtype=np.int64)
    scons_out = np.full(n_pairs, np.nan, dtype=np.float64)
    bmin_out = np.full(n_pairs, np.nan, dtype=np.float64)
    bmax_out = np.full(n_pairs, np.nan, dtype=np.float64)
    bstd_out = np.full(n_pairs, np.nan, dtype=np.float64)

    if n_pairs == 0:
        return (
            mean_out,
            std_out,
            t_out,
            p_out,
            neff_out,
            ndays_out,
            scons_out,
            bmin_out,
            bmax_out,
            bstd_out,
        )

    fin_mask = np.isfinite(rho_2d)
    counts = np.count_nonzero(fin_mask, axis=1)

    # n == 1 边界快速处理
    one_idx = np.flatnonzero(counts == 1)
    if one_idx.size > 0:
        for pi in one_idx.tolist():
            val = float(rho_2d[pi, fin_mask[pi]][0])
            mean_out[pi] = val
            neff_out[pi] = 1.0
            ndays_out[pi] = 1
            scons_out[pi] = 1.0 if val != 0.0 else 0.0
            bmin_out[pi] = val
            bmax_out[pi] = val
            bstd_out[pi] = 0.0

    # n >= 2 按精确有效日掩码签名分组，通常所有 F*C 对仅聚合为少数掩码组
    ge2_idx = np.flatnonzero(counts >= 2)
    if ge2_idx.size == 0:
        return (
            mean_out,
            std_out,
            t_out,
            p_out,
            neff_out,
            ndays_out,
            scons_out,
            bmin_out,
            bmax_out,
            bstd_out,
        )

    packed = np.packbits(fin_mask[ge2_idx], axis=1)
    groups: dict[bytes, tuple[np.ndarray, list[int]]] = {}
    for pos, pi in enumerate(ge2_idx.tolist()):
        sig = packed[pos].tobytes()
        entry = groups.get(sig)
        if entry is None:
            groups[sig] = (fin_mask[pi], [pi])
        else:
            entry[1].append(pi)

    for v_mask, p_indices in groups.values():
        idx_arr = np.asarray(p_indices, dtype=np.intp)
        x_mat = np.asarray(rho_2d[idx_arr][:, v_mask], dtype=np.float64)  # (G, n)
        n = int(x_mat.shape[1])
        ndays_out[idx_arr] = n

        means = np.mean(x_mat, axis=1)
        stds = np.std(x_mat, axis=1, ddof=1)
        mean_out[idx_arr] = means
        std_out[idx_arr] = stds

        const_mask = stds <= _EPS
        if np.any(const_mask):
            c_idx = idx_arr[const_mask]
            c_means = means[const_mask]
            nz = np.abs(c_means) > _EPS
            t_out[c_idx] = np.where(nz, np.copysign(1e6, c_means), 0.0)
            p_out[c_idx] = np.where(nz, 0.0, 1.0)
            neff_out[c_idx] = float(n)
            scons_out[c_idx] = np.where(nz, 1.0, 0.0)
            bmin_out[c_idx] = c_means
            bmax_out[c_idx] = c_means
            bstd_out[c_idx] = 0.0

        var_mask = ~const_mask
        if not np.any(var_mask):
            continue

        v_idx = idx_arr[var_mask]
        x_var = x_mat[var_mask]
        v_means = means[var_mask]
        centered = x_var - v_means[:, None]
        gamma0 = np.sum(centered * centered, axis=1) / float(n)

        if nw_max_lags is None:
            lags = max(1, min(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))), n - 1))
        else:
            lags = max(0, min(int(nw_max_lags), n - 1))

        lrv = gamma0.copy()
        for lag in range(1, lags + 1):
            weight = 1.0 - float(lag) / float(lags + 1)
            cov = np.sum(centered[:, lag:] * centered[:, :-lag], axis=1) / float(n)
            lrv += 2.0 * weight * cov

        lrv = np.maximum(lrv, 0.25 * gamma0)
        n_eff = np.clip(float(n) * (gamma0 / lrv), 1.0, float(n))
        se = np.sqrt(lrv / float(n))
        t_adj = np.where(se > _EPS, v_means / np.where(se > _EPS, se, 1.0), np.nan)
        df = np.maximum(n_eff - 1.0, 1.0)
        p_vals = np.where(
            np.isfinite(t_adj),
            2.0 * stats.t.sf(np.abs(np.where(np.isfinite(t_adj), t_adj, 0.0)), df=df),
            np.nan,
        )

        k_blocks = max(1, min(int(n_time_blocks), n))
        split_indices = np.array_split(np.arange(n, dtype=np.intp), k_blocks)
        blk_means_list = [np.mean(x_var[:, blk], axis=1) for blk in split_indices if blk.size > 0]
        if blk_means_list:
            blk_mat = np.column_stack(blk_means_list)  # (G_v, K_b)
            overall_sign = np.where(v_means >= 0.0, 1.0, -1.0)[:, None]
            sign_cons = np.mean((blk_mat * overall_sign) > 0.0, axis=1)
            b_min = np.min(blk_mat, axis=1)
            b_max = np.max(blk_mat, axis=1)
            b_std = (
                np.std(blk_mat, axis=1, ddof=1)
                if blk_mat.shape[1] > 1
                else np.zeros(blk_mat.shape[0], dtype=np.float64)
            )
        else:
            sign_cons = np.zeros(v_idx.size, dtype=np.float64)
            b_min = np.full(v_idx.size, np.nan, dtype=np.float64)
            b_max = np.full(v_idx.size, np.nan, dtype=np.float64)
            b_std = np.full(v_idx.size, np.nan, dtype=np.float64)

        t_out[v_idx] = t_adj
        p_out[v_idx] = p_vals
        neff_out[v_idx] = n_eff
        scons_out[v_idx] = sign_cons
        bmin_out[v_idx] = b_min
        bmax_out[v_idx] = b_max
        bstd_out[v_idx] = b_std

    return (
        mean_out,
        std_out,
        t_out,
        p_out,
        neff_out,
        ndays_out,
        scons_out,
        bmin_out,
        bmax_out,
        bstd_out,
    )


@dataclass(frozen=True)
class DecoderConfig:
    """一级白盒字典匹配解码器配置。"""

    min_names: int = 5
    min_valid_days: int = 10
    date_chunk_size: int = 128
    candidate_batch_size: int = 32
    factor_chunk_size: int = 32
    cache_mb: int = 256
    dev_end_date: str | None = None
    fdr_alpha: float = 0.05
    high_fidelity_threshold: float = 0.70
    partial_threshold: float = 0.30
    min_sign_consistency: float = 0.75
    n_time_blocks: int = 4
    newey_west_max_lags: int | None = None
    top_k_per_factor: int = 5

    def __post_init__(self) -> None:
        if self.min_names < 2:
            raise ConfigError(f"min_names 必须 >= 2，实际 {self.min_names}")
        if self.min_valid_days < 1:
            raise ConfigError(f"min_valid_days 必须 >= 1，实际 {self.min_valid_days}")
        if self.date_chunk_size < 1 or self.candidate_batch_size < 1 or self.factor_chunk_size < 1:
            raise ConfigError(
                "date_chunk_size / candidate_batch_size / factor_chunk_size 必须 >= 1"
            )
        if not 0.0 < self.fdr_alpha < 1.0:
            raise ConfigError(f"fdr_alpha 必须在 (0, 1) 内，实际 {self.fdr_alpha}")
        if not 0.0 < self.partial_threshold <= self.high_fidelity_threshold <= 1.0:
            raise ConfigError("阈值须满足 0 < partial_threshold <= high_fidelity_threshold <= 1")
        if not 0.0 <= self.min_sign_consistency <= 1.0:
            raise ConfigError(
                f"min_sign_consistency 必须在 [0, 1] 内，实际 {self.min_sign_consistency}"
            )


@dataclass(frozen=True)
class DecodeMatchRecord:
    """单个匿名因子与最佳白盒代理公式的匹配结果。"""

    factor_index: int
    factor_name: str
    tier: MatchTier
    best_candidate_id: int
    best_canon_expr: str
    best_canon_hash: str
    best_family: str
    match_sign: int
    raw_mean_corr: float
    signed_mean_corr: float
    corr_std: float
    t_stat_adj: float
    p_value: float
    q_value: float
    bonferroni_p: float
    fdr_significant: bool
    n_eff: float
    valid_days: int
    sign_consistency: float
    block_corr_min: float
    block_corr_max: float
    block_corr_std: float
    family_size: int
    dev_end_date: str | None
    descriptive_only: bool
    reason: str
    top_k_candidates: tuple[dict[str, Any], ...] = ()

    def to_flat_dict(self) -> dict[str, Any]:
        return {
            "factor_index": int(self.factor_index),
            "factor_name": self.factor_name,
            "tier": self.tier,
            "best_candidate_id": int(self.best_candidate_id),
            "best_canon_expr": self.best_canon_expr,
            "best_canon_hash": self.best_canon_hash,
            "best_family": self.best_family,
            "match_sign": int(self.match_sign),
            "raw_mean_corr": float(self.raw_mean_corr),
            "signed_mean_corr": float(self.signed_mean_corr),
            "corr_std": float(self.corr_std),
            "t_stat_adj": float(self.t_stat_adj),
            "p_value": float(self.p_value),
            "q_value": float(self.q_value),
            "bonferroni_p": float(self.bonferroni_p),
            "fdr_significant": bool(self.fdr_significant),
            "n_eff": float(self.n_eff),
            "valid_days": int(self.valid_days),
            "sign_consistency": float(self.sign_consistency),
            "block_corr_min": float(self.block_corr_min),
            "block_corr_max": float(self.block_corr_max),
            "block_corr_std": float(self.block_corr_std),
            "family_size": int(self.family_size),
            "dev_end_date": self.dev_end_date,
            "descriptive_only": bool(self.descriptive_only),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class WhiteboxDecodeReport:
    """一级白盒字典匹配完整报告。"""

    matches: tuple[DecodeMatchRecord, ...]
    high_fidelity: tuple[DecodeMatchRecord, ...]
    partial: tuple[DecodeMatchRecord, ...]
    unmatched: tuple[DecodeMatchRecord, ...]
    dictionary_stats: DictionaryAuditStats
    family_size: int
    n_factors: int
    n_candidates: int
    n_dates_evaluated: int
    config: DecoderConfig
    summary: dict[str, Any]

    def to_dataframe(self) -> pl.DataFrame:
        if not self.matches:
            return pl.DataFrame()
        return pl.DataFrame([m.to_flat_dict() for m in self.matches])

    def write_outputs(self, output_dir: str | Path) -> tuple[Path, Path]:
        """原子写出匹配结果 Parquet 与冻结摘要 JSON（不触碰注册库）。"""
        out = Path(output_dir)
        parquet_path = out / "anon400_decode.parquet"
        summary_path = out / "anon400_decode_summary.json"
        write_parquet_atomic(parquet_path, self.to_dataframe())
        write_json_atomic(summary_path, self.summary, indent=2)
        return parquet_path, summary_path


def _align_dates_and_symbols(
    cube_dates: Sequence[str],
    cube_symbols: Sequence[str],
    panel_dates: Sequence[Any],
    panel_symbols: Sequence[str],
    *,
    dev_end_date: str | None = None,
) -> tuple[list[int], list[int], list[int], list[int], list[str]]:
    """按 ISO 日期与 6 位代码严格对齐 anon400 与纯 `rq` 面板，拒绝盲目 reshape。"""

    def _sym6(s: Any) -> str:
        raw = str(s).strip().upper()
        if "." in raw:
            raw = raw.split(".", 1)[0]
        if raw.startswith(("SH", "SZ", "BJ")):
            raw = raw[2:]
        return raw.zfill(6) if raw.isdigit() and len(raw) < 6 else raw

    c_dates = [str(d)[:10] for d in cube_dates]
    p_dates = [str(d)[:10] for d in panel_dates]
    validate_trading_dates(c_dates)
    validate_trading_dates(p_dates)

    p_date_to_idx = {d: i for i, d in enumerate(p_dates)}
    c_date_idx: list[int] = []
    p_date_idx: list[int] = []
    matched_dates: list[str] = []
    end_iso = str(dev_end_date).strip()[:10] if dev_end_date is not None else None
    for ci, d in enumerate(c_dates):
        if end_iso is not None and d > end_iso:
            continue
        pi = p_date_to_idx.get(d)
        if pi is not None:
            c_date_idx.append(ci)
            p_date_idx.append(pi)
            matched_dates.append(d)

    p_sym_to_idx: dict[str, int] = {}
    for pi, s in enumerate(panel_symbols):
        s6 = _sym6(s)
        if s6 not in p_sym_to_idx:
            p_sym_to_idx[s6] = pi

    c_sym_idx: list[int] = []
    p_sym_idx: list[int] = []
    for ci, s in enumerate(cube_symbols):
        s6 = _sym6(s)
        pi = p_sym_to_idx.get(s6)
        if pi is not None:
            c_sym_idx.append(ci)
            p_sym_idx.append(pi)

    if not c_date_idx or not c_sym_idx:
        raise DataAlignmentError(
            f"anon400 与纯 rq 面板无共同日期或股票交集: "
            f"matched_dates={len(c_date_idx)}, matched_symbols={len(c_sym_idx)}"
        )
    return c_date_idx, p_date_idx, c_sym_idx, p_sym_idx, matched_dates


def run_whitebox_decoder(
    cube: Anon400CubeLike | np.ndarray,
    panel: Panel,
    *,
    dictionary: WhiteboxDictionary | None = None,
    dates: Sequence[str] | None = None,
    symbols: Sequence[str] | None = None,
    factor_names: Sequence[str] | None = None,
    config: DecoderConfig | None = None,
    output_dir: str | Path | None = None,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
) -> WhiteboxDecodeReport:
    """运行一级纯 `rq` 白盒字典匹配解码器。

    - 严格拦截任何 Barra / 特质收益 / 标签字段泄漏；
    - 按日期块、候选批次调用 `Engine.eval_batch`（带回看预热并批次清缓存）；
    - 按精确平均秩 Spearman 比较所有 ``(F, C)`` 配对，并在完整检验族上执行 BH-FDR。
    """
    cfg = config or DecoderConfig()
    assert_pure_rq_fields(list(panel.fields.keys()))

    cube_if = _ensure_cube_interface(cube, dates=dates, symbols=symbols, factor_names=factor_names)
    n_f, _n_t_cube, _n_n_cube = cube_if.shape
    all_factor_names = list(cube_if.factor_names)

    dict_obj = (
        dictionary
        if dictionary is not None
        else build_whitebox_dictionary(
            allowed_fields=[f for f in PURE_RQ_CAUSAL_FIELDS if f in panel.fields]
        )
    )
    cands = dict_obj.candidates
    n_c = len(cands)
    if n_c == 0:
        raise ConfigError("白盒字典为空，无法执行匹配")

    # 校验所有候选仅依赖 panel.fields 中存在的纯 rq 字段
    req_fields = sorted({f for c in cands for f in c.field_windows})
    assert_pure_rq_fields(req_fields)
    missing_fields = [f for f in req_fields if f not in panel.fields]
    if missing_fields:
        raise DataAlignmentError(f"纯 rq 面板缺少白盒候选所需字段: {missing_fields}")

    c_d_idx, p_d_idx, c_s_idx, p_s_idx, matched_dates = _align_dates_and_symbols(
        cube_if.dates,
        _get_cube_stocks(cube_if),
        cast(Sequence[Any], panel.dates.tolist()),
        panel.symbols,
        dev_end_date=cfg.dev_end_date,
    )
    n_eval_t = len(matched_dates)

    # 严格保留原始 panel 的完整前置历史供预热，禁止因股票子集对齐而丢弃早期历史或整面板拷贝！
    p_d_arr = np.asarray(p_d_idx, dtype=np.int64)
    c_d_arr = np.asarray(c_d_idx, dtype=np.int64)
    p_s_arr = np.asarray(p_s_idx, dtype=np.int64)
    c_s_arr = np.asarray(c_s_idx, dtype=np.int64)

    # 反转外层循环为「日期块 -> 全候选批次求值一次 -> 全因子单日批秩相关」：
    # 1) 避免按因子分块重复调用 Engine.eval_batch；
    # 2) 按预算上限自动切分因子与日期工作集（400x497x1943x4B = 1.54 GiB <= 2 GiB，单轮完成）；
    # 3) 日内所有候选聚合至同次 cross_sectional_spearman_batch_day，使匿名因子每日仅排序一次。
    matches: list[DecodeMatchRecord] = []
    family_size = n_f * n_c
    n_sym = len(c_s_idx)

    # 控制单轮 rho_buf <= 2 GiB，单块候选矩阵 cand_blk <= 1.2 GiB，
    # 同时保证单次 anon_cube 分块工作集不超过 max_chunk_bytes（默认 512 MiB）
    max_rho_bytes = 2_000_000_000
    bytes_per_factor_rho = max(1, n_c * n_eval_t * 4)
    eff_factor_pass = min(n_f, max(1, max_rho_bytes // bytes_per_factor_rho))
    read_date_slice = getattr(cube_if, "read_date_slice", None)
    if not callable(read_date_slice):
        # 仅实现 iter_factor_chunks 的自定义适配器，仍须严格遵守 max_chunk_bytes 工作集上限
        factor_slice_bytes = max(1, _n_t_cube * _n_n_cube * 4)
        eff_factor_pass = min(
            eff_factor_pass,
            _clamp_chunk_size(
                cfg.factor_chunk_size,
                slice_bytes=factor_slice_bytes,
                max_chunk_bytes=max_chunk_bytes,
            ),
        )

    bytes_per_day_cand = max(1, n_c * n_sym * 8)
    eff_date_chunk = min(cfg.date_chunk_size, max(1, 1_400_000_000 // bytes_per_day_cand))
    day_slice_bytes = max(1, n_f * _n_n_cube * 4)
    eff_date_chunk = min(
        eff_date_chunk,
        _clamp_chunk_size(
            cfg.date_chunk_size,
            slice_bytes=day_slice_bytes,
            max_chunk_bytes=max_chunk_bytes,
        ),
    )
    max_workers = max(1, min(16, os.cpu_count() or 1))

    mean_all = np.full((n_f, n_c), np.nan, dtype=np.float64)
    std_all = np.full((n_f, n_c), np.nan, dtype=np.float64)
    t_all = np.full((n_f, n_c), np.nan, dtype=np.float64)
    p_all = np.full((n_f, n_c), np.nan, dtype=np.float64)
    neff_all = np.full((n_f, n_c), np.nan, dtype=np.float64)
    ndays_all = np.zeros((n_f, n_c), dtype=np.int64)
    scons_all = np.full((n_f, n_c), np.nan, dtype=np.float64)
    bmin_all = np.full((n_f, n_c), np.nan, dtype=np.float64)
    bmax_all = np.full((n_f, n_c), np.nan, dtype=np.float64)
    bstd_all = np.full((n_f, n_c), np.nan, dtype=np.float64)

    def _run_factor_pass(
        f_start: int,
        f_end: int,
        read_anon_blk: Any,
    ) -> None:
        f_sub_count = int(f_end - f_start)
        rho_buf = np.full((f_sub_count, n_c, n_eval_t), np.nan, dtype=np.float32)

        for t_blk_start in range(0, n_eval_t, eff_date_chunk):
            t_blk_end = min(t_blk_start + eff_date_chunk, n_eval_t)
            blk_t = t_blk_end - t_blk_start
            p_rows_blk = p_d_arr[t_blk_start:t_blk_end]
            c_rows_blk = c_d_arr[t_blk_start:t_blk_end]
            p_chunk_start = int(p_rows_blk[0])
            p_chunk_end = int(p_rows_blk[-1]) + 1
            local_row_offsets = p_rows_blk - p_chunk_start

            anon_blk = read_anon_blk(c_rows_blk)  # (f_sub, blk_t, n_sym)
            mask_blk = np.asarray(panel.mask[p_rows_blk, :][:, p_s_arr], dtype=bool)
            cand_blk = np.empty((n_c, blk_t, n_sym), dtype=np.float64)

            for orig_indices, _batch_cands, cand_mats in _iter_evaluated_candidate_batches(
                panel=panel,
                candidates=cands,
                chunk_start=p_chunk_start,
                chunk_end=p_chunk_end,
                batch_size=cfg.candidate_batch_size,
                cache_mb=cfg.cache_mb,
            ):
                for orig_ci, mat in zip(orig_indices, cand_mats, strict=True):
                    cand_blk[orig_ci] = mat[local_row_offsets, :][:, p_s_arr]

            def _eval_day(
                local_t: int,
                ab: np.ndarray = anon_blk,
                cb: np.ndarray = cand_blk,
                mb: np.ndarray = mask_blk,
            ) -> tuple[int, np.ndarray]:
                a_day = np.asarray(ab[:, local_t, :], dtype=np.float64)
                c_day = cb[:, local_t, :]
                day_mat = cross_sectional_spearman_batch_day(
                    a_day,
                    c_day,
                    mb[local_t],
                    min_names=cfg.min_names,
                )
                return local_t, day_mat.astype(np.float32)

            use_threads = (f_sub_count * n_c >= 1024) and blk_t >= 2 and max_workers > 1
            if use_threads:
                with (
                    _limit_blas_threads(1),
                    ThreadPoolExecutor(max_workers=min(max_workers, blk_t)) as pool,
                ):
                    for local_t, day_res in pool.map(_eval_day, range(blk_t)):
                        rho_buf[:, :, t_blk_start + local_t] = day_res
            else:
                for local_t in range(blk_t):
                    _, day_res = _eval_day(local_t)
                    rho_buf[:, :, t_blk_start + local_t] = day_res

            del cand_blk, anon_blk

        flat_rho = rho_buf.reshape(f_sub_count * n_c, n_eval_t)
        (
            m_v,
            s_v,
            t_v,
            p_v,
            ne_v,
            nd_v,
            sc_v,
            bmn_v,
            bmx_v,
            bst_v,
        ) = _corr_series_stats_batch(
            flat_rho,
            n_time_blocks=cfg.n_time_blocks,
            nw_max_lags=cfg.newey_west_max_lags,
        )
        mean_all[f_start:f_end] = m_v.reshape(f_sub_count, n_c)
        std_all[f_start:f_end] = s_v.reshape(f_sub_count, n_c)
        t_all[f_start:f_end] = t_v.reshape(f_sub_count, n_c)
        p_all[f_start:f_end] = p_v.reshape(f_sub_count, n_c)
        neff_all[f_start:f_end] = ne_v.reshape(f_sub_count, n_c)
        ndays_all[f_start:f_end] = nd_v.reshape(f_sub_count, n_c)
        scons_all[f_start:f_end] = sc_v.reshape(f_sub_count, n_c)
        bmin_all[f_start:f_end] = bmn_v.reshape(f_sub_count, n_c)
        bmax_all[f_start:f_end] = bmx_v.reshape(f_sub_count, n_c)
        bstd_all[f_start:f_end] = bst_v.reshape(f_sub_count, n_c)

    if callable(read_date_slice):
        for f_start in range(0, n_f, eff_factor_pass):
            f_end = min(f_start + eff_factor_pass, n_f)

            def _read_slice(
                c_rows_blk: np.ndarray, fs: int = f_start, fe: int = f_end
            ) -> np.ndarray:
                c0 = int(c_rows_blk[0])
                c1 = int(c_rows_blk[-1]) + 1
                sub_view = np.asarray(read_date_slice(c0, c1))
                rel_rows = c_rows_blk - c0
                return sub_view[fs:fe, :, :][:, rel_rows, :][:, :, c_s_arr]

            _run_factor_pass(f_start, f_end, _read_slice)
    else:
        for raw_chunk in cube_if.iter_factor_chunks(eff_factor_pass):
            f_start, f_end, f_chunk = _unpack_factor_chunk(raw_chunk)
            chunk_view = np.asarray(f_chunk)

            def _read_chunk(c_rows_blk: np.ndarray, cv: np.ndarray = chunk_view) -> np.ndarray:
                return cv[:, c_rows_blk, :][:, :, c_s_arr]

            _run_factor_pass(f_start, f_end, _read_chunk)

    # 在完整 F * C 匹配检验族上执行 BH-FDR 与 Bonferroni 校正
    q_all = bh_fdr_adjust(p_all.ravel(), family_size=family_size).reshape(n_f, n_c)
    bonf_all = np.where(np.isfinite(p_all), np.minimum(1.0, p_all * float(family_size)), np.nan)
    fdr_sig_all = np.isfinite(q_all) & (q_all <= cfg.fdr_alpha)

    high_list: list[DecodeMatchRecord] = []
    partial_list: list[DecodeMatchRecord] = []
    unmatched_list: list[DecodeMatchRecord] = []
    descriptive_only = cfg.dev_end_date is None

    for fi in range(n_f):
        f_name = all_factor_names[fi]
        valid_cis = np.flatnonzero(np.isfinite(mean_all[fi]) & (ndays_all[fi] > 0))
        if valid_cis.size == 0:
            rec = DecodeMatchRecord(
                factor_index=fi,
                factor_name=f_name,
                tier="unmatched",
                best_candidate_id=-1,
                best_canon_expr="",
                best_canon_hash="",
                best_family="",
                match_sign=0,
                raw_mean_corr=float("nan"),
                signed_mean_corr=float("nan"),
                corr_std=float("nan"),
                t_stat_adj=float("nan"),
                p_value=float("nan"),
                q_value=float("nan"),
                bonferroni_p=float("nan"),
                fdr_significant=False,
                n_eff=0.0,
                valid_days=0,
                sign_consistency=0.0,
                block_corr_min=float("nan"),
                block_corr_max=float("nan"),
                block_corr_std=float("nan"),
                family_size=family_size,
                dev_end_date=cfg.dev_end_date,
                descriptive_only=descriptive_only,
                reason="zero_valid_days",
                top_k_candidates=(),
            )
            matches.append(rec)
            unmatched_list.append(rec)
            continue

        rows_sorted = sorted(
            (
                {
                    "ci": int(ci),
                    "mean": float(mean_all[fi, ci]),
                    "std": float(std_all[fi, ci]),
                    "t_adj": float(t_all[fi, ci]),
                    "p": float(p_all[fi, ci]),
                    "q": float(q_all[fi, ci]),
                    "bonf": float(bonf_all[fi, ci]),
                    "fdr_sig": bool(fdr_sig_all[fi, ci]),
                    "n_eff": float(neff_all[fi, ci]),
                    "valid_days": int(ndays_all[fi, ci]),
                    "sign_cons": float(scons_all[fi, ci]),
                    "b_min": float(bmin_all[fi, ci]),
                    "b_max": float(bmax_all[fi, ci]),
                    "b_std": float(bstd_all[fi, ci]),
                }
                for ci in valid_cis.tolist()
            ),
            key=lambda r: (
                int(r["valid_days"]) >= cfg.min_valid_days,
                bool(r["fdr_sig"]),
                abs(float(r["mean"])),
            ),
            reverse=True,
        )
        best = rows_sorted[0]
        best_cand = cands[int(best["ci"])]
        mean_r = float(best["mean"])
        abs_r = abs(mean_r)
        m_sign = 1 if mean_r >= 0.0 else -1
        v_days = int(best["valid_days"])
        fdr_sig = bool(best["fdr_sig"])
        s_cons = float(best["sign_cons"])

        if v_days < cfg.min_valid_days:
            tier: MatchTier = "unmatched"
            reason = f"insufficient_valid_days({v_days}<{cfg.min_valid_days})"
        elif not fdr_sig:
            tier = "unmatched"
            reason = f"fdr_not_significant(q={best['q']:.4g})"
        elif abs_r >= cfg.high_fidelity_threshold and s_cons >= cfg.min_sign_consistency:
            tier = "high_fidelity"
            reason = "high_fidelity_proxy_match"
        elif abs_r >= cfg.partial_threshold:
            tier = "partial"
            reason = (
                "partial_proxy_low_block_stability"
                if abs_r >= cfg.high_fidelity_threshold
                else "partial_proxy_match"
            )
        else:
            tier = "unmatched"
            reason = f"below_partial_threshold(|r|={abs_r:.4f}<{cfg.partial_threshold})"

        top_k = tuple(
            {
                "candidate_id": int(r["ci"]),
                "canon_expr": cands[int(r["ci"])].canon_expr,
                "family": cands[int(r["ci"])].family,
                "match_sign": 1 if float(r["mean"]) >= 0.0 else -1,
                "raw_mean_corr": float(r["mean"]),
                "signed_mean_corr": abs(float(r["mean"])),
                "q_value": float(r["q"]),
                "fdr_significant": bool(r["fdr_sig"]),
                "sign_consistency": float(r["sign_cons"]),
                "valid_days": int(r["valid_days"]),
            }
            for r in rows_sorted[: max(1, cfg.top_k_per_factor)]
        )
        rec = DecodeMatchRecord(
            factor_index=fi,
            factor_name=f_name,
            tier=tier,
            best_candidate_id=best_cand.candidate_id,
            best_canon_expr=best_cand.canon_expr,
            best_canon_hash=best_cand.canon_hash,
            best_family=best_cand.family,
            match_sign=m_sign,
            raw_mean_corr=mean_r,
            signed_mean_corr=abs_r,
            corr_std=float(best["std"]),
            t_stat_adj=float(best["t_adj"]),
            p_value=float(best["p"]),
            q_value=float(best["q"]),
            bonferroni_p=float(best["bonf"]),
            fdr_significant=fdr_sig,
            n_eff=float(best["n_eff"]),
            valid_days=v_days,
            sign_consistency=s_cons,
            block_corr_min=float(best["b_min"]),
            block_corr_max=float(best["b_max"]),
            block_corr_std=float(best["b_std"]),
            family_size=family_size,
            dev_end_date=cfg.dev_end_date,
            descriptive_only=descriptive_only,
            reason=reason,
            top_k_candidates=top_k,
        )
        matches.append(rec)
        if tier == "high_fidelity":
            high_list.append(rec)
        elif tier == "partial":
            partial_list.append(rec)
        else:
            unmatched_list.append(rec)

    summary: dict[str, Any] = {
        "n_factors": n_f,
        "n_candidates": n_c,
        "family_size": family_size,
        "n_dates_evaluated": n_eval_t,
        "dev_end_date": cfg.dev_end_date,
        "descriptive_only": descriptive_only,
        "dictionary_hash": dict_obj.stats.dictionary_hash,
        "dictionary_raw_count": dict_obj.stats.raw_count,
        "dictionary_alias_count": dict_obj.stats.alias_count,
        "dictionary_exact_duplicate_count": dict_obj.stats.exact_duplicate_count,
        "dictionary_near_duplicate_count": dict_obj.stats.near_duplicate_count,
        "dictionary_effective_count": dict_obj.stats.effective_count,
        "n_high_fidelity": len(high_list),
        "n_partial": len(partial_list),
        "n_unmatched": len(unmatched_list),
        "note": "高相关匹配仅支持代理公式结论，不构成原始源码还原证明",
    }
    report = WhiteboxDecodeReport(
        matches=tuple(matches),
        high_fidelity=tuple(high_list),
        partial=tuple(partial_list),
        unmatched=tuple(unmatched_list),
        dictionary_stats=dict_obj.stats,
        family_size=family_size,
        n_factors=n_f,
        n_candidates=n_c,
        n_dates_evaluated=n_eval_t,
        config=cfg,
        summary=summary,
    )
    if output_dir is not None:
        report.write_outputs(output_dir)
    return report


__all__ = [
    "PURE_RQ_CAUSAL_FIELDS",
    "CandidateExpr",
    "DecodeMatchRecord",
    "DecoderConfig",
    "DictionaryAuditStats",
    "WhiteboxDecodeReport",
    "WhiteboxDictionary",
    "assert_pure_rq_fields",
    "bh_fdr_adjust",
    "build_whitebox_dictionary",
    "cross_sectional_spearman_batch_day",
    "daily_spearman_accelerated",
    "daily_spearman_exact",
    "deduplicate_numerical_near_duplicates",
    "load_pure_rq_panel",
    "run_whitebox_decoder",
]
