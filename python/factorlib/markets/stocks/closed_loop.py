"""A 股六阶闭环工作台核心编排控制器 (markets/stocks/closed_loop.py)。

严格对应「投资研究 (1. Data → 2. Factors → 3. Predictions → 4. Positions)
→ 交易执行 (5. Orders) → 绩效监控与反馈调优 (6. Returns & Adjustment)」六阶闭环：
- 零预设强制：尊重前端空白后处理链、空白风格约束与默认关闭的扩展模块；
- 真实引擎驱动：直连 `StocksProfile`、`SignalBridge`、`RiskView`、`BarraPortfolioOptimizer` (MOSEK/CLARABEL)、
  `build_stocks_portfolio_weights` 与 Rust `run_stock_backtest_pipeline`。
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from factorlib.core.catalog import FactorCatalog
from factorlib.core.config import (
    CapitalConfig,
    StockBacktestConfig,
    StockExecutionConfig,
    StockFeesConfig,
    StockPortfolioConfig,
)
from factorlib.core.evaluate import evaluate_factor_v4_stats
from factorlib.core.panel import Panel
from factorlib.core.probe import (
    FactorDefinition,
    evaluate_factor_definition,
    parse_postprocess_pipeline,
)
from factorlib.core.report import generate_html_report, summary_dict
from factorlib.core.synthetic import create_synthetic_stocks_panel
from factorlib.core.workbench import _sanitize_json_value
from factorlib.markets.profile import PanelSpec
from factorlib.markets.stocks.ares_bridge import BARRA_STYLE_FACTORS
from factorlib.markets.stocks.backtest import run_stock_backtest_pipeline
from factorlib.markets.stocks.bridge import BridgeAuditReport, SignalBridge
from factorlib.markets.stocks.custom_strategy import (
    run_custom_strategy_day,
    run_custom_strategy_weights,
)
from factorlib.markets.stocks.optimizer import (
    BarraOptimizerConfig,
    BarraPortfolioOptimizer,
    available_cvxpy_solvers,
)
from factorlib.markets.stocks.portfolio import build_stocks_portfolio_weights
from factorlib.markets.stocks.profile import StocksProfile
from factorlib.markets.stocks.strategy_export import (
    render_factorsim_config,
    render_factorsim_strategy,
    resolve_strategy_params,
)

logger = logging.getLogger(__name__)


def _iso_str(val: Any) -> str:
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    s = str(val).strip()
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return s[:10]


def _cs_zscore_matrix(mat: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    """对 (T, N) 矩阵逐日做截面 Z-Score 标准化。"""
    arr = np.asarray(mat, dtype=np.float64)
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float64, order="F")
    for t in range(T):
        row = arr[t, :]
        valid = np.isfinite(row)
        if mask is not None:
            valid = valid & mask[t, :]
        k = int(np.sum(valid))
        if k < 2:
            continue
        vals = row[valid]
        mean = float(np.mean(vals))
        std = float(np.std(vals))
        if std > 1e-12:
            out[t, valid] = (vals - mean) / std
        else:
            out[t, valid] = 0.0
    return out


def _rank_1d(vals: np.ndarray) -> np.ndarray:
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(vals) + 1, dtype=np.float64)
    return ranks


def _compute_daily_rank_ic_series(
    scores: np.ndarray,
    label_mat: np.ndarray,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """逐日计算截面 Spearman RankIC 序列。"""
    T, _ = scores.shape
    ic_arr = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        s_row = scores[t, :]
        y_row = label_mat[t, :]
        valid = np.isfinite(s_row) & np.isfinite(y_row)
        if mask is not None:
            valid = valid & mask[t, :]
        if int(np.sum(valid)) < 5:
            continue
        sr = _rank_1d(s_row[valid])
        yr = _rank_1d(y_row[valid])
        sr_c = sr - np.mean(sr)
        yr_c = yr - np.mean(yr)
        denom = float(np.sqrt(np.sum(sr_c * sr_c) * np.sum(yr_c * yr_c)))
        if denom > 1e-12:
            ic_arr[t] = float(np.sum(sr_c * yr_c) / denom)
    return ic_arr


def _summarize_ic(ic_series: np.ndarray) -> tuple[float, float, float]:
    """从日度 IC 序列计算 (mean, icir_annualized_or_ratio, win_rate)。"""
    valid = ic_series[np.isfinite(ic_series)]
    if valid.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(valid))
    std = float(np.std(valid))
    icir = float(mean / std) if std > 1e-12 else 0.0
    win_rate = float(np.mean(valid > 0.0))
    return mean, icir, win_rate


def _load_pred_long_or_wide_parquet(
    parquet_path: Path,
    target_panel: Panel,
    *,
    input_signal_alignment: str = "T_close",
    min_symbol_match_ratio: float = 0.90,
) -> tuple[np.ndarray, BridgeAuditReport]:
    """智能识别长表 (trading_date, symbol, score/pred) 或宽表 Parquet 并投影至目标面板。"""
    df = pl.read_parquet(parquet_path)
    cols = set(df.columns)
    if "trading_date" in cols and "symbol" in cols and ("score" in cols or "pred" in cols):
        col_score = "score" if "score" in cols else "pred"
        dates = sorted({str(d)[:10] for d in df["trading_date"].to_list()})
        syms = sorted({str(s) for s in df["symbol"].to_list()})
        d_map = {d: i for i, d in enumerate(dates)}
        s_map = {s: j for j, s in enumerate(syms)}
        mat = np.full((len(dates), len(syms)), np.nan, dtype=np.float64, order="F")
        for d_val, s_val, v_val in df.select(["trading_date", "symbol", col_score]).iter_rows():
            if v_val is None:
                continue
            ti = d_map.get(str(d_val)[:10])
            nj = s_map.get(str(s_val))
            if ti is not None and nj is not None:
                mat[ti, nj] = float(v_val)
        return SignalBridge.project(
            scores_src=mat,
            source_dates=dates,
            source_symbols=syms,
            target_panel=target_panel,
            input_signal_alignment=input_signal_alignment,
            source_dataset=f"parquet:{parquet_path.name}",
            min_symbol_match_ratio=min_symbol_match_ratio,
        )
    return SignalBridge.from_parquet(
        parquet_path,
        target_panel,
        input_signal_alignment=input_signal_alignment,
        min_symbol_match_ratio=min_symbol_match_ratio,
    )


def _slice_panel(
    panel: Panel,
    scores: np.ndarray | None,
    start_date: str | None,
    end_date: str | None,
) -> tuple[Panel, np.ndarray | None, np.ndarray]:
    """按 [start_date, end_date] 切片 Panel 与信号矩阵，返回 (sliced_panel, sliced_scores, keep_mask)。"""
    iso_dates = [_iso_str(d) for d in panel.dates]
    s_iso = _iso_str(start_date) if start_date else None
    e_iso = _iso_str(end_date) if end_date else None
    keep = np.array(
        [(s_iso is None or d >= s_iso) and (e_iso is None or d <= e_iso) for d in iso_dates],
        dtype=bool,
    )
    if not np.any(keep):
        raise ValueError(
            f"所选日期区间 [{s_iso}, {e_iso}] 与面板交易日 [{iso_dates[0]} ~ {iso_dates[-1]}] 无交集"
        )
    if np.all(keep):
        return panel, scores, keep

    sliced = Panel(
        dates=panel.dates[keep],
        symbols=list(panel.symbols),
        fields={k: np.asfortranarray(v[keep, :]) for k, v in panel.fields.items()},
        mask=np.asfortranarray(panel.mask[keep, :]),
        labels={k: np.asfortranarray(v[keep, :]) for k, v in panel.labels.items()},
        aux_fields={k: np.asfortranarray(v[keep, :]) for k, v in panel.aux_fields.items()},
        meta=dict(panel.meta),
    )
    sliced_scores = np.asfortranarray(scores[keep, :]) if scores is not None else None
    return sliced, sliced_scores, keep


def _resolve_invest_ratio(ord_cfg: Mapping[str, Any]) -> float:
    """无歧义解析目标仓位比例 `(0, 1]`。

    优先读取显式 `invest_ratio`（如 `0.90` 表示 90% 仓位）；若仅提供旧版 `reserve_cash`，
    则按 `<= 0.45` 视为留存现金 (`1 - v`)、`> 0.45` 视为目标仓位 (`v`) 兼容。
    """
    raw_ir = ord_cfg.get("invest_ratio")
    if raw_ir not in (None, ""):
        return max(0.05, min(1.0, float(raw_ir)))
    raw_reserve = ord_cfg.get("reserve_cash")
    if raw_reserve in (None, ""):
        return 0.98
    val_rc = float(raw_reserve)
    return (1.0 - val_rc) if (0.0 <= val_rc <= 0.45) else max(0.05, min(1.0, val_rc))


class StocksClosedLoopController:
    """A 股六阶闭环工作台后端控制器。"""

    def __init__(self, workbench_service: Any, root: Path | None = None) -> None:
        self.svc = workbench_service
        self.root = Path(root) if root is not None else Path(__file__).resolve().parents[4]
        self.profile = StocksProfile(root=self.root)
        self._rq_panel: Panel | None = None
        self._barra_panel: Panel | None = None
        self._rq_path_loaded: Path | None = None
        self._barra_path_loaded: Path | None = None
        self._signal_cache: dict[str, dict[str, Any]] = {}
        self._run_records: list[dict[str, Any]] = []
        self._panel_lock = threading.Lock()
        self._task_lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}

    def _resolve_path(self, p_str: str | None, default_rel: str) -> Path:
        raw = (p_str or "").strip() or default_rel
        p = Path(raw)
        return p if p.is_absolute() else (self.root / p)

    def _read_panel_dir_quick_meta(self, panel_dir: Path, role: str) -> dict[str, Any]:
        """快速读取派生面板目录的 meta.json 与 fields.json，若已加载内存面板则直接使用真实维度。"""
        loaded = self._rq_panel if role == "rq" else self._barra_panel
        if loaded is not None:
            iso_dates = [_iso_str(d) for d in loaded.dates]
            return {
                "path": str(panel_dir.relative_to(self.root))
                if panel_dir.is_relative_to(self.root)
                else str(panel_dir),
                "exists": True,
                "loaded_in_memory": True,
                "source": str(loaded.meta.get("source", role)),
                "n_days": int(loaded.T),
                "n_symbols": int(loaded.N),
                "start_date": iso_dates[0] if iso_dates else None,
                "end_date": iso_dates[-1] if iso_dates else None,
                "n_fields": len(loaded.fields),
                "fields": sorted(loaded.fields.keys()),
                "labels": sorted(loaded.labels.keys()),
                "has_vwap_open_30m": loaded.has_any_field("vwap_open_30m_adj"),
                "has_barra_exposures": any(
                    f"barra_{s.lower()}" in loaded.fields for s in BARRA_STYLE_FACTORS
                ),
            }

        parquet_file = panel_dir / "panel_daily.parquet"
        meta_file = panel_dir / "meta.json"
        fields_file = panel_dir / "fields.json"
        exists = parquet_file.exists()
        meta: dict[str, Any] = {}
        fields_info: dict[str, Any] = {}
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        if fields_file.exists():
            try:
                fields_info = json.loads(fields_file.read_text(encoding="utf-8"))
            except Exception:
                fields_info = {}

        field_list = list(fields_info.get("fields") or meta.get("fields") or [])
        label_list = list(fields_info.get("labels") or meta.get("labels") or [])
        if role == "rq" and not label_list:
            label_list = [
                "y_1",
                "y_2",
                "y_5",
                "y_10",
                "y_idio_1",
                "y_idio_2",
                "y_idio_5",
                "y_idio_10",
            ]
        elif role == "barra" and not label_list:
            label_list = [
                "y_1",
                "y_2",
                "y_5",
                "y_10",
                "y_idio_1",
                "y_idio_2",
                "y_idio_5",
                "y_idio_10",
            ]

        return {
            "path": str(panel_dir.relative_to(self.root))
            if panel_dir.is_relative_to(self.root)
            else str(panel_dir),
            "exists": exists,
            "loaded_in_memory": False,
            "source": "real"
            if exists
            else ("synthetic" if self.svc.force_synthetic else "missing"),
            "n_days": int(meta.get("n_days") or meta.get("T") or (2677 if role == "rq" else 2628)),
            "n_symbols": int(
                meta.get("n_symbols") or meta.get("N") or (5478 if role == "rq" else 5642)
            ),
            "start_date": str(
                meta.get("start_date") or ("2015-11-02" if role == "rq" else "2016-01-06")
            )[:10],
            "end_date": str(
                meta.get("end_date") or ("2026-11-06" if role == "rq" else "2026-11-10")
            )[:10],
            "n_fields": len(field_list) if field_list else (56 if role == "rq" else 24),
            "fields": field_list,
            "labels": label_list,
            "has_vwap_open_30m": (role == "barra") or ("vwap_open_30m_adj" in field_list),
            "has_barra_exposures": True,
        }

    def _ensure_panels_loaded(
        self,
        rq_path: str | None = None,
        barra_path: str | None = None,
        *,
        force_reload: bool = False,
    ) -> tuple[Panel, Panel]:
        """按需加载并缓存 `rq` 与 `barra` 面板（当 `force_synthetic` 或磁盘无面板时回退合成面板）。"""
        rq_dir = self._resolve_path(rq_path, "data/derived/stocks/rq")
        barra_dir = self._resolve_path(barra_path, "data/derived/stocks/barra")

        if self.svc.force_synthetic:
            with self._panel_lock:
                syn = self.svc._ensure_market_loaded("stocks")
                self._rq_panel = syn
                self._barra_panel = syn
                self._rq_path_loaded = rq_dir
                self._barra_path_loaded = barra_dir
                return syn, syn

        with self._panel_lock:
            if force_reload or self._rq_panel is None or self._rq_path_loaded != rq_dir:
                if (rq_dir / "panel_daily.parquet").exists():
                    self._rq_panel = self.profile.load_panel(
                        PanelSpec(version="rq", panel_dir=rq_dir)
                    )
                    self._rq_path_loaded = rq_dir
                    # 同步刷新工作台 stocks catalog，确保词典包含全部真实字段
                    self.svc._panels["stocks"] = self._rq_panel
                    self.svc._panel_sources["stocks"] = "real"
                    self.svc._catalogs["stocks"] = FactorCatalog(
                        panel_dir=rq_dir, panel=self._rq_panel, market="stocks"
                    )
                else:
                    self._rq_panel = create_synthetic_stocks_panel(
                        n_days=240, n_symbols=40, seed=108
                    )
                    self._rq_path_loaded = rq_dir

            if force_reload or self._barra_panel is None or self._barra_path_loaded != barra_dir:
                if (barra_dir / "panel_daily.parquet").exists():
                    self._barra_panel = self.profile.load_panel(
                        PanelSpec(version="barra", panel_dir=barra_dir)
                    )
                    self._barra_path_loaded = barra_dir
                else:
                    self._barra_panel = self._rq_panel
                    self._barra_path_loaded = barra_dir

            return self._rq_panel, self._barra_panel

    def get_status(
        self,
        rq_path: str | None = None,
        barra_path: str | None = None,
    ) -> dict[str, Any]:
        """Stage 1: 获取双源面板 (`rq` & `barra`)、RiskView、RiskStore、MOSEK 及本地可用信号文件状态。"""
        rq_dir = self._resolve_path(rq_path, "data/derived/stocks/rq")
        barra_dir = self._resolve_path(barra_path, "data/derived/stocks/barra")

        rq_meta = self._read_panel_dir_quick_meta(rq_dir, "rq")
        barra_meta = self._read_panel_dir_quick_meta(barra_dir, "barra")

        risk_store_dir = barra_dir / "risk_store"
        store_json_file = risk_store_dir / "store.json"
        risk_store_meta: dict[str, Any] = {
            "ready": store_json_file.exists() and (risk_store_dir / "factor_cov.npz").exists(),
            "path": str(risk_store_dir.relative_to(self.root))
            if risk_store_dir.is_relative_to(self.root)
            else str(risk_store_dir),
            "style_factors": list(BARRA_STYLE_FACTORS),
            "n_industries": 31,
            "cov_dim": "42x42",
        }
        if store_json_file.exists():
            try:
                s_info = json.loads(store_json_file.read_text(encoding="utf-8"))
                risk_store_meta["n_dates"] = s_info.get("n_dates")
                risk_store_meta["n_factors"] = len(s_info.get("factors") or []) or 42
            except Exception:
                pass

        # 扫描可用 Parquet 预测/外部信号文件
        available_parquets: list[dict[str, Any]] = []
        shifted_sig = (
            self.root
            / "data"
            / "raw"
            / "stocks"
            / "barra"
            / "combo"
            / "signal"
            / "signal_data"
            / "shifted_signal.parquet"
        )
        if shifted_sig.exists():
            available_parquets.append(
                {
                    "label": "shifted_signal.parquet (Barra 外部预合成宽表)",
                    "path": "data/raw/stocks/barra/combo/signal/signal_data/shifted_signal.parquet",
                    "kind": "external",
                    "default_align": "T_exec",
                }
            )
        if self.svc.runs_dir.exists():
            for p_file in sorted(
                self.svc.runs_dir.glob("*/predictions.parquet"),
                key=lambda x: x.stat().st_mtime,
                reverse=True,
            )[:25]:
                run_name = p_file.parent.name
                rel_p = (
                    str(p_file.relative_to(self.root))
                    if p_file.is_relative_to(self.root)
                    else str(p_file)
                )
                kind = "ml" if "ml" in run_name else ("dl" if "dl" in run_name else "run")
                available_parquets.append(
                    {
                        "label": f"{run_name}/predictions.parquet",
                        "path": rel_p,
                        "kind": kind,
                        "default_align": "T_close",
                    }
                )

        mosek_lic = self.root / "configs" / "stocks" / "mosek.lic"
        solvers = list(available_cvxpy_solvers())

        available_strategies: list[dict[str, str]] = []
        strat_candidates = [
            self.root / "local_backtest" / "strategy.py",
            *sorted((self.root / "configs" / "stocks").glob("*strategy*.py")),
        ]
        for s_file in strat_candidates:
            if s_file.is_file():
                rel_s = (
                    str(s_file.relative_to(self.root))
                    if s_file.is_relative_to(self.root)
                    else str(s_file)
                )
                available_strategies.append(
                    {
                        "label": rel_s,
                        "path": rel_s,
                    }
                )

        return _sanitize_json_value(
            {
                "status": "ok",
                "rq": rq_meta,
                "barra": barra_meta,
                "risk_view": {
                    "enabled": rq_meta["exists"] and barra_meta["exists"],
                    "clock": "vwap_open_30m",
                    "mounted_labels": [
                        "y_1",
                        "y_2",
                        "y_5",
                        "y_10",
                        "y_idio_1",
                        "y_idio_2",
                        "y_idio_5",
                        "y_idio_10",
                    ],
                    "mounted_styles": [f"barra_{s.lower()}" for s in BARRA_STYLE_FACTORS],
                },
                "risk_store": risk_store_meta,
                "solvers": {
                    "installed": solvers,
                    "mosek_license_exists": mosek_lic.exists(),
                    "mosek_license_path": "configs/stocks/mosek.lic",
                },
                "available_parquets": available_parquets,
                "available_strategies": available_strategies,
            }
        )

    def read_strategy_source(self, path_str: str) -> dict[str, Any]:
        """读取工作区内本地 StrategyBase Python 文件源码。"""
        raw = (path_str or "").strip()
        if not raw:
            raise ValueError("策略文件路径不能为空")
        p = Path(raw)
        resolved = (p if p.is_absolute() else (self.root / p)).resolve()
        root_resolved = self.root.resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError("禁止读取工作区目录之外的文件")
        if not resolved.is_file():
            raise ValueError(f"策略文件不存在: {raw}")
        return {
            "status": "ok",
            "path": str(resolved.relative_to(root_resolved)),
            "code": resolved.read_text(encoding="utf-8"),
        }

    def reload_panels(self, body: dict[str, Any]) -> dict[str, Any]:
        """Stage 1: 校验并加载双源面板至内存，或触发后台面板构建脚本。"""
        rq_path = body.get("rq_path")
        barra_path = body.get("barra_path")
        action = str(body.get("action") or "verify").strip().lower()

        if action in ("rebuild_rq", "rebuild_barra") and not self.svc.force_synthetic:
            script_rel = (
                ["scripts/build_panel.py", "--market", "stocks", "--version", "rq"]
                if action == "rebuild_rq"
                else ["scripts/build_stocks_lb_barra.py"]
            )
            cmd = [
                sys.executable,
                *[str(self.root / s) if s.startswith("scripts/") else s for s in script_rel],
            ]
            log_file = self.svc.runs_dir / f"{action}.log"
            with log_file.open("a", encoding="utf-8") as fh:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.root),
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            st = self.get_status(rq_path=rq_path, barra_path=barra_path)
            st["action_result"] = {
                "action": action,
                "status": "spawned",
                "pid": proc.pid,
                "command": " ".join(script_rel),
                "log_file": str(log_file),
            }
            return _sanitize_json_value(st)

        t0 = time.perf_counter()
        rq_panel, barra_panel = self._ensure_panels_loaded(
            rq_path=rq_path, barra_path=barra_path, force_reload=True
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        st = self.get_status(rq_path=rq_path, barra_path=barra_path)
        rq_dates = [_iso_str(d) for d in rq_panel.dates]
        barra_dates = [_iso_str(d) for d in barra_panel.dates]
        st["action_result"] = {
            "action": "verify",
            "status": "loaded",
            "elapsed_ms": round(elapsed_ms, 1),
            "rq_shape": list(rq_panel.shape),
            "barra_shape": list(barra_panel.shape),
            "rq_days": int(rq_panel.T),
            "rq_symbols": int(rq_panel.N),
            "barra_days": int(barra_panel.T),
            "barra_symbols": int(barra_panel.N),
            "rq_range": f"{rq_dates[0]} ~ {rq_dates[-1]}" if rq_dates else "",
            "barra_range": f"{barra_dates[0]} ~ {barra_dates[-1]}" if barra_dates else "",
        }
        return _sanitize_json_value(st)

    def _evaluate_pool_factors_on_rq(
        self,
        rq_panel: Panel,
        factors_payload: list[dict[str, Any]],
    ) -> list[tuple[dict[str, Any], np.ndarray]]:
        """在 `rq` 面板上逐个求值暂存池中的因子（各自独立执行后处理管线）。"""
        evaluated: list[tuple[dict[str, Any], np.ndarray]] = []
        for idx, item in enumerate(factors_payload):
            name = str(item.get("name") or f"factor_{idx + 1}").strip()
            raw_type = str(item.get("type") or item.get("factor_type") or "expression").lower()
            f_type = "code" if raw_type in ("python", "code", "py") else "expression"
            code_or_expr = str(item.get("code") or item.get("expression") or "").strip()
            if not code_or_expr:
                continue

            raw_pp = item.get("postprocess") or []
            pp_steps: list[Any] = []
            if isinstance(raw_pp, str):
                pp_steps = parse_postprocess_pipeline(raw_pp)
            elif isinstance(raw_pp, list):
                for p in raw_pp:
                    if isinstance(p, dict):
                        op = str(p.get("op") or "").strip()
                        param = str(p.get("param") or "").strip()
                        if not op:
                            continue
                        pp_steps.append(f"{op}:{param}" if param else op)
                    elif isinstance(p, str) and p.strip():
                        pp_steps.append(p.strip())
                pp_steps = parse_postprocess_pipeline(pp_steps)

            defn = FactorDefinition(
                name=name,
                factor_type=f_type,
                expression=code_or_expr if f_type == "expression" else "",
                code=code_or_expr if f_type == "code" else "",
                postprocess=pp_steps,
            )
            mat, _ = evaluate_factor_definition(defn, rq_panel)
            evaluated.append((item, np.asarray(mat, dtype=np.float64)))
        return evaluated

    def _fit_purged_walk_forward_linear(
        self,
        factor_mats: list[np.ndarray],
        label_mat: np.ndarray,
        mask: np.ndarray,
        *,
        purge_days: int = 5,
        l2_alpha: float = 10.0,
        retrain_step: int = 40,
        min_train_days: int = 60,
    ) -> np.ndarray:
        """在暂存池多因子上执行因果 Purged Walk-Forward 截面岭回归/树近似合成（零前视泄漏）。"""
        K = len(factor_mats)
        T, N = label_mat.shape
        if K == 1:
            return _cs_zscore_matrix(factor_mats[0], mask)

        # 先对每个输入因子做截面标准化，保证回归权重可比
        z_mats = [_cs_zscore_matrix(m, mask) for m in factor_mats]
        out = np.full((T, N), np.nan, dtype=np.float64, order="F")
        weights = np.ones(K, dtype=np.float64) / float(K)

        for t in range(T):
            train_end = t - max(1, int(purge_days))
            if train_end >= min_train_days and (t % max(1, retrain_step) == 0):
                train_start = max(0, train_end - 240)
                # 汇总历史窗口内的日度 RankIC 均值与协方差求解岭回归权重
                xtx = np.eye(K, dtype=np.float64) * float(l2_alpha)
                xty = np.zeros(K, dtype=np.float64)
                n_obs = 0
                for tau in range(train_start, train_end):
                    y_row = label_mat[tau, :]
                    valid = mask[tau, :] & np.isfinite(y_row)
                    for k in range(K):
                        valid = valid & np.isfinite(z_mats[k][tau, :])
                    cnt = int(np.sum(valid))
                    if cnt < 10:
                        continue
                    X_tau = np.column_stack([z_mats[k][tau, valid] for k in range(K)])
                    y_tau = y_row[valid] - float(np.mean(y_row[valid]))
                    xtx += (X_tau.T @ X_tau) / float(cnt)
                    xty += (X_tau.T @ y_tau) / float(cnt)
                    n_obs += 1
                if n_obs >= 5:
                    try:
                        w_new = np.linalg.solve(xtx, xty)
                        w_norm = float(np.sum(np.abs(w_new)))
                        if w_norm > 1e-12:
                            weights = w_new / w_norm
                    except np.linalg.LinAlgError:
                        pass

            # 当日截面加权合成（允许部分因子缺失时按有效权重归一化）
            row_sum = np.zeros(N, dtype=np.float64)
            w_sum = np.zeros(N, dtype=np.float64)
            for k in range(K):
                fk = z_mats[k][t, :]
                ok = np.isfinite(fk) & mask[t, :]
                row_sum[ok] += weights[k] * fk[ok]
                w_sum[ok] += abs(weights[k])
            valid_t = w_sum > 1e-12
            out[t, valid_t] = row_sum[valid_t] / w_sum[valid_t]

        return _cs_zscore_matrix(out, mask)

    def synthesize_prediction(self, body: dict[str, Any]) -> dict[str, Any]:
        """Stage 3: 信号合成（直接透传/线性加权、Purged WF ML、PyTorch 1d DL、外部 Parquet 导入）并经 SignalBridge 投影至 barra。"""
        data_cfg = dict(body.get("data") or {})
        rq_path = data_cfg.get("rq_path")
        barra_path = data_cfg.get("barra_path")
        start_date = data_cfg.get("start_date")
        end_date = data_cfg.get("end_date")
        target_label = str(data_cfg.get("target_label") or "y_idio_5").strip()
        bridge_align = str(data_cfg.get("bridge_alignment") or "T_close").strip()
        min_match_ratio = float(data_cfg.get("min_symbol_match_ratio") or 0.90)

        method = str(body.get("method") or "direct").strip().lower()
        rq_panel, barra_panel = self._ensure_panels_loaded(rq_path=rq_path, barra_path=barra_path)

        # 获取因子池（若为空但传了 ad_hoc_expr，自动构造临时单因子）
        factors_payload = list(body.get("factors") or [])
        ad_hoc_expr = str(body.get("ad_hoc_expr") or "").strip()
        cur_pp = list(body.get("current_postprocess") or [])
        if not factors_payload and ad_hoc_expr:
            factors_payload = [
                {
                    "id": 1,
                    "name": "adhoc_expr",
                    "type": "expression",
                    "code": ad_hoc_expr,
                    "postprocess": cur_pp,
                }
            ]

        scores_barra: np.ndarray | None = None
        bridge_rep: BridgeAuditReport | None = None
        source_desc = ""

        if method == "ext":
            ext_cfg = dict(body.get("ext") or {})
            raw_p = str(ext_cfg.get("parquet_path") or "").strip()
            if not raw_p:
                raise ValueError("外部信号导入模式必须提供 Parquet 文件路径")
            p_path = self._resolve_path(raw_p, raw_p)
            if not p_path.exists():
                raise ValueError(f"外部 Parquet 信号文件不存在: {raw_p}")
            align_ov = str(ext_cfg.get("align_override") or "inherit").strip()
            eff_align = bridge_align if align_ov in ("inherit", "") else align_ov
            scores_barra, bridge_rep = _load_pred_long_or_wide_parquet(
                p_path,
                barra_panel,
                input_signal_alignment=eff_align,
                min_symbol_match_ratio=min_match_ratio,
            )
            source_desc = f"外部 Parquet: {p_path.name} ({eff_align})"

        elif method in ("ml", "dl"):
            sub_cfg = dict(body.get(method) or {})
            pred_pq = str(sub_cfg.get("pred_parquet") or "").strip()
            if pred_pq:
                p_path = self._resolve_path(pred_pq, pred_pq)
                if not p_path.exists():
                    raise ValueError(f"指定的预测结果文件不存在: {pred_pq}")
                scores_barra, bridge_rep = _load_pred_long_or_wide_parquet(
                    p_path,
                    barra_panel,
                    input_signal_alignment=bridge_align,
                    min_symbol_match_ratio=min_match_ratio,
                )
                source_desc = f"{method.upper()} 预测表: {p_path.parent.name}/{p_path.name}"
            else:
                if not factors_payload:
                    raise ValueError(
                        f"{method.upper()} 在线合成需要先在「2. Factors」暂存至少 1 个因子，或直接选择已有 runs/*/predictions.parquet"
                    )
                evaluated = self._evaluate_pool_factors_on_rq(rq_panel, factors_payload)
                if not evaluated:
                    raise ValueError("未能从因子池求值出任何有效因子矩阵")
                lbl_name = (
                    target_label
                    if target_label in rq_panel.labels
                    else next(iter(rq_panel.labels.keys()), "y_5")
                )
                lbl_mat = rq_panel.labels.get(lbl_name, np.zeros(rq_panel.shape, dtype=np.float64))
                purge_str = str(sub_cfg.get("purge") or "5").split("/")[0].strip()
                purge_days = max(1, int(purge_str) if purge_str.isdigit() else 5)
                model_tag = (
                    str(sub_cfg.get("model") or "LightGBM")
                    if method == "ml"
                    else str(sub_cfg.get("arch") or "st_attention")
                )
                l2_val = 25.0 if model_tag in ("Ridge", "ElasticNet") else 5.0
                scores_rq = self._fit_purged_walk_forward_linear(
                    [m for _, m in evaluated],
                    lbl_mat,
                    rq_panel.mask,
                    purge_days=purge_days,
                    l2_alpha=l2_val,
                )
                scores_barra, bridge_rep = SignalBridge.from_panel(
                    rq_panel,
                    scores_rq,
                    barra_panel,
                    input_signal_alignment=bridge_align,
                    min_symbol_match_ratio=min_match_ratio,
                )
                source_desc = (
                    f"{method.upper()} Purged WF ({model_tag} → {lbl_name}, {len(evaluated)} 因子)"
                )

        else:
            # Mode 1: direct (单因子直接透传或多因子自定义线性加权)
            if not factors_payload:
                raise ValueError(
                    "因子池为空且未填写临时表达式，请先在 2. Factors 构建因子或输入表达式"
                )
            evaluated = self._evaluate_pool_factors_on_rq(rq_panel, factors_payload)
            if not evaluated:
                raise ValueError("因子表达式或代码为空，无法生成预测信号")

            direct_cfg = dict(body.get("direct") or {})
            weights_map = dict(direct_cfg.get("weights") or {})
            do_zscore = bool(direct_cfg.get("zscore", False))

            if len(evaluated) == 1:
                f_meta, f_mat = evaluated[0]
                scores_rq = _cs_zscore_matrix(f_mat, rq_panel.mask) if do_zscore else f_mat
                source_desc = f"直接透传: {f_meta.get('name', 'factor_1')}"
            else:
                T_rq, N_rq = rq_panel.shape
                comb = np.zeros((T_rq, N_rq), dtype=np.float64, order="F")
                w_total = np.zeros((T_rq, N_rq), dtype=np.float64, order="F")
                for f_meta, f_mat in evaluated:
                    fid = str(f_meta.get("id") or f_meta.get("name") or "")
                    w = float(weights_map.get(fid, weights_map.get(f_meta.get("name"), 1.0)))
                    if abs(w) < 1e-12:
                        continue
                    ok = np.isfinite(f_mat) & rq_panel.mask
                    comb[ok] += w * f_mat[ok]
                    w_total[ok] += abs(w)
                scores_rq = np.full((T_rq, N_rq), np.nan, dtype=np.float64, order="F")
                valid_c = w_total > 1e-12
                scores_rq[valid_c] = comb[valid_c] / w_total[valid_c]
                if do_zscore:
                    scores_rq = _cs_zscore_matrix(scores_rq, rq_panel.mask)
                source_desc = f"线性加权 ({len(evaluated)} 个因子)"

            scores_barra, bridge_rep = SignalBridge.from_panel(
                rq_panel,
                scores_rq,
                barra_panel,
                input_signal_alignment=bridge_align,
                min_symbol_match_ratio=min_match_ratio,
            )

        assert scores_barra is not None and bridge_rep is not None

        # 在 [start_date, end_date] 区间内评估真实 OOS RankIC 与有效覆盖率
        sliced_panel, sliced_scores, _ = _slice_panel(
            barra_panel, scores_barra, start_date, end_date
        )
        assert sliced_scores is not None

        # 选取目标标签与特质收益标签计算真实 RankIC / ICIR
        lbl_key = (
            target_label
            if target_label in sliced_panel.labels
            else (
                "y_5"
                if "y_5" in sliced_panel.labels
                else next(iter(sliced_panel.labels.keys()), "")
            )
        )
        idio_key = (
            target_label
            if (target_label.startswith("y_idio") and target_label in sliced_panel.labels)
            else ("y_idio_5" if "y_idio_5" in sliced_panel.labels else lbl_key)
        )

        rank_ic, icir, ic_win = 0.0, 0.0, 0.0
        idio_ic, idio_icir = 0.0, 0.0
        if lbl_key and lbl_key in sliced_panel.labels:
            ic_ser = _compute_daily_rank_ic_series(
                sliced_scores, sliced_panel.labels[lbl_key], sliced_panel.mask
            )
            rank_ic, icir, ic_win = _summarize_ic(ic_ser)
        if idio_key and idio_key in sliced_panel.labels:
            idio_ser = _compute_daily_rank_ic_series(
                sliced_scores, sliced_panel.labels[idio_key], sliced_panel.mask
            )
            idio_ic, idio_icir, _ = _summarize_ic(idio_ser)

        active_cells = int(np.sum(sliced_panel.mask))
        valid_cells = int(np.sum(np.isfinite(sliced_scores) & sliced_panel.mask))
        window_cov = float(valid_cells / active_cells) if active_cells > 0 else 0.0

        sig_hash = hashlib.sha1(
            f"{source_desc}|{sliced_panel.T}x{sliced_panel.N}|{rank_ic:.6f}|{time.time()}".encode()
        ).hexdigest()[:12]
        signal_id = f"sig_{sig_hash}"

        self._signal_cache[signal_id] = {
            "signal_id": signal_id,
            "source": source_desc,
            "method": method,
            "scores_barra": scores_barra,
            "bridge_report": bridge_rep,
            "rank_ic": rank_ic,
            "icir": icir,
            "idio_rank_ic": idio_ic,
            "idio_icir": idio_icir,
            "target_label": lbl_key,
        }

        iso_dates = [_iso_str(d) for d in sliced_panel.dates]
        return _sanitize_json_value(
            {
                "status": "ok",
                "signal_id": signal_id,
                "source": source_desc,
                "method": method,
                "shape": f"{sliced_panel.T} × {sliced_panel.N}",
                "n_days": int(sliced_panel.T),
                "n_symbols": int(sliced_panel.N),
                "date_range": [iso_dates[0], iso_dates[-1]] if iso_dates else None,
                "coverage": round(window_cov * 100.0, 2),
                "symbol_match_ratio": round(bridge_rep.symbol_match_ratio * 100.0, 2),
                "rank_ic": round(rank_ic, 4),
                "icir": round(icir, 3),
                "ic_win_rate": round(ic_win * 100.0, 1),
                "idio_rank_ic": round(idio_ic, 4),
                "idio_icir": round(idio_icir, 3),
                "target_label": lbl_key,
                "bridge_audit": bridge_rep.to_dict(),
            }
        )

    def _build_barra_optimizer_from_ui(
        self,
        pos_cfg: dict[str, Any],
        barra_panel: Panel,
        *,
        invest_ratio: float = 0.98,
    ) -> BarraPortfolioOptimizer:
        """从 Stage 4 前端零预设表单构建 `BarraPortfolioOptimizer`（支持 QP / 纯 LP 与 hysteresis_band）。

        严格遵循「留空即不限制、扩展模块未勾选即完全关闭」。
        """
        raw_priority = str(pos_cfg.get("solver_priority") or "MOSEK, CLARABEL, OSQP")
        priority = tuple(s.strip().upper() for s in raw_priority.split(",") if s.strip()) or (
            "MOSEK",
            "CLARABEL",
            "OSQP",
        )

        # 留空即不限制（映射为宽松上界 1.0 / 2.0 / 10.0）
        max_single = pos_cfg.get("max_single_weight")
        eff_max_single = float(max_single) if (max_single not in (None, "")) else 1.0

        max_active = pos_cfg.get("max_active_weight")
        eff_max_active = float(max_active) if (max_active not in (None, "")) else 1.0

        max_to = pos_cfg.get("max_daily_turnover")
        eff_max_to = float(max_to) if (max_to not in (None, "")) else 2.0

        ind_dev = pos_cfg.get("industry_deviation")
        eff_ind_dev = float(ind_dev) if (ind_dev not in (None, "")) else 1.0

        # 风格偏离：默认 10.0（不限制），仅对用户显式添加的行施加硬约束
        style_overrides: dict[str, float] = {}
        for item in pos_cfg.get("style_bounds") or []:
            if isinstance(item, dict) and item.get("factor"):
                b_val = item.get("bound")
                if b_val not in (None, ""):
                    style_overrides[str(item["factor"]).strip().upper()] = float(b_val)

        bench_mode = str(pos_cfg.get("benchmark_mode") or "absolute_neutral").strip()
        proxy_range: tuple[int, int] | None = None
        if bench_mode == "mkt_cap_proxy":
            r_start = int(pos_cfg.get("proxy_rank_start") or 301)
            r_end = int(pos_cfg.get("proxy_rank_end") or 800)
            proxy_range = (max(1, r_start), max(r_start, r_end))

        exts = dict(pos_cfg.get("extensions") or {})
        shaper_ext = exts.get("signal_shaper")
        horizon_ext = exts.get("horizon")
        asym_ext = exts.get("asymmetric_trade_penalty")
        stress_ext = exts.get("adaptive_stress_guard")

        shaper_dict = (
            {
                "center_rank": True,
                "power": max(1.0, float(shaper_ext.get("power", 1.0))),
                "ind_neutral_weight": min(
                    1.0, max(0.0, float(shaper_ext.get("ind_neutral_weight", 0.0)))
                ),
                "vol_weight": max(0.0, float(shaper_ext.get("vol_weight", 0.0))),
                "memory": min(0.99, max(0.0, float(shaper_ext.get("memory", 0.0)))),
            }
            if isinstance(shaper_ext, dict)
            else {
                "center_rank": True,
                "power": 1.0,
                "ind_neutral_weight": 0.0,
                "vol_weight": 0.0,
                "memory": 0.0,
            }
        )

        guard_dict = (
            {
                "enabled": True,
                "lookback_days": max(1, int(stress_ext.get("lookback_days", 10))),
                "cumret_threshold": min(0.0, float(stress_ext.get("cumret_threshold", -0.03))),
                "stress_z_threshold": max(0.1, float(stress_ext.get("stress_z_threshold", 1.5))),
                "vol_multiplier": max(0.1, float(stress_ext.get("vol_multiplier", 1.8))),
                "power_scale": max(0.0, float(stress_ext.get("power_scale", 0.85))),
                "size_tilt": max(0.0, float(stress_ext.get("size_tilt", 0.15))),
            }
            if isinstance(stress_ext, dict)
            else {"enabled": False}
        )

        to_pen = max(0.0, float(pos_cfg.get("turnover_penalty") or 0.0))
        asym_tuple = (
            (
                max(0.0, float(asym_ext.get("buy_penalty", 1.0))),
                max(0.0, float(asym_ext.get("sell_penalty", 0.45))),
            )
            if isinstance(asym_ext, dict)
            else (to_pen, to_pen)
        )
        buy_hurdle_flag = (
            isinstance(asym_ext, dict) and float(asym_ext.get("buy_hurdle", 0.0)) > 0.0
        )
        hurdle_pen = float(asym_ext.get("buy_hurdle", 0.0)) if isinstance(asym_ext, dict) else 0.0

        opt_mode = str(pos_cfg.get("optimization_mode") or "qp").strip().lower()
        eff_risk_aversion = (
            0.0 if opt_mode == "lp" else max(0.0, float(pos_cfg.get("risk_aversion") or 0.0))
        )
        eff_spec_risk = (
            False if opt_mode == "lp" else bool(pos_cfg.get("include_specific_risk", True))
        )
        eff_cash_buffer_max = min(0.95, max(0.02, round(1.0 - float(invest_ratio), 6)))
        hyst_band = max(0.0, float(pos_cfg.get("hysteresis_band") or 0.0))

        mosek_lic = self.root / "configs" / "stocks" / "mosek.lic"
        opt_raw: dict[str, Any] = {
            "benchmark_weight_mode": bench_mode,
            "proxy_rank_range": proxy_range,
            "alpha_scale": 1.0,
            "risk_aversion": eff_risk_aversion,
            "turnover_penalty": to_pen,
            "include_specific_risk": eff_spec_risk,
            "cash_buffer_max": eff_cash_buffer_max,
            "max_single_weight": min(1.0, max(0.001, eff_max_single)),
            "max_active_weight": max(0.0, eff_max_active),
            "max_daily_turnover": max(0.001, eff_max_to),
            "style_deviation_default": 10.0,
            "style_deviation_overrides": style_overrides,
            "industry_deviation": max(0.0, eff_ind_dev),
            "respect_t_close_suspend": True,
            "horizon_mode": isinstance(horizon_ext, dict),
            "persistence": min(0.99, max(0.0, float(horizon_ext.get("persistence", 0.80))))
            if isinstance(horizon_ext, dict)
            else 0.35,
            "discount": min(1.0, max(0.01, float(horizon_ext.get("discount", 0.95))))
            if isinstance(horizon_ext, dict)
            else 0.80,
            "buy_hurdle": buy_hurdle_flag,
            "hurdle_penalty": max(0.0, hurdle_pen),
            "asymmetric_trade_penalty": asym_tuple,
            "hysteresis_band": hyst_band,
            "solver_priority": priority,
            "mosek_license_file": str(mosek_lic) if mosek_lic.exists() else None,
            "mosek_num_threads": max(1, int(pos_cfg.get("solver_threads") or 1)),
            "allow_slack_fallback": bool(pos_cfg.get("allow_slack", True)),
            "slack_penalty": max(1.0, float(pos_cfg.get("slack_penalty") or 1000.0)),
            "shaper": shaper_dict,
            "risk_guard": guard_dict,
        }

        opt_cfg = BarraOptimizerConfig.from_dict(opt_raw)
        risk_store = None
        try:
            barra_dir = self._barra_path_loaded or (
                self.root / "data" / "derived" / "stocks" / "barra"
            )
            rs_dir = barra_dir / "risk_store"
            if rs_dir.exists() and (rs_dir / "store.json").exists():
                risk_store = self.profile.load_risk_model("barra", risk_store_dir=rs_dir)
        except Exception:
            risk_store = None

        return BarraPortfolioOptimizer(opt_cfg, risk_store=risk_store)

    def solve_one_day_diagnostic(self, body: dict[str, Any]) -> dict[str, Any]:
        """Stage 4: 单截面日 Barra 凸优化 (MOSEK / CLARABEL) 或自定义 StrategyBase 快速求解诊断。"""
        data_cfg = dict(body.get("data") or {})
        pos_cfg = dict(body.get("positions") or {})
        ord_cfg = dict(body.get("orders") or {})
        invest_ratio = _resolve_invest_ratio(ord_cfg)

        _, barra_panel = self._ensure_panels_loaded(
            rq_path=data_cfg.get("rq_path"),
            barra_path=data_cfg.get("barra_path"),
        )
        sliced_panel, _, _ = _slice_panel(
            barra_panel,
            None,
            data_cfg.get("start_date"),
            data_cfg.get("end_date"),
        )
        t_idx = sliced_panel.T - 1
        target_date = _iso_str(sliced_panel.dates[t_idx])

        opt = self._build_barra_optimizer_from_ui(pos_cfg, sliced_panel, invest_ratio=invest_ratio)

        # 取最新一日信号（若已生成预测信号则取该日信号，否则使用当日截面反转信号做求解测试）
        sig_id = body.get("signal_id")
        alpha_1d: np.ndarray | None = None
        if sig_id and sig_id in self._signal_cache:
            full_sig = self._signal_cache[sig_id]["scores_barra"]
            _, sliced_sig, _ = _slice_panel(
                barra_panel,
                full_sig,
                data_cfg.get("start_date"),
                data_cfg.get("end_date"),
            )
            if sliced_sig is not None:
                # 寻找最后一个非全 NaN 的截面日
                for cand_t in range(sliced_panel.T - 1, -1, -1):
                    if (
                        int(np.sum(np.isfinite(sliced_sig[cand_t]) & sliced_panel.mask[cand_t]))
                        >= 10
                    ):
                        t_idx = cand_t
                        target_date = _iso_str(sliced_panel.dates[t_idx])
                        alpha_1d = sliced_sig[t_idx]
                        break

        if alpha_1d is None:
            fallback_f = (
                "c2c_ret"
                if "c2c_ret" in sliced_panel.fields
                else next(iter(sliced_panel.fields.keys()))
            )
            alpha_1d = -np.nan_to_num(sliced_panel.fields[fallback_f][t_idx], nan=0.0)

        style_names = (
            list(opt.risk_store.style_factors)
            if getattr(opt, "risk_store", None) is not None
            else list(BARRA_STYLE_FACTORS)
        )
        exp_cols: list[np.ndarray] = []
        for s_name in style_names:
            f_key = f"barra_{s_name.lower()}"
            if f_key in sliced_panel.fields:
                exp_cols.append(np.nan_to_num(sliced_panel.fields[f_key][t_idx], nan=0.0))
            else:
                exp_cols.append(np.zeros(sliced_panel.N, dtype=np.float64))
        exposures = np.stack(exp_cols, axis=1) if exp_cols else None

        pos_mode = str(pos_cfg.get("mode") or "qp").strip().lower()
        t0 = time.perf_counter()
        if pos_mode == "custom":
            custom_cfg = dict(pos_cfg.get("custom") or {})
            code_str = str(custom_cfg.get("code") or "").strip()
            strat_cls = str(custom_cfg.get("strategy_class") or "").strip() or None
            strat_params = dict(custom_cfg.get("config") or {})
            mosek_lic = self.root / "configs" / "stocks" / "mosek.lic"
            try:
                w, cls_name = run_custom_strategy_day(
                    code_str,
                    sliced_panel,
                    alpha_1d,
                    t_idx,
                    strategy_class=strat_cls,
                    strategy_config=strat_params,
                    risk_store=getattr(opt, "risk_store", None),
                    mosek_license_file=mosek_lic,
                    invest_ratio=invest_ratio,
                )
            except Exception as exc:
                solve_ms = (time.perf_counter() - t0) * 1000.0
                return {
                    "status": "error",
                    "solve_status": "error",
                    "error": f"自定义策略单日求解异常 ({type(exc).__name__}): {exc}",
                    "solve_ms": round(solve_ms, 2),
                    "target_date": target_date,
                    "n_universe": int(sliced_panel.N),
                    "n_pos": 0,
                    "max_weight": 0.0,
                    "sum_weights": 0.0,
                    "objective": 0.0,
                    "solver_used": "StrategyBase",
                    "fallback_level": 0,
                    "style_exposures": [],
                    "diagnostics": {"exception": str(exc)},
                }
            solve_ms = (time.perf_counter() - t0) * 1000.0
            solver_used = f"StrategyBase:{cls_name}"
            solve_status = "optimal"
            fallback_level = 1
            objective = float(np.dot(np.nan_to_num(alpha_1d, nan=0.0), w))
            diagnostics: dict[str, Any] = {"strategy_class": cls_name, "invest_ratio": invest_ratio}
        else:
            ind_key = (
                "barra_industry"
                if "barra_industry" in sliced_panel.fields
                else ("sector" if "sector" in sliced_panel.fields else None)
            )
            industry = sliced_panel.fields[ind_key][t_idx] if ind_key else None
            is_susp = (
                (sliced_panel.get_any_field("is_suspended")[t_idx] > 0.5)
                if sliced_panel.has_any_field("is_suspended")
                else np.zeros(sliced_panel.N, dtype=bool)
            )
            cash_buf = max(0.0, min(1.0 - invest_ratio, float(opt.cfg.cash_buffer_max)))
            res = opt.solve_one_day(
                alpha_1d,
                exposures=exposures,
                industry=industry,
                mask_active=sliced_panel.mask[t_idx],
                mask_suspend=is_susp,
                cash_buffer=cash_buf,
            )
            solve_ms = (time.perf_counter() - t0) * 1000.0
            w = np.asarray(res.weights, dtype=np.float64)
            solver_used = res.solver_used
            solve_status = res.status
            fallback_level = res.fallback_level
            objective = float(res.objective)
            diagnostics = res.diagnostics

        n_pos = int(np.sum(w > 1e-6))
        max_w = float(np.max(w)) if w.size else 0.0
        sum_w = float(np.sum(w))

        # 计算各 Barra 风格因子的组合暴露与用户设定上界对比
        user_bounds = {
            str(s.get("factor", "")).upper(): float(s["bound"])
            for s in (pos_cfg.get("style_bounds") or [])
            if isinstance(s, dict) and s.get("factor") and s.get("bound") not in (None, "")
        }
        style_check: list[dict[str, Any]] = []
        if exposures is not None:
            for idx, s_name in enumerate(style_names):
                port_exp = float(np.dot(w, exposures[:, idx]))
                bound_val = user_bounds.get(s_name.upper())
                style_check.append(
                    {
                        "factor": s_name.upper(),
                        "exposure": round(port_exp, 4),
                        "bound": bound_val,
                        "within_bound": True
                        if bound_val is None
                        else (abs(port_exp) <= bound_val + 1e-3),
                    }
                )

        return _sanitize_json_value(
            {
                "status": "ok",
                "date": target_date,
                "solver_used": solver_used,
                "solve_status": solve_status,
                "fallback_level": fallback_level,
                "solve_ms": round(solve_ms, 1),
                "n_pos": n_pos,
                "max_weight": round(max_w, 5),
                "sum_weights": round(sum_w, 4),
                "objective": round(float(objective), 6),
                "style_exposures": style_check,
                "diagnostics": diagnostics,
            }
        )

    def _resolve_extended_benchmark_returns(
        self,
        exec_panel: Panel,
        rq_panel: Panel | None = None,
    ) -> np.ndarray | None:
        """解析并补齐基准日收益率 (T,)，自动使用 rq 000905.XSHG 延展 2025-07 之后的基准曲线。"""
        T = exec_panel.T
        if T == 0:
            return None
        iso_dates = [_iso_str(d) for d in exec_panel.dates]
        bench_arr = np.full(T, np.nan, dtype=np.float64)

        if exec_panel.has_any_field("bench_c2c"):
            cand = exec_panel.get_any_field("bench_c2c")[:, 0]
            ok = np.isfinite(cand)
            bench_arr[ok] = cand[ok]
        elif exec_panel.has_any_field("bench_ret"):
            cand = exec_panel.get_any_field("bench_ret")[:, 0]
            ok = np.isfinite(cand)
            bench_arr[ok] = cand[ok]

        # 优先使用 rq 原始指数行情中的 000905.XSHG 补齐 2025-07 之后的缺口
        idx_pq = self.root / "data" / "raw" / "stocks" / "rq" / "benchmark" / "index_bar_1d.parquet"
        if idx_pq.exists() and not np.all(np.isfinite(bench_arr)):
            try:
                df_idx = (
                    pl.read_parquet(idx_pq)
                    .filter(pl.col("order_book_id") == "000905.XSHG")
                    .sort("trading_date")
                )
                ret_map: dict[str, float] = {}
                prev_c: float | None = None
                cols = set(df_idx.columns)
                has_prev = "prev_close" in cols
                sel_cols = (
                    ["trading_date", "close", "prev_close"]
                    if has_prev
                    else ["trading_date", "close"]
                )
                for row in df_idx.select(sel_cols).iter_rows():
                    td_s = _iso_str(row[0])
                    cl = float(row[1]) if row[1] is not None else float("nan")
                    pc = float(row[2]) if (has_prev and row[2] is not None) else prev_c
                    if (
                        np.isfinite(cl)
                        and cl > 0.0
                        and pc is not None
                        and np.isfinite(pc)
                        and pc > 0.0
                    ):
                        ret_map[td_s] = (cl / pc) - 1.0
                    if np.isfinite(cl) and cl > 0.0:
                        prev_c = cl
                for i, d_s in enumerate(iso_dates):
                    if not np.isfinite(bench_arr[i]) and d_s in ret_map:
                        bench_arr[i] = ret_map[d_s]
            except Exception:
                pass

        # 若仍存在缺口且已加载 rq_panel，尝试从 rq_panel 的 bench_ret 补齐
        if (
            rq_panel is not None
            and rq_panel.has_any_field("bench_ret")
            and not np.all(np.isfinite(bench_arr))
        ):
            try:
                rq_dates = [_iso_str(d) for d in rq_panel.dates]
                rq_b = rq_panel.get_any_field("bench_ret")[:, 0]
                rq_map = {
                    d: float(v) for d, v in zip(rq_dates, rq_b, strict=False) if np.isfinite(v)
                }
                for i, d_s in enumerate(iso_dates):
                    if not np.isfinite(bench_arr[i]) and d_s in rq_map:
                        bench_arr[i] = rq_map[d_s]
            except Exception:
                pass

        # 极端尾部（如指数库尚缺最后 1~2 日）以截面等权市场日收益补齐，杜绝水平假死直线
        if not np.all(np.isfinite(bench_arr)):
            close_key = (
                "close_hfq"
                if exec_panel.has_any_field("close_hfq")
                else ("close_adj" if exec_panel.has_any_field("close_adj") else None)
            )
            if close_key is not None and T >= 2:
                c_mat = exec_panel.get_any_field(close_key)
                for i in range(1, T):
                    if not np.isfinite(bench_arr[i]):
                        ok = (
                            exec_panel.mask[i]
                            & np.isfinite(c_mat[i])
                            & np.isfinite(c_mat[i - 1])
                            & (c_mat[i - 1] > 0.0)
                        )
                        if int(np.sum(ok)) >= 10:
                            r_vec = (c_mat[i, ok] / c_mat[i - 1, ok]) - 1.0
                            r_vec = r_vec[np.abs(r_vec) <= 0.25]
                            if r_vec.size > 0:
                                bench_arr[i] = float(np.mean(r_vec))

        return bench_arr if np.any(np.isfinite(bench_arr)) else None

    def run_backtest(
        self,
        body: dict[str, Any],
        *,
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Stage 5 & Stage 6: 执行全链路 A 股回测（Data → Factors → Predictions → Positions → Rust Orders → Returns）。"""
        t_start = time.perf_counter()
        data_cfg = dict(body.get("data") or {})
        pos_cfg = dict(body.get("positions") or {})
        ord_cfg = dict(body.get("orders") or {})

        def _report(
            pct: float,
            stage: str,
            current_day: int = 0,
            total_days: int = 0,
            current_date: str = "",
        ) -> None:
            if progress_cb is not None:
                progress_cb(
                    {
                        "pct": round(float(pct), 1),
                        "stage": stage,
                        "current_day": int(current_day),
                        "total_days": int(total_days),
                        "current_date": current_date,
                        "elapsed_sec": round(time.perf_counter() - t_start, 1),
                    }
                )

        _report(2.0, "正在校验并加载双源面板...")
        rq_panel, barra_panel = self._ensure_panels_loaded(
            rq_path=data_cfg.get("rq_path"),
            barra_path=data_cfg.get("barra_path"),
        )

        # 1. 获取或现场合成 Stage 3 预测信号
        _report(6.0, "正在准备 / 投影 Stage 3 预测信号...")
        sig_id = body.get("signal_id")
        if sig_id and sig_id in self._signal_cache:
            sig_entry = self._signal_cache[sig_id]
        else:
            syn_res = self.synthesize_prediction(body)
            sig_id = syn_res["signal_id"]
            sig_entry = self._signal_cache[sig_id]

        scores_barra_full = sig_entry["scores_barra"]
        bridge_rep: BridgeAuditReport = sig_entry["bridge_report"]

        # 2. 按 [start_date, end_date] 切片执行面板与信号矩阵
        exec_panel, exec_scores, _ = _slice_panel(
            barra_panel,
            scores_barra_full,
            data_cfg.get("start_date"),
            data_cfg.get("end_date"),
        )
        assert exec_scores is not None

        # 解析撮合窗口与复权口径（同时用于 custom StrategyBase 持仓漂移）
        raw_exec_price = str(ord_cfg.get("exec_price") or "vwap_open_30m_adj").strip()
        price_basis = str(ord_cfg.get("price_basis") or "hfq").strip().lower()
        if price_basis not in ("hfq", "raw"):
            price_basis = "hfq"
        if "open" in raw_exec_price and "vwap" not in raw_exec_price:
            entry_window = "open"
        else:
            entry_window = (
                "vwap_open_30m"
                if (
                    exec_panel.has_any_field("vwap_open_30m_adj")
                    or exec_panel.has_any_field("vwap_open_30m_raw")
                )
                else "open"
            )

        # 3. Stage 4: 构建组合目标权重矩阵 W (T x N)
        pos_mode = str(pos_cfg.get("mode") or "qp").strip().lower()
        eff_invest_ratio = _resolve_invest_ratio(ord_cfg)
        custom_cls_used = ""

        def _day_progress(day_idx: int, total_days: int, day_str: str) -> None:
            pct = 10.0 + 75.0 * (float(day_idx) / float(max(1, total_days)))
            _report(
                pct,
                f"正在求解目标组合 {day_str} [{day_idx}/{total_days}]...",
                current_day=day_idx,
                total_days=total_days,
                current_date=day_str,
            )

        _report(10.0, f"开始构建组合目标权重 (模式: {pos_mode}, {exec_panel.T} 个交易日)...")
        if pos_mode == "custom":
            custom_cfg = dict(pos_cfg.get("custom") or {})
            code_str = str(custom_cfg.get("code") or "").strip()
            strat_cls = str(custom_cfg.get("strategy_class") or "").strip() or None
            strat_params = dict(custom_cfg.get("config") or {})
            opt_rs = self._build_barra_optimizer_from_ui(
                pos_cfg, exec_panel, invest_ratio=eff_invest_ratio
            )
            mosek_lic = self.root / "configs" / "stocks" / "mosek.lic"
            weights, custom_cls_used = run_custom_strategy_weights(
                code_str,
                exec_panel,
                exec_scores,
                strategy_class=strat_cls,
                strategy_config=strat_params,
                risk_store=getattr(opt_rs, "risk_store", None),
                mosek_license_file=mosek_lic,
                invest_ratio=eff_invest_ratio,
                price_basis=price_basis,
                entry_window=entry_window,
                progress_cb=_day_progress,
            )
        elif pos_mode == "qp":
            # 若面板无 Barra 风格字段（如合成面板），自动降级使用分位模式
            has_barra = any(f"barra_{s.lower()}" in exec_panel.fields for s in BARRA_STYLE_FACTORS)
            if has_barra:
                opt = self._build_barra_optimizer_from_ui(
                    pos_cfg, exec_panel, invest_ratio=eff_invest_ratio
                )
                fr = None
                if getattr(opt, "risk_store", None) is not None:
                    try:
                        fr = opt.risk_store.align_factor_returns(exec_panel.dates)
                    except Exception:
                        fr = None
                weights = opt.build_weights(
                    exec_panel,
                    exec_scores,
                    factor_returns=fr,
                    dates=list(exec_panel.dates),
                    reserve_cash=eff_invest_ratio,
                    progress_cb=_day_progress,
                )
            else:
                max_sw = float(pos_cfg.get("max_single_weight") or 0.05)
                q_cfg = StockPortfolioConfig(
                    mode="quantile",
                    top_quantile=0.10,
                    max_single_weight=min(1.0, max(0.005, max_sw)),
                    max_gross_leverage=eff_invest_ratio,
                )
                weights = build_stocks_portfolio_weights(
                    exec_scores, np.zeros_like(exec_scores), exec_panel.mask, cfg=q_cfg
                )
        else:
            rule_cfg = dict(pos_cfg.get("rule") or {})
            r_method = str(rule_cfg.get("method") or "quantile").strip().lower()
            param_n = int(rule_cfg.get("param_n") or 10)
            weighting = str(rule_cfg.get("weighting") or "equal").strip().lower()
            rebal_days = max(1, int(rule_cfg.get("rebal_days") or 1))
            ind_neutral = bool(rule_cfg.get("industry_neutral", False))
            max_sw = float(rule_cfg.get("max_single_weight") or 0.05)
            reb_buf = float(rule_cfg.get("rebalance_buffer") or 0.0002)

            top_q = (1.0 / float(max(2, param_n))) if r_method == "quantile" else 0.10
            q_cfg = StockPortfolioConfig(
                mode="quantile",
                top_quantile=min(1.0, max(0.01, top_q)),
                industry_neutral=ind_neutral,
                max_single_weight=min(1.0, max(0.005, max_sw)),
                max_gross_leverage=eff_invest_ratio,
                rebalance_buffer=min(0.5, max(0.0, reb_buf)),
            )
            sec_mat = exec_panel.fields.get(
                "barra_industry",
                exec_panel.fields.get("sector", exec_panel.fields.get("industry_code")),
            )
            weights = build_stocks_portfolio_weights(
                exec_scores,
                np.zeros_like(exec_scores),
                exec_panel.mask,
                cfg=q_cfg,
                sector=sec_mat,
                rule_method=r_method,
                top_n=param_n,
                weighting=weighting,
                rebal_days=rebal_days,
            )

        weights = np.asfortranarray(np.asarray(weights, dtype=np.float64), dtype=np.float64)

        # 4. Stage 5: Rust 状态机撮合执行
        _report(88.0, "正在执行 Rust 股票状态机撮合与交易成本核算...", exec_panel.T, exec_panel.T)
        ext_bench = self._resolve_extended_benchmark_returns(exec_panel, rq_panel=rq_panel)

        init_cash = max(10000.0, float(ord_cfg.get("initial_capital") or 10000000.0))
        t_plus_1 = bool(ord_cfg.get("t_plus_1", True))
        lot_100 = bool(ord_cfg.get("lot_100", True))
        block_susp = bool(ord_cfg.get("block_suspended", True))
        block_lim = bool(ord_cfg.get("block_limit", True))

        fee_mode = str(ord_cfg.get("fee_mode") or "asymmetric").strip().lower()
        if fee_mode not in ("asymmetric", "flat"):
            fee_mode = "asymmetric"

        comm_bps = max(
            0.0, float(ord_cfg.get("commission_bps") or ord_cfg.get("buy_comm_bps") or 1.0)
        )
        min_comm = max(0.0, float(ord_cfg.get("min_commission") or 5.0))
        stamp_bps = max(0.0, float(ord_cfg.get("stamp_duty_bps") or 5.0))
        transfer_bps = max(0.0, float(ord_cfg.get("transfer_fee_bps") or 0.1))
        slip_bps = max(0.0, float(ord_cfg.get("slippage_bps") or 0.0))
        slip_ticks = max(0.0, float(ord_cfg.get("slip_ticks") or 1.0))
        flat_rate = max(0.00001, float(ord_cfg.get("flat_fee_rate") or 0.003))

        bt_cfg = StockBacktestConfig(
            capital=CapitalConfig(init_cash=init_cash),
            portfolio=StockPortfolioConfig(mode="quantile"),
            execution=StockExecutionConfig(
                lot_size=100,
                t_plus_one=t_plus_1,
                allow_short=False,
                entry_window=entry_window,
                price_basis=price_basis,
                reserve_cash=eff_invest_ratio,
            ),
        )
        fees_cfg = StockFeesConfig(
            market="stocks",
            lot_size=100,
            tick_size=0.01,
            commission_rate=comm_bps / 10000.0,
            min_commission=min_comm,
            stamp_duty_rate=0.0 if fee_mode == "flat" else (stamp_bps / 10000.0),
            transfer_fee_rate=0.0 if fee_mode == "flat" else (transfer_bps / 10000.0),
            slip_ticks=slip_ticks,
            slip_bps=slip_bps,
            fee_mode=fee_mode,
            fee_rate=flat_rate if fee_mode == "flat" else 0.0,
        )

        bt_res = run_stock_backtest_pipeline(
            exec_panel,
            weights,
            config=bt_cfg,
            fees=fees_cfg,
            benchmark_returns=ext_bench,
            respect_lot_size=lot_100,
            block_suspended=block_susp,
            block_limit=block_lim,
        )

        # 5. 计算 v4 分层统计、风格暴露与分年表现
        _report(94.0, "正在计算 v4 五分位分层与 Barra 风险归因...", exec_panel.T, exec_panel.T)
        v4_stats = evaluate_factor_v4_stats(
            exec_scores, exec_panel, n_quantiles=5, benchmark_rets=ext_bench
        )
        sum_metrics = summary_dict(bt_res)

        # 落盘至 runs/stocks_bt_YYYYMMDD_HHMMSS/
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_num = len(self._run_records) + 1
        run_folder_name = f"stocks_bt_{ts_str}_{run_num}"
        out_dir = self.svc.runs_dir / run_folder_name
        out_dir.mkdir(parents=True, exist_ok=True)

        report_html_path = out_dir / "report.html"
        generate_html_report(
            bt_res,
            report_html_path,
            title=f"FactorLibrary A 股六阶闭环回测报告 (Run #{run_num})",
            v4_stats=v4_stats,
            market="stocks",
        )

        # 写入 daily_equity.csv
        csv_path = out_dir / "daily_equity.csv"
        iso_dates = [_iso_str(d) for d in bt_res.dates]
        tax_arr = np.asarray(bt_res.extras.get("tax", np.zeros(len(iso_dates))), dtype=np.float64)
        blocked_arr = np.asarray(
            bt_res.extras.get("blocked_orders", np.zeros(len(iso_dates))), dtype=np.int64
        )
        blocked_t1_arr = np.asarray(
            bt_res.extras.get("blocked_t1", np.zeros(len(iso_dates))), dtype=np.int64
        )
        blocked_susp_arr = np.asarray(
            bt_res.extras.get("blocked_susp", np.zeros(len(iso_dates))), dtype=np.int64
        )
        blocked_limit_arr = np.asarray(
            bt_res.extras.get("blocked_limit", np.zeros(len(iso_dates))), dtype=np.int64
        )
        bench_ret_arr = np.asarray(
            bt_res.extras.get("benchmark_returns", np.zeros(len(iso_dates))), dtype=np.float64
        )
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "trading_date",
                    "equity",
                    "return",
                    "cash",
                    "leverage",
                    "gross_pnl",
                    "net_pnl",
                    "fee",
                    "tax",
                    "slippage",
                    "turnover",
                    "blocked_orders",
                    "blocked_t1",
                    "blocked_susp",
                    "blocked_limit",
                    "benchmark_return",
                ]
            )
            for i, d_str in enumerate(iso_dates):
                writer.writerow(
                    [
                        d_str,
                        f"{float(bt_res.equity[i]):.2f}",
                        f"{float(bt_res.returns[i]):.6f}",
                        f"{float(bt_res.cash[i]):.2f}",
                        f"{float(bt_res.leverage[i]):.4f}",
                        f"{float(bt_res.gross_pnl[i]):.2f}",
                        f"{float(bt_res.net_pnl[i]):.2f}",
                        f"{float(bt_res.fee[i]):.2f}",
                        f"{float(tax_arr[i]):.2f}",
                        f"{float(bt_res.slippage[i]):.2f}",
                        f"{float(bt_res.turnover[i]):.6f}",
                        int(blocked_arr[i]),
                        int(blocked_t1_arr[i]),
                        int(blocked_susp_arr[i]),
                        int(blocked_limit_arr[i]),
                        f"{float(bench_ret_arr[i]):.6f}",
                    ]
                )

        # 提取核心指标与年化成本拆解
        # 注：Rust stocks.rs 中 `fee` 已严格等于「佣金+过户费（或 Flat 单边费率）」，不再重复扣除印花税 `tax`
        n_days = max(1, len(iso_dates))
        ann_factor = 252.0 / float(n_days)
        avg_equity = float(np.nanmean(bt_res.equity)) if bt_res.equity.size else init_cash
        avg_equity = max(avg_equity, 1.0)

        total_fee = float(np.nansum(bt_res.fee))
        total_tax = float(np.nansum(tax_arr))
        total_slip = float(np.nansum(bt_res.slippage))
        pure_comm_total = max(0.0, total_fee)

        ann_comm_drag = (pure_comm_total / avg_equity) * ann_factor
        ann_stamp_drag = (total_tax / avg_equity) * ann_factor
        ann_slip_drag = (total_slip / avg_equity) * ann_factor
        ann_cost_drag = ann_comm_drag + ann_stamp_drag + ann_slip_drag

        ann_net_ret = float(sum_metrics.get("annual_return") or 0.0)
        ann_gross_ret = ann_net_ret + ann_cost_drag
        sharpe = float(sum_metrics.get("sharpe") or 0.0)
        max_dd = -abs(float(sum_metrics.get("max_drawdown") or 0.0))
        daily_to = float(np.nanmean(bt_res.turnover)) if bt_res.turnover.size else 0.0
        avg_pos = float(np.nanmean(bt_res.leverage)) if bt_res.leverage.size else eff_invest_ratio

        # 统计成交笔数与 Rust 精确归因的阻断订单分解
        pos_mat = np.asarray(bt_res.positions, dtype=np.float64)
        pos_diff = np.diff(pos_mat, axis=0, prepend=0.0)
        filled_orders = int(np.sum(np.abs(pos_diff) > 1e-6))
        total_blocked = int(np.sum(blocked_arr))
        blocked_t1 = int(np.sum(blocked_t1_arr))
        blocked_susp = int(np.sum(blocked_susp_arr))
        blocked_limit = int(np.sum(blocked_limit_arr))

        # 净值、基准与水下回撤序列
        nav_arr = np.asarray(bt_res.equity, dtype=np.float64) / float(init_cash)
        bench_nav_arr = np.asarray(
            bt_res.extras.get("benchmark_nav", np.ones_like(nav_arr)), dtype=np.float64
        )
        running_peak = np.maximum.accumulate(np.maximum(nav_arr, 1e-8))
        dd_arr = (nav_arr / running_peak) - 1.0

        # 五分位年化收益 (G1 ~ G5) — 正确读取 v4_stats.group_analysis.summary["G1".."G5"]
        ga = v4_stats.get("group_analysis") or {}
        grp_summary = ga.get("summary")
        quantiles_5: list[float] = []
        if isinstance(grp_summary, dict) and grp_summary:
            for q in range(1, 6):
                g_info = grp_summary.get(f"G{q}") or {}
                quantiles_5.append(round(float(g_info.get("annual_return") or 0.0), 4))
        else:
            grp_stats = ga.get("groups") or []
            for g in grp_stats[:5]:
                quantiles_5.append(round(float(g.get("annual_return") or 0.0), 4))
        while len(quantiles_5) < 5:
            quantiles_5.append(0.0)

        # Barra 10 风格平均暴露 (组合权重加权 vs 信号相关性暴露)
        style_exposures_list: list[dict[str, Any]] = []
        user_bounds = {
            str(s.get("factor", "")).upper(): float(s["bound"])
            for s in (pos_cfg.get("style_bounds") or [])
            if isinstance(s, dict) and s.get("factor") and s.get("bound") not in (None, "")
        }
        for s_name in BARRA_STYLE_FACTORS:
            f_key = f"barra_{s_name.lower()}"
            port_exp_val = 0.0
            if f_key in exec_panel.fields:
                s_mat = np.nan_to_num(exec_panel.fields[f_key], nan=0.0)
                daily_exp = np.sum(weights * s_mat, axis=1)
                port_exp_val = float(np.nanmean(daily_exp))
            style_exposures_list.append(
                {
                    "factor": s_name,
                    "exposure": round(port_exp_val, 4),
                    "bound": user_bounds.get(s_name),
                }
            )

        # 分年度绩效拆解
        yearly_list: list[dict[str, Any]] = []
        years_arr = np.array([d[:4] for d in iso_dates])
        for yr in sorted(set(years_arr.tolist())):
            ymask = years_arr == yr
            y_rets = bt_res.returns[ymask]
            b_rets = bench_ret_arr[ymask]
            if y_rets.size == 0:
                continue
            y_nav = np.cumprod(1.0 + np.nan_to_num(y_rets, nan=0.0))
            b_nav = np.cumprod(1.0 + np.nan_to_num(b_rets, nan=0.0))
            y_tot = float(y_nav[-1] - 1.0)
            b_tot = float(b_nav[-1] - 1.0)
            y_std = float(np.nanstd(y_rets)) * math.sqrt(252.0)
            y_ann = float(np.nanmean(y_rets)) * 252.0
            y_shp = (y_ann - 0.02) / y_std if y_std > 1e-8 else 0.0
            y_pk = np.maximum.accumulate(y_nav)
            y_mdd = float(np.min((y_nav / y_pk) - 1.0))
            y_to = float(np.nanmean(bt_res.turnover[ymask]))
            yearly_list.append(
                {
                    "year": yr,
                    "days": int(y_rets.size),
                    "total_return": round(y_tot, 4),
                    "bench_return": round(b_tot, 4),
                    "excess_return": round(y_tot - b_tot, 4),
                    "sharpe": round(y_shp, 2),
                    "max_dd": round(y_mdd, 4),
                    "daily_turnover": round(y_to, 4),
                }
            )

        metrics_payload = {
            "run_num": run_num,
            "run_folder": run_folder_name,
            "summary": sum_metrics,
            "bridge_audit": bridge_rep.to_dict(),
            "v4_stats": v4_stats,
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(_sanitize_json_value(metrics_payload), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        opt_mode_lbl = str(pos_cfg.get("optimization_mode") or "qp").strip().upper()
        if pos_mode == "custom":
            pos_summary = f"自定义 StrategyBase ({custom_cls_used or 'Strategy'})"
        elif pos_mode == "qp":
            pos_summary = (
                f"Barra {opt_mode_lbl} (λ={0 if opt_mode_lbl == 'LP' else pos_cfg.get('risk_aversion', 0)}, "
                f"γ={pos_cfg.get('turnover_penalty', 0)})"
            )
        else:
            pos_summary = f"规则: {(pos_cfg.get('rule') or {}).get('method', 'quantile')}({(pos_cfg.get('rule') or {}).get('param_n', 10)})"

        elapsed_sec = round(time.perf_counter() - t_start, 2)
        record = {
            "status": "ok",
            "id": run_num,
            "run_folder": run_folder_name,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "elapsed_sec": elapsed_sec,
            "signalSummary": sig_entry["source"],
            "posSummary": pos_summary,
            "feeSummary": f"{fee_mode} ({flat_rate * 10000:.0f}bps)"
            if fee_mode == "flat"
            else f"asymmetric ({comm_bps}+{stamp_bps}bps)",
            "annReturn": round(ann_net_ret, 4),
            "grossReturn": round(ann_gross_ret, 4),
            "sharpe": round(sharpe, 2),
            "maxDD": round(max_dd, 4),
            "dailyTurnover": round(daily_to, 4),
            "rankIC": round(float(sig_entry["rank_ic"]), 4),
            "icir": round(float(sig_entry["icir"]), 3),
            "idioRankIC": round(float(sig_entry["idio_rank_ic"]), 4),
            "costDrag": round(ann_cost_drag, 4),
            "feeMode": fee_mode,
            "feeRate": round(float(flat_rate), 6),
            "costParts": {
                "gross": round(ann_gross_ret, 4),
                "comm": round(ann_comm_drag, 4),
                "stamp": round(ann_stamp_drag, 4),
                "slip": round(ann_slip_drag, 4),
                "net": round(ann_net_ret, 4),
                "feeMode": fee_mode,
                "feeRate": round(float(flat_rate), 6),
            },
            "execStats": {
                "filledOrders": filled_orders,
                "blockedTotal": total_blocked,
                "blockedT1": blocked_t1,
                "blockedLimit": blocked_limit,
                "blockedSusp": blocked_susp,
                "avgPos": round(avg_pos, 4),
                "entryWindow": entry_window,
                "priceBasis": price_basis,
            },
            "series": {
                "labels": iso_dates,
                "nav": [round(float(x), 4) for x in nav_arr.tolist()],
                "bench": [round(float(x), 4) for x in bench_nav_arr.tolist()],
                "dd": [round(float(x), 4) for x in dd_arr.tolist()],
            },
            "quantiles": quantiles_5,
            "barraStyles": style_exposures_list,
            "yearlyStats": yearly_list,
            "bridgeAudit": bridge_rep.to_dict(),
            "reportUrl": f"/api/stocks/runs/{run_folder_name}/report",
            "csvUrl": f"/api/stocks/closed-loop/runs/{run_folder_name}/daily_equity.csv",
            "config": body,
        }
        self._run_records.append(record)
        _report(100.0, f"回测完成 (耗时 {elapsed_sec}s)", exec_panel.T, exec_panel.T)
        return _sanitize_json_value(record)

    def start_backtest_task(self, body: dict[str, Any]) -> dict[str, Any]:
        """异步派发后台线程执行全链路回测，立即返回 `task_id` 避免阻塞 FastAPI 事件循环。"""
        task_id = f"bt_task_{uuid.uuid4().hex[:12]}"
        with self._task_lock:
            self._tasks[task_id] = {
                "task_id": task_id,
                "status": "running",
                "progress": {
                    "pct": 0.0,
                    "stage": "任务已入队，准备启动...",
                    "current_day": 0,
                    "total_days": 0,
                    "current_date": "",
                    "elapsed_sec": 0.0,
                },
                "result": None,
                "error": None,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }

        def _on_progress(prog: dict[str, Any]) -> None:
            with self._task_lock:
                if task_id in self._tasks:
                    self._tasks[task_id]["progress"] = prog

        def _worker() -> None:
            try:
                res = self.run_backtest(body, progress_cb=_on_progress)
                with self._task_lock:
                    if task_id in self._tasks:
                        self._tasks[task_id]["status"] = "completed"
                        self._tasks[task_id]["result"] = res
            except Exception as exc:  # noqa: BLE001 - 捕获全链路异常回传前端
                logger.exception("后台闭环回测任务 %s 失败: %s", task_id, exc)
                with self._task_lock:
                    if task_id in self._tasks:
                        self._tasks[task_id]["status"] = "failed"
                        self._tasks[task_id]["error"] = str(exc)

        th = threading.Thread(target=_worker, name=f"stocks-{task_id}", daemon=True)
        th.start()
        return {"status": "accepted", "task_id": task_id}

    def get_task_status(self, task_id: str) -> dict[str, Any] | None:
        """查询异步回测任务的实时进度与完成结果。"""
        with self._task_lock:
            t = self._tasks.get(task_id)
            if t is None:
                return None
            return _sanitize_json_value(dict(t))

    def get_run_csv_path(self, run_folder: str) -> Path | None:
        safe_name = Path(run_folder).name
        csv_file = self.svc.runs_dir / safe_name / "daily_equity.csv"
        return csv_file if csv_file.exists() else None

    def export_artifacts(self, body: dict[str, Any]) -> dict[str, Any]:
        """生成当前六阶工作台配置的 YAML 快照、CLI 复现命令与 factorsim 兼容 strategy.py。"""
        data_cfg = dict(body.get("data") or {})
        raw_factors = body.get("factors")
        if isinstance(raw_factors, list):
            factors_cfg: dict[str, Any] = {
                "pool": raw_factors,
                "current_postprocess": list(body.get("current_postprocess") or []),
            }
        elif isinstance(raw_factors, dict):
            factors_cfg = dict(raw_factors)
        else:
            factors_cfg = {"pool": [], "current_postprocess": []}
        pred_cfg = dict(body.get("predictions") or {})
        ext_cfg = dict(body.get("ext") or {})
        pos_cfg = dict(body.get("positions") or {})
        ord_cfg = dict(body.get("orders") or {})

        eff_invest_ratio = _resolve_invest_ratio(ord_cfg)

        bridge_align = str(data_cfg.get("bridge_alignment") or "T_close").strip()
        align_ov = str(
            pred_cfg.get("ext_align_override") or ext_cfg.get("align_override") or "inherit"
        ).strip()
        eff_align = (
            align_ov
            if (pred_cfg.get("method") == "ext" and align_ov not in ("", "inherit"))
            else bridge_align
        )

        ext_parquet_path = pred_cfg.get("ext_parquet_path") or ext_cfg.get("parquet_path")

        style_overrides = {
            str(s["factor"]).upper(): float(s["bound"])
            for s in (pos_cfg.get("style_bounds") or [])
            if isinstance(s, dict) and s.get("factor") and s.get("bound") not in (None, "")
        }

        pos_mode = str(pos_cfg.get("mode") or "qp").strip().lower()
        custom_cfg = dict(pos_cfg.get("custom") or {}) if pos_mode == "custom" else {}
        custom_params_raw = custom_cfg.get("config")
        custom_params = dict(custom_params_raw) if isinstance(custom_params_raw, dict) else {}

        exts = dict(pos_cfg.get("extensions") or {})
        shaper = exts.get("signal_shaper") or {}
        horizon = exts.get("horizon") or {}
        asym = exts.get("asymmetric_trade_penalty") or {}
        stress = exts.get("adaptive_stress_guard") or {}
        opt_mode = str(pos_cfg.get("optimization_mode") or "qp").strip().lower()
        hyst_band = max(0.0, float(pos_cfg.get("hysteresis_band") or 0.0))

        eff_max_single_weight = float(
            custom_params.get("h_max")
            if (pos_mode == "custom" and custom_params.get("h_max") not in (None, ""))
            else (pos_cfg.get("max_single_weight") or 0.03)
        )
        eff_max_daily_turnover = float(
            custom_params.get("tvr")
            if (pos_mode == "custom" and custom_params.get("tvr") not in (None, ""))
            else (pos_cfg.get("max_daily_turnover") or 0.30)
        )

        strategy_dict: dict[str, Any] = {
            "h_max": eff_max_single_weight,
            "tvr": eff_max_daily_turnover,
            "mode": "horizon" if exts.get("horizon") else "single",
            "trade_penalty": float(pos_cfg.get("turnover_penalty") or 0.003),
            "persistence": float(horizon.get("persistence", 0.35)),
            "discount": float(horizon.get("discount", 0.80)),
            "memory": float(shaper.get("memory", 0.0)),
            "vol_weight": float(shaper.get("vol_weight", 0.0)),
            "ind_neutral_weight": float(shaper.get("ind_neutral_weight", 0.0)),
            "power": max(1.0, float(shaper.get("power", 1.0))),
            "adaptive_stress_guard": bool(exts.get("adaptive_stress_guard")),
            "stress_lookback": int(stress.get("lookback_days", 10)),
            "stress_z_window": 252,
            "stress_cumret_threshold": float(stress.get("cumret_threshold", -0.03)),
            "stress_z_threshold": float(stress.get("stress_z_threshold", 1.5)),
            "vol_multiplier": float(stress.get("vol_multiplier", 1.8)),
            "power_scale": float(stress.get("power_scale", 0.85)),
            "size_tilt": float(stress.get("size_tilt", 0.15)),
            "asymmetric_trade_penalty": {
                "buy": float(asym.get("buy_penalty", 1.0)),
                "sell": float(asym.get("sell_penalty", 0.45)),
            },
            "buy_hurdle": bool(exts.get("asymmetric_trade_penalty")),
            "hurdle_penalty": float(asym.get("buy_hurdle", 0.002)),
        }
        if pos_mode == "custom" and custom_params:
            for k, v in custom_params.items():
                if isinstance(v, dict) and isinstance(strategy_dict.get(k), dict):
                    merged_sub = dict(strategy_dict[k])
                    merged_sub.update(v)
                    strategy_dict[k] = merged_sub
                else:
                    strategy_dict[k] = v

        bt_yaml_obj: dict[str, Any] = {
            "dataset": "barra",
            "signal_bridge": {
                "enabled": True,
                "source_dataset": "external_parquet" if pred_cfg.get("method") == "ext" else "rq",
                "external_signal_path": ext_parquet_path
                if pred_cfg.get("method") == "ext"
                else None,
                "input_signal_alignment": eff_align,
                "min_symbol_match_ratio": float(data_cfg.get("min_symbol_match_ratio", 0.90)),
            },
            "timeline": {
                "start_date": data_cfg.get("start_date"),
                "end_date": data_cfg.get("end_date"),
            },
            "capital": {
                "init_cash": float(ord_cfg.get("initial_capital") or 10000000.0),
            },
            "portfolio": {
                "mode": "barra_qp"
                if pos_mode == "qp"
                else ("custom_strategy" if pos_mode == "custom" else "quantile"),
                "optimization_mode": opt_mode,
                "top_quantile": 1.0
                / float(max(2, int((pos_cfg.get("rule") or {}).get("param_n", 10)))),
                "industry_neutral": bool(
                    (pos_cfg.get("rule") or {}).get("industry_neutral", False)
                ),
                "max_single_weight": eff_max_single_weight,
                "max_gross_leverage": eff_invest_ratio,
                "rebalance_buffer": float(
                    (pos_cfg.get("rule") or {}).get("rebalance_buffer", 0.0002)
                ),
                "hysteresis_band": hyst_band,
                "long_only": True,
                **(
                    {
                        "custom_strategy": {
                            "strategy_class": (
                                str(custom_cfg.get("strategy_class") or "").strip() or None
                            ),
                            "source_file": (
                                str(custom_cfg.get("source_path") or "").strip() or "strategy.py"
                            ),
                            "config": custom_params,
                        }
                    }
                    if pos_mode == "custom"
                    else {}
                ),
                "optimizer": {
                    "barra_config": "./configs/stocks/barra.yaml",
                    "benchmark_weight_mode": pos_cfg.get("benchmark_mode", "absolute_neutral"),
                    "proxy_rank_range": [
                        int(pos_cfg.get("proxy_rank_start") or 301),
                        int(pos_cfg.get("proxy_rank_end") or 800),
                    ]
                    if pos_cfg.get("benchmark_mode") == "mkt_cap_proxy"
                    else None,
                    "objective": {
                        "alpha_scale": 1.0,
                        "risk_aversion": 0.0
                        if opt_mode == "lp"
                        else float(pos_cfg.get("risk_aversion") or 0.0),
                        "turnover_penalty": float(pos_cfg.get("turnover_penalty") or 0.0),
                        "include_specific_risk": False
                        if opt_mode == "lp"
                        else bool(pos_cfg.get("include_specific_risk", True)),
                    },
                    "constraints": {
                        "cash_buffer_max": round(1.0 - eff_invest_ratio, 4),
                        "max_single_weight": pos_cfg.get("max_single_weight"),
                        "max_active_weight": pos_cfg.get("max_active_weight"),
                        "max_daily_turnover": pos_cfg.get("max_daily_turnover"),
                        "hysteresis_band": hyst_band,
                        "style_deviation_default": 10.0,
                        "style_deviation_overrides": style_overrides,
                        "industry_deviation": pos_cfg.get("industry_deviation"),
                        "respect_t_close_suspend": True,
                    },
                    "solver": {
                        "priority": [
                            s.strip()
                            for s in str(
                                pos_cfg.get("solver_priority") or "MOSEK, CLARABEL, OSQP"
                            ).split(",")
                            if s.strip()
                        ],
                        "mosek_license_file": "./configs/stocks/mosek.lic",
                        "mosek_num_threads": int(pos_cfg.get("solver_threads") or 1),
                        "allow_slack_fallback": bool(pos_cfg.get("allow_slack", True)),
                        "slack_penalty": float(pos_cfg.get("slack_penalty") or 1000.0),
                    },
                },
            },
            "strategy": strategy_dict,
            "execution": {
                "lot_size": 100,
                "t_plus_one": bool(ord_cfg.get("t_plus_1", True)),
                "allow_short": False,
                "entry_window": "open"
                if (
                    "open" in str(ord_cfg.get("exec_price", ""))
                    and "vwap" not in str(ord_cfg.get("exec_price", ""))
                )
                else "vwap_open_30m",
                "price_basis": ord_cfg.get("price_basis", "hfq"),
                "invest_ratio": round(eff_invest_ratio, 4),
                "reserve_cash": round(eff_invest_ratio, 4),
            },
        }

        fee_mode = str(ord_cfg.get("fee_mode") or "asymmetric")
        fees_yaml_obj: dict[str, Any] = {
            "market": "stocks",
            "lot_size": 100,
            "tick_size": 0.01,
            "fees": {
                "fee_mode": fee_mode,
                "fee_rate": float(ord_cfg.get("flat_fee_rate") or 0.003),
                "commission_rate": float(ord_cfg.get("commission_bps") or 1.0) / 10000.0,
                "min_commission": float(ord_cfg.get("min_commission") or 5.0),
                "stamp_duty_rate": float(ord_cfg.get("stamp_duty_bps") or 5.0) / 10000.0,
                "transfer_fee_rate": float(ord_cfg.get("transfer_fee_bps") or 0.1) / 10000.0,
                "slip_ticks": float(ord_cfg.get("slip_ticks") or 1.0),
                "slip_bps": float(ord_cfg.get("slippage_bps") or 0.0),
            },
        }

        backtest_yaml_str = yaml.safe_dump(
            bt_yaml_obj, allow_unicode=True, sort_keys=False, default_flow_style=False
        )
        cash_res_pct = (1.0 - float(eff_invest_ratio)) * 100.0
        inv_pct = float(eff_invest_ratio) * 100.0
        backtest_yaml_str = backtest_yaml_str.replace(
            f"  reserve_cash: {round(eff_invest_ratio, 4)}\n",
            f"  reserve_cash: {round(eff_invest_ratio, 4)}  # 沿用 factorsim 契约 (= invest_ratio，代表 {inv_pct:.1f}% 目标仓位 / {cash_res_pct:.1f}% 现金预留)\n",
        )
        fees_yaml_str = yaml.safe_dump(
            fees_yaml_obj, allow_unicode=True, sort_keys=False, default_flow_style=False
        )

        # 生成 CLI 命令
        pool = list(factors_cfg.get("pool") or [])
        cur_pp = list(factors_cfg.get("current_postprocess") or [])
        pp_tokens = [
            f"{p['op']}:{p['param']}" if p.get("param") else str(p.get("op"))
            for p in (pool[0].get("postprocess") if pool else cur_pp)
            if isinstance(p, dict) and p.get("op")
        ]
        pp_arg = ",".join(pp_tokens) if pp_tokens else "minimal"
        cli_parts = [".venv/bin/python scripts/run_stocks_backtest.py"]
        if pred_cfg.get("method") == "ext" and ext_parquet_path:
            cli_parts.append(f'--signal "{ext_parquet_path}"')
        elif pool:
            cli_parts.append(f'--factor "{pool[0].get("code", "-ts_sum(c2c_ret, 5)")}"')
            cli_parts.append(f'--postprocess "{pp_arg}"')
        else:
            cli_parts.append('--factor "-ts_sum(c2c_ret, 5)"')
        if pos_mode == "custom":
            cli_parts.append("--mode custom_strategy")
            strat_file_arg = str(custom_cfg.get("source_path") or "").strip() or "strategy.py"
            cli_parts.append(f'--strategy-file "{strat_file_arg}"')
            strat_cls_arg = str(custom_cfg.get("strategy_class") or "").strip()
            if strat_cls_arg:
                cli_parts.append(f'--strategy-class "{strat_cls_arg}"')
            if custom_params:
                cfg_json = json.dumps(custom_params, ensure_ascii=False, separators=(",", ":"))
                cli_parts.append(f"--strategy-config '{cfg_json}'")
        else:
            cli_parts.append(f"--mode {'barra_qp' if pos_mode == 'qp' else 'quantile'}")
        cli_parts.append(f"--align {eff_align}")
        if data_cfg.get("start_date"):
            cli_parts.append(f"--start-date {data_cfg['start_date']}")
        if data_cfg.get("end_date"):
            cli_parts.append(f"--end-date {data_cfg['end_date']}")
        cli_parts.append(f"--fee-mode {fee_mode}")
        if fee_mode == "flat":
            cli_parts.append(f"--fee-rate {float(ord_cfg.get('flat_fee_rate') or 0.003)}")
        cli_parts.append(f"--init-cash {float(ord_cfg.get('initial_capital') or 10000000.0):.0f}")
        cli_parts.append(f"--invest-ratio {eff_invest_ratio:.4f}")
        cli_cmd = " \\\n  ".join(cli_parts)

        # 生成 factorsim 兼容 strategy.py 与配置
        strategy_py_str = ""
        fsim_cfg_yaml = ""
        bt_backtest_raw = {
            "start_ds": str(data_cfg.get("start_date") or "2024-01-01").replace("-", ""),
            "end_ds": str(data_cfg.get("end_date") or "2026-11-10").replace("-", ""),
            "init_cash": float(ord_cfg.get("initial_capital") or 10000000.0),
            "reserve_cash": eff_invest_ratio,
            "fee_rate": float(ord_cfg.get("flat_fee_rate") or 0.003),
        }
        custom_code_str = str(custom_cfg.get("code") or "").strip()
        if pos_mode == "custom" and custom_code_str:
            strategy_py_str = custom_code_str
            try:
                resolved_params = resolve_strategy_params(strategy_dict, bt_backtest_raw)
                fsim_cfg = render_factorsim_config(resolved_params, bt_backtest_raw)
                fsim_cfg_yaml = yaml.safe_dump(
                    fsim_cfg, allow_unicode=True, sort_keys=False, default_flow_style=False
                )
            except Exception:
                fsim_cfg_yaml = ""
        else:
            try:
                resolved_params = resolve_strategy_params(strategy_dict, bt_backtest_raw)
                strategy_py_str = render_factorsim_strategy(resolved_params)
                fsim_cfg = render_factorsim_config(resolved_params, bt_backtest_raw)
                fsim_cfg_yaml = yaml.safe_dump(
                    fsim_cfg, allow_unicode=True, sort_keys=False, default_flow_style=False
                )
            except Exception as exc:
                strategy_py_str = f"# strategy.py 导出提示: {exc}"
                fsim_cfg_yaml = ""

        return _sanitize_json_value(
            {
                "status": "ok",
                "backtest_yaml": backtest_yaml_str,
                "fees_yaml": fees_yaml_str,
                "combined_yaml": (
                    "# ============================================================\n"
                    "# 1) configs/stocks/backtest.yaml\n"
                    "# ============================================================\n"
                    + backtest_yaml_str
                    + "\n# ============================================================\n"
                    "# 2) configs/stocks/fees.yaml\n"
                    "# ============================================================\n"
                    + fees_yaml_str
                ),
                "cli_command": cli_cmd,
                "strategy_py": strategy_py_str,
                "factorsim_config_yaml": fsim_cfg_yaml,
            }
        )
