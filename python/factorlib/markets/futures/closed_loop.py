"""期货六阶闭环工作台核心编排控制器 (markets/futures/closed_loop.py)。

严格对应「投资研究 (1. Data -> 2. Factors -> 3. Predictions -> 4. Positions)
-> 交易执行 (5. Orders) -> 绩效监控与反馈调优 (6. Returns & Adjustment)」六阶闭环：
- 零预设强制：保留空白后处理链、空白风格/板块约束，支持 CS（截面多空）与 TS（时序 CTA）双流派；
- 真实引擎驱动：直连 `FuturesProfile`、14 因子 `FuturesRiskModel`、`FuturesPortfolioOptimizer`
  (`rule` / `lp` / `qp` / `custom`) 与 Rust `futures.rs` v2 高精度动态撮合状态机。
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import time
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from factorlib.core.closed_loop_base import (
    ClosedLoopControllerBase,
    compute_daily_rank_ic_series,
    cs_zscore_matrix,
    iso_str,
    slice_panel,
    summarize_ic,
)
from factorlib.core.config import BacktestConfig, CapitalConfig, ExecutionConfig, PortfolioConfig
from factorlib.core.optimizer_base import available_cvxpy_solvers
from factorlib.core.panel import Panel
from factorlib.core.probe import (
    FactorDefinition,
    evaluate_factor_definition,
    parse_postprocess_pipeline,
)
from factorlib.core.report import generate_html_report, summary_dict
from factorlib.core.synthetic import create_synthetic_futures_panel
from factorlib.core.workbench import _sanitize_json_value
from factorlib.markets.futures.backtest import run_futures_backtest_pipeline
from factorlib.markets.futures.etl.fields import AUX_BACKTEST_FIELDS
from factorlib.markets.futures.optimizer import (
    FuturesOptimizerConfig,
    FuturesPortfolioOptimizer,
    _resolve_margin_and_multiplier_mats,
)
from factorlib.markets.futures.profile import FuturesProfile
from factorlib.markets.futures.risk_model import (
    FUTURES_ASSET_CLASS_SECTORS,
    FUTURES_RISK_FACTORS,
    FUTURES_SECTOR_NAMES,
    FUTURES_STYLE_FACTORS,
    FuturesRiskModel,
    build_asset_sector_mask,
    compute_chained_daily_returns,
    compute_equal_weight_benchmark,
)
from factorlib.markets.futures.strategy_export import (
    render_futures_backtest_yaml,
    render_futures_cli_command,
    render_futures_strategy_py,
)

logger = logging.getLogger(__name__)


def _load_futures_external_parquet(parquet_path: Path, target_panel: Panel) -> np.ndarray:
    """加载外部长表 (`trading_date`, `symbol`, `score`/`pred`) 或宽表 Parquet 并对齐至期货面板。"""
    df = pl.read_parquet(parquet_path)
    cols = set(df.columns)
    T, N = target_panel.shape
    mat = np.full((T, N), np.nan, dtype=np.float64, order="F")
    d_map = {iso_str(d): i for i, d in enumerate(target_panel.dates)}
    s_map = {s: j for j, s in enumerate(target_panel.symbols)}

    if "trading_date" in cols and "symbol" in cols and ("score" in cols or "pred" in cols):
        c_score = "score" if "score" in cols else "pred"
        for d_val, s_val, v_val in df.select(["trading_date", "symbol", c_score]).iter_rows():
            if v_val is None:
                continue
            ti = d_map.get(iso_str(d_val))
            nj = s_map.get(str(s_val))
            if ti is not None and nj is not None:
                mat[ti, nj] = float(v_val)
        return mat

    date_col = next((c for c in ("trading_date", "date", "index") if c in cols), None)
    if date_col is not None:
        d_list = df[date_col].to_list()
        for sym in df.columns:
            if sym == date_col or sym not in s_map:
                continue
            nj = s_map[sym]
            vals = df[sym].to_list()
            for idx_row, dv in enumerate(d_list):
                ti = d_map.get(iso_str(dv))
                val = vals[idx_row]
                if ti is not None and val is not None:
                    mat[ti, nj] = float(val)
        return mat

    raise ValueError(
        f"外部信号文件 {parquet_path.name} 需包含 trading_date/symbol/score 列或宽表日期+品种列"
    )


def _compute_quantile_returns(
    scores: np.ndarray,
    label_mat: np.ndarray,
    mask: np.ndarray,
    n_quantiles: int = 5,
) -> list[float]:
    """计算 5 分位平均标签年化收益率 G1..G5。"""
    T, _ = scores.shape
    sums = np.zeros(n_quantiles, dtype=np.float64)
    counts = np.zeros(n_quantiles, dtype=np.int64)
    for t in range(T):
        s_row = scores[t]
        y_row = label_mat[t]
        valid = mask[t] & np.isfinite(s_row) & np.isfinite(y_row)
        k = int(np.sum(valid))
        if k < n_quantiles:
            continue
        order = np.argsort(s_row[valid], kind="mergesort")
        y_sorted = y_row[valid][order]
        bins = np.array_split(y_sorted, n_quantiles)
        for q, b_vals in enumerate(bins):
            if b_vals.size > 0:
                sums[q] += float(np.mean(b_vals))
                counts[q] += 1
    out: list[float] = []
    for q in range(n_quantiles):
        mean_r = float(sums[q] / counts[q]) if counts[q] > 0 else 0.0
        out.append(round(mean_r * 50.4, 4))  # 5日周期年化近似 (252/5 = 50.4)
    return out


def _compute_ts_diagnostics(
    scores: np.ndarray,
    label_mat: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float, float]:
    """计算时序 CTA 信号诊断指标: (direction_win_rate, signal_autocorr, avg_holding_days)。"""
    valid = mask & np.isfinite(scores) & np.isfinite(label_mat) & (np.abs(scores) > 1e-12)
    if int(np.sum(valid)) > 0:
        win_rate = float(np.mean((scores[valid] * label_mat[valid]) > 0.0))
    else:
        win_rate = 0.0

    # Lag-1 autocorrelation & average holding period via sign flip frequency
    T, N = scores.shape
    s_cur = scores[1:, :]
    s_prev = scores[:-1, :]
    pair_ok = mask[1:, :] & mask[:-1, :] & np.isfinite(s_cur) & np.isfinite(s_prev)
    if int(np.sum(pair_ok)) >= 10:
        a = s_prev[pair_ok]
        b = s_cur[pair_ok]
        ac_c = a - float(np.mean(a))
        bc_c = b - float(np.mean(b))
        denom = float(np.sqrt(np.sum(ac_c * ac_c) * np.sum(bc_c * bc_c)))
        autocorr = float(np.sum(ac_c * bc_c) / denom) if denom > 1e-12 else 0.0

        flips = (a * b) < 0.0
        flip_rate = float(np.mean(flips))
        avg_hold = min(float(T), 1.0 / flip_rate) if flip_rate > 1e-4 else float(min(T, 252))
    else:
        autocorr = 0.0
        avg_hold = 0.0
    return win_rate, autocorr, avg_hold


def _compute_realized_notional_weights(
    panel: Panel,
    bt_res: Any,
    adapter: Any | None = None,
) -> np.ndarray:
    """从 Rust 回测真实离散手数 (`positions` + `pending_roll_positions`) 反算逐日真实名义持仓权重。"""
    T, N = panel.shape
    pos = np.asarray(bt_res.positions, dtype=np.float64)
    equity = np.maximum(np.asarray(bt_res.equity, dtype=np.float64), 1.0)
    mult_mat, _ = _resolve_margin_and_multiplier_mats(panel, adapter)

    px_mat: np.ndarray | None = None
    for pc in ("settle_raw", "close_raw", "close"):
        if panel.has_any_field(pc):
            px_mat = np.asarray(panel.get_any_field(pc), dtype=np.float64)
            break
    if px_mat is None:
        return np.zeros((T, N), dtype=np.float64, order="F")

    px_clean = np.where(np.isfinite(px_mat) & (px_mat > 0.0), px_mat, 0.0)
    notional = pos * px_clean * mult_mat

    pending = (
        bt_res.extras.get("pending_roll_positions") if isinstance(bt_res.extras, dict) else None
    )
    if pending is not None:
        pend_arr = np.asarray(pending, dtype=np.float64)
        if pend_arr.shape == (T, N) and np.any(pend_arr != 0.0):
            old_px = (
                np.asarray(panel.get_any_field("settle_raw_old"), dtype=np.float64)
                if panel.has_any_field("settle_raw_old")
                else px_clean
            )
            old_px_clean = np.where(np.isfinite(old_px) & (old_px > 0.0), old_px, px_clean)
            old_mult = (
                np.asarray(panel.get_any_field("prev_multiplier"), dtype=np.float64)
                if panel.has_any_field("prev_multiplier")
                else mult_mat
            )
            old_mult_clean = np.where(np.isfinite(old_mult) & (old_mult > 0.0), old_mult, mult_mat)
            notional = notional + pend_arr * old_px_clean * old_mult_clean

    realized = notional / equity[:, None]
    return np.asfortranarray(np.nan_to_num(realized, nan=0.0, posinf=0.0, neginf=0.0))


def _fit_purged_walk_forward_lgbm(
    factor_mats: list[np.ndarray],
    label_mat: np.ndarray,
    mask: np.ndarray,
    *,
    purge_days: int = 5,
    refit_every: int = 20,
    min_train_days: int = 60,
    train_window_days: int = 480,
    min_obs_per_day: int = 5,
    standardize_output: bool = True,
) -> np.ndarray:
    """严格因果 Purged Walk-Forward 浅层正则化 LightGBM 期货多因子合成。"""
    import lightgbm as lgb

    K = len(factor_mats)
    T, N = label_mat.shape
    z_mats = [cs_zscore_matrix(m, mask) for m in factor_mats]
    out = np.full((T, N), np.nan, dtype=np.float64, order="F")
    model: lgb.LGBMRegressor | None = None
    last_fit_t = -10_000

    # 先预提取每日截面标准化目标（仅在训练窗使用）与有效样本索引
    eff_purge = max(1, int(purge_days))
    eff_min_train = max(20, int(min_train_days))
    eff_step = max(5, int(refit_every))

    for t in range(T):
        train_end = t - eff_purge
        if train_end >= eff_min_train and (model is None or (t - last_fit_t) >= eff_step):
            train_start = max(0, train_end - int(train_window_days))
            xs: list[np.ndarray] = []
            ys: list[np.ndarray] = []
            for tau in range(train_start, train_end):
                y_row = label_mat[tau, :]
                valid = mask[tau, :] & np.isfinite(y_row)
                for k in range(K):
                    valid &= np.isfinite(z_mats[k][tau, :])
                cnt = int(np.sum(valid))
                if cnt < min_obs_per_day:
                    continue
                x_tau = np.column_stack([z_mats[k][tau, valid] for k in range(K)])
                y_tau = y_row[valid]
                y_std = float(np.std(y_tau))
                if y_std > 1e-12:
                    y_tau = (y_tau - float(np.mean(y_tau))) / y_std
                else:
                    y_tau = y_tau - float(np.mean(y_tau))
                xs.append(x_tau)
                ys.append(y_tau)
            if len(xs) >= 10:
                x_tr = np.vstack(xs)
                y_tr = np.concatenate(ys)
                if x_tr.shape[0] >= 50:
                    est = lgb.LGBMRegressor(
                        n_estimators=60,
                        max_depth=3,
                        num_leaves=7,
                        learning_rate=0.05,
                        min_child_samples=25,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_alpha=1.0,
                        reg_lambda=10.0,
                        random_state=42,
                        n_jobs=1,
                        verbosity=-1,
                    )
                    est.fit(x_tr, y_tr)
                    model = est
                    last_fit_t = t

        if model is not None:
            valid_t = mask[t, :].copy()
            for k in range(K):
                valid_t &= np.isfinite(z_mats[k][t, :])
            if int(np.sum(valid_t)) >= 1:
                x_pred = np.column_stack([z_mats[k][t, valid_t] for k in range(K)])
                preds = np.asarray(model.predict(x_pred), dtype=np.float64)
                out[t, valid_t] = preds

    return cs_zscore_matrix(out, mask) if standardize_output else out


class FuturesClosedLoopController(ClosedLoopControllerBase):
    """期货六阶闭环工作台后端控制器。"""

    _task_thread_prefix = "futures"

    def __init__(self, workbench_service: Any, root: Path | None = None) -> None:
        super().__init__(workbench_service, root=root)
        self.profile = FuturesProfile(root=self.root)
        self._panel: Panel | None = None
        self._loaded_version: str | None = None
        self._loaded_path: Path | None = None
        self._risk_model: FuturesRiskModel | None = None
        self._risk_clock: str | None = None

    def _default_version(self, req_version: str | None = None) -> str:
        if req_version and str(req_version).strip():
            return str(req_version).strip()
        if self._loaded_version:
            return self._loaded_version
        if (self.root / "data" / "derived" / "futures" / "v2" / "panel_daily.parquet").exists():
            return "v2"
        return "v1"

    def _read_panel_quick_meta(self, version: str, panel_dir: Path) -> dict[str, Any]:
        loaded = self._panel
        if loaded is not None and (self._loaded_path == panel_dir or loaded.meta.get("synthetic")):
            iso_dates = [iso_str(d) for d in loaded.dates]
            return {
                "version": version,
                "path": str(panel_dir.relative_to(self.root))
                if panel_dir.is_relative_to(self.root)
                else str(panel_dir),
                "exists": True,
                "loaded_in_memory": True,
                "synthetic": bool(loaded.meta.get("synthetic", False)),
                "n_days": int(loaded.T),
                "n_symbols": int(loaded.N),
                "start_date": iso_dates[0] if iso_dates else None,
                "end_date": iso_dates[-1] if iso_dates else None,
                "n_fields": len(loaded.fields),
                "fields": sorted(loaded.fields.keys()),
                "labels": sorted(loaded.labels.keys()),
                "has_dual_clocks": (
                    loaded.has_any_field("exec_vwap_day_open")
                    and loaded.has_any_field("exec_vwap_session_open")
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

        field_specs = fields_info.get("fields") or meta.get("fields") or []
        field_names = [f["name"] if isinstance(f, dict) else str(f) for f in field_specs]
        date_range = meta.get("date_range") or [None, None]
        labels = list(
            fields_info.get("labels")
            or [
                "y_1",
                "y_3",
                "y_5",
                "y_10",
                "y_20",
                "y_session_1",
                "y_session_3",
                "y_session_5",
                "y_session_10",
                "y_session_20",
            ]
        )
        return {
            "version": version,
            "path": str(panel_dir.relative_to(self.root))
            if panel_dir.is_relative_to(self.root)
            else str(panel_dir),
            "exists": exists,
            "loaded_in_memory": False,
            "synthetic": False,
            "n_days": int(meta.get("total_trading_days") or 0),
            "n_symbols": int(meta.get("total_symbols") or 0),
            "start_date": date_range[0] if len(date_range) >= 2 else None,
            "end_date": date_range[1] if len(date_range) >= 2 else None,
            "n_fields": len(field_names),
            "fields": sorted(field_names),
            "labels": labels,
            "has_dual_clocks": (
                "exec_vwap_day_open" in field_names and "exec_vwap_session_open" in field_names
            ),
        }

    def _ensure_panel_loaded(
        self,
        *,
        version: str | None = None,
        panel_path: str | None = None,
        use_synthetic: bool = False,
        force_reload: bool = False,
    ) -> Panel:
        ver = self._default_version(version)
        target_dir = (
            self._resolve_path(panel_path, f"data/derived/futures/{ver}")
            if panel_path
            else (self.root / "data" / "derived" / "futures" / ver)
        )
        with self._panel_lock:
            want_synth = bool(use_synthetic or getattr(self.svc, "force_synthetic", False))
            if not want_synth and not (target_dir / "panel_daily.parquet").exists():
                want_synth = False
                raise FileNotFoundError(
                    f"期货面板文件不存在: {target_dir / 'panel_daily.parquet'}，请先运行 build_panel.py 或启用 synthetic"
                )

            if (
                not force_reload
                and self._panel is not None
                and (
                    (want_synth and self._panel.meta.get("synthetic"))
                    or (not want_synth and self._loaded_path == target_dir)
                )
            ):
                return self._panel

            if want_synth:
                panel = create_synthetic_futures_panel(n_days=150, seed=42)
                panel.meta["synthetic"] = True
                panel.meta["market"] = "futures"
            else:
                panel = Panel.load(
                    target_dir,
                    load_labels=True,
                    aux_field_names=AUX_BACKTEST_FIELDS,
                )
                panel.meta.setdefault("market", "futures")
                ext_dir = self.root / "data" / "extensions" / "futures"
                if (ext_dir / "member_crowd_consist" / "pack.json").exists():
                    try:
                        panel.attach_extension("member_crowd_consist", extensions_dir=ext_dir)
                    except Exception:
                        logger.warning(
                            "挂载会员持仓扩展包 member_crowd_consist 失败", exc_info=True
                        )

            self._panel = panel
            self._loaded_version = ver
            self._loaded_path = target_dir
            self._risk_model = None
            self._risk_clock = None
            return panel

    def _get_or_fit_risk_model(self, panel: Panel, exec_clock: str = "default") -> FuturesRiskModel:
        if (
            self._risk_model is not None
            and self._risk_clock == exec_clock
            and self._risk_model.exposures.shape[:2] == panel.shape
            and len(self._risk_model.symbols) == len(panel.symbols)
        ):
            return self._risk_model
        rm = FuturesRiskModel.fit(panel, exec_clock=exec_clock)
        if panel is self._panel:
            self._risk_model = rm
            self._risk_clock = exec_clock
        return rm

    def _apply_stage1_filters(
        self,
        panel: Panel,
        scores: np.ndarray | None,
        data_cfg: Mapping[str, Any],
    ) -> tuple[Panel, np.ndarray | None, np.ndarray, dict[str, Any]]:
        """执行 Stage 1 日期切片、资产大类/7板块筛选与流动性门槛叠加过滤。"""
        sliced, sliced_scores, keep_mask = slice_panel(
            panel,
            scores,
            data_cfg.get("start_date"),
            data_cfg.get("end_date"),
        )
        asset_class = str(data_cfg.get("asset_class") or "all").strip().lower()
        sectors = [str(s).strip() for s in (data_cfg.get("sectors") or []) if str(s).strip()]
        sec_mask = build_asset_sector_mask(sliced, asset_class=asset_class, sectors=sectors or None)

        eff_mask = np.asfortranarray(sliced.mask & sec_mask[None, :])

        min_adv20 = data_cfg.get("min_adv20_turnover")
        if min_adv20 not in (None, "") and sliced.has_any_field("adv20_turnover"):
            adv = np.asarray(sliced.get_any_field("adv20_turnover"), dtype=np.float64)
            eff_mask = eff_mask & np.isfinite(adv) & (adv >= float(min_adv20))

        min_listed = data_cfg.get("min_listed_days")
        if min_listed not in (None, "") and sliced.has_any_field("listed_days"):
            ld = np.asarray(sliced.get_any_field("listed_days"), dtype=np.float64)
            eff_mask = eff_mask & np.isfinite(ld) & (ld >= float(min_listed))

        min_exp = data_cfg.get("min_days_to_expiry")
        if min_exp not in (None, "") and sliced.has_any_field("days_to_expiry"):
            dte = np.asarray(sliced.get_any_field("days_to_expiry"), dtype=np.float64)
            eff_mask = eff_mask & np.isfinite(dte) & (dte >= float(min_exp))

        eff_mask = np.asfortranarray(eff_mask)
        filtered = Panel(
            dates=sliced.dates,
            symbols=list(sliced.symbols),
            fields=sliced.fields,
            mask=eff_mask,
            labels=sliced.labels,
            aux_fields=sliced.aux_fields,
            meta=dict(sliced.meta),
        )
        per_day_counts = np.sum(eff_mask, axis=1)
        active_syms = int(np.sum(np.any(eff_mask, axis=0)))
        stats = {
            "n_days": int(filtered.T),
            "n_symbols_total": int(filtered.N),
            "n_symbols_active": active_syms,
            "avg_names_per_day": round(
                float(np.mean(per_day_counts)) if filtered.T > 0 else 0.0, 1
            ),
            "asset_class": asset_class,
            "sectors": sectors
            or list(FUTURES_ASSET_CLASS_SECTORS.get(asset_class, FUTURES_SECTOR_NAMES)),
        }
        return filtered, sliced_scores, keep_mask, stats

    def get_status(
        self,
        version: str | None = None,
        panel_path: str | None = None,
    ) -> dict[str, Any]:
        """Stage 1: 获取期货研究面板、14 因子风险模型、CVXPY 求解器与可用信号/策略文件状态。"""
        ver = self._default_version(version)
        p_dir = (
            self._resolve_path(panel_path, f"data/derived/futures/{ver}")
            if panel_path
            else (self.root / "data" / "derived" / "futures" / ver)
        )
        panel_meta = self._read_panel_quick_meta(ver, p_dir)

        available_parquets: list[dict[str, Any]] = []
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
                available_parquets.append(
                    {
                        "label": f"{run_name}/predictions.parquet",
                        "path": rel_p,
                        "kind": "ml" if "ml" in run_name else ("dl" if "dl" in run_name else "run"),
                    }
                )

        mosek_futures = self.root / "configs" / "futures" / "solver_license"
        mosek_stocks = self.root / "configs" / "stocks" / "solver_license"
        mosek_lic = mosek_futures if mosek_futures.exists() else mosek_stocks

        available_strategies: list[dict[str, str]] = []
        for s_file in [
            *sorted((self.root / "configs" / "futures").glob("*strategy*.py")),
            *(
                sorted((self.root / "local_backtest").glob("*futures*.py"))
                if (self.root / "local_backtest").exists()
                else []
            ),
        ]:
            if s_file.is_file():
                rel_s = (
                    str(s_file.relative_to(self.root))
                    if s_file.is_relative_to(self.root)
                    else str(s_file)
                )
                available_strategies.append({"label": rel_s, "path": rel_s})

        return _sanitize_json_value(
            {
                "status": "ok",
                "market": "futures",
                "panel": panel_meta,
                "risk_model": {
                    "n_factors": len(FUTURES_RISK_FACTORS),
                    "factors": list(FUTURES_RISK_FACTORS),
                    "style_factors": list(FUTURES_STYLE_FACTORS),
                    "sector_factors": list(FUTURES_SECTOR_NAMES),
                    "fitted": self._risk_model is not None,
                },
                "solvers": {
                    "installed": list(available_cvxpy_solvers()),
                    "mosek_license_exists": mosek_lic.exists(),
                    "mosek_license_path": str(mosek_lic.relative_to(self.root))
                    if mosek_lic.is_relative_to(self.root)
                    else str(mosek_lic),
                },
                "sectors": list(FUTURES_SECTOR_NAMES),
                "asset_classes": [
                    {"id": "all", "label": "全品种 (97)"},
                    {"id": "commodity", "label": "商品期货"},
                    {"id": "financial", "label": "金融股指"},
                    {"id": "bond", "label": "国债期货"},
                ],
                "exec_clocks": ["day_open_30m", "session_open_30m", "default"],
                "available_parquets": available_parquets,
                "available_strategies": available_strategies,
            }
        )

    def reload_panels(self, body: dict[str, Any]) -> dict[str, Any]:
        """Stage 1: 加载指定版本/路径期货面板并计算大类/板块/流动性筛选后的截面统计。"""
        version = body.get("version")
        panel_path = body.get("panel_path")
        action = str(body.get("action") or "verify").strip().lower()
        use_synth = bool(body.get("use_synthetic", action == "synthetic"))

        panel = self._ensure_panel_loaded(
            version=version,
            panel_path=panel_path,
            use_synthetic=use_synth,
            force_reload=(action in ("reload", "synthetic")),
        )
        filtered, _, _, stats = self._apply_stage1_filters(panel, None, body)
        exec_clock = str(body.get("exec_clock") or "day_open_30m")
        if panel.meta.get("synthetic") and not panel.has_any_field("exec_vwap_day_open"):
            exec_clock = "default"
        rm = self._get_or_fit_risk_model(panel, exec_clock=exec_clock)

        ver = self._default_version(version)
        p_dir = (
            self._resolve_path(panel_path, f"data/derived/futures/{ver}")
            if panel_path
            else (self.root / "data" / "derived" / "futures" / ver)
        )
        return _sanitize_json_value(
            {
                "status": "ok",
                "action": action,
                "panel": self._read_panel_quick_meta(ver, p_dir),
                "universe_stats": stats,
                "effective_shape": f"{filtered.T} × {filtered.N}",
                "risk_model_ready": rm.exposures.shape[2] == len(FUTURES_RISK_FACTORS),
            }
        )

    def _evaluate_pool_factors(
        self,
        panel: Panel,
        factors_payload: list[dict[str, Any]],
    ) -> list[tuple[dict[str, Any], np.ndarray]]:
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
            if isinstance(raw_pp, str) and raw_pp.strip():
                pp_steps = parse_postprocess_pipeline(raw_pp)
            elif isinstance(raw_pp, list):
                step_strs: list[str] = []
                for p in raw_pp:
                    if isinstance(p, dict):
                        op = str(p.get("op") or "").strip()
                        param = str(p.get("param") or "").strip()
                        if op:
                            step_strs.append(f"{op}:{param}" if param else op)
                    elif isinstance(p, str) and p.strip():
                        step_strs.append(p.strip())
                pp_steps = parse_postprocess_pipeline(step_strs) if step_strs else []

            defn = FactorDefinition(
                name=name,
                factor_type=f_type,
                expression=code_or_expr if f_type == "expression" else "",
                code=code_or_expr if f_type == "code" else "",
                postprocess=pp_steps,
            )
            mat, _ = evaluate_factor_definition(defn, panel)
            evaluated.append((item, np.asarray(mat, dtype=np.float64)))
        return evaluated

    def _resolve_target_and_idio_labels(
        self,
        panel: Panel,
        target_label: str,
        exec_clock: str,
    ) -> tuple[np.ndarray, np.ndarray, str, str]:
        rm = self._get_or_fit_risk_model(panel, exec_clock=exec_clock)
        h_part = target_label.split("_")[-1]
        h_int = int(h_part) if h_part.isdigit() else 5
        idio_labels = rm.compute_idiosyncratic_labels(horizons=(h_int,))
        idio_key = f"y_idio_{h_int}"
        y_idio = idio_labels[idio_key]

        if target_label in panel.labels:
            y_target = np.asarray(panel.labels[target_label], dtype=np.float64)
            lbl_key = target_label
        elif target_label.startswith("y_idio_") and idio_key in idio_labels:
            y_target = y_idio
            lbl_key = idio_key
        elif "y_5" in panel.labels:
            y_target = np.asarray(panel.labels["y_5"], dtype=np.float64)
            lbl_key = "y_5"
        elif panel.labels:
            lbl_key = next(iter(panel.labels.keys()))
            y_target = np.asarray(panel.labels[lbl_key], dtype=np.float64)
        else:
            lbl_key = "chained_ret_1"
            y_target = rm.daily_returns.copy()
        return y_target, y_idio, lbl_key, idio_key

    def synthesize_prediction(self, body: dict[str, Any]) -> dict[str, Any]:
        """Stage 3: 期货多因子预测合成与双流派 (CS/TS) 诊断。"""
        data_cfg = dict(body.get("data") or {})
        method = str(body.get("method") or "direct").strip().lower()
        strategy_style = (
            str(
                body.get("strategy_style")
                or (body.get("predictions") or {}).get("strategy_style")
                or "cs"
            )
            .strip()
            .lower()
        )
        target_label = str(data_cfg.get("target_label") or "y_5").strip()
        exec_clock = str(data_cfg.get("exec_clock") or "default").strip()

        panel = self._ensure_panel_loaded(
            version=data_cfg.get("version"),
            panel_path=data_cfg.get("panel_path"),
            use_synthetic=bool(data_cfg.get("use_synthetic", False)),
        )
        if panel.meta.get("synthetic") and not panel.has_any_field("exec_vwap_day_open"):
            exec_clock = "default"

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

        y_target, y_idio, lbl_key, idio_key = self._resolve_target_and_idio_labels(
            panel, target_label, exec_clock
        )

        scores_full: np.ndarray | None = None
        source_desc = ""

        if method == "ext":
            ext_cfg = dict(body.get("ext") or {})
            raw_p = str(ext_cfg.get("parquet_path") or "").strip()
            if not raw_p:
                raise ValueError("外部信号导入模式必须提供 Parquet 文件路径")
            p_path = self._resolve_path(raw_p, raw_p)
            if not p_path.exists():
                raise ValueError(f"外部 Parquet 信号文件不存在: {raw_p}")
            scores_full = _load_futures_external_parquet(p_path, panel)
            source_desc = f"外部信号: {p_path.name}"

        elif method == "dl":
            sub_cfg = dict(body.get("dl") or {})
            pred_pq = str(sub_cfg.get("pred_parquet") or "").strip()
            if not pred_pq:
                raise ValueError(
                    "DL 深度模型合成不支持前端同步降级拟合，请先运行后台 PyTorch 训练脚本 (scripts/run_dl.py) 或在下方选择已生成的 predictions.parquet 文件"
                )
            p_path = self._resolve_path(pred_pq, pred_pq)
            if not p_path.exists():
                raise ValueError(f"指定的 DL 预测文件不存在: {pred_pq}")
            scores_full = _load_futures_external_parquet(p_path, panel)
            source_desc = f"DL 预测表: {p_path.parent.name}/{p_path.name}"

        elif method == "ml":
            sub_cfg = dict(body.get("ml") or {})
            pred_pq = str(sub_cfg.get("pred_parquet") or "").strip()
            if pred_pq:
                p_path = self._resolve_path(pred_pq, pred_pq)
                if not p_path.exists():
                    raise ValueError(f"指定的 ML 预测文件不存在: {pred_pq}")
                scores_full = _load_futures_external_parquet(p_path, panel)
                source_desc = f"ML 预测表: {p_path.parent.name}/{p_path.name}"
            else:
                if not factors_payload:
                    raise ValueError("ML 合成需要在「2. Factors」至少输入或暂存 1 个因子")
                evaluated = self._evaluate_pool_factors(panel, factors_payload)
                if not evaluated:
                    raise ValueError("未能从因子池求值出任何有效因子矩阵")
                h_part = lbl_key.split("_")[-1]
                h_lbl = int(h_part) if h_part.isdigit() else 5
                purge_str = str(sub_cfg.get("purge") or str(h_lbl)).split("/")[0].strip()
                purge_days = max(h_lbl, int(purge_str) if purge_str.isdigit() else h_lbl)
                model_tag = str(sub_cfg.get("model") or "Ridge").strip()
                model_key = model_tag.lower()
                min_tr = min(60, max(15, panel.T // 4))
                if model_key in ("lightgbm", "lgbm", "gbdt"):
                    scores_full = _fit_purged_walk_forward_lgbm(
                        [m for _, m in evaluated],
                        y_target,
                        panel.mask,
                        purge_days=purge_days,
                        min_train_days=min_tr,
                        min_obs_per_day=5,
                        standardize_output=(strategy_style == "cs"),
                    )
                    source_desc = (
                        f"ML Purged WF LightGBM ({model_tag} -> {lbl_key}, {len(evaluated)} 因子)"
                    )
                elif model_key in ("ridge", "elasticnet", "linear"):
                    l2_val = 25.0 if model_key in ("ridge", "elasticnet") else 5.0
                    scores_full = self._fit_purged_walk_forward_linear(
                        [m for _, m in evaluated],
                        y_target,
                        panel.mask,
                        purge_days=purge_days,
                        l2_alpha=l2_val,
                        min_train_days=min_tr,
                        min_obs_per_day=5,
                        standardize_output=(strategy_style == "cs"),
                    )
                    source_desc = (
                        f"ML Purged WF Ridge ({model_tag} -> {lbl_key}, {len(evaluated)} 因子)"
                    )
                else:
                    raise ValueError(
                        f"不支持的期货即时 ML 模型: {model_tag}（支持 Ridge / ElasticNet / LightGBM）"
                    )

        elif method in ("equal_weight", "rolling_icir"):
            if not factors_payload:
                raise ValueError("多因子合成需要先构建至少 1 个因子")
            evaluated = self._evaluate_pool_factors(panel, factors_payload)
            T, N = panel.shape
            comb = np.zeros((T, N), dtype=np.float64, order="F")
            w_tot = np.zeros((T, N), dtype=np.float64, order="F")
            for _f_meta, f_mat in evaluated:
                base_m = cs_zscore_matrix(f_mat, panel.mask) if strategy_style == "cs" else f_mat
                if method == "rolling_icir":
                    ic_ser = compute_daily_rank_ic_series(base_m, y_target, panel.mask)
                    # 严格因果滚动 60 日 ICIR 权重
                    for t in range(T):
                        hi = max(0, t - 5)
                        lo = max(0, hi - 60)
                        ic_win = ic_ser[lo:hi]
                        ic_win = ic_win[np.isfinite(ic_win)]
                        w_t = (
                            (float(np.mean(ic_win)) / max(float(np.std(ic_win)), 1e-3))
                            if ic_win.size >= 10
                            else 1.0
                        )
                        ok = np.isfinite(base_m[t]) & panel.mask[t]
                        comb[t, ok] += w_t * base_m[t, ok]
                        w_tot[t, ok] += abs(w_t)
                else:
                    ok = np.isfinite(base_m) & panel.mask
                    comb[ok] += base_m[ok]
                    w_tot[ok] += 1.0
            scores_full = np.full((T, N), np.nan, dtype=np.float64, order="F")
            valid_c = w_tot > 1e-12
            scores_full[valid_c] = comb[valid_c] / w_tot[valid_c]
            source_desc = f"{method} ({len(evaluated)} 因子, {strategy_style.upper()})"

        else:
            if not factors_payload:
                raise ValueError("因子池为空且未输入临时表达式")
            evaluated = self._evaluate_pool_factors(panel, factors_payload)
            if not evaluated:
                raise ValueError("未能从因子表达式求值出有效信号")
            direct_cfg = dict(body.get("direct") or {})
            weights_map = dict(direct_cfg.get("weights") or {})
            do_zscore = bool(direct_cfg.get("zscore", strategy_style == "cs"))

            if len(evaluated) == 1:
                f_meta, f_mat = evaluated[0]
                scores_full = cs_zscore_matrix(f_mat, panel.mask) if do_zscore else f_mat
                source_desc = f"直接透传: {f_meta.get('name', 'factor_1')}"
            else:
                T, N = panel.shape
                comb = np.zeros((T, N), dtype=np.float64, order="F")
                w_tot = np.zeros((T, N), dtype=np.float64, order="F")
                for f_meta, f_mat in evaluated:
                    fid = str(f_meta.get("id") or f_meta.get("name") or "")
                    w = float(weights_map.get(fid, weights_map.get(f_meta.get("name"), 1.0)))
                    if abs(w) < 1e-12:
                        continue
                    ok = np.isfinite(f_mat) & panel.mask
                    comb[ok] += w * f_mat[ok]
                    w_tot[ok] += abs(w)
                scores_full = np.full((T, N), np.nan, dtype=np.float64, order="F")
                valid_c = w_tot > 1e-12
                scores_full[valid_c] = comb[valid_c] / w_tot[valid_c]
                if do_zscore:
                    scores_full = cs_zscore_matrix(scores_full, panel.mask)
                source_desc = f"线性加权 ({len(evaluated)} 因子)"

        assert scores_full is not None

        sliced_panel, sliced_scores, keep_mask, _ = self._apply_stage1_filters(
            panel, scores_full, data_cfg
        )
        assert sliced_scores is not None
        y_target_sub = y_target[keep_mask, :]
        y_idio_sub = y_idio[keep_mask, :]

        ic_ser = compute_daily_rank_ic_series(sliced_scores, y_target_sub, sliced_panel.mask)
        rank_ic, icir, ic_win = summarize_ic(ic_ser)
        idio_ser = compute_daily_rank_ic_series(sliced_scores, y_idio_sub, sliced_panel.mask)
        idio_ic, idio_icir, _ = summarize_ic(idio_ser)
        quantiles_5 = _compute_quantile_returns(sliced_scores, y_target_sub, sliced_panel.mask)
        ts_win, ts_ac, ts_hold = _compute_ts_diagnostics(
            sliced_scores, y_target_sub, sliced_panel.mask
        )

        active_cells = int(np.sum(sliced_panel.mask))
        valid_cells = int(np.sum(np.isfinite(sliced_scores) & sliced_panel.mask))
        coverage = float(valid_cells / active_cells) if active_cells > 0 else 0.0

        sig_hash = hashlib.sha1(
            f"{source_desc}|{sliced_panel.T}x{sliced_panel.N}|{rank_ic:.6f}|{time.time()}".encode()
        ).hexdigest()[:12]
        signal_id = f"fut_sig_{sig_hash}"

        self._signal_cache[signal_id] = {
            "signal_id": signal_id,
            "source": source_desc,
            "method": method,
            "strategy_style": strategy_style,
            "scores": scores_full,
            "rank_ic": rank_ic,
            "icir": icir,
            "idio_rank_ic": idio_ic,
            "idio_icir": idio_icir,
            "target_label": lbl_key,
        }

        iso_dates = [iso_str(d) for d in sliced_panel.dates]
        return _sanitize_json_value(
            {
                "status": "ok",
                "signal_id": signal_id,
                "source": source_desc,
                "method": method,
                "strategy_style": strategy_style,
                "shape": f"{sliced_panel.T} × {sliced_panel.N}",
                "n_days": int(sliced_panel.T),
                "n_symbols": int(sliced_panel.N),
                "date_range": [iso_dates[0], iso_dates[-1]] if iso_dates else None,
                "coverage": round(coverage * 100.0, 2),
                "rank_ic": round(rank_ic, 4),
                "icir": round(icir, 3),
                "ic_win_rate": round(ic_win * 100.0, 1),
                "idio_rank_ic": round(idio_ic, 4),
                "idio_icir": round(idio_icir, 3),
                "quantiles": quantiles_5,
                "ts_metrics": {
                    "direction_win_rate": round(ts_win * 100.0, 1),
                    "signal_autocorr": round(ts_ac, 4),
                    "avg_holding_days": round(ts_hold, 1),
                },
                "target_label": lbl_key,
                "idio_label": idio_key,
            }
        )

    def _build_optimizer_from_ui(
        self,
        pos_cfg: Mapping[str, Any],
        ord_cfg: Mapping[str, Any],
        *,
        data_cfg: Mapping[str, Any] | None = None,
        is_synthetic: bool = False,
    ) -> FuturesOptimizerConfig:
        d_cfg = dict(data_cfg or {})
        style_bounds = {
            str(s["factor"]).upper(): float(s["bound"])
            for s in (pos_cfg.get("style_bounds") or [])
            if isinstance(s, dict) and s.get("factor") and s.get("bound") not in (None, "")
        }
        sector_bounds = {
            str(s["sector"]).strip(): float(s["bound"])
            for s in (pos_cfg.get("sector_bounds") or [])
            if isinstance(s, dict) and s.get("sector") and s.get("bound") not in (None, "")
        }
        custom_cfg = dict(pos_cfg.get("custom") or {})
        mosek_futures = self.root / "configs" / "futures" / "solver_license"
        mosek_stocks = self.root / "configs" / "stocks" / "solver_license"
        mosek_lic = (
            mosek_futures
            if mosek_futures.exists()
            else (mosek_stocks if mosek_stocks.exists() else None)
        )

        mode = str(pos_cfg.get("mode") or "rule").strip().lower()
        if mode not in ("rule", "lp", "qp", "custom"):
            mode = "rule"
        style = str(pos_cfg.get("strategy_style") or "cs").strip().lower()
        max_gross = float(pos_cfg.get("max_gross_leverage") or 2.0)

        net_min_raw = pos_cfg.get("net_exposure_min")
        net_max_raw = pos_cfg.get("net_exposure_max")
        net_min = (
            float(net_min_raw)
            if net_min_raw not in (None, "")
            else (-max_gross if style == "ts" else -0.05)
        )
        net_max = (
            float(net_max_raw)
            if net_max_raw not in (None, "")
            else (max_gross if style == "ts" else 0.05)
        )

        init_cash = float(
            ord_cfg.get("initial_capital") or ord_cfg.get("init_cash") or 20_000_000.0
        )
        raw_ev_rate = d_cfg.get("min_exec_volume_20d_rate")
        if raw_ev_rate in (None, ""):
            raw_ev_rate = pos_cfg.get("min_exec_volume_20d_rate")
        min_exec_vol_rate = (
            float(raw_ev_rate) if raw_ev_rate not in (None, "") else (0.0 if is_synthetic else 0.80)
        )

        filter_lot_raw = d_cfg.get("filter_oversized_lot")
        if filter_lot_raw is None:
            filter_lot_raw = pos_cfg.get("filter_oversized_lot")
        filter_oversized_lot = (
            (not is_synthetic) if filter_lot_raw is None else bool(filter_lot_raw)
        )
        min_lot_cap = init_cash if filter_oversized_lot else 0.0

        raw_tp = pos_cfg.get("turnover_penalty")
        turnover_pen = float(raw_tp) if raw_tp not in (None, "") else 0.003

        return FuturesOptimizerConfig(
            mode=mode,
            strategy_style=style,
            target_volatility=float(pos_cfg.get("target_volatility") or 0.12),
            vol_lookback=int(pos_cfg.get("vol_lookback") or 20),
            cov_shrink_lookback=int(pos_cfg.get("cov_shrink_lookback") or 120),
            max_single_weight=float(pos_cfg.get("max_single_weight") or 0.12),
            max_gross_leverage=max_gross,
            max_margin_ratio=float(ord_cfg.get("max_margin_ratio") or 0.50),
            margin_safety_multiplier=float(ord_cfg.get("margin_safety_multiplier") or 1.1),
            rebalance_buffer=float(pos_cfg.get("rebalance_buffer") or 0.0),
            sector_neutral_rule=bool(pos_cfg.get("sector_neutral_rule", False)),
            net_exposure_min=net_min,
            net_exposure_max=net_max,
            max_daily_turnover=float(pos_cfg.get("max_daily_turnover") or 1.0),
            min_exec_volume_20d_rate=min_exec_vol_rate,
            min_lot_capital=min_lot_cap,
            risk_aversion=float(pos_cfg.get("risk_aversion") or 1.0),
            alpha_scale=float(pos_cfg.get("alpha_scale") or 1.0),
            turnover_penalty=turnover_pen,
            buy_penalty=float(pos_cfg.get("buy_penalty") or 1.0),
            sell_penalty=float(pos_cfg.get("sell_penalty") or 1.0),
            horizon_enabled=bool(pos_cfg.get("horizon_enabled", False)),
            horizon_persistence=float(pos_cfg.get("horizon_persistence") or 0.35),
            horizon_discount=float(pos_cfg.get("horizon_discount") or 0.80),
            hysteresis_band=float(pos_cfg.get("hysteresis_band") or 0.0),
            style_bounds=style_bounds,
            sector_bounds=sector_bounds,
            mosek_license_file=mosek_lic,
            custom_code=str(custom_cfg.get("code") or ""),
            custom_strategy_class=(str(custom_cfg.get("strategy_class") or "").strip() or None),
            custom_config=dict(custom_cfg.get("config") or {}),
        )

    def solve_one_day_diagnostic(self, body: dict[str, Any]) -> dict[str, Any]:
        """Stage 4: 单截面日期货四模式组合求解诊断与保证金/风格/板块敞口校验。"""
        data_cfg = dict(body.get("data") or {})
        pos_cfg = dict(body.get("positions") or {})
        ord_cfg = dict(body.get("orders") or {})

        panel = self._ensure_panel_loaded(
            version=data_cfg.get("version"),
            panel_path=data_cfg.get("panel_path"),
            use_synthetic=bool(data_cfg.get("use_synthetic", False)),
        )
        exec_clock = str(ord_cfg.get("exec_clock") or data_cfg.get("exec_clock") or "default")
        if panel.meta.get("synthetic") and not panel.has_any_field("exec_vwap_day_open"):
            exec_clock = "default"

        sliced_panel, _, keep_mask, _ = self._apply_stage1_filters(panel, None, data_cfg)
        rm = self._get_or_fit_risk_model(sliced_panel, exec_clock=exec_clock)
        opt_cfg = self._build_optimizer_from_ui(
            pos_cfg,
            ord_cfg,
            data_cfg=data_cfg,
            is_synthetic=bool(sliced_panel.meta.get("synthetic", False)),
        )
        opt = FuturesPortfolioOptimizer(opt_cfg, risk_model=rm)

        t_idx = sliced_panel.T - 1
        alpha_1d: np.ndarray | None = None
        sig_id = body.get("signal_id")
        if sig_id and sig_id in self._signal_cache:
            full_sig = self._signal_cache[sig_id]["scores"]
            sub_sig = full_sig[keep_mask, :]
            for cand_t in range(sliced_panel.T - 1, -1, -1):
                if int(np.sum(np.isfinite(sub_sig[cand_t]) & sliced_panel.mask[cand_t])) >= 3:
                    t_idx = cand_t
                    alpha_1d = sub_sig[cand_t]
                    break

        if alpha_1d is None:
            fallback_ret = compute_chained_daily_returns(sliced_panel, exec_clock=exec_clock)
            alpha_1d = -np.nan_to_num(fallback_ret[t_idx], nan=0.0)

        t0 = time.perf_counter()
        try:
            res = opt.solve_one_day(
                alpha_1d, panel=sliced_panel, t_idx=t_idx, exec_clock=exec_clock
            )
        except Exception as exc:  # noqa: BLE001
            solve_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "status": "error",
                "solve_status": "error",
                "error": f"期货单日求解异常 ({type(exc).__name__}): {exc}",
                "solve_ms": round(solve_ms, 2),
                "date": iso_str(sliced_panel.dates[t_idx]),
                "n_pos": 0,
                "n_long": 0,
                "n_short": 0,
                "max_weight": 0.0,
                "gross_leverage": 0.0,
                "net_exposure": 0.0,
                "margin_utilization": 0.0,
                "solver_used": opt_cfg.mode,
                "fallback_level": 0,
                "style_exposures": [],
                "sector_exposures": [],
                "diagnostics": {"exception": str(exc)},
            }

        solve_ms = (time.perf_counter() - t0) * 1000.0
        w = res.weights
        return _sanitize_json_value(
            {
                "status": "ok",
                "date": iso_str(sliced_panel.dates[t_idx]),
                "solver_used": res.solver_used,
                "solve_status": res.status,
                "fallback_level": res.fallback_level,
                "solve_ms": round(solve_ms, 2),
                "n_pos": int(np.sum(np.abs(w) > 1e-6)),
                "n_long": int(np.sum(w > 1e-6)),
                "n_short": int(np.sum(w < -1e-6)),
                "max_weight": round(float(np.max(np.abs(w))) if w.size else 0.0, 5),
                "gross_leverage": round(res.gross_leverage, 4),
                "net_exposure": round(res.net_exposure, 4),
                "margin_utilization": round(res.margin_utilization, 4),
                "style_exposures": res.style_exposures,
                "sector_exposures": res.sector_exposures,
                "objective": round(res.objective, 6),
                "diagnostics": res.diagnostics,
            }
        )

    def run_backtest(
        self,
        body: dict[str, Any],
        progress_cb: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Stage 5 + Stage 6: 执行全链路期货高精度离散手数回测、基准对照与 14 因子归因。"""
        t_start = time.perf_counter()

        def _report(
            pct: float, stage: str, cur_day: int = 0, tot_day: int = 0, cur_d: str = ""
        ) -> None:
            if progress_cb is not None:
                progress_cb(
                    {
                        "pct": round(float(pct), 1),
                        "stage": stage,
                        "current_day": int(cur_day),
                        "total_days": int(tot_day),
                        "current_date": cur_d,
                        "elapsed_sec": round(time.perf_counter() - t_start, 2),
                    }
                )

        data_cfg = dict(body.get("data") or {})
        pos_cfg = dict(body.get("positions") or {})
        ord_cfg = dict(body.get("orders") or {})

        _report(2.0, "1/5 解析预测信号并切片期货研究面板...")
        panel = self._ensure_panel_loaded(
            version=data_cfg.get("version"),
            panel_path=data_cfg.get("panel_path"),
            use_synthetic=bool(data_cfg.get("use_synthetic", False)),
        )
        exec_clock = str(ord_cfg.get("exec_clock") or data_cfg.get("exec_clock") or "default")
        if panel.meta.get("synthetic") and not panel.has_any_field("exec_vwap_day_open"):
            exec_clock = "default"

        sig_id = body.get("signal_id")
        if sig_id and sig_id in self._signal_cache:
            sig_entry = self._signal_cache[sig_id]
        else:
            pred_res = self.synthesize_prediction(body)
            sig_entry = self._signal_cache[pred_res["signal_id"]]

        exec_panel, exec_scores, _, _ = self._apply_stage1_filters(
            panel, sig_entry["scores"], data_cfg
        )
        assert exec_scores is not None

        _report(15.0, "2/5 因果拟合 14 因子期货风险模型...", 0, exec_panel.T)
        rm = FuturesRiskModel.fit(exec_panel, exec_clock=exec_clock)

        _report(25.0, "3/5 执行四模式逐日组合优化...", 0, exec_panel.T)
        opt_cfg = self._build_optimizer_from_ui(
            pos_cfg,
            ord_cfg,
            data_cfg=data_cfg,
            is_synthetic=bool(exec_panel.meta.get("synthetic", False)),
        )
        opt = FuturesPortfolioOptimizer(opt_cfg, risk_model=rm)

        def _on_opt_day(cur_d: int, tot_d: int, d_str: str) -> None:
            pct = 25.0 + 45.0 * (cur_d / max(1, tot_d))
            _report(pct, f"3/5 组合构建 ({opt_cfg.mode.upper()}) {d_str}...", cur_d, tot_d, d_str)

        weights, solver_meta = opt.build_weights(
            exec_panel, exec_scores, exec_clock=exec_clock, progress_cb=_on_opt_day
        )

        _report(75.0, "4/5 运行 Rust 期货实盘状态机 (futures.rs v2)...", exec_panel.T, exec_panel.T)
        init_cash = float(
            ord_cfg.get("initial_capital") or ord_cfg.get("init_cash") or 20_000_000.0
        )
        fee_mode = str(ord_cfg.get("fee_mode") or "realistic").strip().lower()
        flat_fee_rate = float(ord_cfg.get("flat_fee_rate") or 0.0003) if fee_mode == "flat" else 0.0
        slip_bps = float(ord_cfg.get("slip_bps") or 0.0)
        lot_rounding = str(ord_cfg.get("lot_rounding") or "round").strip().lower()

        bt_cfg = BacktestConfig(
            capital=CapitalConfig(init_cash=init_cash),
            portfolio=PortfolioConfig(
                mode=opt_cfg.strategy_style,
                target_volatility=opt_cfg.target_volatility,
                max_single_weight=opt_cfg.max_single_weight,
                max_gross_leverage=opt_cfg.max_gross_leverage,
            ),
            execution=ExecutionConfig(
                max_margin_ratio=opt_cfg.max_margin_ratio,
                margin_safety_multiplier=opt_cfg.margin_safety_multiplier,
                lot_rounding=lot_rounding,
                exec_clock=exec_clock,
                fee_mode=fee_mode,
                flat_fee_rate=flat_fee_rate,
                slip_bps=slip_bps,
                use_panel_specs=bool(ord_cfg.get("use_panel_specs", True)),
            ),
        )
        bt_res = run_futures_backtest_pipeline(exec_panel, weights, config=bt_cfg)

        _report(
            90.0, "5/5 计算基准对比、14 因子收益归因与 HTML 报告...", exec_panel.T, exec_panel.T
        )
        bench_ret, bench_nav = compute_equal_weight_benchmark(
            exec_panel, exec_clock=exec_clock, mask=exec_panel.mask
        )
        realized_weights = _compute_realized_notional_weights(exec_panel, bt_res, opt.adapter)
        attribution = rm.attribute_portfolio_returns(
            realized_weights,
            gross_pnl=bt_res.gross_pnl,
            fee=bt_res.fee,
            slippage=bt_res.slippage,
            roll_cost=bt_res.roll_cost,
            equity=bt_res.equity,
            weight_basis="realized_positions",
        )

        # 持久化 runs 目录产物 (daily_equity.csv / metrics.json / report.html)
        run_num = len(self._run_records) + 1
        ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_folder_name = f"fut_cl_{ts_str}_{run_num:03d}"
        out_dir = self.svc.runs_dir / run_folder_name
        out_dir.mkdir(parents=True, exist_ok=True)

        iso_dates = [iso_str(d) for d in exec_panel.dates]
        sum_metrics = summary_dict(bt_res)

        generate_html_report(
            bt_res,
            out_dir / "report.html",
            title=f"FactorLibrary 期货六阶闭环回测报告 (Run #{run_num})",
            market="futures",
        )

        blk_tot = np.asarray(
            bt_res.extras.get("blocked_orders", np.zeros(exec_panel.T)), dtype=np.int64
        )
        blk_lu = np.asarray(
            bt_res.extras.get("blocked_limit_up", np.zeros(exec_panel.T)), dtype=np.int64
        )
        blk_ld = np.asarray(
            bt_res.extras.get("blocked_limit_down", np.zeros(exec_panel.T)), dtype=np.int64
        )
        blk_uni = np.asarray(
            bt_res.extras.get("blocked_unilateral", np.zeros(exec_panel.T)), dtype=np.int64
        )
        blk_nv = np.asarray(
            bt_res.extras.get("blocked_no_volume", np.zeros(exec_panel.T)), dtype=np.int64
        )
        blk_roll = np.asarray(
            bt_res.extras.get("blocked_roll", np.zeros(exec_panel.T)), dtype=np.int64
        )

        with (out_dir / "daily_equity.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                [
                    "trading_date",
                    "equity",
                    "returns",
                    "cash",
                    "margin_used",
                    "leverage",
                    "gross_pnl",
                    "net_pnl",
                    "fee",
                    "slippage",
                    "roll_cost",
                    "turnover",
                    "blocked_orders",
                    "blocked_roll",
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
                        f"{float(bt_res.margin_used[i]):.2f}",
                        f"{float(bt_res.leverage[i]):.4f}",
                        f"{float(bt_res.gross_pnl[i]):.2f}",
                        f"{float(bt_res.net_pnl[i]):.2f}",
                        f"{float(bt_res.fee[i]):.2f}",
                        f"{float(bt_res.slippage[i]):.2f}",
                        f"{float(bt_res.roll_cost[i]):.2f}",
                        f"{float(bt_res.turnover[i]):.6f}",
                        int(blk_tot[i]),
                        int(blk_roll[i]),
                        f"{float(bench_ret[i]):.6f}",
                    ]
                )

        # 净值、水下回撤、保证金与多空杠杆序列
        nav_arr = np.asarray(bt_res.equity, dtype=np.float64) / float(init_cash)
        running_peak = np.maximum.accumulate(np.maximum(nav_arr, 1e-8))
        dd_arr = (nav_arr / running_peak) - 1.0
        margin_util_arr = np.asarray(bt_res.margin_used, dtype=np.float64) / np.maximum(
            np.asarray(bt_res.equity, dtype=np.float64), 1.0
        )
        long_notional = np.asarray(
            bt_res.extras.get("long_notional", np.zeros(exec_panel.T)), dtype=np.float64
        )
        short_notional = np.asarray(
            bt_res.extras.get("short_notional", np.zeros(exec_panel.T)), dtype=np.float64
        )
        net_exp_arr = (long_notional - short_notional) / np.maximum(
            np.asarray(bt_res.equity, dtype=np.float64), 1.0
        )

        # 分年度绩效拆解
        yearly_list: list[dict[str, Any]] = []
        years_arr = np.array([d[:4] for d in iso_dates])
        for yr in sorted(set(years_arr.tolist())):
            ymask = years_arr == yr
            y_rets = bt_res.returns[ymask]
            b_rets = bench_ret[ymask]
            if y_rets.size == 0:
                continue
            y_nav = np.cumprod(1.0 + np.nan_to_num(y_rets, nan=0.0))
            b_nav = np.cumprod(1.0 + np.nan_to_num(b_rets, nan=0.0))
            y_tot = float(y_nav[-1] - 1.0)
            b_tot = float(b_nav[-1] - 1.0)
            y_std = float(np.nanstd(y_rets)) * math.sqrt(252.0)
            y_ann = float(np.nanmean(y_rets)) * 252.0
            y_shp = y_ann / y_std if y_std > 1e-8 else 0.0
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
                    "avg_margin_util": round(float(np.nanmean(margin_util_arr[ymask])), 4),
                    "blocked_orders": int(np.sum(blk_tot[ymask])),
                }
            )

        # 按品种穿透贡献榜 Top 10 / Bottom 10 (基于真实离散持仓权重)
        sym_contribs: list[dict[str, Any]] = []
        if exec_panel.T > 1:
            sym_ret = np.nansum(
                np.nan_to_num(realized_weights[:-1, :], nan=0.0)
                * np.nan_to_num(rm.daily_returns[1:, :], nan=0.0),
                axis=0,
            )
            for j, sym in enumerate(exec_panel.symbols):
                sym_contribs.append({"symbol": sym, "contribution": round(float(sym_ret[j]), 6)})
        sym_contribs.sort(key=lambda x: x["contribution"], reverse=True)
        top_symbols = sym_contribs[:10]
        bottom_symbols = sorted(sym_contribs[-10:], key=lambda x: x["contribution"])

        metrics_payload = {
            "run_num": run_num,
            "run_folder": run_folder_name,
            "summary": sum_metrics,
            "solver_meta": solver_meta,
            "attribution": attribution["summary"],
        }
        (out_dir / "metrics.json").write_text(
            json.dumps(_sanitize_json_value(metrics_payload), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        elapsed_sec = round(time.perf_counter() - t_start, 2)
        ann_net = float(sum_metrics.get("annual_return") or 0.0)
        sharpe = float(sum_metrics.get("sharpe") or 0.0)
        sortino = float(sum_metrics.get("sortino") or 0.0)
        calmar = float(sum_metrics.get("calmar") or 0.0)
        max_dd = -abs(float(sum_metrics.get("max_drawdown") or 0.0))

        pos_summary = (
            f"期货 {opt_cfg.mode.upper()} ({opt_cfg.strategy_style.upper()}, "
            f"lev<={opt_cfg.max_gross_leverage}, w<={opt_cfg.max_single_weight})"
        )
        record = {
            "status": "ok",
            "market": "futures",
            "id": run_num,
            "run_folder": run_folder_name,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "elapsed_sec": elapsed_sec,
            "signalSummary": sig_entry["source"],
            "posSummary": pos_summary,
            "feeSummary": f"flat ({flat_fee_rate * 10000:.1f}bps)"
            if fee_mode == "flat"
            else "realistic (fees.yaml)",
            "annReturn": round(ann_net, 4),
            "grossReturn": round(float(attribution["summary"]["ann_gross"]), 4),
            "totalReturn": round(float(sum_metrics.get("total_return") or 0.0), 4),
            "sharpe": round(sharpe, 2),
            "sortino": round(sortino, 2),
            "calmar": round(calmar, 2),
            "maxDD": round(max_dd, 4),
            "dailyTurnover": round(
                float(np.nanmean(bt_res.turnover)) if bt_res.turnover.size else 0.0, 4
            ),
            "rankIC": round(float(sig_entry["rank_ic"]), 4),
            "icir": round(float(sig_entry["icir"]), 3),
            "idioRankIC": round(float(sig_entry["idio_rank_ic"]), 4),
            "execClock": exec_clock,
            "feeMode": fee_mode,
            "avgMarginUtil": round(
                float(bt_res.metrics.get("avg_margin_utilization") or np.mean(margin_util_arr)), 4
            ),
            "maxMarginUtil": round(
                float(bt_res.metrics.get("max_margin_utilization") or np.max(margin_util_arr)), 4
            ),
            "avgLeverage": round(
                float(bt_res.metrics.get("avg_leverage") or np.mean(bt_res.leverage)), 4
            ),
            "maxLeverage": round(
                float(bt_res.metrics.get("max_leverage") or np.max(bt_res.leverage)), 4
            ),
            "execStats": {
                "totalTrades": int(bt_res.metrics.get("total_trades") or 0),
                "totalRolls": int(bt_res.metrics.get("total_rolls") or 0),
                "blockedTotal": int(np.sum(blk_tot)),
                "blockedLimitUp": int(np.sum(blk_lu)),
                "blockedLimitDown": int(np.sum(blk_ld)),
                "blockedUnilateral": int(np.sum(blk_uni)),
                "blockedNoVolume": int(np.sum(blk_nv)),
                "blockedRoll": int(np.sum(blk_roll)),
                "forcedDeleverageDays": int(bt_res.metrics.get("forced_deleverage_days") or 0),
                "isBankrupt": bool(bt_res.metrics.get("is_bankrupt") or False),
                "execClock": exec_clock,
            },
            "series": {
                "labels": iso_dates,
                "nav": [round(float(x), 4) for x in nav_arr.tolist()],
                "bench": [round(float(x), 4) for x in bench_nav.tolist()],
                "dd": [round(float(x), 4) for x in dd_arr.tolist()],
                "margin_util": [round(float(x), 4) for x in margin_util_arr.tolist()],
                "gross_leverage": [round(float(x), 4) for x in bt_res.leverage.tolist()],
                "net_exposure": [round(float(x), 4) for x in net_exp_arr.tolist()],
            },
            "attribution": {
                "summary": attribution["summary"],
                "factors": attribution["factors"],
                "cum_styles": attribution["cum_styles"],
                "cum_sectors": attribution["cum_sectors"],
            },
            "topSymbols": top_symbols,
            "bottomSymbols": bottom_symbols,
            "yearlyStats": yearly_list,
            "reportUrl": f"/api/futures/runs/{run_folder_name}/report",
            "csvUrl": f"/api/futures/closed-loop/runs/{run_folder_name}/daily_equity.csv",
            "config": body,
        }
        self._run_records.append(record)
        _report(100.0, f"回测完成 (耗时 {elapsed_sec}s)", exec_panel.T, exec_panel.T)
        return _sanitize_json_value(record)

    def export_artifacts(self, body: dict[str, Any]) -> dict[str, Any]:
        """生成期货 3-Tab 复现产物：YAML 配置快照、CLI 命令与 StrategyBase Python 策略。"""
        return _sanitize_json_value(
            {
                "status": "ok",
                "market": "futures",
                "backtest_yaml": render_futures_backtest_yaml(body),
                "cli_command": render_futures_cli_command(body),
                "strategy_py": render_futures_strategy_py(body),
            }
        )


__all__ = ["FuturesClosedLoopController"]
