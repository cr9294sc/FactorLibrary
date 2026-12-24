"""FactorLibrary A 股中证 1000 (主) / 中证 500 (辅) 指增全链路实证研究套件。

采用三步 Checkpoint 流水线（`a1`: S-Exp1 因子池与 STGP；`a2`: S-Exp2 双标签 ML + RTX 4070S DL；
`b`: S-Exp3 Barra QP 消融 + S-Exp4 微盘危机归因与 DSR/PBO），
严格隔离样本区间（Train 2016–2020 | Valid 2021 | Lockbox OOS 2022–2026.11），
生成实证研究报告 `docs/research/stocks_zz1000_enhancement_report.md`。
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import factorlib_core
import numpy as np
import polars as pl
import yaml

from factorlib.core.backtest import BacktestResult
from factorlib.core.config import (
    AdmissionConfig,
    GPConfig,
    LightGBMConfig,
    MLConfig,
    WalkForwardConfig,
)
from factorlib.core.errors import ConfigError, DataAlignmentError, FactorLibError
from factorlib.core.evaluate import calc_active_performance_metrics
from factorlib.core.io import write_json_atomic, write_npz_atomic, write_text_atomic
from factorlib.core.overfitting_audit import compute_dsr, run_overfitting_audit
from factorlib.core.panel import Panel
from factorlib.core.probe import (
    FactorDefinition,
    evaluate_factor_definition,
    parse_postprocess_pipeline,
)
from factorlib.gp.engine import GPEngine
from factorlib.markets.profile import PanelSpec
from factorlib.markets.stocks.alpha_pool import (
    evaluate_and_select_alpha_pool,
    register_candidates_to_sqlite,
)
from factorlib.markets.stocks.backtest import (
    run_stock_backtest_pipeline,
    run_stock_closed_loop_backtest,
)
from factorlib.markets.stocks.barra import (
    BarraAttributionResult,
    attribute_stock_backtest_result,
)
from factorlib.markets.stocks.bridge import SignalBridge
from factorlib.markets.stocks.config import (
    StockFeesConfig,
    StockPortfolioConfig,
    load_stock_backtest_config,
    load_stock_barra_config,
)
from factorlib.markets.stocks.optimizer import (
    BarraOptimizerConfig,
    BarraPortfolioOptimizer,
)
from factorlib.markets.stocks.panel_loader import benchmark_returns
from factorlib.markets.stocks.portfolio import build_stocks_portfolio_weights
from factorlib.markets.stocks.profile import StocksProfile
from factorlib.ml.pipeline import WalkForwardPipeline

DEFAULT_OUT_DIR = Path("runs/phase1_stocks_research")
DEFAULT_REPORT_MD = Path("docs/research/stocks_zz1000_enhancement_report.md")
STYLE_KEYS_REPORT = ("SIZE", "SIZENL", "RESVOL", "LIQUIDTY", "MOMENTUM")
GP_BASE_FIELDS = (
    "close_hfq",
    "open_adj",
    "high_adj",
    "low_adj",
    "vwap_adj",
    "amount",
    "volume",
    "log_amount",
    "c2c_ret",
    "daily_derived_returns_intra",
    "turnover_rate",
    "avg_trade_size",
    "num_trades",
    "pe_ratio_ttm",
    "pb_ratio_lf",
    "circ_mv",
)


def _date_indices(dates: np.ndarray, start_iso: str, end_iso: str) -> np.ndarray:
    d_strs = [str(d)[:10] for d in dates]
    return np.array([i for i, d in enumerate(d_strs) if start_iso <= d <= end_iso], dtype=np.int64)


def _cs_zscore_matrix(mat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float64, order="F")
    for t in range(arr.shape[0]):
        ok = mask[t, :] & np.isfinite(arr[t, :])
        if int(np.sum(ok)) < 5:
            continue
        vals = arr[t, ok]
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        out[t, ok] = np.clip((vals - mu) / sd, -4.0, 4.0) if sd > 1e-12 else 0.0
    return out


def _eval_signal_metrics(
    pred: np.ndarray,
    panel: Panel,
    rows: np.ndarray,
    *,
    horizon: int = 5,
) -> dict[str, Any]:
    sub_p = np.asfortranarray(pred[rows, :], dtype=np.float64)
    sub_m = np.asfortranarray(panel.mask[rows, :], dtype=bool)
    y_tot = np.asfortranarray(panel.get_label(f"y_{horizon}")[rows, :], dtype=np.float64)
    y_idio = np.asfortranarray(panel.get_label(f"y_idio_{horizon}")[rows, :], dtype=np.float64)

    res_tot = factorlib_core.calc_ic(sub_p, y_tot, sub_m, min_names=20, rank=True, horizon=horizon)
    res_idio = factorlib_core.calc_ic(
        sub_p, y_idio, sub_m, min_names=20, rank=True, horizon=horizon
    )
    to_res = factorlib_core.calc_top_quantile_turnover(
        sub_p, sub_m, n_quantiles=10, min_names=20, sign=1
    )

    style_exp: dict[str, float] = {}
    for s_key in STYLE_KEYS_REPORT:
        fld_name = f"barra_{s_key.lower()}"
        if not panel.has_any_field(fld_name):
            style_exp[s_key] = 0.0
            continue
        s_mat = np.asarray(panel.get_any_field(fld_name)[rows, :], dtype=np.float64)
        daily_exp: list[float] = []
        for t in range(sub_p.shape[0]):
            ok = sub_m[t, :] & np.isfinite(sub_p[t, :]) & np.isfinite(s_mat[t, :])
            cnt = int(np.sum(ok))
            if cnt < 20:
                continue
            k_top = max(1, math.ceil(cnt * 0.10))
            idx_ok = np.flatnonzero(ok)
            top_idx = idx_ok[np.argsort(-sub_p[t, idx_ok])[:k_top]]
            daily_exp.append(float(np.mean(s_mat[t, top_idx])))
        style_exp[s_key] = float(np.mean(daily_exp)) if daily_exp else 0.0

    return {
        "total_ic": float(res_tot.get("ic_mean", 0.0)),
        "total_icir": float(res_tot.get("ic_ir", 0.0)),
        "idio_ic": float(res_idio.get("ic_mean", 0.0)),
        "idio_icir": float(res_idio.get("ic_ir", 0.0)),
        "idio_t": float(res_idio.get("ic_t", 0.0)),
        "idio_win_rate": float(res_idio.get("ic_win_rate", 0.0)),
        "top10_turnover": float(to_res.get("turnover", 0.0)),
        "valid_days": int(res_idio.get("valid_days", 0)),
        "top10_style_exposure": style_exp,
    }


def _load_official_index_returns(
    parquet_path: Path,
    order_book_id: str,
    target_dates: np.ndarray,
) -> np.ndarray:
    df = (
        pl.read_parquet(parquet_path)
        .filter(pl.col("order_book_id") == order_book_id)
        .sort("trading_date")
    )
    # 对齐面板日历后再求相邻日收益，缺行时不能跨过缺口取更早的收盘价。
    closes: dict[str, float] = {}
    for td, close in df.select(["trading_date", "close"]).iter_rows():
        day = str(td)[:10].replace("-", "")
        if day in closes:
            raise DataAlignmentError(f"{order_book_id} 重复交易日 {day}")
        closes[day] = float(close) if close is not None else np.nan
    prices = np.array([closes.get(str(d)[:10].replace("-", ""), np.nan) for d in target_dates])
    _, daily = benchmark_returns(prices)
    return daily


def _project_constituent_weights(
    weights: np.ndarray,
    source_dates: list[str],
    source_symbols: list[str],
    panel: Panel,
    *,
    index_id: str,
) -> np.ndarray:
    if weights.shape != (len(source_dates), len(source_symbols)):
        raise DataAlignmentError(f"{index_id} 成分权重形状 {weights.shape} 与源日期或证券不符")
    for symbols in (source_symbols, panel.symbols):
        codes = {str(symbol).strip().split(".", 1)[0].zfill(6) for symbol in symbols}
        if len(codes) != len(symbols):
            raise DataAlignmentError(f"{index_id} 成分权重映射存在重复证券代码")
    rows = {day: i for i, day in enumerate(source_dates)}
    target_days = [str(day)[:10] for day in panel.dates]
    if len(rows) != len(source_dates) or len(set(target_days)) != len(target_days):
        raise DataAlignmentError(f"{index_id} 成分权重映射存在重复日期")
    try:
        source_rows = [rows[day] for day in target_days]
    except KeyError as exc:
        raise DataAlignmentError(f"{index_id} 缺少 {exc.args[0]} 的成分权重") from exc
    if np.any(np.isinf(weights) | (weights < 0)):
        raise DataAlignmentError(f"{index_id} 成分权重含无穷值或负值")
    projected, _ = SignalBridge.project(
        scores_src=weights,
        source_dates=source_dates,
        source_symbols=source_symbols,
        target_panel=panel,
        input_signal_alignment="T_close",
        source_dataset=f"rq:{index_id}",
        min_symbol_match_ratio=0.85,
    )
    # 非成分股可为空，任何正权重成分丢失都会改变真实基准。
    expected = np.count_nonzero(weights > 0, axis=1)[source_rows]
    missing = np.flatnonzero(expected != np.count_nonzero(projected > 0, axis=1))
    if missing.size:
        raise DataAlignmentError(f"{index_id} 在 {target_days[missing[0]]} 有成分证券未匹配")
    arr = np.where(np.isfinite(projected), projected, 0.0)
    row_sums = np.sum(arr, axis=1, keepdims=True)
    missing = np.flatnonzero(~np.isfinite(row_sums) | (row_sums <= 1e-12))
    if missing.size:
        raise DataAlignmentError(f"{index_id} 在 {target_days[missing[0]]} 缺少有效成分权重")
    return np.asfortranarray(arr / row_sums, dtype=np.float64)


def _summarize_backtest_with_excess(
    name: str,
    bt_res: BacktestResult,
    bench_rets: np.ndarray,
    *,
    solve_seconds: float = 0.0,
) -> dict[str, Any]:
    m = bt_res.metrics
    start = m["stat_start"]
    ex = calc_active_performance_metrics(bt_res.returns, bench_rets, bt_res.dates, stat_start=start)
    n_days = ex["n_active_days"]
    if not n_days:
        raise DataAlignmentError(f"{name} 无实际成交或持仓，不能参与主动绩效比较")
    tot_fee = float(np.sum(bt_res.fee[start:]))
    tot_tax = float(np.sum(bt_res.extras["tax"][start:]))
    tot_slip = float(np.sum(bt_res.slippage[start:]))
    cost_drag_ann = float(252.0 * np.mean(_compute_cost_drag_series(bt_res)[start:]))
    return {
        **ex,
        "name": name,
        "n_days": n_days,
        "sharpe": float(m["sharpe"]),
        "max_drawdown": float(m["max_drawdown"]),
        "annual_turnover": float(m["annual_turnover"]),
        "daily_turnover": float(m["daily_turnover_mean"]),
        "cost_drag_ann": cost_drag_ann,
        "total_fees_and_tax": tot_fee + tot_tax,
        "total_slippage": tot_slip,
        "blocked_orders_sum": int(np.sum(bt_res.extras.get("blocked_orders", 0))),
        "solve_seconds": float(solve_seconds),
    }


def _compute_cost_drag_series(bt_res: BacktestResult) -> np.ndarray:
    eq = np.asarray(bt_res.equity, dtype=np.float64)
    fee = np.asarray(bt_res.fee, dtype=np.float64)
    tax = np.asarray(bt_res.extras.get("tax", np.zeros_like(eq)), dtype=np.float64)
    slip = np.asarray(bt_res.slippage, dtype=np.float64)
    prev_eq = np.concatenate((eq[:1], eq[:-1]))
    return (fee + tax + slip) / np.maximum(prev_eq, 1.0)


def run_stage_a1(out_dir: Path, *, root: Path, reuse_pool: bool, skip_gp: bool) -> dict[str, Any]:
    """Step A1 (S-Exp1): 手工 4 大逻辑族筛选 + 轻内存多岛 STGP 正交增量挖掘 -> s_exp1_pool.npz。"""
    t0 = time.perf_counter()
    print("[Step A1] 加载 A 股 rq 面板 (S-Exp1)...", file=sys.stderr, flush=True)
    profile = StocksProfile(root=root)
    rq_panel = profile.load_panel(PanelSpec(version="rq"))
    oos_rows = _date_indices(rq_panel.dates, "2022-01-01", "2026-12-31")
    is_rows = _date_indices(rq_panel.dates, "2010-01-01", "2021-12-31")
    valid_rows = _date_indices(rq_panel.dates, "2021-01-01", "2021-12-31")
    tr_rows = _date_indices(rq_panel.dates, "2016-01-01", "2020-12-31")

    cfg_path = root / "configs/stocks/alpha_library_v1.yaml"
    db_path = root / "data/registry/factors.sqlite"
    pool_json = out_dir / "alpha_pool_eval.json"

    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    default_pp_str = str(raw_cfg.get("default_postprocess") or "standard")
    pp_steps = parse_postprocess_pipeline(default_pp_str)

    if reuse_pool and pool_json.exists():
        print(
            f"[S-Exp1] 复用因子筛选清单 {pool_json}，物化入选特征矩阵...",
            file=sys.stderr,
            flush=True,
        )
        eval_payload = json.loads(pool_json.read_text(encoding="utf-8"))
        manual_summary = list(eval_payload["factors"])
        selected_manual = [d for d in manual_summary if d.get("selected")]
        eng_small = rq_panel.to_rust_engine(cache_mb=256)
        feature_matrices: dict[str, np.ndarray] = {}
        for d in selected_manual:
            defn = FactorDefinition(
                name=d["name"],
                factor_type="expression",
                expression=d["expression"],
                postprocess=pp_steps,
                market="stocks",
            )
            mat, _ = evaluate_factor_definition(defn, rq_panel, engine=eng_small, profile=profile)
            eng_small.clear_cache()
            feature_matrices[d["name"]] = np.asarray(mat * float(d["sign"]), dtype=np.float32)
            del mat
        object.__setattr__(rq_panel, "_cached_engine_pair", None)
        del eng_small
        gc.collect()
    else:
        print("[S-Exp1] 评估并筛选 40 个手工逻辑因子...", file=sys.stderr, flush=True)
        candidates, _ = evaluate_and_select_alpha_pool(
            rq_panel, cfg_path, root=root, keep_selected_matrices=True
        )
        register_candidates_to_sqlite(
            candidates, db_path=db_path, default_postprocess=default_pp_str
        )
        manual_summary = [c.to_summary_dict() for c in candidates]
        write_json_atomic(
            pool_json,
            {
                "total_candidates": len(candidates),
                "selected_count": sum(1 for c in candidates if c.selected),
                "factors": manual_summary,
            },
            indent=2,
        )
        feature_matrices = {
            c.name: np.asarray(c.matrix, dtype=np.float32)
            for c in candidates
            if c.selected and c.matrix is not None
        }
        del candidates
        gc.collect()

    manual_names = list(feature_matrices.keys())
    gp_summary: dict[str, Any] = {
        "skipped": bool(skip_gp),
        "admitted": [],
        "total_unique_evaluated": 0,
    }

    if not skip_gp:
        print(
            "[S-Exp1] 构建轻量 GP 面板并启动多岛 STGP (target=y_idio_5, pop=60, gen=6, islands=3)...",
            file=sys.stderr,
            flush=True,
        )
        gp_fields = {k: rq_panel.fields[k] for k in GP_BASE_FIELDS if k in rq_panel.fields}
        gp_panel = Panel(
            dates=rq_panel.dates,
            symbols=rq_panel.symbols,
            fields=gp_fields,
            mask=rq_panel.mask,
            labels={"y_idio_5": rq_panel.labels["y_idio_5"]},
            aux_fields={},
            meta={"market": "stocks", "panel_version": "rq"},
        )
        gp_cfg = GPConfig(
            seed=42,
            mode="cs",
            label="y_idio_5",
            splits={
                "train": ("2016-01-01", "2020-12-31"),
                "valid": ("2021-01-01", "2021-12-31"),
                "test": ("2022-01-01", "2026-11-06"),
            },
            population=60,
            generations=6,
            islands=3,
            admission=AdmissionConfig(
                min_valid_ic_ir=0.30,
                require_sign_consistency=True,
                max_library_corr=0.60,
                max_turnover=0.85,
                top_k_candidates=25,
            ),
        )
        gp_engine = GPEngine(
            cfg=gp_cfg,
            panel=gp_panel,
            registry=None,
            market="stocks",
            feature_set={
                "base_fields": list(gp_fields.keys()),
                "windows": [5, 10, 20, 60],
            },
            register_status="candidate",
        )
        gp_admitted = gp_engine.run(run_id="phase1_stocks_gp", register_to_db=False)
        n_gp_eval = int(gp_engine.total_unique_evaluated)
        gp_summary["total_unique_evaluated"] = n_gp_eval
        print(
            f"  [STGP] 演化完成，共求值 {n_gp_eval} 棵独立树，候选 {len(gp_admitted)} 条",
            file=sys.stderr,
            flush=True,
        )

        cand_exprs: list[str] = [a.canon_expr for a in gp_admitted]
        for ind in gp_engine.hall_of_fame.top_k(20):
            if ind.canon_expr not in cand_exprs:
                cand_exprs.append(ind.canon_expr)

        gp_engine.rust_engine.clear_cache()
        object.__setattr__(gp_panel, "_cached_engine_pair", None)
        del gp_engine, gp_panel, gp_fields
        gc.collect()

        eng_small = rq_panel.to_rust_engine(cache_mb=256)
        y_idio = np.asarray(rq_panel.get_label("y_idio_5"), dtype=np.float64)
        is_mask = np.asfortranarray(rq_panel.mask[is_rows, :], dtype=bool)
        val_mask = np.asfortranarray(rq_panel.mask[valid_rows, :], dtype=bool)
        oos_mask = np.asfortranarray(rq_panel.mask[oos_rows, :], dtype=bool)

        bench_val = [
            np.asfortranarray(feature_matrices[n][valid_rows, :], dtype=np.float64)
            for n in manual_names
        ]
        bench_oos = [
            np.asfortranarray(feature_matrices[n][oos_rows, :], dtype=np.float64)
            for n in manual_names
        ]
        y_val = np.asfortranarray(y_idio[valid_rows, :], dtype=np.float64)
        y_oos = np.asfortranarray(y_idio[oos_rows, :], dtype=np.float64)

        added_gp = 0
        for g_idx, g_expr in enumerate(cand_exprs, start=1):
            if added_gp >= 3:
                break
            try:
                defn = FactorDefinition(
                    name=f"gp_stgp_{g_idx}",
                    factor_type="expression",
                    expression=g_expr,
                    postprocess=pp_steps,
                    market="stocks",
                )
                mat, _ = evaluate_factor_definition(
                    defn, rq_panel, engine=eng_small, profile=profile
                )
                eng_small.clear_cache()
            except (
                FactorLibError,
                ValueError,
                TypeError,
                LookupError,
                ArithmeticError,
                OSError,
                RuntimeError,
                pl.exceptions.PolarsError,
            ):
                logging.warning(
                    "跳过求值失败的 GP 候选 %d，表达式 %s", g_idx, g_expr, exc_info=True
                )
                continue

            tr_ic = factorlib_core.calc_ic(
                np.asfortranarray(mat[tr_rows, :], dtype=np.float64),
                np.asfortranarray(y_idio[tr_rows, :], dtype=np.float64),
                np.asfortranarray(rq_panel.mask[tr_rows, :], dtype=bool),
                min_names=20,
                rank=True,
                horizon=5,
            )
            g_sign = 1 if float(tr_ic.get("ic_ir", 0.0)) >= 0.0 else -1
            directed = mat * float(g_sign)
            del mat

            cand_is = np.asfortranarray(directed[is_rows, :], dtype=np.float64)
            max_rho = 0.0
            for fn in feature_matrices:
                sel_is = np.asfortranarray(feature_matrices[fn][is_rows, :], dtype=np.float64)
                rho = abs(
                    float(
                        factorlib_core.calc_pairwise_correlation(
                            cand_is, sel_is, is_mask, min_names=20, rank=True
                        )
                    )
                )
                if math.isfinite(rho) and rho > max_rho:
                    max_rho = rho
            if max_rho >= 0.60:
                continue

            span_val = factorlib_core.calc_spanning_test(
                np.asfortranarray(directed[valid_rows, :], dtype=np.float64),
                bench_val,
                y_val,
                val_mask,
                min_names=20,
                horizon=5,
            )
            if float(span_val.get("t_stat", 0.0)) < 1.5:
                continue

            span_oos = factorlib_core.calc_spanning_test(
                np.asfortranarray(directed[oos_rows, :], dtype=np.float64),
                bench_oos,
                y_oos,
                oos_mask,
                min_names=20,
                horizon=5,
            )
            oos_ic = factorlib_core.calc_ic(
                np.asfortranarray(directed[oos_rows, :], dtype=np.float64),
                y_oos,
                oos_mask,
                min_names=20,
                rank=True,
                horizon=5,
            )
            dsr_gp = compute_dsr(
                np.asarray(oos_ic.get("daily_ic", []), dtype=np.float64),
                n_trials=max(1, n_gp_eval),
                annualization_factor=252.0,
            )
            gp_name = f"gp_stgp_{added_gp + 1}"
            feature_matrices[gp_name] = np.asarray(directed, dtype=np.float32)
            added_gp += 1
            print(
                f"  [STGP+] {gp_name}: {g_expr} | Span_t={float(span_oos.get('t_stat', 0.0)):.2f} | "
                f"OOS_IdioIC={float(oos_ic.get('ic_mean', 0.0)):+.4f} | DSR={dsr_gp.dsr * 100:.1f}%",
                file=sys.stderr,
                flush=True,
            )
            gp_summary["admitted"].append(
                {
                    "name": gp_name,
                    "expression": g_expr,
                    "sign": g_sign,
                    "is_max_corr": float(max_rho),
                    "valid_span_t": float(span_val.get("t_stat", 0.0)),
                    "oos_idio_ic": float(oos_ic.get("ic_mean", 0.0)),
                    "oos_idio_icir": float(oos_ic.get("ic_ir", 0.0)),
                    "oos_span_resid_ic": float(span_oos.get("mean_ic", 0.0)),
                    "oos_span_resid_icir": float(span_oos.get("icir", 0.0)),
                    "oos_span_t": float(span_oos.get("t_stat", 0.0)),
                    "oos_dsr_vs_gp_trials": float(dsr_gp.dsr),
                }
            )
        del bench_val, bench_oos, is_mask, val_mask, oos_mask, eng_small
        object.__setattr__(rq_panel, "_cached_engine_pair", None)
        gc.collect()

    all_feat_names = sorted(feature_matrices.keys())
    pool_npz = out_dir / "s_exp1_pool.npz"
    write_npz_atomic(
        pool_npz,
        compressed=True,
        feature_names=np.array(all_feat_names),
        **{f"feat__{k}": feature_matrices[k] for k in all_feat_names},
    )
    s1_summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "n_manual_candidates": len(manual_summary),
        "n_manual_selected": len(manual_names),
        "manual_factors": manual_summary,
        "gp_summary": gp_summary,
        "final_feature_names": all_feat_names,
    }
    write_json_atomic(out_dir / "s_exp1_summary.json", s1_summary, indent=2)
    print(
        f"[Step A1] 完成 ({s1_summary['elapsed_seconds']}s), 特征池 {len(all_feat_names)} 个已保存至 {pool_npz}",
        file=sys.stderr,
        flush=True,
    )
    return s1_summary


def run_stage_a2(out_dir: Path, *, root: Path, skip_dl: bool, device: str) -> dict[str, Any]:
    """Step A2 (S-Exp2): 双标签 ML (y_5 vs y_idio_5) + RTX 4070S PyTorch DL 消融 -> stage_a_checkpoint.npz。"""
    t0 = time.perf_counter()
    s1_summary = json.loads((out_dir / "s_exp1_summary.json").read_text(encoding="utf-8"))
    all_feat_names = list(s1_summary["final_feature_names"])

    print(
        f"[Step A2] 加载 rq 面板与 {len(all_feat_names)} 个入模特征矩阵...",
        file=sys.stderr,
        flush=True,
    )
    profile = StocksProfile(root=root)
    rq_full = profile.load_panel(PanelSpec(version="rq"))
    keep_fields = {
        k: rq_full.fields[k]
        for k in (
            "sector",
            "industry_code",
            "index_weight_000852_sh",
            "index_weight_000905_sh",
            *(f"barra_{s.lower()}" for s in STYLE_KEYS_REPORT),
        )
        if k in rq_full.fields
    }
    rq_panel = Panel(
        dates=rq_full.dates,
        symbols=list(rq_full.symbols),
        fields=keep_fields,
        mask=rq_full.mask,
        labels={k: rq_full.labels[k] for k in ("y_5", "y_idio_5") if k in rq_full.labels},
        aux_fields={},
        meta=dict(rq_full.meta),
    )
    del rq_full, keep_fields
    gc.collect()
    oos_rows = _date_indices(rq_panel.dates, "2022-01-01", "2026-12-31")

    with np.load(out_dir / "s_exp1_pool.npz", allow_pickle=False) as npz:
        feature_matrices_f32 = {
            k: np.asarray(npz[f"feat__{k}"], dtype=np.float32) for k in all_feat_names
        }
    feature_signs = dict.fromkeys(all_feat_names, 1)

    oos_preds: dict[str, np.ndarray] = {}
    model_metrics: dict[str, Any] = {}

    factor_mats_f64 = {
        k: np.asfortranarray(v, dtype=np.float64) for k, v in feature_matrices_f32.items()
    }
    for lbl_tag, target_lbl in (("total", "y_5"), ("idio", "y_idio_5")):
        print(
            f"[S-Exp2] 运行 Purged Walk-Forward ML (target={target_lbl}, 2022–2026)...",
            file=sys.stderr,
            flush=True,
        )
        ml_cfg = MLConfig(
            target_label=target_lbl,
            walk_forward=WalkForwardConfig(
                start_predict_year=2022,
                end_predict_year=2026,
                train_window="expanding",
                min_train_years=4,
                purge_window=5,
                validation_size_days=252,
                embargo_window=0,
            ),
            lightgbm=LightGBMConfig(
                max_depth=4,
                num_leaves=15,
                learning_rate=0.03,
                n_estimators=500,
                min_child_samples=200,
                feature_fraction=0.70,
                bagging_fraction=0.80,
                early_stopping_rounds=40,
                seed=42,
            ),
            models=("equal_weight", "rolling_icir", "ridge", "lightgbm"),
        )
        wf_pipe = WalkForwardPipeline(
            panel=rq_panel,
            config=ml_cfg,
            factor_matrices=factor_mats_f64,
            factor_signs=feature_signs,
            feature_names=all_feat_names,
        )
        wf_res = wf_pipe.run(strict_min_years=True)
        for m_name, pred_mat in wf_res.predictions.items():
            key = f"{m_name}_{lbl_tag}"
            oos_preds[key] = _cs_zscore_matrix(pred_mat, rq_panel.mask)
            model_metrics[key] = _eval_signal_metrics(oos_preds[key], rq_panel, oos_rows, horizon=5)
            print(
                f"  [{key:<18}] TotIC={model_metrics[key]['total_ic']:+.4f} | "
                f"IdioIC={model_metrics[key]['idio_ic']:+.4f} (ICIR={model_metrics[key]['idio_icir']:+.3f}) | "
                f"TO={model_metrics[key]['top10_turnover']:.3f} | SIZE_exp={model_metrics[key]['top10_style_exposure']['SIZE']:+.3f}",
                file=sys.stderr,
                flush=True,
            )
        del wf_pipe, wf_res
        gc.collect()

    del factor_mats_f64
    gc.collect()

    if not skip_dl:
        import torch

        from factorlib.dl.trainer import DLTrainConfig, train_dl_walk_forward

        dl_fields = dict(feature_matrices_f32)
        if "sector" in rq_panel.fields:
            dl_fields["sector"] = np.asarray(rq_panel.fields["sector"], dtype=np.float32)
        elif "industry_code" in rq_panel.fields:
            dl_fields["sector"] = np.asarray(rq_panel.fields["industry_code"], dtype=np.float32)

        dl_panel = Panel(
            dates=rq_panel.dates,
            symbols=rq_panel.symbols,
            fields=dl_fields,
            mask=rq_panel.mask,
            labels={"y_idio_5": rq_panel.labels["y_idio_5"]},
            aux_fields={},
            meta={"market": "stocks"},
        )

        dl_specs = [
            ("gru_no_to", "gru", 0.0),
            ("gru_to", "gru", 0.08),
            ("st_attn_to", "st_attention", 0.08),
        ]
        for dl_key, arch_name, to_w in dl_specs:
            print(
                f"[S-Exp2] 训练 PyTorch DL ({dl_key}, arch={arch_name}, to_w={to_w}, device={device})...",
                file=sys.stderr,
                flush=True,
            )
            dl_cfg = DLTrainConfig(
                market="stocks",
                arch=arch_name,
                target_label="y_idio_5",
                seq_len=20,
                hidden_dim=64,
                n_layers=2,
                dropout=0.25,
                lr=1e-3,
                weight_decay=1e-4,
                epochs=12,
                patience=4,
                batch_days=8,
                n_folds=5,
                n_seeds=2,
                purge_window=5,
                turnover_weight=to_w,
                huber_weight=0.15,
                ic_weight=1.0,
                prefer_yearly_folds=True,
                device=device,
                min_names=20,
            )
            dl_res = train_dl_walk_forward(dl_panel, feature_names=all_feat_names, config=dl_cfg)
            oos_preds[dl_key] = _cs_zscore_matrix(dl_res.oos_matrix, rq_panel.mask)
            model_metrics[dl_key] = _eval_signal_metrics(
                oos_preds[dl_key], rq_panel, oos_rows, horizon=5
            )
            print(
                f"  [{dl_key:<18}] TotIC={model_metrics[dl_key]['total_ic']:+.4f} | "
                f"IdioIC={model_metrics[dl_key]['idio_ic']:+.4f} (ICIR={model_metrics[dl_key]['idio_icir']:+.3f}) | "
                f"TO={model_metrics[dl_key]['top10_turnover']:.3f}",
                file=sys.stderr,
                flush=True,
            )
            del dl_res
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
        del dl_panel, dl_fields
        gc.collect()

    ens_candidates = [
        k for k in ("ridge_idio", "lightgbm_idio", "gru_to", "st_attn_to") if k in oos_preds
    ]
    ens_mat = np.zeros(rq_panel.shape, dtype=np.float64, order="F")
    ens_cnt = np.zeros(rq_panel.shape, dtype=np.float64, order="F")
    for k in ens_candidates:
        m = oos_preds[k]
        ok = rq_panel.mask & np.isfinite(m)
        ens_mat[ok] += m[ok]
        ens_cnt[ok] += 1.0
    ens_raw = np.where(ens_cnt > 0.0, ens_mat / np.maximum(ens_cnt, 1.0), np.nan)
    oos_preds["ensemble_idio"] = _cs_zscore_matrix(ens_raw, rq_panel.mask)
    model_metrics["ensemble_idio"] = _eval_signal_metrics(
        oos_preds["ensemble_idio"], rq_panel, oos_rows, horizon=5
    )
    print(
        f"  [ensemble_idio     ] TotIC={model_metrics['ensemble_idio']['total_ic']:+.4f} | "
        f"IdioIC={model_metrics['ensemble_idio']['idio_ic']:+.4f} (ICIR={model_metrics['ensemble_idio']['idio_icir']:+.3f}) | "
        f"TO={model_metrics['ensemble_idio']['top10_turnover']:.3f}",
        file=sys.stderr,
        flush=True,
    )

    corr_keys = [
        k
        for k in ("ridge_idio", "lightgbm_idio", "gru_to", "st_attn_to", "ensemble_idio")
        if k in oos_preds
    ]
    oos_m_mask = np.asfortranarray(rq_panel.mask[oos_rows, :], dtype=bool)
    model_corr: dict[str, dict[str, float]] = {k: {} for k in corr_keys}
    for ki in corr_keys:
        mi = np.asfortranarray(oos_preds[ki][oos_rows, :], dtype=np.float64)
        for kj in corr_keys:
            if ki == kj:
                model_corr[ki][kj] = 1.0
            elif kj in model_corr and ki in model_corr[kj]:
                model_corr[ki][kj] = model_corr[kj][ki]
            else:
                mj = np.asfortranarray(oos_preds[kj][oos_rows, :], dtype=np.float64)
                model_corr[ki][kj] = float(
                    factorlib_core.calc_pairwise_correlation(
                        mi, mj, oos_m_mask, min_names=20, rank=True
                    )
                )

    ckpt_path = out_dir / "stage_a_checkpoint.npz"
    save_dict: dict[str, Any] = {
        "dates": np.array([str(d)[:10] for d in rq_panel.dates]),
        "symbols": np.array(list(rq_panel.symbols)),
        "index_weight_000852_sh": np.asarray(
            rq_panel.get_any_field("index_weight_000852_sh"), dtype=np.float32
        ),
        "index_weight_000905_sh": np.asarray(
            rq_panel.get_any_field("index_weight_000905_sh"), dtype=np.float32
        ),
    }
    for k, m in oos_preds.items():
        save_dict[f"pred_{k}"] = np.asarray(m, dtype=np.float32)
    write_npz_atomic(ckpt_path, **save_dict)

    stage_a_summary = {
        **s1_summary,
        "step_a2_elapsed_seconds": round(time.perf_counter() - t0, 1),
        "ensemble_members": ens_candidates,
        "model_metrics": model_metrics,
        "model_corr": model_corr,
    }
    write_json_atomic(out_dir / "stage_a_summary.json", stage_a_summary, indent=2)
    del rq_panel, feature_matrices_f32, oos_preds, save_dict
    gc.collect()
    print(
        f"[Step A2] 完成 ({stage_a_summary['step_a2_elapsed_seconds']}s), Checkpoint 已保存至 {ckpt_path}",
        file=sys.stderr,
        flush=True,
    )
    return stage_a_summary


def run_stage_b(out_dir: Path, *, root: Path, report_md: Path) -> dict[str, Any]:
    """Stage B: 仅持有 `barra` 面板运行 S-Exp3 (Barra QP 消融) 与 S-Exp4 (2024微盘归因+DSR/PBO)。"""
    t0 = time.perf_counter()
    ckpt_path = out_dir / "stage_a_checkpoint.npz"
    stage_a_summary = json.loads((out_dir / "stage_a_summary.json").read_text(encoding="utf-8"))

    bt_cfg = load_stock_backtest_config(root / "configs/stocks/backtest.yaml", root=root)
    optimizer = bt_cfg.portfolio.optimizer
    solver = dict(optimizer.get("solver", {}))
    if license_file := solver.get("mosek_license_file"):
        solver["mosek_license_file"] = str(root / license_file)
    barra_path = optimizer.get("barra_config") or "configs/stocks/barra.yaml"
    barra_cfg = load_stock_barra_config(root / barra_path, root=root)
    if barra_cfg.risk_store_dir is None:
        raise ConfigError(f"{barra_path} 缺少 risk_store_dir，无法运行指数增强研究")

    with np.load(ckpt_path, allow_pickle=False) as npz:
        for key in ("index_weight_000852_sh", "index_weight_000905_sh"):
            if key not in npz.files:
                raise DataAlignmentError(f"{ckpt_path} 缺少真实指数成分权重 {key}")
        src_dates = [str(d)[:10] for d in npz["dates"].tolist()]
        src_syms = [str(s) for s in npz["symbols"].tolist()]
        ens_src = np.asarray(npz["pred_ensemble_idio"], dtype=np.float64)
        w1000_src = np.asarray(npz["index_weight_000852_sh"], dtype=np.float64)
        w500_src = np.asarray(npz["index_weight_000905_sh"], dtype=np.float64)

    print("[Step B] 加载 barra 执行面板与 Barra 42 因子 RiskStore...", file=sys.stderr, flush=True)
    profile = StocksProfile(root=root)
    risk_store = profile.load_risk_model("barra", risk_store_dir=barra_cfg.risk_store_dir)
    barra_panel = profile.load_panel(PanelSpec(version="barra"))

    print(
        "[Step B] 经 SignalBridge (T_close) 将 ensemble_idio 与指数成分权重投影至 barra...",
        file=sys.stderr,
        flush=True,
    )
    scores_barra, bridge_rep = SignalBridge.project(
        scores_src=ens_src,
        source_dates=src_dates,
        source_symbols=src_syms,
        target_panel=barra_panel,
        input_signal_alignment="T_close",
        source_dataset="rq:ensemble_idio",
        min_symbol_match_ratio=0.85,
    )

    oos_idx = _date_indices(barra_panel.dates, "2022-01-04", "2026-11-06")
    oos_panel = Panel(
        dates=barra_panel.dates[oos_idx],
        symbols=list(barra_panel.symbols),
        fields={k: np.asfortranarray(v[oos_idx, :]) for k, v in barra_panel.fields.items()},
        mask=np.asfortranarray(barra_panel.mask[oos_idx, :]),
        labels={k: np.asfortranarray(v[oos_idx, :]) for k, v in barra_panel.labels.items()},
        aux_fields={k: np.asfortranarray(v[oos_idx, :]) for k, v in barra_panel.aux_fields.items()},
        meta=dict(barra_panel.meta),
    )
    oos_scores = np.asfortranarray(scores_barra[oos_idx, :], dtype=np.float64)
    del barra_panel, scores_barra, ens_src
    w_b_1000 = _project_constituent_weights(
        w1000_src, src_dates, src_syms, oos_panel, index_id="000852.XSHG"
    )
    w_b_500 = _project_constituent_weights(
        w500_src, src_dates, src_syms, oos_panel, index_id="000905.XSHG"
    )
    del w1000_src, w500_src
    gc.collect()

    idx_pq = root / "data/raw/stocks/rq/benchmark/index_bar_1d.parquet"
    bench_1000 = _load_official_index_returns(idx_pq, "000852.XSHG", oos_panel.dates)
    bench_500 = _load_official_index_returns(idx_pq, "000905.XSHG", oos_panel.dates)
    fr_aligned = risk_store.align_factor_returns(list(oos_panel.dates))

    fees_real = StockFeesConfig(
        market="stocks",
        lot_size=100,
        tick_size=0.01,
        commission_rate=0.0001,
        min_commission=5.0,
        stamp_duty_rate=0.0005,
        transfer_fee_rate=0.00001,
        slip_ticks=1.0,
        slip_bps=0.0,
        fee_mode="asymmetric",
    )
    fees_2x = replace(
        fees_real,
        commission_rate=0.0002,
        stamp_duty_rate=0.0010,
        slip_ticks=2.0,
        slip_bps=5.0,
    )

    sec_mat = oos_panel.fields.get("barra_industry", oos_panel.fields.get("sector"))

    bt_summaries: dict[str, dict[str, Any]] = {}
    results: dict[str, BacktestResult] = {}
    attr_results: dict[str, BarraAttributionResult] = {}

    print("[S-Exp3] 运行 ZZ1000_T1_Top10_EW...", file=sys.stderr, flush=True)
    t_s = time.perf_counter()
    w_t1 = build_stocks_portfolio_weights(
        oos_scores,
        np.zeros_like(oos_scores),
        oos_panel.mask,
        cfg=StockPortfolioConfig(
            mode="quantile",
            top_quantile=0.10,
            industry_neutral=False,
            max_single_weight=0.03,
            rebalance_buffer=0.0002,
        ),
    )
    res_t1 = run_stock_backtest_pipeline(
        oos_panel, w_t1, config=bt_cfg, fees=fees_real, benchmark_returns=bench_1000
    )
    bt_summaries["ZZ1000_T1_Top10_EW"] = _summarize_backtest_with_excess(
        "ZZ1000_T1_Top10_EW", res_t1, bench_1000, solve_seconds=time.perf_counter() - t_s
    )
    results["ZZ1000_T1_Top10_EW"] = res_t1
    attr_results["ZZ1000_T1_Top10_EW"] = attribute_stock_backtest_result(
        res_t1, w_b_1000, oos_panel, risk_store, bench_1000
    )

    print("[S-Exp3] 运行 ZZ1000_T2_IndNeut_Top10...", file=sys.stderr, flush=True)
    t_s = time.perf_counter()
    w_t2 = build_stocks_portfolio_weights(
        oos_scores,
        np.zeros_like(oos_scores),
        oos_panel.mask,
        cfg=StockPortfolioConfig(
            mode="quantile",
            top_quantile=0.10,
            industry_neutral=True,
            max_single_weight=0.03,
            rebalance_buffer=0.0002,
        ),
        sector=sec_mat,
    )
    res_t2 = run_stock_backtest_pipeline(
        oos_panel, w_t2, config=bt_cfg, fees=fees_real, benchmark_returns=bench_1000
    )
    bt_summaries["ZZ1000_T2_IndNeut_Top10"] = _summarize_backtest_with_excess(
        "ZZ1000_T2_IndNeut_Top10", res_t2, bench_1000, solve_seconds=time.perf_counter() - t_s
    )
    results["ZZ1000_T2_IndNeut_Top10"] = res_t2

    def _make_opt_cfg(*, guard_enabled: bool) -> BarraOptimizerConfig:
        # 两组指数各自使用 A 阶段保存的真实成分权重，仅切换风控守卫用于消融。
        return BarraOptimizerConfig.from_dict(
            {
                **optimizer,
                "solver": solver,
                "benchmark_weight_mode": "constituent",
                "benchmark_weights_path": None,
                "guard": {**optimizer.get("guard", {}), "adaptive_stress_guard": guard_enabled},
            }
        )

    print("[S-Exp3] 求解 ZZ1000_T3_Barra_QP...", file=sys.stderr, flush=True)
    t_s = time.perf_counter()
    opt_t3 = BarraPortfolioOptimizer(
        _make_opt_cfg(guard_enabled=False),
        require_covariance=True,
        risk_store=risk_store,
        benchmark_weights=w_b_1000,
    )
    res_t3 = run_stock_closed_loop_backtest(
        oos_panel,
        oos_scores,
        opt_t3,
        config=bt_cfg,
        fees=fees_real,
        benchmark_returns=bench_1000,
        factor_returns=fr_aligned,
        dates=list(oos_panel.dates),
    )
    t3_solve_s = time.perf_counter() - t_s
    bt_summaries["ZZ1000_T3_Barra_QP"] = _summarize_backtest_with_excess(
        "ZZ1000_T3_Barra_QP", res_t3, bench_1000, solve_seconds=t3_solve_s
    )
    bt_summaries["ZZ1000_T3_Barra_QP"]["optimizer_diagnostics"] = res_t3.extras[
        "optimizer_diagnostics"
    ]
    results["ZZ1000_T3_Barra_QP"] = res_t3
    attr_results["ZZ1000_T3_Barra_QP"] = attribute_stock_backtest_result(
        res_t3, w_b_1000, oos_panel, risk_store, bench_1000
    )
    print(
        f"  [T3] AnnEx={bt_summaries['ZZ1000_T3_Barra_QP']['annualized_active_return'] * 100:+.2f}% | "
        f"IR={bt_summaries['ZZ1000_T3_Barra_QP']['information_ratio']:.2f} | "
        f"TO={bt_summaries['ZZ1000_T3_Barra_QP']['annual_turnover']:.1f}x ({t3_solve_s:.1f}s)",
        file=sys.stderr,
        flush=True,
    )

    print(
        "[S-Exp3] 求解 ZZ1000_T4_Barra_QP_Guard (DynamicRiskGuard)...", file=sys.stderr, flush=True
    )
    t_s = time.perf_counter()
    opt_t4 = BarraPortfolioOptimizer(
        _make_opt_cfg(guard_enabled=True),
        require_covariance=True,
        risk_store=risk_store,
        benchmark_weights=w_b_1000,
    )
    res_t4 = run_stock_closed_loop_backtest(
        oos_panel,
        oos_scores,
        opt_t4,
        config=bt_cfg,
        fees=fees_real,
        benchmark_returns=bench_1000,
        factor_returns=fr_aligned,
        dates=list(oos_panel.dates),
    )
    t4_solve_s = time.perf_counter() - t_s
    bt_summaries["ZZ1000_T4_Barra_QP_Guard"] = _summarize_backtest_with_excess(
        "ZZ1000_T4_Barra_QP_Guard", res_t4, bench_1000, solve_seconds=t4_solve_s
    )
    bt_summaries["ZZ1000_T4_Barra_QP_Guard"]["optimizer_diagnostics"] = res_t4.extras[
        "optimizer_diagnostics"
    ]
    results["ZZ1000_T4_Barra_QP_Guard"] = res_t4
    attr_results["ZZ1000_T4_Barra_QP_Guard"] = attribute_stock_backtest_result(
        res_t4, w_b_1000, oos_panel, risk_store, bench_1000
    )
    print(
        f"  [T4] AnnEx={bt_summaries['ZZ1000_T4_Barra_QP_Guard']['annualized_active_return'] * 100:+.2f}% | "
        f"IR={bt_summaries['ZZ1000_T4_Barra_QP_Guard']['information_ratio']:.2f} | "
        f"TO={bt_summaries['ZZ1000_T4_Barra_QP_Guard']['annual_turnover']:.1f}x ({t4_solve_s:.1f}s)",
        file=sys.stderr,
        flush=True,
    )

    t_s = time.perf_counter()
    res_t4_2x = run_stock_closed_loop_backtest(
        oos_panel,
        oos_scores,
        opt_t4,
        config=bt_cfg,
        fees=fees_2x,
        benchmark_returns=bench_1000,
        factor_returns=fr_aligned,
        dates=list(oos_panel.dates),
    )
    t4_2x_solve_s = time.perf_counter() - t_s
    bt_summaries["ZZ1000_T4_Stress_2x"] = _summarize_backtest_with_excess(
        "ZZ1000_T4_Stress_2x", res_t4_2x, bench_1000, solve_seconds=t4_2x_solve_s
    )
    bt_summaries["ZZ1000_T4_Stress_2x"]["optimizer_diagnostics"] = res_t4_2x.extras[
        "optimizer_diagnostics"
    ]

    print("[S-Exp3] 求解 ZZ500_Barra_QP_Guard (中证500对照)...", file=sys.stderr, flush=True)
    t_s = time.perf_counter()
    opt_500 = BarraPortfolioOptimizer(
        _make_opt_cfg(guard_enabled=True),
        require_covariance=True,
        risk_store=risk_store,
        benchmark_weights=w_b_500,
    )
    res_500 = run_stock_closed_loop_backtest(
        oos_panel,
        oos_scores,
        opt_500,
        config=bt_cfg,
        fees=fees_real,
        benchmark_returns=bench_500,
        factor_returns=fr_aligned,
        dates=list(oos_panel.dates),
    )
    t500_solve_s = time.perf_counter() - t_s
    bt_summaries["ZZ500_Barra_QP_Guard"] = _summarize_backtest_with_excess(
        "ZZ500_Barra_QP_Guard", res_500, bench_500, solve_seconds=t500_solve_s
    )
    bt_summaries["ZZ500_Barra_QP_Guard"]["optimizer_diagnostics"] = res_500.extras[
        "optimizer_diagnostics"
    ]
    results["ZZ500_Barra_QP_Guard"] = res_500
    attr_results["ZZ500_Barra_QP_Guard"] = attribute_stock_backtest_result(
        res_500, w_b_500, oos_panel, risk_store, bench_500
    )
    print(
        f"  [ZZ500] AnnEx={bt_summaries['ZZ500_Barra_QP_Guard']['annualized_active_return'] * 100:+.2f}% | "
        f"IR={bt_summaries['ZZ500_Barra_QP_Guard']['information_ratio']:.2f} ({t500_solve_s:.1f}s)",
        file=sys.stderr,
        flush=True,
    )

    audit_names = list(results)
    results["ZZ1000_T4_Stress_2x"] = res_t4_2x
    common_start = max(m["stat_start"] for m in bt_summaries.values())
    dates = oos_panel.dates
    comparison = {}
    for key, result in results.items():
        perf = calc_active_performance_metrics(
            result.returns, result.extras["benchmark_returns"], dates, stat_start=common_start
        )
        perf["annual_turnover"] = float(252.0 * np.mean(result.turnover[common_start:]))
        perf["cost_drag_ann"] = float(
            252.0 * np.mean(_compute_cost_drag_series(result)[common_start:])
        )
        comparison[key] = perf

    crisis_attr: dict[str, dict[str, Any]] = {}
    full_attr: dict[str, dict[str, Any]] = {}
    for k, att in attr_results.items():
        period = att.slice_period(str(dates[common_start]), str(dates[-1]))
        full_attr[k] = {
            "summary_cum": {
                "active_return": period["active_return_sum"],
                **{
                    field: period[field]
                    for field in (
                        "style_total",
                        "industry_total",
                        "country",
                        "transaction_cost",
                        "specific_alpha",
                        "trading_timing_gap",
                        "residual",
                    )
                },
                **{f"style_{style}": value for style, value in period["style_details"].items()},
            },
            "mean_active_style_exposure": period["mean_active_style_exposure"],
        }
        crisis_attr[k] = att.slice_period(max(period["start_date"], "2024-01-02"), "2024-02-29")

    audit_mat = np.column_stack(
        [results[k].extras["excess_returns"][common_start:] for k in audit_names]
    )
    audit_rep = run_overfitting_audit(
        audit_mat,
        trial_names=audit_names,
        selected="ZZ1000_T4_Barra_QP_Guard",
        n_splits=16,
        metric="sharpe",
        title="A 股中证 1000/500 指增组合样本外过拟合统计审计 (2022–2026)",
    )
    write_json_atomic(
        out_dir / "overfitting_audit.json", audit_rep.to_dict(include_series=True), indent=2
    )
    write_text_atomic(out_dir / "overfitting_audit.md", audit_rep.to_markdown())
    write_text_atomic(out_dir / "overfitting_audit.html", audit_rep.to_html())

    stage_b_summary = {
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
        "oos_date_range": [str(oos_panel.dates[0])[:10], str(oos_panel.dates[-1])[:10]],
        "oos_n_days": int(oos_panel.T),
        "bridge_audit": bridge_rep.to_dict(),
        "backtests": bt_summaries,
        "comparison": comparison,
        "comparison_date_range": [str(dates[common_start]), str(dates[-1])],
        "comparison_n_days": len(dates) - common_start,
        "full_attribution": full_attr,
        "crisis_2024_attribution": crisis_attr,
        "overfitting_audit": audit_rep.to_dict(include_series=False),
    }
    write_json_atomic(out_dir / "stage_b_summary.json", stage_b_summary, indent=2)
    _write_research_report(stage_a_summary, stage_b_summary, report_md)
    print(
        f"[Step B] 完成 ({stage_b_summary['elapsed_seconds']}s), 研报已写入 {report_md}",
        file=sys.stderr,
        flush=True,
    )
    return stage_b_summary


def _write_research_report(
    sa: dict[str, Any],
    sb: dict[str, Any],
    report_path: Path,
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    sel_manual = [f for f in sa["manual_factors"] if f.get("selected")]
    sel_sorted = sorted(sel_manual, key=lambda x: x["oos_idio_icir"], reverse=True)

    lines: list[str] = [
        "# A 股中证 1000 / 中证 500 指数增强全链路量化研究实证报告",
        "",
        f"> **样本区间**：Train `2016-01-06 ~ 2020-12-31` ｜ Valid `2021-01-04 ~ 2021-12-31` ｜ Lockbox OOS `{sb['oos_date_range'][0]} ~ {sb['oos_date_range'][1]}`（共 `{sb['oos_n_days']}` 个交易日）  ",
        "> **执行时钟与成本**：`SignalBridge (T_close)` → `barra (vwap_open_30m_adj)` 撮合，100 股整手、T+1 锁仓、停牌/涨跌停阻断、A 股真实非对称税费（买佣金万1 / 卖佣金万1+印花税万5+过户费0.1bps+滑点1tick）",
        "",
        "---",
        "",
        "## 1. S-Exp1：4 大逻辑因子族与 STGP 正交增量挖掘",
        "",
        f"- 手工构建候选池 **{sa['n_manual_candidates']}** 个因子（统一经 `baseUniMask -> trdMask -> dropNewStock(120) -> MAD(3) -> indNeut -> riskNeutMulti(SIZE,SIZENL,RESVOL,LIQUIDTY) -> zScore`），严格在 `<= 2021-12-31` 确定方向与去重（`max|ρ| < 0.60`），共入选 **{sa['n_manual_selected']}** 个手工因子。",
        f"- 多岛 STGP 在 `y_idio_5` 上共评估 **{sa['gp_summary'].get('total_unique_evaluated', 0)}** 棵独立表达式树，经正交 Spanning (`valid t >= 1.5`) 与相关性去重后新增 **{len(sa['gp_summary'].get('admitted', []))}** 个增量因子，最终入模特征池共 **{len(sa['final_feature_names'])}** 个因子。",
        "",
        "### 1.1 入选核心因子 Lockbox OOS 表现（Top 15 按特质 ICIR 排序）",
        "",
        "| 因子名称 | 逻辑族 | IS ICIR | OOS 总 RankIC | OOS 特质 RankIC | OOS 特质 ICIR | Top10% 日换手 | DSR (40 trials) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for f in sel_sorted[:15]:
        lines.append(
            f"| `{f['name']}` | `{f['family']}` | `{f['is_idio_icir']:+.3f}` | `{f['oos_total_ic']:+.4f}` | "
            f"`{f['oos_idio_ic']:+.4f}` | `{f['oos_idio_icir']:+.3f}` | `{f['oos_turnover']:.3f}` | `{f['oos_dsr'] * 100:.1f}%` |"
        )

    if sa["gp_summary"].get("admitted"):
        lines.extend(
            [
                "",
                "### 1.2 STGP 正交增量因子（Spanning Audit）",
                "",
                "| 因子 | 表达式 | Valid Span t | OOS 特质 IC | OOS 残差 IC | OOS Span t | DSR (vs GP Trials) |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for g in sa["gp_summary"]["admitted"]:
            lines.append(
                f"| `{g['name']}` | `{g['expression']}` | `{g['valid_span_t']:.2f}` | "
                f"`{g['oos_idio_ic']:+.4f}` | `{g['oos_span_resid_ic']:+.4f}` | `{g['oos_span_t']:.2f}` | `{g['oos_dsr_vs_gp_trials'] * 100:.1f}%` |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. S-Exp2：双标签 (`y_5` vs `y_idio_5`) 与 ML/DL 合成消融 (2022–2026 OOS)",
            "",
            "| 模型 | 标签 | OOS 总 RankIC | OOS 特质 RankIC | OOS 特质 ICIR | Top10% 日换手 | Top10% `SIZE` 暴露 | Top10% `RESVOL` 暴露 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for m_key, m in sa["model_metrics"].items():
        lbl = "y_5 (总收益)" if m_key.endswith("_total") else "y_idio_5 (特质)"
        se = m["top10_style_exposure"]
        lines.append(
            f"| `{m_key}` | {lbl} | `{m['total_ic']:+.4f}` | `{m['idio_ic']:+.4f}` | "
            f"`{m['idio_icir']:+.3f}` | `{m['top10_turnover']:.3f}` | `{se['SIZE']:+.3f}` | `{se['RESVOL']:+.3f}` |"
        )

    lines.extend(["", "### 2.1 OOS 模型预测截面 Rank 相关矩阵", ""])
    ckeys = list(sa["model_corr"].keys())
    lines.append("| 模型 | " + " | ".join(f"`{k}`" for k in ckeys) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in ckeys) + " |")
    for ki in ckeys:
        vals = " | ".join(f"`{sa['model_corr'][ki][kj]:.3f}`" for kj in ckeys)
        lines.append(f"| `{ki}` | {vals} |")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. S-Exp3：Barra CNE5 组合优化消融与实盘撮合表现 (2022–2026 OOS)",
            "",
            f"共同比较区间 {sb['comparison_date_range'][0]} 至 {sb['comparison_date_range'][1]}，共 {sb['comparison_n_days']} 个交易日。",
            "",
            "| 策略档位 | 年化收益 | 基准年化 | 年化主动收益 | 年化相对收益 | IR | 跟踪误差 | 相对净值最大回撤 | 加法最大回撤 | 年化换手 | 年化成本拖累 |",
            "| :--- |" + " :---: |" * 10,
        ]
    )

    def active_cells(metrics: dict[str, Any]) -> str:
        return (
            f"{metrics['annualized_active_return']:+.2%} | {metrics['annualized_relative_return']:+.2%} | "
            f"{metrics['information_ratio']:.2f} | {metrics['tracking_error']:.2%} | "
            f"{metrics['active_max_drawdown']:.2%} | {metrics['additive_max_drawdown']:.2%}"
        )

    for b_key, b in sb["comparison"].items():
        lines.append(
            f"| `{b_key}` | {b['annual_return']:+.2%} | {b['bench_annual_return']:+.2%} | "
            f"{active_cells(b)} | {b['annual_turnover']:.1f}x | {b['cost_drag_ann']:.2%} |"
        )

    lines.extend(["", "### 3.1 `ZZ1000_T4_Barra_QP_Guard` 分年度超额表现", ""])
    t4_yr = sb["comparison"]["ZZ1000_T4_Barra_QP_Guard"]["annual_breakdown"]
    lines.append(
        "| 年份 | 天数 | 组合收益 | 基准收益 | 年化主动收益 | 年化相对收益 | IR | 跟踪误差 | 相对净值最大回撤 | 加法最大回撤 |"
    )
    lines.append("|" + " :---: |" * 10)
    for yr, yv in sorted(t4_yr.items()):
        lines.append(
            f"| {yr} | {yv['n_active_days']} | {yv['total_return']:+.2%} | {yv['bench_total_return']:+.2%} | "
            f"{active_cells(yv)} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. S-Exp4：2024 微盘流动性危机 Barra 42 因子归因与过拟合审计",
            "",
            "### 4.1 `2024-01-02 ~ 2024-02-29` 微盘踩踏危机期归因拆解（加性累计口径）",
            "",
            "| 策略档位 | 区间主动收益 | 风格合计 | `SIZE` 贡献 | `SIZENL` 贡献 | `RESVOL` 贡献 | 行业合计 | 交易成本 | **纯特质 Alpha** |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for k, ca in sb["crisis_2024_attribution"].items():
        sd = ca["style_details"]
        lines.append(
            f"| `{k}` | `{ca['active_return_sum'] * 100:+.2f}%` | `{ca['style_total'] * 100:+.2f}%` | "
            f"`{sd.get('SIZE', 0.0) * 100:+.2f}%` | `{sd.get('SIZENL', 0.0) * 100:+.2f}%` | "
            f"`{sd.get('RESVOL', 0.0) * 100:+.2f}%` | `{ca['industry_total'] * 100:+.2f}%` | "
            f"`-{ca['transaction_cost'] * 100:.2f}%` | **`{ca['specific_alpha'] * 100:+.2f}%`** |"
        )

    lines.extend(
        [
            "",
            "### 4.2 全周期 OOS (2022–2026) Barra 归因与多重检验 DSR/PBO",
            "",
            "| 策略档位 | 累计主动收益 | 风格合计 | 行业合计 | 国家因子 | 交易成本 | **纯特质 Alpha** |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for k, fa in sb["full_attribution"].items():
        sc = fa["summary_cum"]
        lines.append(
            f"| `{k}` | `{sc['active_return'] * 100:+.2f}%` | `{sc['style_total'] * 100:+.2f}%` | "
            f"`{sc['industry_total'] * 100:+.2f}%` | `{sc['country'] * 100:+.2f}%` | "
            f"`-{sc['transaction_cost'] * 100:.2f}%` | **`{sc['specific_alpha'] * 100:+.2f}%`** |"
        )

    oa = sb["overfitting_audit"]
    dsr_d = oa["dsr"]
    cscv_d = oa.get("cscv") or {}
    lines.extend(
        [
            "",
            f"- **多重检验审计 (`ZZ1000_T4_Barra_QP_Guard`)**：有效独立试验数 $N_{{\\text{{eff}}}} = {dsr_d['effective_trials']:.2f}$，"
            f"年化超额 Sharpe `{dsr_d['sr_annualized']:.3f}`，DSR = **`{dsr_d['dsr'] * 100:.2f}%`**"
            + (
                f"，CSCV PBO = **`{cscv_d.get('pbo', 0.0) * 100:.2f}%`**（$S={cscv_d.get('n_splits', 16)}$）。"
                if cscv_d
                else "。"
            ),
        ]
    )

    write_text_atomic(report_path, "\n".join(lines) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="运行 Phase 1 A 股中证 1000/500 指增全链路实证研究套件 (S-Exp1 ~ S-Exp4)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="实验产物输出目录",
    )
    parser.add_argument(
        "--report-md",
        type=Path,
        default=DEFAULT_REPORT_MD,
        help="输出实证研究报告 Markdown 路径",
    )
    parser.add_argument(
        "--step",
        choices=["all", "a1", "a2", "b"],
        default="all",
        help="分步 Checkpoint 执行 (a1=S-Exp1, a2=S-Exp2, b=S-Exp3+4)",
    )
    parser.add_argument("--reuse-pool", action="store_true", help="复用已有 alpha_pool_eval.json")
    parser.add_argument("--skip-gp", action="store_true", help="跳过 STGP 挖掘")
    parser.add_argument("--skip-dl", action="store_true", help="跳过 PyTorch DL 训练")
    parser.add_argument("--device", type=str, default="auto", help="DL 设备 (auto | cuda | cpu)")
    return parser


def run_stocks_research_suite(
    *,
    root: Path | None = None,
    out_dir: Path = DEFAULT_OUT_DIR,
    report_md: Path = DEFAULT_REPORT_MD,
    step: str = "all",
    reuse_pool: bool = False,
    skip_gp: bool = False,
    skip_dl: bool = False,
    device: str = "auto",
) -> dict[str, Any]:
    """按检查点顺序运行，返回本次各步骤的摘要。"""
    if step not in ("all", "a1", "a2", "b"):
        raise ValueError(f"未知股票研究步骤 {step!r}")
    root = (root or Path.cwd()).resolve()
    out_dir = root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    if step in ("all", "a1"):
        results["a1"] = run_stage_a1(out_dir, root=root, reuse_pool=reuse_pool, skip_gp=skip_gp)
    if step in ("all", "a2"):
        results["a2"] = run_stage_a2(out_dir, root=root, skip_dl=skip_dl, device=device)
    if step in ("all", "b"):
        results["b"] = run_stage_b(out_dir, root=root, report_md=root / report_md)
    return results


def run_stocks_suite_cli(argv: list[str] | None = None, *, root: Path | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_stocks_research_suite(root=root, **vars(args))
    return 0
