#!/usr/bin/env python3
"""A 股 4 大逻辑因子族静态探针校验、样本内去重筛选与入库注册脚本
(scripts/register_stocks_alpha_pool.py)。

严格遵循防前视隔离契约：
- 仅在 Train+Valid (`<= 2021-12-31`) 上计算 `y_idio_5` 方向 (`sign`)、|ICIR| 排序与两两截面相关去重；
- 在 Lockbox OOS (`2022-01-01 ~ 2026-11-06`) 上只读统计特质 RankIC / 总 RankIC / 换手率与 DSR；
- 将通过筛选的低相关因子池以 `status='accepted'` 注册至 `data/registry/factors.sqlite`。
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import factorlib_core
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from factorlib.core.overfitting_audit import compute_dsr  # noqa: E402
from factorlib.core.panel import Panel  # noqa: E402
from factorlib.core.probe import (  # noqa: E402
    FactorDefinition,
    evaluate_factor_definition,
    parse_postprocess_pipeline,
    probe_factor,
)
from factorlib.core.registry import FactorMetricsRecord, FactorRecord, FactorRegistry  # noqa: E402
from factorlib.markets.profile import PanelSpec  # noqa: E402
from factorlib.markets.stocks.profile import StocksProfile  # noqa: E402


@dataclass
class EvaluatedAlphaCandidate:
    name: str
    family: str
    rationale: str
    expression: str
    canon_expr: str
    canon_hash: str
    n_nodes: int
    depth: int
    sign: int
    matrix: np.ndarray | None  # 仅在 keep_selected_matrices=True 时为入选因子保留 (T, N)
    train_idio_ic: float
    train_idio_icir: float
    valid_idio_ic: float
    valid_idio_icir: float
    is_idio_icir: float
    oos_total_ic: float
    oos_total_icir: float
    oos_idio_ic: float
    oos_idio_icir: float
    oos_ic_win_rate: float
    oos_turnover: float
    oos_coverage: float
    oos_daily_ic: np.ndarray
    oos_dsr: float
    selected: bool = False
    drop_reason: str = ""
    max_corr_with_pool: float = 0.0

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "family": self.family,
            "rationale": self.rationale,
            "expression": self.expression,
            "canon_expr": self.canon_expr,
            "sign": int(self.sign),
            "n_nodes": int(self.n_nodes),
            "depth": int(self.depth),
            "train_idio_ic": float(self.train_idio_ic),
            "train_idio_icir": float(self.train_idio_icir),
            "valid_idio_ic": float(self.valid_idio_ic),
            "valid_idio_icir": float(self.valid_idio_icir),
            "is_idio_icir": float(self.is_idio_icir),
            "oos_total_ic": float(self.oos_total_ic),
            "oos_total_icir": float(self.oos_total_icir),
            "oos_idio_ic": float(self.oos_idio_ic),
            "oos_idio_icir": float(self.oos_idio_icir),
            "oos_ic_win_rate": float(self.oos_ic_win_rate),
            "oos_turnover": float(self.oos_turnover),
            "oos_coverage": float(self.oos_coverage),
            "oos_dsr": float(self.oos_dsr),
            "selected": bool(self.selected),
            "drop_reason": self.drop_reason,
            "max_corr_with_pool": float(self.max_corr_with_pool),
        }


def _date_slice_indices(dates: np.ndarray, start_iso: str, end_iso: str) -> np.ndarray:
    d_strs = [str(d)[:10] for d in dates]
    return np.array([i for i, d in enumerate(d_strs) if start_iso <= d <= end_iso], dtype=np.int64)


def _eval_ic_slice(
    mat: np.ndarray,
    label_mat: np.ndarray,
    mask_mat: np.ndarray,
    rows: np.ndarray,
    *,
    horizon: int = 5,
    min_names: int = 20,
) -> dict[str, Any]:
    if rows.size == 0:
        return {"ic_mean": 0.0, "ic_std": 0.0, "ic_ir": 0.0, "ic_win_rate": 0.0, "daily_ic": []}
    f_sub = np.asfortranarray(mat[rows, :], dtype=np.float64)
    l_sub = np.asfortranarray(label_mat[rows, :], dtype=np.float64)
    m_sub = np.asfortranarray(mask_mat[rows, :], dtype=bool)
    return factorlib_core.calc_ic(
        f_sub,
        l_sub,
        m_sub,
        min_names=min_names,
        rank=True,
        horizon=max(1, int(horizon)),
    )


def evaluate_and_select_alpha_pool(
    panel: Panel,
    cfg_path: Path,
    *,
    train_end: str = "2020-12-31",
    valid_start: str = "2021-01-01",
    valid_end: str = "2021-12-31",
    oos_start: str = "2022-01-01",
    oos_end: str = "2026-12-31",
    max_corr: float = 0.60,
    min_valid_icir: float = 0.15,
    min_train_icir: float = 0.15,
    require_sign_consistency: bool = True,
    probe_only: bool = False,
    keep_selected_matrices: bool = False,
) -> tuple[list[EvaluatedAlphaCandidate], list[dict[str, Any]]]:
    """对 YAML 因子库执行探针校验、严格样本内方向确认、去重筛选与只读 OOS 评估。"""
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    default_pp_str = str(raw_cfg.get("default_postprocess") or "standard")
    target_lbl = str(raw_cfg.get("target_label") or "y_idio_5")
    factors_spec: list[dict[str, Any]] = list(raw_cfg.get("factors") or [])
    pp_steps = parse_postprocess_pipeline(default_pp_str)

    probe_reports: list[dict[str, Any]] = []
    engine = panel.to_rust_engine(cache_mb=256)
    profile = StocksProfile()

    if probe_only:
        for item in factors_spec:
            defn = FactorDefinition(
                name=str(item["name"]),
                factor_type="expression",
                expression=str(item["expression"]),
                postprocess=pp_steps,
                description=str(item.get("rationale") or ""),
                market="stocks",
            )
            rep = probe_factor(defn, panel=panel)
            rep["family"] = str(item.get("family") or "")
            probe_reports.append(rep)
        return [], probe_reports

    y_total = np.asarray(panel.get_label("y_5"), dtype=np.float64)
    y_idio = np.asarray(panel.get_label(target_lbl), dtype=np.float64)

    train_rows = _date_slice_indices(panel.dates, "2010-01-01", train_end)
    valid_rows = _date_slice_indices(panel.dates, valid_start, valid_end)
    is_rows = _date_slice_indices(panel.dates, "2010-01-01", valid_end)
    oos_rows = _date_slice_indices(panel.dates, oos_start, oos_end)

    candidates: list[EvaluatedAlphaCandidate] = []
    # 仅暂存通过 IS 门槛因子的 is_rows (float32) 矩阵用于相关去重，控制内存峰值
    is_mats_cache: dict[str, np.ndarray] = {}
    n_trials = max(1, len(factors_spec))

    for idx_f, item in enumerate(factors_spec, start=1):
        name = str(item["name"])
        family = str(item.get("family") or "")
        rationale = str(item.get("rationale") or "")
        expr = str(item["expression"])

        defn = FactorDefinition(
            name=name,
            factor_type="expression",
            expression=expr,
            postprocess=pp_steps,
            description=rationale,
            market="stocks",
        )
        mat, rep = evaluate_factor_definition(defn, panel, engine=engine, profile=profile)
        engine.clear_cache()
        rep["family"] = family
        probe_reports.append(rep)

        canon_info = factorlib_core.parse_and_canonicalize(expr)
        canon_expr = str(canon_info["canon_expr"])
        canon_hash = str(canon_info["canon_hash"])
        n_nodes = int(canon_info["n_nodes"])
        depth = int(canon_info["depth"])

        # 严格在 Train+Valid 上确定单因子方向 sign，禁止使用 OOS 数据定方向
        tr_stats = _eval_ic_slice(mat, y_idio, panel.mask, train_rows)
        va_stats = _eval_ic_slice(mat, y_idio, panel.mask, valid_rows)
        is_stats = _eval_ic_slice(mat, y_idio, panel.mask, is_rows)

        tr_icir_raw = float(tr_stats.get("ic_ir", 0.0))
        va_icir_raw = float(va_stats.get("ic_ir", 0.0))
        is_icir_raw = float(is_stats.get("ic_ir", 0.0))

        sign = 1 if tr_icir_raw >= 0.0 else -1
        directed = np.asfortranarray(mat * float(sign), dtype=np.float64)
        del mat

        tr_ic = float(tr_stats.get("ic_mean", 0.0)) * sign
        tr_icir = tr_icir_raw * sign
        va_ic = float(va_stats.get("ic_mean", 0.0)) * sign
        va_icir = va_icir_raw * sign
        is_icir = is_icir_raw * sign

        # Lockbox OOS 只读评估
        oos_idio_res = _eval_ic_slice(directed, y_idio, panel.mask, oos_rows)
        oos_tot_res = _eval_ic_slice(directed, y_total, panel.mask, oos_rows)

        oos_f = np.asfortranarray(directed[oos_rows, :], dtype=np.float64)
        oos_m = np.asfortranarray(panel.mask[oos_rows, :], dtype=bool)
        to_res = factorlib_core.calc_top_quantile_turnover(
            oos_f, oos_m, n_quantiles=10, min_names=20, sign=1
        )
        oos_turnover = float(to_res.get("turnover", 0.0))

        valid_oos_cnt = int(np.sum(np.isfinite(oos_f) & oos_m))
        pool_oos_cnt = max(1, int(np.sum(oos_m)))
        oos_cov = float(valid_oos_cnt) / float(pool_oos_cnt)
        del oos_f, oos_m

        daily_ic_arr = np.asarray(oos_idio_res.get("daily_ic", []), dtype=np.float64)
        dsr_res = compute_dsr(daily_ic_arr, n_trials=n_trials, annualization_factor=252.0)

        passes_is = (
            tr_icir >= min_train_icir
            and va_icir >= min_valid_icir
            and (not require_sign_consistency or va_icir > 0.0)
        )
        if passes_is:
            is_mats_cache[name] = np.asarray(directed[is_rows, :], dtype=np.float32)

        print(
            f"  [{idx_f:02d}/{len(factors_spec)}] {name:<30} "
            f"TR_ICIR={tr_icir:+.3f} VA_ICIR={va_icir:+.3f} OOS_IdioIC={float(oos_idio_res.get('ic_mean', 0.0)):+.4f}",
            flush=True,
        )
        del directed
        if idx_f % 8 == 0:
            gc.collect()

        candidates.append(
            EvaluatedAlphaCandidate(
                name=name,
                family=family,
                rationale=rationale,
                expression=expr,
                canon_expr=canon_expr,
                canon_hash=canon_hash,
                n_nodes=n_nodes,
                depth=depth,
                sign=sign,
                matrix=None,
                train_idio_ic=tr_ic,
                train_idio_icir=tr_icir,
                valid_idio_ic=va_ic,
                valid_idio_icir=va_icir,
                is_idio_icir=is_icir,
                oos_total_ic=float(oos_tot_res.get("ic_mean", 0.0)),
                oos_total_icir=float(oos_tot_res.get("ic_ir", 0.0)),
                oos_idio_ic=float(oos_idio_res.get("ic_mean", 0.0)),
                oos_idio_icir=float(oos_idio_res.get("ic_ir", 0.0)),
                oos_ic_win_rate=float(oos_idio_res.get("ic_win_rate", 0.0)),
                oos_turnover=oos_turnover,
                oos_coverage=oos_cov,
                oos_daily_ic=daily_ic_arr,
                oos_dsr=float(dsr_res.dsr),
            )
        )

    # 严格按样本内 (<= 2021-12-31) 的 Valid/IS 表现排序并做贪婪相关去重
    ranked = sorted(candidates, key=lambda c: c.is_idio_icir, reverse=True)
    selected_mats_is: list[np.ndarray] = []
    is_mask = np.asfortranarray(panel.mask[is_rows, :], dtype=bool)

    for cand in ranked:
        if cand.train_idio_icir < min_train_icir:
            cand.drop_reason = f"train_icir<{min_train_icir:.2f} ({cand.train_idio_icir:.3f})"
            continue
        if require_sign_consistency and cand.valid_idio_icir <= 0.0:
            cand.drop_reason = f"valid_sign_flip ({cand.valid_idio_icir:.3f})"
            continue
        if cand.valid_idio_icir < min_valid_icir:
            cand.drop_reason = f"valid_icir<{min_valid_icir:.2f} ({cand.valid_idio_icir:.3f})"
            continue

        cand_is = np.asfortranarray(is_mats_cache[cand.name], dtype=np.float64)
        max_rho = 0.0
        for sel_m in selected_mats_is:
            rho = abs(
                float(
                    factorlib_core.calc_pairwise_correlation(
                        cand_is, sel_m, is_mask, min_names=20, rank=True
                    )
                )
            )
            if math.isfinite(rho) and rho > max_rho:
                max_rho = rho
        cand.max_corr_with_pool = max_rho

        if max_rho >= max_corr:
            cand.drop_reason = f"corr>={max_corr:.2f} ({max_rho:.3f})"
            continue

        cand.selected = True
        cand.drop_reason = "selected"
        selected_mats_is.append(cand_is)

    is_mats_cache.clear()
    selected_mats_is.clear()
    gc.collect()

    if keep_selected_matrices:
        for cand in candidates:
            if not cand.selected:
                continue
            defn = FactorDefinition(
                name=cand.name,
                factor_type="expression",
                expression=cand.expression,
                postprocess=pp_steps,
                description=cand.rationale,
                market="stocks",
            )
            mat, _ = evaluate_factor_definition(defn, panel, engine=engine, profile=profile)
            engine.clear_cache()
            cand.matrix = np.asarray(mat * float(cand.sign), dtype=np.float32)
            del mat
        gc.collect()

    return candidates, probe_reports


def register_candidates_to_sqlite(
    candidates: list[EvaluatedAlphaCandidate],
    *,
    db_path: Path,
    default_postprocess: str,
    run_id: str = "alpha_library_v1",
) -> int:
    """将筛选入选因子（status='accepted'）幂等注册到 SQLite 因子库。"""
    registry = FactorRegistry(db_path=db_path)
    pp_list = [step.to_dict() for step in parse_postprocess_pipeline(default_postprocess)]
    count = 0

    for cand in candidates:
        if not cand.selected:
            continue
        defn_dict = {
            "name": cand.name,
            "factor_type": "expression",
            "expression": cand.expression,
            "postprocess": pp_list,
            "description": f"[{cand.family}] {cand.rationale}",
            "market": "stocks",
        }
        rec = FactorRecord(
            market="stocks",
            canon_expr=cand.canon_expr,
            canon_hash=cand.canon_hash,
            mode="cs",
            sign=int(cand.sign),
            n_nodes=cand.n_nodes,
            depth=cand.depth,
            source="manual",
            source_run=run_id,
            data_version="rq",
            status="accepted",
            name=cand.name,
            factor_type="expression",
            definition_json=json.dumps(defn_dict, ensure_ascii=False),
            metrics=[
                FactorMetricsRecord(
                    factor_id=0,
                    split="train",
                    horizon=5,
                    ic_mean=cand.train_idio_ic,
                    ic_std=0.0,
                    ic_ir=cand.train_idio_icir,
                    ic_t=0.0,
                    ic_win_rate=0.5,
                    coverage=cand.oos_coverage,
                    turnover=cand.oos_turnover,
                    ls_sharpe=0.0,
                    ls_annual_ret=0.0,
                    ls_max_dd=0.0,
                ),
                FactorMetricsRecord(
                    factor_id=0,
                    split="valid",
                    horizon=5,
                    ic_mean=cand.valid_idio_ic,
                    ic_std=0.0,
                    ic_ir=cand.valid_idio_icir,
                    ic_t=0.0,
                    ic_win_rate=0.5,
                    coverage=cand.oos_coverage,
                    turnover=cand.oos_turnover,
                    ls_sharpe=0.0,
                    ls_annual_ret=0.0,
                    ls_max_dd=0.0,
                ),
                FactorMetricsRecord(
                    factor_id=0,
                    split="test",
                    horizon=5,
                    ic_mean=cand.oos_idio_ic,
                    ic_std=0.0,
                    ic_ir=cand.oos_idio_icir,
                    ic_t=0.0,
                    ic_win_rate=cand.oos_ic_win_rate,
                    coverage=cand.oos_coverage,
                    turnover=cand.oos_turnover,
                    ls_sharpe=0.0,
                    ls_annual_ret=0.0,
                    ls_max_dd=0.0,
                ),
            ],
        )
        registry.register_factor(rec, run_id=run_id, upsert=True)
        count += 1
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="A 股 4 大逻辑因子族探针检查、样本内相关性去重与入库注册工具",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/stocks/alpha_library_v1.yaml",
        help="因子库 YAML 配置路径",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=ROOT / "data/registry/factors.sqlite",
        help="SQLite 因子库路径",
    )
    parser.add_argument("--max-corr", type=float, default=0.60, help="样本内截面 Rank 相关去重上限")
    parser.add_argument("--min-train-icir", type=float, default=0.15, help="训练集最小特质 ICIR")
    parser.add_argument("--min-valid-icir", type=float, default=0.15, help="验证集最小特质 ICIR")
    parser.add_argument("--probe-only", action="store_true", help="仅运行探针静检，不求值入库")
    parser.add_argument("--no-register", action="store_true", help="仅评估筛选，不写入 SQLite")
    parser.add_argument("--out-json", type=Path, default=None, help="导出评估结果 JSON 路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg_path = args.config if args.config.is_absolute() else (ROOT / args.config)
    db_path = args.db if args.db.is_absolute() else (ROOT / args.db)

    profile = StocksProfile(root=ROOT)
    panel = profile.load_panel(PanelSpec(version="rq"))

    candidates, probe_reports = evaluate_and_select_alpha_pool(
        panel,
        cfg_path,
        max_corr=args.max_corr,
        min_valid_icir=args.min_valid_icir,
        min_train_icir=args.min_train_icir,
        probe_only=bool(args.probe_only),
    )

    if args.probe_only:
        failed = [r for r in probe_reports if r.get("status") != "ok"]
        print(f"Probe checked {len(probe_reports)} factors, failed={len(failed)}")
        for r in failed:
            print("  FAIL:", r.get("name"), r.get("errors"))
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(probe_reports, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return 0 if not failed else 1

    sel = [c for c in candidates if c.selected]
    print(
        f"Evaluated {len(candidates)} manual factors -> selected {len(sel)} (max|rho|<{args.max_corr})"
    )
    for c in sorted(sel, key=lambda x: x.oos_idio_icir, reverse=True):
        print(
            f"  [SELECTED] {c.name:<30} ({c.family:<21}) | "
            f"IS_ICIR={c.is_idio_icir:.3f} | OOS_IdioIC={c.oos_idio_ic:.4f} (ICIR={c.oos_idio_icir:.3f}) | "
            f"OOS_TotIC={c.oos_total_ic:.4f} | TO={c.oos_turnover:.3f} | DSR={c.oos_dsr * 100:.1f}%"
        )

    if not args.no_register:
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        n_reg = register_candidates_to_sqlite(
            candidates,
            db_path=db_path,
            default_postprocess=str(raw_cfg.get("default_postprocess") or "standard"),
        )
        print(f"Registered/updated {n_reg} factors into {db_path}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "total_candidates": len(candidates),
            "selected_count": len(sel),
            "factors": [c.to_summary_dict() for c in candidates],
        }
        args.out_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
