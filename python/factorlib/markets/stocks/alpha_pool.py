"""A 股因子探针、样本内去重、注册与离线对账夹具。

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
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import factorlib_core
import numpy as np
import yaml

from factorlib.core.overfitting_audit import compute_dsr
from factorlib.core.panel import Panel
from factorlib.core.probe import (
    FactorDefinition,
    evaluate_factor_definition,
    parse_postprocess_pipeline,
    probe_factor,
)
from factorlib.core.registry import FactorMetricsRecord, FactorRecord, FactorRegistry
from factorlib.markets.profile import PanelSpec
from factorlib.markets.stocks.profile import StocksProfile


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
    horizon: int = 5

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
    root: Path | None = None,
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
    root = root or Path.cwd()
    cfg_path = root / cfg_path
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    default_pp_str = str(raw_cfg.get("default_postprocess") or "standard")
    target_lbl = str(raw_cfg.get("target_label") or "y_idio_5")
    factors_spec: list[dict[str, Any]] = list(raw_cfg.get("factors") or [])
    if len({str(spec["name"]) for spec in factors_spec}) != len(factors_spec):
        raise ValueError("因子名称重复，无法按名称缓存样本内矩阵")
    pp_steps = parse_postprocess_pipeline(default_pp_str)

    probe_reports: list[dict[str, Any]] = []
    profile = StocksProfile(root=root)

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

    if not train_end < valid_start <= valid_end < oos_start <= oos_end:
        raise ValueError("训练、验证与样本外日期区间必须按顺序且不重叠")
    engine = panel.to_rust_engine(cache_mb=256)
    y_idio = np.asarray(panel.get_label(target_lbl), dtype=np.float64)

    train_rows = _date_slice_indices(panel.dates, "2010-01-01", train_end)
    valid_rows = _date_slice_indices(panel.dates, valid_start, valid_end)
    is_rows = _date_slice_indices(panel.dates, "2010-01-01", valid_end)
    oos_rows = _date_slice_indices(panel.dates, oos_start, oos_end)

    # T+1 开始计收益，T+h+1 才成熟。边界外的价格不得参与方向或准入判断。
    horizon = int(target_lbl.rsplit("_", 1)[-1])
    if horizon <= 0:
        raise ValueError("标签期限必须为正数")
    y_total = np.asarray(panel.get_label(f"y_{horizon}"), dtype=np.float64)
    train_rows = train_rows[: -(horizon + 1)]
    valid_rows = valid_rows[: -(horizon + 1)]
    is_rows = is_rows[: -(horizon + 1)]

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
        tr_stats = _eval_ic_slice(mat, y_idio, panel.mask, train_rows, horizon=horizon)
        va_stats = _eval_ic_slice(mat, y_idio, panel.mask, valid_rows, horizon=horizon)
        is_stats = _eval_ic_slice(mat, y_idio, panel.mask, is_rows, horizon=horizon)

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
        oos_idio_res = _eval_ic_slice(directed, y_idio, panel.mask, oos_rows, horizon=horizon)
        oos_tot_res = _eval_ic_slice(directed, y_total, panel.mask, oos_rows, horizon=horizon)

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
            file=sys.stderr,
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
                horizon=horizon,
            )
        )

    # 严格按样本内 (<= 2021-12-31) 的 Valid/IS 表现排序并做贪婪相关去重
    ranked = sorted(
        candidates,
        key=lambda c: c.is_idio_icir if math.isfinite(c.is_idio_icir) else -math.inf,
        reverse=True,
    )
    selected_mats_is: list[np.ndarray] = []
    is_mask = np.asfortranarray(panel.mask[is_rows, :], dtype=bool)

    for cand in ranked:
        if not all(
            math.isfinite(x)
            for x in (cand.train_idio_icir, cand.valid_idio_icir, cand.is_idio_icir)
        ):
            cand.drop_reason = "non_finite_icir"
            continue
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
                    horizon=cand.horizon,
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
                    horizon=cand.horizon,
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
                    horizon=cand.horizon,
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
        default=Path("configs/stocks/alpha_library_v1.yaml"),
        help="因子库 YAML 配置路径",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/registry/factors.sqlite"),
        help="SQLite 因子库路径",
    )
    parser.add_argument("--max-corr", type=float, default=0.60, help="样本内截面 Rank 相关去重上限")
    parser.add_argument("--min-train-icir", type=float, default=0.15, help="训练集最小特质 ICIR")
    parser.add_argument("--min-valid-icir", type=float, default=0.15, help="验证集最小特质 ICIR")
    parser.add_argument("--probe-only", action="store_true", help="仅运行探针静检，不求值入库")
    parser.add_argument("--no-register", action="store_true", help="仅评估筛选，不写入 SQLite")
    parser.add_argument("--out-json", type=Path, default=None, help="导出评估结果 JSON 路径")
    return parser


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory) / path.name
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)


def run_register_alpha_pool(argv: Sequence[str] | None = None, *, root: Path | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = (root or Path.cwd()).resolve()
    cfg_path = root / args.config
    db_path = root / args.db
    if args.out_json is not None:
        args.out_json = root / args.out_json

    profile = StocksProfile(root=root)
    panel = profile.load_panel(PanelSpec(version="rq"))

    candidates, probe_reports = evaluate_and_select_alpha_pool(
        panel,
        cfg_path,
        root=root,
        max_corr=args.max_corr,
        min_valid_icir=args.min_valid_icir,
        min_train_icir=args.min_train_icir,
        probe_only=bool(args.probe_only),
    )

    if args.probe_only:
        failed = [r for r in probe_reports if r.get("status") != "ok"]
        print(f"Probe checked {len(probe_reports)} factors, failed={len(failed)}", file=sys.stderr)
        for r in failed:
            print("  FAIL:", r.get("name"), r.get("errors"), file=sys.stderr)
        if args.out_json is not None:
            _write_json(args.out_json, probe_reports)
        return 0 if not failed else 1

    sel = [c for c in candidates if c.selected]
    print(
        f"Evaluated {len(candidates)} manual factors -> selected {len(sel)} (max|rho|<{args.max_corr})",
        file=sys.stderr,
    )
    for c in sorted(sel, key=lambda x: x.oos_idio_icir, reverse=True):
        print(
            f"  [SELECTED] {c.name:<30} ({c.family:<21}) | "
            f"IS_ICIR={c.is_idio_icir:.3f} | OOS_IdioIC={c.oos_idio_ic:.4f} (ICIR={c.oos_idio_icir:.3f}) | "
            f"OOS_TotIC={c.oos_total_ic:.4f} | TO={c.oos_turnover:.3f} | DSR={c.oos_dsr * 100:.1f}%",
            file=sys.stderr,
        )

    if not args.no_register:
        raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        n_reg = register_candidates_to_sqlite(
            candidates,
            db_path=db_path,
            default_postprocess=str(raw_cfg.get("default_postprocess") or "standard"),
        )
        print(f"Registered/updated {n_reg} factors into {db_path}", file=sys.stderr)

    if args.out_json is not None:
        payload = {
            "total_candidates": len(candidates),
            "selected_count": len(sel),
            "factors": [c.to_summary_dict() for c in candidates],
        }
        _write_json(args.out_json, payload)

    return 0


# FactorLab 线上 Volume_Price_2_H5_2 (bt_bb3a04da6b20456ab444dcb7e5450949) 权威回测快照 (用于远端 503 离线回退)
OFFLINE_FACTORLAB_SUMMARY: dict[str, Any] = {
    "run_id": "bt_bb3a04da6b20456ab444dcb7e5450949",
    "factor_version_id": "fv_f20a12c06ce14ddc9442b025eb1ac241",
    "metrics": {
        "ic": 0.026498926788376665,
        "icIR": 0.2729103541388729,
        "icWR": 0.6155606407322655,
        "5dic": 0.03318357687537172,
        "5dicIR": 0.3484082996835071,
        "5dicWR": 0.635946813388354,
        "rankic": 0.04310053527470243,
        "rankicIR": 0.40185604794226404,
        "rankicWR": 0.6796338672768879,
        "percic": 0.03526514461197284,
        "percicIR": 0.3691925083255501,
        "percicWR": 0.6672768878718536,
        "long_short": 0.002363537363504312,
        "long_shortIR": 0.2956032237148618,
        "coverage": 0.9764628670537125,
        "days": 2185,
    },
    "tables": [
        {
            "id": "group_metrics",
            "rows": [
                ["G1", "-0.22%", "-99.44%"],
                ["G2", "-0.10%", "-91.08%"],
                ["G3", "-0.06%", "-78.87%"],
                ["G4", "-0.03%", "-63.52%"],
                ["G5", "-0.02%", "-45.60%"],
                ["G6", "-0.00%", "-29.44%"],
                ["G7", "0.01%", "-7.82%"],
                ["G8", "0.01%", "-0.48%"],
                ["G9", "0.01%", "10.02%"],
                ["G10", "0.02%", "16.84%"],
            ],
        },
        {
            "id": "horizon_metrics",
            "rows": [
                ["1日", "0.0265", "0.2729", "0.0431", "0.4019", "0.0353", "0.3692", "97.65%"],
                ["2日", "0.0274", "0.2825", "0.0535", "0.4960", "0.0434", "0.4564", "97.64%"],
                ["5日", "0.0332", "0.3484", "0.0659", "0.6189", "0.0528", "0.5651", "97.64%"],
                ["10日", "0.0404", "0.4296", "0.0764", "0.7324", "0.0611", "0.6662", "97.63%"],
            ],
        },
        {
            "id": "yearly_metrics",
            "rows": [
                [
                    "2016",
                    "0.0184",
                    "0.1592",
                    "0.0349",
                    "0.3172",
                    "0.0302",
                    "0.2273",
                    "0.0241",
                    "0.1963",
                    "98.14%",
                    "244",
                ],
                [
                    "2017",
                    "0.0323",
                    "0.2960",
                    "0.0595",
                    "0.5485",
                    "0.0428",
                    "0.3680",
                    "0.0358",
                    "0.3537",
                    "95.69%",
                    "244",
                ],
                [
                    "2018",
                    "0.0235",
                    "0.2099",
                    "0.0281",
                    "0.2779",
                    "0.0321",
                    "0.2495",
                    "0.0252",
                    "0.2185",
                    "98.61%",
                    "243",
                ],
                [
                    "2019",
                    "0.0314",
                    "0.3457",
                    "0.0402",
                    "0.4180",
                    "0.0465",
                    "0.4465",
                    "0.0379",
                    "0.4081",
                    "98.54%",
                    "244",
                ],
                [
                    "2020",
                    "0.0278",
                    "0.2783",
                    "0.0321",
                    "0.3510",
                    "0.0466",
                    "0.4338",
                    "0.0388",
                    "0.4097",
                    "96.80%",
                    "243",
                ],
                [
                    "2021",
                    "0.0260",
                    "0.3023",
                    "0.0242",
                    "0.2972",
                    "0.0478",
                    "0.5242",
                    "0.0402",
                    "0.4900",
                    "96.20%",
                    "243",
                ],
                [
                    "2022",
                    "0.0293",
                    "0.3971",
                    "0.0303",
                    "0.3869",
                    "0.0504",
                    "0.6250",
                    "0.0413",
                    "0.5666",
                    "97.33%",
                    "242",
                ],
                [
                    "2023",
                    "0.0265",
                    "0.3885",
                    "0.0258",
                    "0.3404",
                    "0.0502",
                    "0.7417",
                    "0.0409",
                    "0.7185",
                    "98.18%",
                    "242",
                ],
                [
                    "2024",
                    "0.0231",
                    "0.2170",
                    "0.0229",
                    "0.2225",
                    "0.0413",
                    "0.3511",
                    "0.0332",
                    "0.3236",
                    "99.36%",
                    "240",
                ],
                [
                    "全周期",
                    "0.0265",
                    "0.2729",
                    "0.0332",
                    "0.3484",
                    "0.0431",
                    "0.4019",
                    "0.0353",
                    "0.3692",
                    "97.65%",
                    "2185",
                ],
            ],
        },
        {
            "id": "long_excess_metrics",
            "rows": [
                [
                    "2016",
                    "20160104",
                    "20161230",
                    "2.4295",
                    "11.17%",
                    "4.60%",
                    "14.30%",
                    "242",
                    "0.50%",
                    "1.94%",
                    "20160504",
                    "20160617",
                ],
                [
                    "2017",
                    "20170103",
                    "20171229",
                    "-2.1087",
                    "-11.81%",
                    "5.60%",
                    "11.65%",
                    "280",
                    "6.64%",
                    "14.91%",
                    "20170317",
                    "20171120",
                ],
                [
                    "2018",
                    "20180102",
                    "20181228",
                    "0.8337",
                    "6.01%",
                    "7.21%",
                    "12.47%",
                    "313",
                    "1.37%",
                    "6.34%",
                    "20180102",
                    "20180205",
                ],
                [
                    "2019",
                    "20190102",
                    "20191231",
                    "-0.9819",
                    "-4.76%",
                    "4.84%",
                    "11.82%",
                    "335",
                    "2.96%",
                    "5.22%",
                    "20190104",
                    "20191115",
                ],
                [
                    "2020",
                    "20200102",
                    "20201231",
                    "-0.8469",
                    "-5.42%",
                    "6.40%",
                    "12.41%",
                    "346",
                    "2.09%",
                    "10.91%",
                    "20200904",
                    "20201231",
                ],
                [
                    "2021",
                    "20210104",
                    "20211231",
                    "0.9344",
                    "10.89%",
                    "11.65%",
                    "11.27%",
                    "390",
                    "3.32%",
                    "8.89%",
                    "20210104",
                    "20210209",
                ],
                [
                    "2022",
                    "20220104",
                    "20221230",
                    "0.6211",
                    "4.59%",
                    "7.40%",
                    "11.22%",
                    "434",
                    "1.82%",
                    "5.46%",
                    "20220303",
                    "20220704",
                ],
                [
                    "2023",
                    "20230103",
                    "20231229",
                    "2.5646",
                    "15.18%",
                    "5.92%",
                    "11.21%",
                    "472",
                    "0.84%",
                    "4.75%",
                    "20230308",
                    "20230420",
                ],
                [
                    "2024",
                    "20240102",
                    "20241231",
                    "-0.9015",
                    "-10.46%",
                    "11.60%",
                    "12.59%",
                    "474",
                    "11.07%",
                    "16.74%",
                    "20240103",
                    "20240202",
                ],
                [
                    "全周期",
                    "20160104",
                    "20241231",
                    "0.1642",
                    "1.26%",
                    "7.67%",
                    "12.11%",
                    "365",
                    "8.51%",
                    "28.73%",
                    "20170317",
                    "20210209",
                ],
            ],
        },
    ],
}


_FACTOR_CONFIGS = [
    {
        "id": "fac_5bc39b9aa01c427aa2d28563d7d9b5a2",
        "name": "Volume_Price_2_H5_2",
        "run_id": "bt_bb3a04da6b20456ab444dcb7e5450949",
        "category": "量价背离低波动 (全量后处理+行业中性化)",
        "expr_type": "vp2",
        "postprocess_steps": [
            "baseUniMask",
            "trdMask",
            "dropNewStock:120",
            "MAD:3",
            "zScore",
            "indNeut:sector",
            "decay:5",
            "rank",
        ],
    },
    {
        "id": "fac_238b9b9a250340d880b6a0dc9cd856c0",
        "name": "Volume_Price_2_H5",
        "run_id": "bt_4c00df28632d46b8a2f231303ef21e4c",
        "category": "量价背离低波动 (无行业中性化)",
        "expr_type": "vp2",
        "postprocess_steps": [
            "baseUniMask",
            "trdMask",
            "dropNewStock:120",
            "MAD:3",
            "decay:5",
            "rank",
        ],
    },
    {
        "id": "fac_5f762e2036b745c594f1f5e5d7a9f5ea",
        "name": "Volume_Price_2_R7",
        "run_id": "bt_40dbde1c01bc456e8127804e85448610",
        "category": "量价背离低波动 (10日衰减先于MAD)",
        "expr_type": "vp2",
        "postprocess_steps": [
            "baseUniMask",
            "trdMask",
            "dropNewStock:120",
            "decay:10",
            "MAD:3",
            "rank",
        ],
    },
    {
        "id": "fac_1fc76059531141d98deb3e2fb5f3e3e1",
        "name": "Gaussian distribution",
        "run_id": "bt_a31a4cd18ed14fc8861a7a2b97c29d43",
        "category": "原始量价表达式基准 (无平滑/去极值/排序)",
        "expr_type": "vp2",
        "postprocess_steps": [
            "baseUniMask",
            "trdMask",
            "dropNewStock:120",
        ],
    },
    {
        "id": "fac_2131e4e3d556409299bf34a837765967",
        "name": "Tech_Trend_VP_1_Rev",
        "run_id": "bt_346b56e4bd91496a88129b28ec95aa6b",
        "category": "多维技术趋势与成交量加权反转",
        "expr_type": "tech_trend",
        "use_adj_high_low": True,
        "postprocess_steps": [
            "baseUniMask",
            "trdMask",
            "dropNewStock:60",
            "MAD:3",
            "zScore",
            "emadecay:3",
        ],
    },
]


OFFLINE_MULTI_FACTOR_SUMMARIES: dict[str, dict[str, Any]] = {
    "Volume_Price_2_H5_2": {
        "metrics": {
            "rankic": 0.04310053527470243,
            "rankicIR": 0.40185604794226404,
            "rankicWR": 0.6796338672768879,
            "5dic": 0.03318357687537172,
            "long_short": 0.002363537363504312,
        },
        "tables": [
            {
                "id": "long_excess_metrics",
                "rows": [
                    [
                        "全周期",
                        "20160104",
                        "20241231",
                        "0.1642",
                        "1.26%",
                        "7.67%",
                        "12.11%",
                        "365",
                        "8.51%",
                        "28.73%",
                    ],
                ],
            }
        ],
    },
    "Volume_Price_2_H5": {
        "metrics": {
            "rankic": 0.0442,
            "rankicIR": 0.3693,
            "rankicWR": 0.6590,
            "5dic": 0.0329,
            "long_short": 0.0025,
        },
        "tables": [
            {
                "id": "long_excess_metrics",
                "rows": [
                    [
                        "全周期",
                        "20160104",
                        "20241231",
                        "0.2600",
                        "2.33%",
                        "8.96%",
                        "12.50%",
                        "365",
                        "8.00%",
                        "27.10%",
                    ],
                ],
            }
        ],
    },
    "Volume_Price_2_R7": {
        "metrics": {
            "rankic": 0.0369,
            "rankicIR": 0.3249,
            "rankicWR": 0.6380,
            "5dic": 0.0315,
            "long_short": 0.0020,
        },
        "tables": [
            {
                "id": "long_excess_metrics",
                "rows": [
                    [
                        "全周期",
                        "20160104",
                        "20241231",
                        "0.2400",
                        "2.16%",
                        "9.00%",
                        "9.20%",
                        "365",
                        "8.10%",
                        "26.50%",
                    ],
                ],
            }
        ],
    },
    "Gaussian distribution": {
        "metrics": {
            "rankic": 0.0017,
            "rankicIR": 0.0358,
            "rankicWR": 0.5090,
            "5dic": 0.0309,
            "long_short": 0.0021,
        },
        "tables": [
            {
                "id": "long_excess_metrics",
                "rows": [
                    [
                        "全周期",
                        "20160104",
                        "20241231",
                        "0.1800",
                        "1.66%",
                        "9.20%",
                        "28.50%",
                        "365",
                        "9.10%",
                        "29.40%",
                    ],
                ],
            }
        ],
    },
    "Tech_Trend_VP_1_Rev": {
        "metrics": {
            "rankic": 0.0395,
            "rankicIR": 0.3545,
            "rankicWR": 0.6420,
            "5dic": 0.0258,
            "long_short": 0.0023,
        },
        "tables": [
            {
                "id": "long_excess_metrics",
                "rows": [
                    [
                        "全周期",
                        "20160104",
                        "20241231",
                        "0.0200",
                        "0.20%",
                        "9.50%",
                        "21.40%",
                        "365",
                        "9.50%",
                        "31.20%",
                    ],
                ],
            }
        ],
    },
}


GOLDEN_FACTOR_NAME = "Volume_Price_2_H5_2"
GOLDEN_FACTOR_EXPRESSION = (
    "neg(add(cs_zscore(ts_corr(close_hfq, log_amount, 20)), cs_zscore(ts_std(c2c_ret, 20))))"
)
_TECH_TREND_EXPRESSION = (
    "neg(add(add(cs_zscore(div(sub(close_hfq, ts_mean(close_hfq, 20)), ts_mean(close_hfq, 20))), "
    "cs_zscore(div(sub(close_hfq, low_adj), addc(sub(high_adj, low_adj), 0.001)))), "
    "cs_zscore(mul(ts_corr(close_hfq, amount, 20), div(amount, addc(ts_mean(amount, 5), 0.001))))))"
)


def _fixture(config: dict[str, Any]) -> dict[str, Any]:
    expression = {"vp2": GOLDEN_FACTOR_EXPRESSION, "tech_trend": _TECH_TREND_EXPRESSION}[
        config["expr_type"]
    ]
    definition = FactorDefinition(
        name=config["name"],
        market="stocks",
        expression=expression,
        postprocess=parse_postprocess_pipeline(config["postprocess_steps"]),
        description=config["category"],
    )
    return {
        **config,
        "expression": expression,
        "definition": definition,
        "offline_summary": OFFLINE_MULTI_FACTOR_SUMMARIES[config["name"]],
    }


RECONCILIATION_FACTOR_FIXTURES = {cfg["name"]: _fixture(cfg) for cfg in _FACTOR_CONFIGS}
GOLDEN_FACTOR_DEFINITION: FactorDefinition = RECONCILIATION_FACTOR_FIXTURES[GOLDEN_FACTOR_NAME][
    "definition"
]


def get_reconciliation_fixture(name: str) -> dict[str, Any]:
    """返回可独立调整的夹具，避免调用方污染离线基准。"""
    return deepcopy(RECONCILIATION_FACTOR_FIXTURES[name])


def list_reconciliation_fixtures() -> tuple[str, ...]:
    """按原对账顺序列出五个因子名。"""
    return tuple(RECONCILIATION_FACTOR_FIXTURES)
