#!/usr/bin/env python3
"""FactorLibrary 多重检验与回测过拟合统计审计 CLI (scripts/audit_overfitting.py)。

支持从宽表 CSV/Parquet 收益率矩阵或一组回测输出目录 (`runs/*/daily_equity.csv`)
对齐样本日期，计算 DSR、有效独立试验数 $N_{\\text{eff}}$ 与 CSCV/PBO 过拟合概率，
并导出 JSON / Markdown / 自包含 SVG HTML 报告。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from factorlib.core.overfitting_audit import run_overfitting_audit  # noqa: E402

_DATE_COL_ALIASES = {"date", "trading_date", "datetime", "time", "timestamp"}


def _load_wide_table(path: Path, is_parquet: bool) -> tuple[np.ndarray, list[str]]:
    df = pl.read_parquet(path) if is_parquet else pl.read_csv(path)
    trial_cols = [
        col
        for col, dtype in zip(df.columns, df.dtypes, strict=True)
        if col.strip().lower() not in _DATE_COL_ALIASES and dtype.is_numeric()
    ]
    if not trial_cols:
        raise ValueError(f"No numeric trial return columns found in {path}")
    mat = df.select(trial_cols).to_numpy().astype(np.float64, copy=False)
    return mat, trial_cols


def _load_runs_dirs(run_dirs: list[Path], *, excess: bool = False) -> tuple[np.ndarray, list[str]]:
    frames: list[pl.DataFrame] = []
    trial_names: list[str] = []
    seen: dict[str, int] = {}

    for run_path in run_dirs:
        csv_path = run_path if run_path.is_file() else run_path / "daily_equity.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"daily_equity.csv not found in {run_path}")

        df = pl.read_csv(csv_path)
        date_col = next((c for c in df.columns if c.strip().lower() in _DATE_COL_ALIASES), None)
        if date_col is None:
            raise ValueError(f"Missing trading_date/date column in {csv_path}")

        ret_col = (
            "returns" if "returns" in df.columns else ("return" if "return" in df.columns else None)
        )
        if ret_col is not None:
            ret_expr = pl.col(ret_col).cast(pl.Float64)
        elif "equity" in df.columns:
            ret_expr = pl.col("equity").cast(pl.Float64).pct_change().fill_null(0.0)
        else:
            raise ValueError(f"Missing returns/return/equity column in {csv_path}")

        if excess and "benchmark_return" in df.columns:
            ret_expr = ret_expr - pl.col("benchmark_return").cast(pl.Float64).fill_null(0.0)

        base_name = run_path.stem if run_path.is_file() else run_path.name
        cnt = seen.get(base_name, 0)
        seen[base_name] = cnt + 1
        col_name = base_name if cnt == 0 else f"{base_name}_{cnt + 1}"
        trial_names.append(col_name)

        sub = df.select(
            pl.col(date_col).cast(pl.String).alias("trading_date"),
            ret_expr.alias(col_name),
        )
        frames.append(sub)

    merged = frames[0]
    for nxt in frames[1:]:
        merged = merged.join(nxt, on="trading_date", how="inner")
    merged = merged.sort("trading_date")
    if merged.height == 0:
        raise ValueError("Aligned runs have 0 overlapping trading dates.")

    mat = merged.select(trial_names).to_numpy().astype(np.float64, copy=False)
    return mat, trial_names


def _parse_selected(raw: str | None) -> int | str | None:
    if raw is None:
        return None
    try:
        return int(raw)
    except ValueError:
        return raw


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="运行 FactorLibrary 多重检验 (DSR) 与回测过拟合概率 (CSCV/PBO) 统计审计。",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--returns-csv", type=Path, help="宽表日频收益率 CSV 路径（每列为一个试验）。")
    src.add_argument("--returns-parquet", type=Path, help="宽表日频收益率 Parquet 路径。")
    src.add_argument(
        "--runs", type=Path, nargs="+", help="一个或多个回测目录（含 daily_equity.csv）。"
    )

    parser.add_argument(
        "--excess", action="store_true", help="使用 --runs 时扣除 benchmark_return。"
    )
    parser.add_argument(
        "--n-splits", type=int, default=16, help="CSCV 时间分块数（偶数 >=4，默认 16）。"
    )
    parser.add_argument(
        "--metric",
        choices=["sharpe", "sortino", "mean"],
        default="sharpe",
        help="CSCV 评估指标（默认 sharpe）。",
    )
    parser.add_argument("--selected", type=str, default=None, help="指定待审计试验名称或列索引。")
    parser.add_argument("--annualization", type=float, default=252.0, help="年化因子（默认 252）。")
    parser.add_argument(
        "--max-combinations", type=int, default=12870, help="CSCV 最大组合枚举/采样数。"
    )
    parser.add_argument("--seed", type=int, default=42, help="确定性随机种子。")
    parser.add_argument(
        "--title", type=str, default="FactorLibrary 过拟合统计审计报告", help="报告标题。"
    )
    parser.add_argument("--out-json", type=Path, default=None, help="输出 JSON 路径。")
    parser.add_argument("--out-md", type=Path, default=None, help="输出 Markdown 路径。")
    parser.add_argument("--out-html", type=Path, default=None, help="输出 HTML 路径。")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.returns_csv is not None:
        mat, names = _load_wide_table(args.returns_csv, is_parquet=False)
    elif args.returns_parquet is not None:
        mat, names = _load_wide_table(args.returns_parquet, is_parquet=True)
    else:
        mat, names = _load_runs_dirs(args.runs, excess=bool(args.excess))

    report = run_overfitting_audit(
        mat,
        trial_names=names,
        selected=_parse_selected(args.selected),
        n_splits=args.n_splits,
        metric=args.metric,
        max_combinations=args.max_combinations,
        seed=args.seed,
        annualization_factor=args.annualization,
        title=args.title,
    )

    d = report.dsr
    print(f"=== {report.title} ===")
    print(
        f"Selected: {report.selected_trial} | Obs: {d.n_obs} | Trials: {d.n_trials} "
        f"(N_eff={d.effective_trials:.2f})"
    )
    print(
        f"Ann.Sharpe: {d.sr_annualized:.3f} | E[max SR]: {d.sr_benchmark_annualized:.3f} | "
        f"PSR(0): {d.psr_zero * 100:.2f}% | DSR: {d.dsr * 100:.2f}% "
        f"({'PASS' if d.passed_95 else 'CAUTION'})"
    )
    if report.dsr_effective is not None:
        de = report.dsr_effective
        print(
            f"DSR(N_eff): {de.dsr * 100:.2f}% | E[max SR](N_eff): {de.sr_benchmark_annualized:.3f}"
        )
    if report.cscv is not None:
        c = report.cscv
        print(
            f"CSCV PBO ({c.metric}, S={c.n_splits}, C={c.n_combinations}): {c.pbo * 100:.2f}% | "
            f"P(OOS<=0): {c.prob_loss_oos * 100:.2f}% | Mean OOS Rank: {c.mean_oos_rank:.3f}"
        )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report.to_dict(include_series=True), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(report.to_markdown(), encoding="utf-8")
    if args.out_html is not None:
        args.out_html.parent.mkdir(parents=True, exist_ok=True)
        args.out_html.write_text(report.to_html(), encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
