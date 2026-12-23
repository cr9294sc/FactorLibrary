#!/usr/bin/env python3
"""FactorLibrary 期货六阶闭环回测独立 CLI 入口 (scripts/run_futures_backtest.py)。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from factorlib.core.config import CapitalConfig
from factorlib.core.panel import Panel
from factorlib.core.panel_utils import cs_zscore_matrix, iso_str, slice_panel, to_json_safe
from factorlib.core.probe import (
    FactorDefinition,
    evaluate_factor_definition,
    parse_postprocess_pipeline,
)
from factorlib.core.synthetic import create_synthetic_futures_panel
from factorlib.markets.futures.backtest import run_futures_backtest_pipeline
from factorlib.markets.futures.config import BacktestConfig, ExecutionConfig, PortfolioConfig
from factorlib.markets.futures.optimizer import FuturesOptimizerConfig, FuturesPortfolioOptimizer
from factorlib.markets.futures.profile import FuturesProfile
from factorlib.markets.futures.risk_model import (
    FuturesRiskModel,
    build_asset_sector_mask,
    compute_equal_weight_benchmark,
)
from factorlib.markets.profile import PanelSpec
from factorlib.markets.registry import get_profile


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FactorLibrary 期货 14 因子风险模型、四模式组合优化与高精度离散回测入口",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", type=str, default="v2", help="期货面板版本 (v1 | v2)")
    parser.add_argument("--start", type=str, default=None, help="回测起始日期 (YYYY-MM-DD)")
    parser.add_argument("--end", type=str, default=None, help="回测结束日期 (YYYY-MM-DD)")
    parser.add_argument(
        "--asset-class",
        type=str,
        default="all",
        choices=["all", "commodity", "financial", "bond"],
        help="期货资产大类筛选",
    )
    parser.add_argument(
        "--sectors",
        type=str,
        default=None,
        help="逗号分隔的一级板块列表 (如 农产品,黑色金属)",
    )
    parser.add_argument(
        "--factor",
        type=str,
        default=None,
        help="DSL 因子表达式 (默认使用 10 日截面/时序动量 ts_delta(close, 10) / delay(close, 10))",
    )
    parser.add_argument(
        "--postprocess",
        type=str,
        default="",
        help="逗号分隔或预设名后处理链 (默认空白)",
    )
    parser.add_argument("--pred", type=Path, default=None, help="外部预测 Parquet 文件路径")
    parser.add_argument(
        "--strategy-style",
        type=str,
        default="cs",
        choices=["cs", "ts"],
        help="策略流派: cs (截面多空) | ts (时序 CTA)",
    )
    parser.add_argument(
        "--pos-mode",
        type=str,
        default="rule",
        choices=["rule", "lp", "qp", "custom"],
        help="Stage 4 组合优化模式",
    )
    parser.add_argument(
        "--strategy-file",
        type=Path,
        default=None,
        help="pos-mode=custom 时的 StrategyBase .py 源码路径",
    )
    parser.add_argument(
        "--exec-clock",
        type=str,
        default="day_open_30m",
        choices=["default", "day_open_30m", "session_open_30m"],
        help="Stage 5 开盘撮合执行时钟",
    )
    parser.add_argument(
        "--fee-mode",
        type=str,
        default="realistic",
        choices=["realistic", "flat"],
        help="费用模式 (realistic 真实分品种 | flat 统一比例对账)",
    )
    parser.add_argument("--flat-fee-rate", type=float, default=0.0, help="flat 模式单边费率")
    parser.add_argument("--slip-bps", type=float, default=0.0, help="额外 bps 滑点")
    parser.add_argument("--target-vol", type=float, default=0.12, help="目标年化波动率")
    parser.add_argument("--max-single-weight", type=float, default=0.12, help="单品种权重上限")
    parser.add_argument("--max-gross-leverage", type=float, default=2.0, help="总名义杠杆上限")
    parser.add_argument("--max-margin-ratio", type=float, default=0.50, help="最大保证金占比")
    parser.add_argument("--init-cash", type=float, default=20_000_000.0, help="初始资金 (元)")
    parser.add_argument("--config", type=Path, default=None, help="可选完整闭环 YAML 配置文件")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="使用内置多板块合成期货面板快速运行冒烟验证",
    )
    parser.add_argument("--out-dir", type=Path, default=None, help="可选结果落盘目录")
    return parser.parse_args(args)


def _load_external_scores(pred_path: Path, panel: Panel) -> np.ndarray:
    import polars as pl

    df = pl.read_parquet(pred_path)
    cols = set(df.columns)
    T, N = panel.shape
    mat = np.full((T, N), np.nan, dtype=np.float64, order="F")
    d_map = {iso_str(d): i for i, d in enumerate(panel.dates)}
    s_map = {s: j for j, s in enumerate(panel.symbols)}
    if "trading_date" in cols and "symbol" in cols and ("score" in cols or "pred" in cols):
        col_score = "score" if "score" in cols else "pred"
        for dv, sv, val in df.select(["trading_date", "symbol", col_score]).iter_rows():
            ti = d_map.get(iso_str(dv))
            nj = s_map.get(str(sv))
            if ti is not None and nj is not None and val is not None:
                mat[ti, nj] = float(val)
        return mat
    raise ValueError(f"无法识别预测表格式 {pred_path}: 需包含 trading_date/symbol/score 列")


def main(cli_args: list[str] | None = None) -> int:
    args = parse_args(cli_args)

    cfg_yaml: dict[str, Any] = {}
    if args.config is not None:
        cfg_yaml = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}

    if args.synthetic:
        panel = create_synthetic_futures_panel(n_days=150, seed=42)
        eff_clock = (
            "default"
            if args.exec_clock == "day_open_30m" and not panel.has_any_field("exec_vwap_day_open")
            else args.exec_clock
        )
    else:
        prof = FuturesProfile(root=Path(__file__).resolve().parent.parent)
        panel = prof.load_panel(PanelSpec(version=args.version, load_labels=False))
        eff_clock = args.exec_clock

    sectors_list = (
        [s.strip() for s in args.sectors.split(",") if s.strip()] if args.sectors else None
    )
    panel, _, _ = slice_panel(panel, None, args.start, args.end)
    sec_mask = build_asset_sector_mask(panel, asset_class=args.asset_class, sectors=sectors_list)
    eff_mask = np.asfortranarray(panel.mask & sec_mask[None, :])
    panel = Panel(
        dates=panel.dates,
        symbols=panel.symbols,
        fields=panel.fields,
        mask=eff_mask,
        labels=panel.labels,
        aux_fields=panel.aux_fields,
        meta=panel.meta,
    )

    if args.pred is not None:
        scores = _load_external_scores(args.pred, panel)
    else:
        expr = args.factor or "ts_delta(close, 10) / delay(close, 10)"
        pp_steps = parse_postprocess_pipeline(args.postprocess) if args.postprocess else []
        defn = FactorDefinition(
            name="cli_futures_factor",
            factor_type="expression",
            expression=expr,
            postprocess=pp_steps,
        )
        raw_scores, _ = evaluate_factor_definition(defn, panel, profile=get_profile("futures"))
        scores = (
            cs_zscore_matrix(raw_scores, panel.mask)
            if args.strategy_style == "cs"
            else np.asfortranarray(raw_scores, dtype=np.float64)
        )

    custom_code = ""
    if args.pos_mode == "custom":
        if args.strategy_file is None or not args.strategy_file.exists():
            raise FileNotFoundError("--pos-mode=custom 需要提供存在的 --strategy-file 路径")
        custom_code = args.strategy_file.read_text(encoding="utf-8")

    pos_sec = dict(cfg_yaml.get("positions") or {})
    rm = FuturesRiskModel.fit(panel, exec_clock=eff_clock)
    opt_cfg = FuturesOptimizerConfig(
        mode=args.pos_mode,
        strategy_style=args.strategy_style,
        target_volatility=float(pos_sec.get("target_volatility", args.target_vol)),
        max_single_weight=float(pos_sec.get("max_single_weight", args.max_single_weight)),
        max_gross_leverage=float(pos_sec.get("max_gross_leverage", args.max_gross_leverage)),
        max_margin_ratio=float(args.max_margin_ratio),
        style_bounds=dict(pos_sec.get("style_bounds") or {}),
        sector_bounds=dict(pos_sec.get("sector_bounds") or {}),
        horizon_enabled=bool(pos_sec.get("horizon_enabled", False)),
        custom_code=custom_code,
    )
    opt = FuturesPortfolioOptimizer(opt_cfg, risk_model=rm)
    weights, solver_meta = opt.build_weights(panel, scores, exec_clock=eff_clock)

    bt_cfg = BacktestConfig(
        capital=CapitalConfig(init_cash=float(args.init_cash)),
        portfolio=PortfolioConfig(
            mode=args.strategy_style,
            target_volatility=args.target_vol,
            max_single_weight=args.max_single_weight,
            max_gross_leverage=args.max_gross_leverage,
        ),
        execution=ExecutionConfig(
            exec_clock=eff_clock,
            max_margin_ratio=args.max_margin_ratio,
            fee_mode=args.fee_mode,
            flat_fee_rate=args.flat_fee_rate,
            slip_bps=args.slip_bps,
            use_panel_specs=True,
        ),
    )
    res = run_futures_backtest_pipeline(panel, weights, config=bt_cfg)
    bench_ret, bench_nav = compute_equal_weight_benchmark(
        panel, exec_clock=eff_clock, mask=eff_mask
    )
    attribution = rm.attribute_portfolio_returns(
        weights,
        gross_pnl=res.gross_pnl,
        fee=res.fee,
        slippage=res.slippage,
        roll_cost=res.roll_cost,
        equity=res.equity,
    )

    summary_payload = to_json_safe(
        {
            "status": "ok",
            "n_days": int(panel.T),
            "n_symbols": int(panel.N),
            "exec_clock": eff_clock,
            "solver_meta": solver_meta,
            "metrics": res.metrics,
            "attribution": attribution["summary"],
            "bench_total_return": float(bench_nav[-1] - 1.0) if bench_nav.size else 0.0,
        }
    )
    print(json.dumps(summary_payload, ensure_ascii=False, indent=2))

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / "metrics.json").write_text(
            json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (args.out_dir / "daily_equity.csv").open("w", newline="", encoding="utf-8") as fh:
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
                    "benchmark_return",
                ]
            )
            for i, d_val in enumerate(panel.dates):
                writer.writerow(
                    [
                        iso_str(d_val),
                        f"{float(res.equity[i]):.2f}",
                        f"{float(res.returns[i]):.6f}",
                        f"{float(res.cash[i]):.2f}",
                        f"{float(res.margin_used[i]):.2f}",
                        f"{float(res.leverage[i]):.4f}",
                        f"{float(res.gross_pnl[i]):.2f}",
                        f"{float(res.net_pnl[i]):.2f}",
                        f"{float(res.fee[i]):.2f}",
                        f"{float(res.slippage[i]):.2f}",
                        f"{float(res.roll_cost[i]):.2f}",
                        f"{float(res.turnover[i]):.6f}",
                        f"{float(bench_ret[i]):.6f}",
                    ]
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
