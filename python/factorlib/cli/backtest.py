"""期货组合回测与 A 股跨源信号回测。"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import replace
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import yaml

from factorlib.core.backtest import run_backtest
from factorlib.core.config import CapitalConfig
from factorlib.core.errors import ConfigError
from factorlib.core.evaluate import evaluate_factor_v4_stats
from factorlib.core.panel import Panel
from factorlib.core.panel_utils import cs_zscore_matrix, iso_str, slice_panel, to_json_safe
from factorlib.core.portfolio import build_portfolio_weights, compute_daily_returns_from_prices
from factorlib.core.probe import (
    FactorDefinition,
    evaluate_factor_definition,
    parse_postprocess_pipeline,
    probe_factor,
)
from factorlib.core.report import generate_html_report, summary_dict
from factorlib.core.synthetic import create_synthetic_futures_panel, create_synthetic_stocks_panel
from factorlib.markets.futures.adapter import FuturesMarketAdapter
from factorlib.markets.futures.backtest import run_futures_backtest_pipeline
from factorlib.markets.futures.config import (
    BacktestConfig,
    ExecutionConfig,
    PortfolioConfig,
    load_backtest_config,
)
from factorlib.markets.futures.optimizer import FuturesOptimizerConfig, FuturesPortfolioOptimizer
from factorlib.markets.futures.profile import FuturesProfile
from factorlib.markets.futures.risk_model import (
    FuturesRiskModel,
    build_asset_sector_mask,
    compute_equal_weight_benchmark,
)
from factorlib.markets.profile import PanelSpec
from factorlib.markets.stocks.alpha_pool import (
    get_reconciliation_fixture,
    list_reconciliation_fixtures,
)
from factorlib.markets.stocks.backtest import run_stock_backtest_pipeline
from factorlib.markets.stocks.bridge import BridgeAuditReport, SignalBridge
from factorlib.markets.stocks.config import (
    StockBacktestConfig,
    StockFeesConfig,
    apply_stock_backtest_profile,
    load_stock_backtest_config,
    load_stock_fees_config,
)
from factorlib.markets.stocks.profile import StocksProfile


def register_backtest_subparser(commands: argparse._SubParsersAction) -> None:
    domain = commands.add_parser("backtest", help="期货与 A 股回测")
    leaves = domain.add_subparsers(dest="command", required=True)
    for name, parser, handler in (
        ("stocks", _stocks_parser(), run_stocks_backtest_cli),
        ("futures", _futures_parser(), run_futures_backtest_cli),
    ):
        leaf = leaves.add_parser(name, parents=[parser], add_help=False, help=parser.description)
        leaf.set_defaults(handler=handler)


def _stocks_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FactorLibrary A 股统一信号桥接、Barra 组合优化与实盘状态机回测入口",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--profile",
        choices=("default", "quantile", "flat_fee"),
        default="default",
        help="backtest.yaml 中的预设作业名，flat_fee 仅切换费率",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--fixture", choices=list_reconciliation_fixtures(), help="直接使用对账因子及其后处理链"
    )
    source.add_argument(
        "--factor",
        type=str,
        default=None,
        help="单因子 DSL 表达式 (在 rq 面板求值并自动经 SignalBridge 投影至 barra)",
    )
    source.add_argument(
        "--factor-file",
        type=Path,
        default=None,
        help="因子定义文件路径 (.json / .yaml / .py)",
    )
    source.add_argument(
        "--pred",
        type=Path,
        default=None,
        help="ML/DL 样本外预测长表 Parquet 路径 (含 trading_date, symbol, score/pred)",
    )
    source.add_argument(
        "--signal",
        type=Path,
        default=None,
        help="外部宽表信号 Parquet 路径 (如 shifted_signal.parquet)",
    )
    parser.add_argument(
        "--postprocess",
        type=str,
        default=None,
        help="单因子声明式后处理管线，默认 standard，夹具默认沿用原链 (预设名或逗号简写)",
    )
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="仅在 rq 域执行静态探针校验并输出 JSON 报告",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["barra_qp", "quantile"],
        default=None,
        help="覆盖组合构建模式",
    )
    parser.add_argument(
        "--align",
        type=str,
        choices=["T_close", "T_exec"],
        default=None,
        help="覆盖 SignalBridge 时间对齐模式 (T_close | T_exec)",
    )
    parser.add_argument("--start-date", type=str, default=None, help="回测起始日期 (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None, help="回测结束日期 (YYYY-MM-DD)")
    parser.add_argument(
        "--fee-mode",
        type=str,
        choices=["asymmetric", "flat"],
        default=None,
        help="覆盖费率模式 (asymmetric | flat)",
    )
    parser.add_argument("--fee-rate", type=float, default=None, help="覆盖 flat 单边费率")
    parser.add_argument("--init-cash", type=float, default=None, help="覆盖初始资金")
    investment = parser.add_mutually_exclusive_group()
    investment.add_argument(
        "--invest-ratio",
        type=float,
        default=None,
        help="目标投资比例 (0, 1]，预留现金不得超过 cash_buffer_max",
    )
    investment.add_argument(
        "--reserve-cash",
        type=float,
        default=None,
        help="目标投资比例，含义同 --invest-ratio",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/stocks/backtest.yaml"),
        help="A 股回测配置文件路径",
    )
    parser.add_argument(
        "--fees",
        type=Path,
        default=Path("configs/stocks/fees.yaml"),
        help="A 股费率配置文件路径",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="回测产物输出目录 (默认 runs/stocks_bt_YYYYMMDD_HHMMSS)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="使用合成演示面板，配合 --profile quantile 可免读风险库和成分权重",
    )
    return parser


def parse_stocks_backtest_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _stocks_parser().parse_args(argv)


def _resolve_factor_definition(args: argparse.Namespace) -> FactorDefinition:
    if args.fixture:
        defn = get_reconciliation_fixture(args.fixture)["definition"]
        if args.postprocess is not None:
            defn.postprocess = parse_postprocess_pipeline(args.postprocess)
        return defn
    postprocess = args.postprocess if args.postprocess is not None else "standard"
    if args.factor_file is not None:
        defn = FactorDefinition.from_file(args.factor_file)
        defn.postprocess = parse_postprocess_pipeline(postprocess)
        return defn

    expr = args.factor or "-ts_sum(c2c_ret, 5)"
    return FactorDefinition(
        name="stocks_cli_factor",
        factor_type="expression",
        expression=expr,
        postprocess=parse_postprocess_pipeline(postprocess),
    )


def _slice_panel_and_scores(
    panel: Panel,
    scores: np.ndarray,
    start_d: date | None,
    end_d: date | None,
) -> tuple[Panel, np.ndarray]:
    if start_d is None and end_d is None:
        return panel, scores
    iso_dates = [str(d)[:10] for d in panel.dates]
    s_iso = start_d.isoformat() if start_d is not None else None
    e_iso = end_d.isoformat() if end_d is not None else None
    keep = np.array(
        [(s_iso is None or d >= s_iso) and (e_iso is None or d <= e_iso) for d in iso_dates],
        dtype=bool,
    )
    if not np.any(keep):
        raise ValueError(f"日期过滤 [{s_iso}, {e_iso}] 后无任何有效交易日")
    if np.all(keep):
        return panel, scores

    sliced = Panel(
        dates=panel.dates[keep],
        symbols=list(panel.symbols),
        fields={k: np.asfortranarray(v[keep, :]) for k, v in panel.fields.items()},
        mask=np.asfortranarray(panel.mask[keep, :]),
        labels={k: np.asfortranarray(v[keep, :]) for k, v in panel.labels.items()},
        aux_fields={k: np.asfortranarray(v[keep, :]) for k, v in panel.aux_fields.items()},
        meta=dict(panel.meta),
    )
    return sliced, np.asfortranarray(scores[keep, :])


def _load_pred_long_table_matrix(pred_path: Path) -> tuple[np.ndarray, list[str], list[str]]:
    df = pl.read_parquet(pred_path)
    col_score = "score" if "score" in df.columns else "pred"
    if col_score not in df.columns:
        raise ValueError(f"预测表 {pred_path} 缺少 'score' 或 'pred' 列: {df.columns}")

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
    return mat, dates, syms


def _apply_cli_overrides(
    bt_cfg: StockBacktestConfig,
    fees_cfg: StockFeesConfig,
    args: argparse.Namespace,
    root: Path,
) -> tuple[StockBacktestConfig, StockFeesConfig]:
    overrides: dict[str, Any] = {}
    if args.init_cash is not None:
        overrides["capital"] = replace(bt_cfg.capital, init_cash=args.init_cash)
    if args.mode is not None:
        overrides["portfolio"] = replace(bt_cfg.portfolio, mode=args.mode)
    ratio = args.invest_ratio if args.invest_ratio is not None else args.reserve_cash
    if ratio is not None:
        overrides["execution"] = replace(bt_cfg.execution, reserve_cash=ratio)
    for field in ("start_date", "end_date"):
        value = getattr(args, field)
        if value is not None:
            try:
                overrides[field] = date.fromisoformat(value)
            except ValueError as exc:
                raise ConfigError(f"{field} 必须是 ISO 日期，实际为 {value!r}") from exc
    bridge_updates: dict[str, Any] = {}
    if args.align is not None:
        bridge_updates["input_signal_alignment"] = args.align
    if args.signal is not None:
        bridge_updates.update(
            source_dataset="external_parquet", external_signal_path=root / args.signal
        )
    elif (
        args.fixture is not None
        or args.factor is not None
        or args.factor_file is not None
        or args.pred is not None
    ):
        bridge_updates.update(source_dataset="rq", external_signal_path=None)
    if bridge_updates:
        overrides["signal_bridge"] = replace(bt_cfg.signal_bridge, **bridge_updates)
    bt_cfg = replace(bt_cfg, **overrides)

    fee_updates: dict[str, Any] = {}
    if args.fee_mode is not None:
        fee_updates["fee_mode"] = str(args.fee_mode)
    if args.fee_rate is not None:
        fee_updates["fee_rate"] = float(args.fee_rate)
    if fee_updates:
        fees_cfg = replace(fees_cfg, **fee_updates)
    return bt_cfg, fees_cfg


def resolve_stocks_backtest_config(
    args: argparse.Namespace, root: Path
) -> tuple[StockBacktestConfig, StockFeesConfig]:
    """先合并 YAML 和所选预设，再一次性验证显式 CLI 覆盖。"""
    bt_cfg = load_stock_backtest_config(root / args.config, root=root)
    fees_cfg = load_stock_fees_config(root / args.fees)
    bt_cfg, fees_cfg = apply_stock_backtest_profile(bt_cfg, fees_cfg, args.profile, root=root)
    return _apply_cli_overrides(bt_cfg, fees_cfg, args, root)


def run_stocks_backtest_cli(args: argparse.Namespace, root_dir: Path | None = None) -> int:
    root = (root_dir or Path.cwd()).resolve()
    if args.factor_file is not None:
        args = argparse.Namespace(**vars(args))
        args.factor_file = root / args.factor_file
    profile = StocksProfile(root=root)

    if args.probe_only:
        defn = _resolve_factor_definition(args)
        rq_panel = (
            create_synthetic_stocks_panel(n_days=120, n_symbols=12, seed=42)
            if args.synthetic
            else profile.load_panel(PanelSpec(version="rq"))
        )
        rep = probe_factor(defn, panel=rq_panel)
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        return 0 if rep.get("status") == "ok" else 1

    bt_cfg, fees_cfg = resolve_stocks_backtest_config(args, root)
    opt = bt_cfg.portfolio.optimizer
    if bt_cfg.portfolio.mode == "barra_qp" and opt.get("benchmark_weight_mode") == "constituent":
        path = opt.get("benchmark_weights_path")
        if not path or not (root / path).is_file():
            raise ConfigError(f"constituent 模式要求有效的 benchmark_weights_path，实际为 {path!r}")

    # 所有 A 股执行统一使用 barra 与 vwap_open_30m 时钟（合成冒烟除外）
    if not args.synthetic and bt_cfg.execution.entry_window != "vwap_open_30m":
        bt_cfg = replace(bt_cfg, execution=replace(bt_cfg.execution, entry_window="vwap_open_30m"))

    if args.synthetic:
        barra_panel = create_synthetic_stocks_panel(n_days=120, n_symbols=12, seed=42)
        bt_cfg = replace(bt_cfg, execution=replace(bt_cfg.execution, entry_window="open"))
    else:
        logging.info("正在加载 A 股统一执行面板 `barra` (vwap_open_30m)...")
        barra_panel = profile.load_panel(PanelSpec(version="barra"))

    align = bt_cfg.signal_bridge.input_signal_alignment
    min_ratio = bt_cfg.signal_bridge.min_symbol_match_ratio
    probe_rep: dict[str, Any] | None = None
    v4_stats: dict[str, Any] | None = None
    bridge_report: BridgeAuditReport | None = None

    has_factor_input = (
        args.fixture is not None or args.factor is not None or args.factor_file is not None
    )
    ext_sig = bt_cfg.signal_bridge.external_signal_path

    if args.pred is not None:
        pred_path = args.pred if args.pred.is_absolute() else (root / args.pred)
        logging.info(f"读取预测长表 {pred_path} 并经 SignalBridge ({align}) 投影至 barra...")
        mat, p_dates, p_syms = _load_pred_long_table_matrix(pred_path)
        scores_barra, bridge_report = SignalBridge.project(
            scores_src=mat,
            source_dates=p_dates,
            source_symbols=p_syms,
            target_panel=barra_panel,
            input_signal_alignment=align,
            source_dataset=f"pred:{pred_path.name}",
            min_symbol_match_ratio=min_ratio,
        )
    elif not has_factor_input and ext_sig is not None:
        logging.info(f"读取外部信号宽表 {ext_sig} 并经 SignalBridge ({align}) 投影至 barra...")
        scores_barra, bridge_report = SignalBridge.from_parquet(
            ext_sig,
            barra_panel,
            input_signal_alignment=align,
            min_symbol_match_ratio=min_ratio,
        )
    else:
        if not has_factor_input:
            logging.info("未指定外部信号或因子，默认使用 '-ts_sum(c2c_ret, 5)' 进行演示回测")
        defn = _resolve_factor_definition(args)
        rq_panel = barra_panel if args.synthetic else profile.load_panel(PanelSpec(version="rq"))
        logging.info(f"在 rq 域求值因子 ({defn.name}) 并计算统计归因...")
        scores_rq, probe_rep = evaluate_factor_definition(defn, rq_panel, profile=profile)
        v4_stats = evaluate_factor_v4_stats(scores_rq, rq_panel, profile=profile)
        logging.info(f"经 SignalBridge ({align}) 将 rq 信号单向投影至 barra...")
        scores_barra, bridge_report = SignalBridge.from_panel(
            rq_panel,
            scores_rq,
            barra_panel,
            input_signal_alignment=align,
            min_symbol_match_ratio=min_ratio,
        )

    exec_panel, exec_scores = _slice_panel_and_scores(
        barra_panel, scores_barra, bt_cfg.start_date, bt_cfg.end_date
    )

    logging.info(
        f"构建目标权重: mode={bt_cfg.portfolio.mode}, "
        f"T={exec_panel.T} 日 ({exec_panel.dates[0]} ~ {exec_panel.dates[-1]}), N={exec_panel.N}"
    )
    logging.info(
        f"调用 Rust 状态机撮合: entry_window={bt_cfg.execution.entry_window}, "
        f"fee_mode={fees_cfg.fee_mode}, reserve_cash={bt_cfg.execution.reserve_cash}"
    )
    if bt_cfg.portfolio.mode == "barra_qp":
        result = profile.run_barra_backtest(exec_panel, exec_scores, config=bt_cfg, fees=fees_cfg)
    elif bt_cfg.portfolio.mode == "quantile":
        weights = profile.build_weights(
            exec_scores,
            np.zeros_like(exec_scores),
            exec_panel.mask,
            config=bt_cfg.portfolio,
            panel=exec_panel,
            reserve_cash=bt_cfg.execution.reserve_cash,
        )
        result = run_stock_backtest_pipeline(
            exec_panel,
            weights,
            config=bt_cfg,
            fees=fees_cfg,
            benchmark_mode="absolute" if args.synthetic else "excess",
        )
    else:
        raise ConfigError(f"不支持的组合模式 {bt_cfg.portfolio.mode!r}")

    out_dir = (
        root / args.output_dir
        if args.output_dir is not None
        else (root / "runs" / f"stocks_bt_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    html_file = out_dir / "report.html"
    generate_html_report(
        result,
        html_file,
        title=f"FactorLibrary A 股回测报告 ({args.profile}) - {out_dir.name}",
        v4_stats=v4_stats,
        probe_report=probe_rep,
        market="stocks",
    )
    csv_file = out_dir / "daily_equity.csv"
    result.to_dataframe().write_csv(csv_file)

    summary = summary_dict(result, v4_stats=v4_stats, probe_report=probe_rep)
    summary["profile"] = args.profile
    summary["portfolio_mode"] = bt_cfg.portfolio.mode
    summary["entry_window"] = bt_cfg.execution.entry_window
    summary["fee_mode"] = fees_cfg.fee_mode
    summary["fee_rate"] = fees_cfg.effective_flat_fee_rate
    summary["reserve_cash"] = bt_cfg.execution.reserve_cash
    if "optimizer_diagnostics" in result.extras:
        summary["optimizer_diagnostics"] = result.extras["optimizer_diagnostics"]
    if "unfilled_orders" in result.extras:
        summary["unfilled_orders_count"] = len(result.extras["unfilled_orders"])
    if bridge_report is not None:
        summary["bridge_audit"] = bridge_report.to_dict()

    metrics_file = out_dir / "metrics.json"
    metrics_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    logging.info(f"[PASS] 诊断报告已落盘: {html_file}")
    logging.info(f"[PASS] 指标汇总已落盘: {metrics_file}")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _futures_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FactorLibrary 期货 14 因子风险模型、四模式组合优化与高精度离散回测入口",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--version", type=str, default=None, help="期货面板版本 (v1 | v2)")
    parser.add_argument(
        "--start", "--start-date", type=str, default=None, help="回测起始日期 (YYYY-MM-DD)"
    )
    parser.add_argument(
        "--end", "--end-date", type=str, default=None, help="回测结束日期 (YYYY-MM-DD)"
    )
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
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--factor",
        type=str,
        default=None,
        help="DSL 因子表达式 (默认使用 10 日截面/时序动量 ts_delta(close, 10) / delay(close, 10))",
    )
    parser.add_argument(
        "--postprocess",
        type=str,
        default=None,
        help="逗号分隔或预设名后处理链 (默认空白)",
    )
    source.add_argument("--pred", type=Path, default=None, help="外部预测 Parquet 文件路径")
    parser.add_argument(
        "--strategy-style",
        type=str,
        default=None,
        choices=["cs", "ts"],
        help="策略流派: cs (截面多空) | ts (时序 CTA)",
    )
    parser.add_argument(
        "--pos-mode",
        type=str,
        default=None,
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
        default=None,
        choices=["default", "day_open_30m", "session_open_30m"],
        help="Stage 5 开盘撮合执行时钟",
    )
    parser.add_argument(
        "--fee-mode",
        type=str,
        default=None,
        choices=["realistic", "flat"],
        help="费用模式 (realistic 真实分品种 | flat 统一比例对账)",
    )
    parser.add_argument(
        "--flat-fee-rate", "--fee-rate", type=float, default=None, help="flat 模式单边费率"
    )
    parser.add_argument("--slip-bps", type=float, default=None, help="额外 bps 滑点")
    parser.add_argument("--target-vol", type=float, default=None, help="目标年化波动率")
    parser.add_argument("--max-single-weight", type=float, default=None, help="单品种权重上限")
    parser.add_argument("--max-gross-leverage", type=float, default=None, help="总名义杠杆上限")
    parser.add_argument("--max-margin-ratio", type=float, default=None, help="最大保证金占比")
    parser.add_argument("--init-cash", type=float, default=None, help="初始资金 (元)")
    parser.add_argument("--config", type=Path, default=None, help="可选完整闭环 YAML 配置文件")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="使用内置多板块合成期货面板快速运行冒烟验证",
    )
    parser.add_argument(
        "--output-dir", "--out-dir", type=Path, default=None, help="可选结果落盘目录"
    )
    parser.add_argument("--panel", "--panel-dir", type=Path, help="研究面板目录")
    parser.add_argument("--fees", type=Path, help="品种规格与费率 YAML")
    source.add_argument("--factor-file", type=Path, help="JSON、YAML 或 Python 因子定义")
    parser.add_argument("--probe-only", action="store_true", help="仅执行静态探针")
    parser.add_argument("--strategy", help="cs/ts、组合模式或 StrategyBase 文件路径")
    parser.add_argument("--strategy-class", help="自定义策略类名")
    parser.add_argument(
        "--mode",
        choices=["cs", "ts", "rule", "lp", "qp", "custom", "quantile"],
        help="策略流派或组合模式",
    )
    parser.add_argument("--top-quantile", type=float, help="选取头部分位比例 (0, 1]")
    parser.add_argument("--long-short", action="store_true", help="分位组合同时做空尾部")
    parser.add_argument("--universe", help="逗号分隔的期货品种或资产大类")
    return parser


def parse_futures_backtest_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _futures_parser().parse_args(argv)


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


def run_futures_backtest_cli(args: argparse.Namespace, root_dir: Path | None = None) -> int:
    root = (root_dir or Path.cwd()).resolve()
    args = argparse.Namespace(**vars(args))
    for name in ("config", "fees", "panel", "factor_file", "pred", "strategy_file", "output_dir"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, root / path)
    if args.probe_only:
        rep = probe_factor(_futures_definition(args))
        print(json.dumps(rep, ensure_ascii=False))
        return 0 if rep.get("status") == "ok" else 1

    for option in (args.strategy, args.mode):
        if option in ("cs", "ts"):
            args.strategy_style = option
        elif option in ("rule", "lp", "qp", "custom", "quantile"):
            args.pos_mode = option
        elif option:
            if args.strategy_file:
                raise ConfigError("请通过 --strategy 或 --strategy-file 指定一个策略文件")
            args.strategy_file = root / option
    if args.strategy_file or args.strategy_class:
        if args.pos_mode not in (None, "custom"):
            raise ConfigError("策略文件和策略类仅适用于 custom 模式")
        args.pos_mode = "custom"
    # 旧因子/预测命令默认读取 v1 并输出 HTML；显式优化参数选择闭环求解器。
    legacy = (
        not args.synthetic
        and not (
            args.pos_mode
            or args.strategy_style
            or args.top_quantile is not None
            or args.long_short
            or args.version
            or args.exec_clock
            or args.max_margin_ratio is not None
            or args.max_gross_leverage is not None
            or args.max_single_weight is not None
            or args.target_vol is not None
            or args.slip_bps is not None
        )
        and any((args.factor, args.factor_file, args.pred, args.panel, args.fees))
    )
    prof = FuturesProfile(root=root)
    if legacy:
        panel = Panel.load(args.panel or root / "data/derived/futures/v1")
        return _run_classic(args, root, prof, _filter_futures(panel, args))
    args.slip_bps = args.slip_bps if args.slip_bps is not None else 0.0
    args.target_vol = args.target_vol if args.target_vol is not None else 0.12
    args.max_single_weight = args.max_single_weight if args.max_single_weight is not None else 0.12
    args.max_gross_leverage = (
        args.max_gross_leverage if args.max_gross_leverage is not None else 2.0
    )
    args.max_margin_ratio = args.max_margin_ratio if args.max_margin_ratio is not None else 0.50
    args.pos_mode = args.pos_mode or "rule"
    args.strategy_style = args.strategy_style or "cs"
    args.exec_clock = args.exec_clock or "day_open_30m"
    args.version = args.version or "v2"
    args.init_cash = args.init_cash if args.init_cash is not None else 20_000_000
    args.fee_mode = args.fee_mode or "realistic"
    args.flat_fee_rate = args.flat_fee_rate if args.flat_fee_rate is not None else 0.0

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
        panel = (
            Panel.load(args.panel)
            if args.panel
            else prof.load_panel(PanelSpec(version=args.version, load_labels=False))
        )
        eff_clock = args.exec_clock

    panel = _filter_futures(panel, args)
    eff_mask = panel.mask
    if args.pred is not None:
        scores = _load_external_scores(args.pred, panel)
    else:
        defn = _futures_definition(args, default="ts_delta(close, 10) / delay(close, 10)")
        raw_scores, _ = evaluate_factor_definition(defn, panel, profile=prof)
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
        mode="rule" if args.pos_mode == "quantile" else args.pos_mode,
        strategy_style=args.strategy_style,
        target_volatility=float(pos_sec.get("target_volatility", args.target_vol)),
        max_single_weight=float(pos_sec.get("max_single_weight", args.max_single_weight)),
        max_gross_leverage=float(pos_sec.get("max_gross_leverage", args.max_gross_leverage)),
        max_margin_ratio=float(args.max_margin_ratio),
        style_bounds=dict(pos_sec.get("style_bounds") or {}),
        sector_bounds=dict(pos_sec.get("sector_bounds") or {}),
        horizon_enabled=bool(pos_sec.get("horizon_enabled", False)),
        custom_code=custom_code,
        custom_strategy_class=args.strategy_class,
    )
    opt = FuturesPortfolioOptimizer(opt_cfg, risk_model=rm)
    if args.pos_mode == "quantile" or args.top_quantile is not None or args.long_short:
        if args.pos_mode not in ("rule", "quantile"):
            raise ConfigError("分位选股不能与 LP、QP 或自定义策略混用")
        weights = _quantile_weights(scores, panel.mask, args)
        solver_meta = {"mode": "quantile", "long_short": args.long_short}
    else:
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
            use_panel_specs=args.fees is None,
        ),
    )
    adapter = FuturesMarketAdapter(
        raw_dir=root / "exports", fees_config_path=args.fees or root / "configs/futures/fees.yaml"
    )
    res = run_futures_backtest_pipeline(panel, weights, config=bt_cfg, adapter=adapter)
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

    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "metrics.json").write_text(
            json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        with (args.output_dir / "daily_equity.csv").open("w", newline="", encoding="utf-8") as fh:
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

    print(json.dumps(summary_payload, ensure_ascii=False, indent=2))
    return 0


def _filter_futures(panel: Panel, args: argparse.Namespace) -> Panel:
    if args.universe in ("all", "commodity", "financial", "bond"):
        args.asset_class = args.universe
        args.universe = None
    sectors_list = (
        [s.strip() for s in args.sectors.split(",") if s.strip()] if args.sectors else None
    )
    panel, _, _ = slice_panel(panel, None, args.start, args.end)
    sec_mask = build_asset_sector_mask(panel, asset_class=args.asset_class, sectors=sectors_list)
    if args.universe:
        symbols = {symbol.strip() for symbol in args.universe.split(",")}
        sec_mask &= np.isin(panel.symbols, list(symbols))
        if not sec_mask.any():
            raise ConfigError("指定品种范围为空")
    eff_mask = np.asfortranarray(panel.mask & sec_mask[None, :])
    return Panel(
        dates=panel.dates,
        symbols=panel.symbols,
        fields=panel.fields,
        mask=eff_mask,
        labels=panel.labels,
        aux_fields=panel.aux_fields,
        meta=panel.meta,
    )


def _quantile_weights(scores: np.ndarray, mask: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    fraction = args.top_quantile if args.top_quantile is not None else 0.2
    if not 0 < fraction <= (0.5 if args.long_short else 1):
        raise ConfigError("分位比例须在 (0,1] 内，多空组合不得超过 0.5")
    weights = np.zeros_like(scores, order="F")
    sides = 2 if args.long_short else 1
    for t, row in enumerate(scores):
        valid = np.flatnonzero(mask[t] & np.isfinite(row))
        count = min(max(1, int(valid.size * fraction)), valid.size // sides)
        if not count:
            continue
        order = valid[np.argsort(row[valid], kind="stable")]
        weight = min(args.max_single_weight, min(1.0, args.max_gross_leverage) / (count * sides))
        weights[t, order[-count:]] = weight
        if args.long_short:
            weights[t, order[:count]] = -weight
    return weights


def _futures_definition(
    args: argparse.Namespace, default: str = "ts_zscore(close, 20)"
) -> FactorDefinition:
    if args.factor_file is not None:
        defn = FactorDefinition.from_file(args.factor_file)
        if args.postprocess is not None:
            defn.postprocess = parse_postprocess_pipeline(args.postprocess)
        return defn

    expr = args.factor or default
    return FactorDefinition(
        name="cli_factor",
        factor_type="expression",
        expression=expr,
        postprocess=parse_postprocess_pipeline(args.postprocess),
    )


def _run_classic(
    args: argparse.Namespace, root: Path, profile: FuturesProfile, panel: Panel
) -> int:
    cfg = load_backtest_config(args.config or root / "configs/futures/backtest.yaml")
    if args.init_cash is not None:
        cfg = replace(cfg, capital=replace(cfg.capital, init_cash=args.init_cash))
    cfg = replace(
        cfg,
        execution=replace(
            cfg.execution,
            use_panel_specs=cfg.execution.use_panel_specs and args.fees is None,
            fee_mode=args.fee_mode or cfg.execution.fee_mode,
            flat_fee_rate=args.flat_fee_rate
            if args.flat_fee_rate is not None
            else cfg.execution.flat_fee_rate,
        ),
    )
    adapter = FuturesMarketAdapter(
        raw_dir=root / "exports", fees_config_path=args.fees or root / "configs/futures/fees.yaml"
    )
    out_dir = args.output_dir or root / "runs" / f"backtest_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    probe_rep = None
    v4_stats = None
    if args.pred:
        scores = _load_external_scores(args.pred, panel)
    else:
        defn = _futures_definition(args)
        scores, probe_rep = evaluate_factor_definition(defn, panel, profile=profile)
        v4_stats = evaluate_factor_v4_stats(scores, panel, profile=profile)

    # 4. 构建组合目标连续权重矩阵 W (T x N)
    logging.info("开始组合构建: 波动率平价、收缩协方差、持仓截断与缓冲带调仓...")
    close_field = panel.get_field("close")
    returns = compute_daily_returns_from_prices(close_field)
    weights = build_portfolio_weights(scores, returns, panel.mask, cfg.portfolio, profile=profile)

    # 5. 执行 Rust 期货实盘状态机回测
    logging.info("调用 Rust 内核执行逐日盯市 (Mark-to-Market) 状态机回测...")
    result = run_backtest(panel, weights, config=cfg, adapter=adapter, profile=profile)

    # 6. 生成交互式 HTML 诊断报告与 JSON 汇总
    html_file = out_dir / "report.html"
    generate_html_report(
        result,
        html_file,
        title=f"FactorLibrary 期货回测诊断报告 - {out_dir.name}",
        v4_stats=v4_stats,
        probe_report=probe_rep,
    )
    logging.info(f"[PASS] 交互式 HTML 诊断报告已成功生成: {html_file}")

    # 导出逐日财务流水账 CSV
    df = result.to_dataframe()
    csv_file = out_dir / "daily_equity.csv"
    df.write_csv(csv_file)
    logging.info(f"[PASS] 每日资产流水记录已导出: {csv_file}")

    # 保存元数据与摘要
    summary_file = out_dir / "metrics.json"
    summary = json.dumps(
        summary_dict(result, v4_stats=v4_stats, probe_report=probe_rep),
        indent=2,
        ensure_ascii=False,
    )
    summary_file.write_text(summary, encoding="utf-8")
    print(summary)
    return 0
