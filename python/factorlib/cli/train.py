"""GP、ML、DL 训练与端到端研究流水线。"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

import yaml
from polars.exceptions import PolarsError

from factorlib.core.admission_audit import audit_candidates
from factorlib.core.config import (
    AdmissionConfig,
    GPConfig,
    MLConfig,
    gp_config_from_dict,
    load_gp_config,
    load_ml_config,
    ml_config_from_dict,
)
from factorlib.core.errors import FactorLibError
from factorlib.core.panel import Panel
from factorlib.core.panel_utils import to_json_safe
from factorlib.core.registry import FactorRegistry, ResearchRecipeRecord
from factorlib.core.runs import RunTracker
from factorlib.core.synthetic import (
    create_synthetic_futures_panel,
    create_synthetic_stocks_panel,
)
from factorlib.gp.engine import GPEngine
from factorlib.markets.profile import MarketProfile, PanelSpec
from factorlib.markets.registry import get_profile
from factorlib.ml.dataset import parse_label_horizon
from factorlib.ml.pipeline import WalkForwardPipeline, WalkForwardResult
from factorlib.research import pipeline

_TRAINING_ERRORS = (
    FactorLibError,
    ValueError,
    TypeError,
    LookupError,
    ArithmeticError,
    OSError,
    RuntimeError,
    ImportError,
    MemoryError,
    PolarsError,
    yaml.YAMLError,
    sqlite3.Error,
)


def register_train_subparser(commands: argparse._SubParsersAction) -> None:
    domain = commands.add_parser("train", help="因子挖掘、模型训练与流水线")
    leaves = domain.add_subparsers(dest="command", required=True)
    for name, parser, handler in (
        ("gp", _gp_parser(), run_gp_cli),
        ("ml", _ml_parser(), run_ml_cli),
        ("dl", _dl_parser(), run_dl_cli),
        ("pipeline", pipeline.build_pipeline_parser(), _run_pipeline),
    ):
        leaf = leaves.add_parser(name, parents=[parser], add_help=False, help=parser.description)
        if name == "pipeline":
            leaf.add_argument("--synthetic", action="store_true", help="使用合成期货面板")
            leaf.add_argument(
                "--config",
                type=Path,
                dest="backtest_config",
                default=argparse.SUPPRESS,
                help="同 --backtest-config",
            )
        leaf.set_defaults(handler=handler)


def _run_pipeline(args: argparse.Namespace, root: Path) -> int:
    result = pipeline.run_pipeline(
        root=root,
        # 按年滚动需要跨过训练、验证和预测年份。
        panel=create_synthetic_futures_panel(n_days=580) if args.synthetic else None,
        panel_dir=args.panel_dir,
        db_path=args.db,
        backtest_config_path=args.backtest_config,
        fees_config_path=args.fees_config,
        gp_config_path=args.gp_config,
        ml_config_path=args.ml_config,
        factor_expr=args.factor,
        run_gp=args.run_gp,
        gp_generations=args.gp_generations,
        gp_population=args.gp_population,
        ml_model=args.ml_model,
        skip_seed=args.skip_seed,
        output_dir=args.output_dir,
    )
    _print_result({k: v for k, v in result.items() if k != "backtest_result"})
    return 0


def _print_result(result: dict[str, Any]) -> None:
    print(json.dumps(to_json_safe(result), ensure_ascii=False, allow_nan=False))


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _gp_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FactorLibrary 强类型遗传规划 (STGP) 自动化因子挖掘入口"
    )
    parser.add_argument(
        "--recipe",
        type=str,
        default=None,
        help="冻结实验配方 ID (从 SQLite research_recipe 表加载配置与 FeatureSet 快照)",
    )
    parser.add_argument(
        "--market",
        type=str,
        default=None,
        choices=["futures", "stocks"],
        help="目标市场域 (futures | stocks，未传 --recipe 时默认 futures)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="GP 配置文件路径 (默认按市场选取 configs/<market>/gp_default.yaml)",
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=None,
        help="派生研究面板目录路径 (默认按市场选取 data/derived/<market>/v1)",
    )
    parser.add_argument(
        "--extension",
        action="append",
        default=[],
        help="挂载的 1m/日频扩展特征包 ID（可多次传入，与配方内扩展包合并）",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/registry/factors.sqlite"),
        help="SQLite 因子注册库路径 (默认: data/registry/factors.sqlite)",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="实验运行轨迹输出根目录 (默认: runs)",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="指定实验 run_id (默认自动按时间戳生成 gp_YYYYMMDD_HHMMSS)",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=None,
        help="覆盖配置中的总种群大小 (例如 1000)",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=None,
        help="覆盖配置中的演化代数 (例如 50)",
    )
    parser.add_argument(
        "--islands",
        type=int,
        default=None,
        help="覆盖配置中的演化岛屿数 (例如 4)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="覆盖配置中的随机种子 (例如 42)",
    )
    parser.add_argument(
        "--min-valid-icir",
        type=float,
        default=None,
        help="覆盖准入管线验证集最小 |ICIR| 阈值 (默认读取配置文件)",
    )
    parser.add_argument(
        "--register-status",
        type=str,
        default=None,
        choices=["candidate", "accepted"],
        help="入库因子初始状态 (--recipe 模式默认 candidate，传统模式默认 accepted)",
    )
    parser.add_argument(
        "--no-register",
        action="store_true",
        help="仅执行挖掘与准入验证，不将结果写入 SQLite 因子库",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="使用内置合成演示面板运行 (当本地派生面板未构建时)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别 (默认: INFO)",
    )
    return parser


def parse_gp_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _gp_parser().parse_args(argv)


def _apply_gp_overrides(cfg: GPConfig, args: argparse.Namespace) -> GPConfig:
    updates: dict[str, object] = {}
    if args.population is not None:
        updates["population"] = int(args.population)
    if args.generations is not None:
        updates["generations"] = int(args.generations)
    if args.islands is not None:
        updates["islands"] = int(args.islands)
    if args.seed is not None:
        updates["seed"] = int(args.seed)
    if args.min_valid_icir is not None:
        updates["admission"] = dataclasses.replace(
            cfg.admission,
            min_valid_ic_ir=float(args.min_valid_icir),
        )
    elif isinstance(cfg.admission, AdmissionConfig):
        pass
    if updates:
        return dataclasses.replace(cfg, **updates)  # type: ignore[arg-type]
    return cfg


def _build_gp_config_from_recipe(
    recipe: ResearchRecipeRecord,
    base_cfg_path: Path | None,
) -> GPConfig:
    raw: dict[str, Any] = {}
    if base_cfg_path is not None and base_cfg_path.exists():
        loaded = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded
    raw = _deep_merge(raw, recipe.params)
    raw["seed"] = int(recipe.seed)
    raw["label"] = recipe.target_label
    if recipe.splits:
        raw["splits"] = copy.deepcopy(recipe.splits)
    return gp_config_from_dict(raw)


def _format_gp_report(
    engine: GPEngine,
    run_id: str,
    elapsed_sec: float,
    recipe_id: str | None = None,
) -> str:
    summary = engine.last_admission_summary
    lines = [
        f"# STGP 因子挖掘实验报告 (`{run_id}`)",
        "",
        "## 1. 实验配置与概览",
        f"- **市场域**: `{engine.market}`",
        f"- **实验配方 ID**: `{recipe_id or 'cli_yaml'}`",
        f"- **随机种子**: `{engine.cfg.seed}`",
        f"- **预测目标标签**: `{engine.label_name}` (horizon = {engine.horizon})",
        f"- **种群规模**: `{engine.cfg.population}` ({engine.cfg.islands} 岛屿)",
        f"- **演化代数**: `{engine.cfg.generations}`",
        f"- **累计唯一求值表达式数**: `{engine.total_unique_evaluated}`",
        f"- **总运行耗时**: `{elapsed_sec:.2f}s`",
        "",
        "## 2. 五步准入筛选漏斗",
    ]
    if summary is not None:
        lines.extend(
            [
                f"- **Step 1 (Top-K 名人堂初筛)**: `{summary.n_step1_top_k}`",
                f"- **Step 2 (验证集同向 & |ICIR| >= {engine.cfg.admission.min_valid_ic_ir})**: "
                f"`{summary.n_step2_valid_ic}`",
                f"- **Step 3 (截面换手率 <= {engine.cfg.admission.max_turnover})**: "
                f"`{summary.n_step3_turnover}`",
                f"- **Step 4 (贪心正交化去相关 max|ρ| < "
                f"{engine.cfg.admission.max_library_corr})**: "
                f"`{summary.n_step4_orthogonal}`",
                f"- **Step 5 (原子化入库登记)**: `{summary.n_step5_registered}`",
                "",
                "## 3. 入围合格因子清单",
                "",
                "| ID | 状态 | 推荐方向 | 规范化表达式 | 训练集 ICIR | "
                "验证集 ICIR | 验证集换手率 | 最大相关性 |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for f in summary.admitted:
            fid_str = str(f.factor_id) if f.factor_id is not None else "-"
            lines.append(
                f"| {fid_str} | {f.status} | {f.sign:+d} | `{f.canon_expr}` | "
                f"{f.train_ic_ir:+.3f} | "
                f"{f.valid_ic_ir:+.3f} | {f.valid_turnover:.2%} | {f.max_corr:.3f} |"
            )
    return "\n".join(lines) + "\n"


def _load_training_panel(
    profile: MarketProfile, market: str, panel_path: Path, extensions: list[str], *, synthetic: bool
) -> Panel | None:
    if synthetic:
        logging.info("正在创建 [%s] 合成演示研究面板...", market)
        panel = (
            create_synthetic_stocks_panel()
            if market == "stocks"
            else create_synthetic_futures_panel()
        )
        if extensions:
            profile.attach_extensions(panel, extensions)
        return panel
    if not panel_path.exists():
        logging.error("研究面板目录不存在: %s", panel_path)
        return None
    logging.info("正在加载 [%s] 研究面板: %s (extensions=%s)...", market, panel_path, extensions)
    return profile.load_panel(PanelSpec(panel_dir=panel_path, extensions=extensions))


def run_gp_cli(args: argparse.Namespace, root_dir: Path | None = None) -> int:
    root = (root_dir or Path.cwd()).resolve()
    db_path = root / args.db
    runs_dir = root / args.runs_dir

    registry = FactorRegistry(db_path=db_path)
    recipe: ResearchRecipeRecord | None = None
    if args.recipe:
        recipe = registry.get_recipe(args.recipe)
        if recipe is None:
            logging.error("未在数据库 %s 中找到配方 ID: %s", db_path, args.recipe)
            return 1
        if recipe.kind != "gp":
            logging.error("配方 %s 类型为 %r，无法用于 GP 挖掘任务", recipe.recipe_id, recipe.kind)
            return 1
        market = recipe.market
        if args.market and args.market != market:
            logging.warning(
                "命令行 --market=%s 与配方所属市场 %s 不一致，强制使用配方市场 %s",
                args.market,
                market,
                market,
            )
    else:
        market = args.market or "futures"

    profile = get_profile(market)
    if hasattr(profile, "root"):
        profile.root = root  # type: ignore[attr-defined]

    default_cfg_path = profile.config_path("gp")
    cfg_path = (root / args.config) if args.config is not None else default_cfg_path

    if recipe is not None:
        cfg = _build_gp_config_from_recipe(recipe, cfg_path if cfg_path.exists() else None)
        extensions: list[str] = list(dict.fromkeys([*recipe.extensions, *(args.extension or [])]))
        feature_set: dict[str, Any] | None = recipe.feature_set or None
        register_status = args.register_status or "candidate"
        panel_override = recipe.params.get("panel_dir")
        default_panel_path = root / panel_override if panel_override else profile.paths().panel_dir
    else:
        if not cfg_path.exists():
            logging.error("GP 配置文件不存在: %s", cfg_path)
            return 1
        cfg = load_gp_config(cfg_path)
        extensions = list(dict.fromkeys(args.extension or []))
        feature_set = None
        register_status = args.register_status or "accepted"
        default_panel_path = profile.paths().panel_dir

    cfg = _apply_gp_overrides(cfg, args)

    panel_path = root / args.panel if args.panel is not None else default_panel_path
    panel = _load_training_panel(profile, market, panel_path, extensions, synthetic=args.synthetic)
    if panel is None:
        return 1
    logging.info(
        "面板加载完成: T=%d 交易日, N=%d 标的, %d 特征字段",
        panel.T,
        panel.N,
        len(panel.fields),
    )

    data_version = str(panel.meta.get("panel_version", recipe.data_version if recipe else "v1"))

    tracker = RunTracker(
        kind="gp",
        run_id=args.run_id,
        runs_root=runs_dir,
        config_yaml=cfg.to_yaml(),
        data_version=data_version,
        registry=registry,
        market=market,
        recipe_id=recipe.recipe_id if recipe is not None else None,
    )
    logging.info(
        "实验运行轨迹目录已创建: %s (run_id=%s, market=%s, recipe=%s)",
        tracker.run_dir,
        tracker.run_id,
        market,
        recipe.recipe_id if recipe is not None else "none",
    )

    t0 = time.perf_counter()
    try:
        gp_engine = GPEngine(
            cfg=cfg,
            panel=panel,
            registry=registry,
            tracker=tracker,
            market=market,
            recipe_id=recipe.recipe_id if recipe is not None else None,
            feature_set=feature_set,
            register_status=register_status,
        )
        admitted = gp_engine.run(
            run_id=tracker.run_id,
            register_to_db=not args.no_register,
        )
        elapsed_sec = time.perf_counter() - t0
        md_report = _format_gp_report(
            gp_engine,
            tracker.run_id,
            elapsed_sec,
            recipe_id=recipe.recipe_id if recipe is not None else None,
        )
        tracker.save_text("summary.md", md_report)
    except _TRAINING_ERRORS as exc:
        logging.exception("GP 挖掘运行异常中断: %s", exc)
        tracker.finish(status="failed")
        return 1

    _print_result(
        {
            "run_id": tracker.run_id,
            "market": market,
            "elapsed_sec": elapsed_sec,
            "evaluated": gp_engine.total_unique_evaluated,
            "register_status": register_status,
            "admitted": [
                {
                    "factor_id": f.factor_id,
                    "sign": f.sign,
                    "train_ic_ir": f.train_ic_ir,
                    "valid_ic_ir": f.valid_ic_ir,
                    "valid_turnover": f.valid_turnover,
                    "max_corr": f.max_corr,
                    "canon_expr": f.canon_expr,
                }
                for f in admitted
            ],
        }
    )
    return 0


def _ml_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FactorLibrary Walk-Forward 机器学习多因子合成入口"
    )
    parser.add_argument(
        "--recipe",
        type=str,
        default=None,
        help="冻结实验配方 ID (从 SQLite research_recipe 表加载配置与 FeatureSet 快照)",
    )
    parser.add_argument(
        "--market",
        type=str,
        default=None,
        choices=["futures", "stocks"],
        help="目标市场域 (futures | stocks，未传 --recipe 时默认 futures)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="ML 配置文件路径 (默认按市场选取 configs/<market>/ml_default.yaml)",
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=None,
        help="派生研究面板目录路径 (默认按市场选取 data/derived/<market>/v1)",
    )
    parser.add_argument(
        "--extension",
        action="append",
        default=[],
        help="挂载的 1m/日频扩展特征包 ID（可多次传入，与配方内扩展包合并）",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/registry/factors.sqlite"),
        help="SQLite 因子注册库路径 (默认: data/registry/factors.sqlite)",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="实验运行轨迹输出根目录 (默认: runs)",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="指定实验 run_id (默认自动按时间戳生成 ml_YYYYMMDD_HHMMSS)",
    )
    parser.add_argument(
        "--start-year",
        type=int,
        default=None,
        help="覆盖预测起始年份 (例如 2018)",
    )
    parser.add_argument(
        "--end-year",
        type=int,
        default=None,
        help="覆盖预测结束年份 (例如 2026)",
    )
    parser.add_argument(
        "--train-window",
        type=str,
        choices=["expanding", "rolling"],
        default=None,
        help="覆盖训练窗口模式 (expanding 或 rolling)",
    )
    parser.add_argument(
        "--purge-window",
        type=int,
        default=None,
        help="覆盖 Purge 隔离天数 h",
    )
    parser.add_argument(
        "--target-label",
        type=str,
        default=None,
        help="覆盖预测目标标签名 (如 y_5 或纯特质标签 y_idio_5)",
    )
    parser.add_argument(
        "--strict-min-years",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="是否强制要求历史训练年份满足 min_train_years (默认 True)",
    )
    parser.add_argument(
        "--out-parquet",
        type=Path,
        default=None,
        help="指定输出的 pred_panel.parquet 路径 (默认位于本次 run 目录中)",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="使用内置合成演示面板运行 (当本地派生面板未构建时)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别 (默认: INFO)",
    )
    return parser


def parse_ml_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _ml_parser().parse_args(argv)


def _apply_ml_overrides(cfg: MLConfig, args: argparse.Namespace) -> MLConfig:
    wf_updates: dict[str, object] = {}
    if args.start_year is not None:
        wf_updates["start_predict_year"] = int(args.start_year)
    if args.end_year is not None:
        wf_updates["end_predict_year"] = int(args.end_year)
    if args.train_window is not None:
        wf_updates["train_window"] = str(args.train_window)
    if args.purge_window is not None:
        wf_updates["purge_window"] = int(args.purge_window)

    if wf_updates:
        new_wf = dataclasses.replace(cfg.walk_forward, **wf_updates)  # type: ignore[arg-type]
        cfg = dataclasses.replace(cfg, walk_forward=new_wf)
    if getattr(args, "target_label", None):
        cfg = dataclasses.replace(cfg, target_label=str(args.target_label))
    return cfg


def _build_ml_config_from_recipe(
    recipe: ResearchRecipeRecord,
    base_cfg_path: Path | None,
) -> MLConfig:
    raw: dict[str, Any] = {}
    if base_cfg_path is not None and base_cfg_path.exists():
        loaded = yaml.safe_load(base_cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded
    raw = _deep_merge(raw, recipe.params)
    raw["target_label"] = recipe.target_label
    return ml_config_from_dict(raw)


def _format_ml_report(
    result: WalkForwardResult,
    cfg: MLConfig,
    run_id: str,
    elapsed_sec: float,
    market: str = "futures",
    recipe_id: str | None = None,
) -> str:
    lines = [
        f"# Walk-Forward 机器学习多因子合成报告 (`{run_id}`)",
        "",
        "## 1. 运行配置与环境",
        f"- **市场域**: `{market}`",
        f"- **实验配方 ID**: `{recipe_id or 'cli_yaml'}`",
        f"- **预测目标标签**: `{cfg.target_label}`",
        f"- **预测时段**: `{cfg.walk_forward.start_predict_year}` ~ "
        f"`{cfg.walk_forward.end_predict_year}`",
        f"- **窗口模式**: `{cfg.walk_forward.train_window}`",
        f"- **时序净化隔离带 (Purge)**: `{cfg.walk_forward.purge_window}` 天",
        f"- **参与特征因子数**: `{len(result.feature_names)}` 个",
        f"- **总耗时**: `{elapsed_sec:.2f}s`",
        "",
        "## 2. 样本外模型综合表现对账 (Out-Of-Sample)",
        "",
        result.summary_table(),
        "",
        "## 3. 逐年切片滚动对账明细",
        "",
        "| 折索引 | 预测年份 | 训练样本数 | 验证样本数 | 测试样本数 | "
        "EqualWeight | RollingICIR | Ridge | LightGBM |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for f in result.fold_metrics:
        m = f.get("models", {})
        lines.append(
            f"| {f['fold_idx']} | {f['predict_year']} | {f['n_train']} | "
            f"{f['n_val']} | {f['n_test']} | "
            f"{m.get('equal_weight', 0.0):+.4f} | "
            f"{m.get('rolling_icir', 0.0):+.4f} | "
            f"{m.get('ridge', 0.0):+.4f} | "
            f"{m.get('lightgbm', 0.0):+.4f} |"
        )

    lines.extend(["", "## 4. 因子库输入特征清单", ""])
    for i, name in enumerate(result.feature_names, 1):
        lines.append(f"{i}. `{name}`")

    return "\n".join(lines) + "\n"


def run_ml_cli(args: argparse.Namespace, root_dir: Path | None = None) -> int:
    root = (root_dir or Path.cwd()).resolve()
    db_path = root / args.db
    runs_dir = root / args.runs_dir

    registry = FactorRegistry(db_path=db_path)
    recipe: ResearchRecipeRecord | None = None
    if args.recipe:
        recipe = registry.get_recipe(args.recipe)
        if recipe is None:
            logging.error("未在数据库 %s 中找到配方 ID: %s", db_path, args.recipe)
            return 1
        if recipe.kind != "ml":
            logging.error("配方 %s 类型为 %r，无法用于 ML 合成任务", recipe.recipe_id, recipe.kind)
            return 1
        market = recipe.market
        if args.market and args.market != market:
            logging.warning(
                "命令行 --market=%s 与配方所属市场 %s 不一致，强制使用配方市场 %s",
                args.market,
                market,
                market,
            )
    else:
        market = args.market or "futures"

    profile = get_profile(market)
    if hasattr(profile, "root"):
        profile.root = root  # type: ignore[attr-defined]

    default_cfg_path = profile.config_path("ml")
    cfg_path = (root / args.config) if args.config is not None else default_cfg_path

    if recipe is not None:
        cfg = _build_ml_config_from_recipe(recipe, cfg_path if cfg_path.exists() else None)
        extensions: list[str] = list(dict.fromkeys([*recipe.extensions, *(args.extension or [])]))
        feature_set: dict[str, Any] | None = recipe.feature_set or None
        strict_min_years = bool(recipe.params.get("strict_min_years", args.strict_min_years))
        panel_override = recipe.params.get("panel_dir")
        default_panel_path = root / panel_override if panel_override else profile.paths().panel_dir
    else:
        if not cfg_path.exists():
            logging.error("ML 配置文件不存在: %s", cfg_path)
            return 1
        cfg = load_ml_config(cfg_path)
        extensions = list(dict.fromkeys(args.extension or []))
        feature_set = None
        strict_min_years = bool(args.strict_min_years)
        default_panel_path = profile.paths().panel_dir

    cfg = _apply_ml_overrides(cfg, args)

    panel_path = root / args.panel if args.panel is not None else default_panel_path
    panel = _load_training_panel(profile, market, panel_path, extensions, synthetic=args.synthetic)
    if panel is None:
        return 1
    logging.info(
        "面板加载完成: T=%d 交易日, N=%d 标的, 日期范围: %s ~ %s",
        panel.T,
        panel.N,
        panel.dates[0],
        panel.dates[-1],
    )

    data_version = str(panel.meta.get("panel_version", recipe.data_version if recipe else "v1"))

    tracker = RunTracker(
        kind="ml",
        run_id=args.run_id,
        runs_root=runs_dir,
        config_yaml=cfg.to_yaml(),
        data_version=data_version,
        registry=registry,
        market=market,
        recipe_id=recipe.recipe_id if recipe is not None else None,
    )
    logging.info(
        "实验运行轨迹目录已创建: %s (run_id=%s, market=%s, recipe=%s)",
        tracker.run_dir,
        tracker.run_id,
        market,
        recipe.recipe_id if recipe is not None else "none",
    )

    t0 = time.perf_counter()
    try:
        pipeline = WalkForwardPipeline.from_registry(
            panel=panel,
            config=cfg,
            registry=registry,
            market=market,
            feature_set=feature_set,
        )
        result = pipeline.run(strict_min_years=strict_min_years, tracker=tracker)
        elapsed_sec = time.perf_counter() - t0

        # 保存输出结果
        out_parquet = (
            root / args.out_parquet
            if args.out_parquet is not None
            else (tracker.run_dir / "pred_panel.parquet")
        )
        result.to_parquet(out_parquet)
        logging.info("样本外预测矩阵已导出至: %s", out_parquet)

        # 保存指标与 Markdown 报告
        tracker.save_json("metrics.json", result.metrics)
        tracker.save_json("fold_metrics.json", result.fold_metrics)
        tracker.save_json("feature_importances.json", result.feature_importances)

        report_md = _format_ml_report(
            result,
            cfg,
            tracker.run_id,
            elapsed_sec,
            market=market,
            recipe_id=recipe.recipe_id if recipe is not None else None,
        )
        tracker.save_text("summary.md", report_md)
        tracker.finish(status="completed")

    except _TRAINING_ERRORS as exc:
        logging.exception("ML 多因子合成运行异常: %s", exc)
        tracker.finish(status="failed")
        return 1

    _print_result(
        {
            "run_id": tracker.run_id,
            "market": market,
            "elapsed_sec": elapsed_sec,
            "out_parquet": str(out_parquet),
            "metrics": result.metrics,
        }
    )
    return 0


def _dl_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FactorLibrary 1d DL Alpha Purged Walk-Forward PyTorch 训练入口"
    )
    parser.add_argument(
        "--recipe",
        type=str,
        default=None,
        help="冻结实验配方 ID (从 SQLite research_recipe 表加载配置与 FeatureSet 快照)",
    )
    parser.add_argument(
        "--market",
        type=str,
        default=None,
        choices=["futures", "stocks"],
        help="目标市场域 (futures | stocks)",
    )
    parser.add_argument(
        "--panel",
        type=Path,
        default=None,
        help="派生研究面板目录路径",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/registry/factors.sqlite"),
        help="SQLite 因子注册库路径",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=Path("runs"),
        help="实验运行轨迹输出根目录",
    )
    parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="指定实验 run_id",
    )
    parser.add_argument(
        "--arch",
        "--model",
        type=str,
        default=None,
        help="模型骨架覆盖 (gated_mlp | gru | tcn | st_attention)",
    )
    parser.add_argument(
        "--target-label",
        type=str,
        default=None,
        help="覆盖预测目标标签 (如 y_5 或纯特质标签 y_idio_5)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="回看时间步长 L (默认 20)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="每折每种子的最大训练轮数 (默认 18)",
    )
    parser.add_argument(
        "--n-folds",
        type=int,
        default=None,
        help="Walk-Forward 折数",
    )
    parser.add_argument(
        "--n-seeds",
        type=int,
        default=None,
        help="每折随机种子集成数 (3~5)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="计算设备 (auto | cpu | cuda)",
    )
    parser.add_argument(
        "--audit",
        action="store_true",
        help="训练入库后立即执行三关正交准入预检并写入 audit_report.json",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="使用内置合成演示面板运行",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别",
    )
    return parser


def parse_dl_args(argv: list[str] | None = None) -> argparse.Namespace:
    return _dl_parser().parse_args(argv)


def _opt_float(val: Any, default: float | None = None) -> float | None:
    if val is None or val == "":
        return default
    return float(val)


def _opt_int(val: Any, default: int | None = None) -> int | None:
    if val is None or val == "":
        return default
    return int(val)


def run_dl_cli(args: argparse.Namespace, root_dir: Path | None = None) -> int:
    root = (root_dir or Path.cwd()).resolve()
    db_path = root / args.db
    runs_dir = root / args.runs_dir

    registry = FactorRegistry(db_path=db_path)
    recipe: ResearchRecipeRecord | None = None
    if args.recipe:
        recipe = registry.get_recipe(args.recipe)
        if recipe is None:
            logging.error("未在数据库 %s 中找到配方 ID: %s", db_path, args.recipe)
            return 1
        if recipe.kind != "dl":
            logging.error("配方 %s 类型为 %r，无法用于 DL 训练任务", recipe.recipe_id, recipe.kind)
            return 1
        market = recipe.market
    else:
        market = args.market or "futures"

    profile = get_profile(market)
    if hasattr(profile, "root"):
        profile.root = root  # type: ignore[attr-defined]

    extensions = list(recipe.extensions) if recipe is not None else []
    if args.synthetic:
        panel = (
            create_synthetic_stocks_panel()
            if market == "stocks"
            else create_synthetic_futures_panel()
        )
        if extensions:
            profile.attach_extensions(panel, extensions)
    else:
        panel_override = recipe.params.get("panel_dir") if recipe else None
        default_panel_path = root / panel_override if panel_override else profile.paths().panel_dir
        panel_path = (root / args.panel) if args.panel is not None else default_panel_path
        if not panel_path.exists():
            logging.warning("研究面板目录 %s 不存在，回退使用内置合成演示面板", panel_path)
            panel = (
                create_synthetic_stocks_panel()
                if market == "stocks"
                else create_synthetic_futures_panel()
            )
        else:
            panel = profile.load_panel(PanelSpec(panel_dir=panel_path, extensions=extensions))

    data_version = str(panel.meta.get("panel_version", recipe.data_version if recipe else "v1"))
    params = dict(recipe.params) if recipe is not None else {}
    target_label = (
        args.target_label
        if getattr(args, "target_label", None)
        else (recipe.target_label if recipe is not None else "y_5")
    )
    if target_label not in panel.labels:
        target_label = "y_5" if "y_5" in panel.labels else next(iter(panel.labels.keys()))

    horizon = parse_label_horizon(target_label, default=5)
    from factorlib.dl.materialize import evaluate_and_materialize_dl_alpha
    from factorlib.dl.models import default_model_hparams, normalize_model_arch
    from factorlib.dl.trainer import DLTrainConfig, train_dl_walk_forward

    arch_key = normalize_model_arch(args.arch or params.get("model"), market=market)
    arch_defaults = default_model_hparams(market=market, arch=arch_key)

    seq_len = max(2, int(args.seq_len or params.get("seq_len") or 20))
    if panel.T < 50:
        seq_len = min(seq_len, max(4, panel.T // 4))

    n_folds = max(2, min(8, int(args.n_folds or params.get("n_folds") or 4)))
    n_seeds = max(1, min(5, int(args.n_seeds or params.get("n_seeds") or 3)))
    epochs = max(1, int(args.epochs or params.get("epochs") or 18))
    purge_window = max(horizon, int(params.get("purge_window", horizon)))

    dl_cfg = DLTrainConfig(
        market=market,
        arch=arch_key,
        target_label=target_label,
        seq_len=seq_len,
        hidden_dim=_opt_int(params.get("hidden_dim"), arch_defaults["hidden_dim"]),
        n_layers=_opt_int(params.get("n_layers"), arch_defaults["n_layers"]),
        dropout=_opt_float(params.get("dropout"), arch_defaults["dropout"]),
        lr=_opt_float(params.get("lr"), arch_defaults["lr"]),
        weight_decay=_opt_float(params.get("weight_decay"), arch_defaults["weight_decay"]),
        epochs=epochs,
        patience=max(2, int(params.get("patience", 6))),
        batch_days=_opt_int(params.get("batch_days"), arch_defaults["batch_days"]),
        n_folds=n_folds,
        n_seeds=n_seeds,
        purge_window=purge_window,
        embargo_window=max(0, int(params.get("embargo_window", 0))),
        train_window=str(params.get("train_window", "expanding")),
        base_seed=int(recipe.seed) if recipe is not None else 42,
        feature_norm=str(params.get("feature_norm", "rank_gauss")),
        label_neutralize=str(params.get("label_neutralize", "demean")),
        causal_ts_window=_opt_int(params.get("causal_ts_window")),
        turnover_weight=float(params.get("turnover_penalty", 0.05)),
        lockbox_start_date=params.get("lockbox_start_date"),
        lockbox_ratio=float(params.get("lockbox_ratio", 0.0)),
        device=str(params.get("device") or args.device or "auto"),
        min_names=max(3, min(5, panel.N // 2)),
    )

    tracker = RunTracker(
        kind="dl",
        run_id=args.run_id,
        runs_root=runs_dir,
        config_yaml=json.dumps({**params, "resolved_arch": arch_key}, ensure_ascii=False, indent=2),
        data_version=data_version,
        registry=registry,
        market=market,
        recipe_id=recipe.recipe_id if recipe is not None else None,
    )

    t0 = time.perf_counter()
    log_lines: list[str] = [
        f"[{tracker.run_id}] PyTorch 1d DL Alpha 启动 | market={market} arch={arch_key} "
        f"seq_len={dl_cfg.seq_len} epochs={dl_cfg.epochs} folds={dl_cfg.n_folds} "
        f"seeds={dl_cfg.n_seeds} purge={dl_cfg.purge_window} neutralize={dl_cfg.label_neutralize}"
    ]

    def _on_progress(prog: dict[str, Any], msg: str) -> None:
        line = f"[{tracker.run_id}] {msg}"
        log_lines.append(line)
        logging.info(msg)
        tracker.update_heartbeat(progress=prog, log_tail="\n".join(log_lines[-30:]))

    try:
        fs_fields = list((recipe.feature_set or {}).get("base_fields", [])) if recipe else []
        ext_fields = list((recipe.feature_set or {}).get("ext_fields", [])) if recipe else []
        req_fields = [f for f in [*fs_fields, *ext_fields] if f in panel.fields]
        if not req_fields:
            req_fields = [
                f
                for f in (
                    "close",
                    "close_hfq",
                    "volume",
                    "log_amount",
                    "c2c_ret",
                    "ry_ann",
                    "wh_z60",
                    "mr_net_ratio",
                    "turnover_rate",
                )
                if f in panel.fields
            ]

        train_res = train_dl_walk_forward(
            panel,
            feature_names=req_fields,
            config=dl_cfg,
            progress_callback=_on_progress,
        )

        # 生成唯一候选名称（体现市场、模型架构与配方尾缀）
        rid_tag = recipe.recipe_id if recipe is not None else tracker.run_id
        assert rid_tag is not None
        cand_name = f"dl_{arch_key}_{rid_tag[-6:]}"
        mat_dir = db_path.parent / "materialized"
        fid, eval_metrics = evaluate_and_materialize_dl_alpha(
            panel=panel,
            registry=registry,
            oos_matrix=train_res.oos_matrix,
            market=market,
            name=cand_name,
            recipe_id=rid_tag,
            content_hash=(recipe.content_hash or "") if recipe is not None else rid_tag,
            run_id=tracker.run_id,
            horizon=horizon,
            min_names=max(3, min(5, panel.N // 2)),
            fold_diagnostics=train_res.fold_diagnostics,
            model_meta=train_res.model_meta,
            postprocess=profile.default_postprocess(),
            status="candidate",
            mat_dir=mat_dir,
        )

        audit_reports: list[dict[str, Any]] = []
        if args.audit or params.get("auto_audit"):
            audit_reports = audit_candidates(
                panel,
                registry,
                [fid],
                market=market,
                profile=profile,
                horizon=horizon,
                min_names=max(3, min(5, panel.N // 2)),
            )
            tracker.save_json("audit_report.json", audit_reports)
            if audit_reports:
                ar = audit_reports[0]
                log_lines.append(
                    f"[{tracker.run_id}] 三关准入预检: Gate1={ar['gate1_pass']} "
                    f"Gate2={ar['gate2_pass']} (resid_ICIR={ar.get('residual_icir', 0):+.3f}, "
                    f"t={ar.get('residual_t_stat', 0):+.2f}) "
                    f"Gate3={ar['gate3_pass']} (ΔSharpe={ar.get('delta_sharpe', 0):+.3f})"
                )

        elapsed_sec = time.perf_counter() - t0
        primary_icir = eval_metrics[0].ic_ir if eval_metrics else train_res.selection_icir
        log_lines.append(
            f"[{tracker.run_id}] 完成 OOS 物化入库: factor_id={fid} ({cand_name}), "
            f"OOS RankICIR={primary_icir:+.3f}, status=candidate, elapsed={elapsed_sec:.2f}s"
        )
        tracker.save_json("fold_diagnostics.json", train_res.fold_diagnostics)
        tracker.save_json("model_meta.json", train_res.model_meta)
        tracker.save_text("run_summary.md", "\n".join(log_lines) + "\n")
        tracker.update_heartbeat(
            progress={
                "stage": "完成 (dl_alpha candidate 已入库)",
                "pct": 1.0,
                "valid_icir": round(float(train_res.selection_icir), 4),
                "oos_icir": round(float(primary_icir), 4),
                "lockbox_icir": round(float(train_res.lockbox_icir), 4)
                if train_res.lockbox_icir is not None
                else None,
                "arch": arch_key,
                "factor_id": fid,
            },
            log_tail="\n".join(log_lines[-30:]),
        )
        tracker.finish(status="completed", n_evaluated=1)
        _print_result(
            {
                "run_id": tracker.run_id,
                "factor_id": fid,
                "name": cand_name,
                "arch": arch_key,
                "selection_icir": train_res.selection_icir,
            }
        )
        return 0
    except _TRAINING_ERRORS as exc:
        logging.exception("DL Alpha 运行失败: %s", exc)
        log_lines.append(f"[{tracker.run_id}] ERROR: {exc}")
        tracker.update_heartbeat(log_tail="\n".join(log_lines[-30:]))
        tracker.finish(status="failed")
        return 1
