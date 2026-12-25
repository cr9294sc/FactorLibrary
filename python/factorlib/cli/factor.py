"""因子目录、静态探针和注册入口。"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from polars.exceptions import PolarsError

from factorlib.core.errors import FactorLibError

if TYPE_CHECKING:
    from factorlib.core.panel import Panel
    from factorlib.core.probe import FactorDefinition

from .data import synthetic_panel


def register_factor_subparser(subparsers: argparse._SubParsersAction) -> None:
    domain = subparsers.add_parser("factor", help="因子检索、探针与注册")
    commands = domain.add_subparsers(dest="command", required=True)
    cat = commands.add_parser("catalog", help="研究目录和已注册因子")
    cat.set_defaults(handler=_catalog)
    cat.add_argument("--action", choices=["context", "stats", "search", "info", "list"])
    cat.add_argument("--panel-dir", type=Path, default=Path("data/derived/futures/v1"))
    cat.add_argument("--catalog", default="all")
    for name in ("query", "category", "name"):
        cat.add_argument("--" + name, default="")
    cat.add_argument("--status")
    cat.add_argument("--min-icir", type=float)
    cat.add_argument("--limit", type=int, default=50)
    cat.add_argument("--format", choices=["json", "table"], default="json")
    cat.add_argument("--json", action="store_const", dest="format", const="json")
    cat.add_argument("--market", choices=["stocks", "futures"])

    probe = commands.add_parser("probe", help="静态检查 DSL 或对账夹具")
    probe.set_defaults(handler=_probe)
    source = probe.add_mutually_exclusive_group(required=True)
    source.add_argument("--factor")
    source.add_argument("--factor-file", type=Path)
    source.add_argument("--fixture")
    source.add_argument("--list-fixtures", action="store_true")
    probe.add_argument("--market", choices=["stocks", "futures"])
    probe.add_argument("--version")
    probe.add_argument("--postprocess", help="预设、JSON 或逗号分隔流水线")
    probe.add_argument(
        "--compare-offline", action="store_true", help="比较夹具的五日 RankIC 与离线摘要"
    )

    seeds = commands.add_parser("init-seeds", help="评估并注册经典种子因子")
    seeds.set_defaults(handler=_init_seeds)
    seeds.add_argument("--run-id", default="seed_init_v1")
    seeds.add_argument("--market", choices=["stocks", "futures"], default="futures")
    seeds.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    for parser in (seeds, probe):
        parser.add_argument("--panel", type=Path)
        parser.add_argument("--synthetic", action="store_true")
    for parser in (cat, seeds):
        parser.add_argument("--db", type=Path)
    pool = commands.add_parser(
        "register-pool", help="筛选并注册股票因子池", argument_default=argparse.SUPPRESS
    )
    pool.set_defaults(handler=_pool)
    for option in ("config", "db", "out-json"):
        pool.add_argument("--" + option, type=Path)
    for option in ("max-corr", "min-train-icir", "min-valid-icir"):
        pool.add_argument("--" + option, type=float)
    pool.add_argument("--probe-only", action="store_true")
    pool.add_argument("--no-register", action="store_true")

    xray = commands.add_parser("xray", help="anon400 匿名因子 Barra CNE5 XRay 剖析（仅诊断不入库）")
    xray.set_defaults(handler=_xray)
    xray.add_argument("--cube-dir", type=Path, default=Path("data/derived/stocks/anon400"))
    xray.add_argument("--barra-panel", type=Path, default=Path("data/derived/stocks/barra"))
    xray.add_argument("--output", type=Path, default=Path("runs/anon400_xray/anon400_xray.parquet"))
    xray.add_argument("--weight-scheme", choices=["sqrt_mkt_cap", "equal"], default="sqrt_mkt_cap")
    xray.add_argument("--dev-end-date", type=str, default=None)
    xray.add_argument("--primary-horizon", type=int, default=5)
    xray.add_argument("--max-lag", type=int, default=20)
    xray.add_argument("--factor-chunk-size", type=int, default=16)
    xray.add_argument("--date-chunk-size", type=int, default=128)
    xray.add_argument("--min-obs", type=int, default=40)
    xray.add_argument("--synthetic", action="store_true", help="使用小型合成网格执行 XRay")
    xray.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    decode = commands.add_parser(
        "decode", help="anon400 纯 rq 一级白盒字典匹配解码（禁用 RiskView，仅诊断不入库）"
    )
    decode.set_defaults(handler=_decode)
    decode.add_argument("--cube-dir", type=Path, default=Path("data/derived/stocks/anon400"))
    decode.add_argument("--rq-panel", type=Path, default=Path("data/derived/stocks/rq"))
    decode.add_argument("--output-dir", type=Path, default=Path("runs/anon400_decode"))
    decode.add_argument("--dev-end-date", type=str, default=None)
    decode.add_argument("--min-candidates", type=int, default=250)
    decode.add_argument("--fdr-alpha", type=float, default=0.05)
    decode.add_argument("--high-fidelity-threshold", type=float, default=0.70)
    decode.add_argument("--partial-threshold", type=float, default=0.30)
    decode.add_argument("--date-chunk-size", type=int, default=128)
    decode.add_argument("--candidate-batch-size", type=int, default=32)
    decode.add_argument("--factor-chunk-size", type=int, default=32)
    decode.add_argument("--cache-mb", type=int, default=256)
    decode.add_argument("--dedup-near-duplicates", action="store_true")
    decode.add_argument("--synthetic", action="store_true", help="使用小型合成纯 rq 网格执行解码")
    decode.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )


def _pool(args: argparse.Namespace, root: Path) -> int:
    from factorlib.markets.stocks.alpha_pool import run_register_alpha_pool

    from .main import forwarded_options

    return run_register_alpha_pool(forwarded_options(args), root=root)


def _catalog(args: argparse.Namespace, root: Path) -> int:
    from factorlib.core.catalog import FactorCatalog
    from factorlib.core.registry import FactorRegistry

    registry_mode = (
        args.db
        or args.status
        or args.market
        or args.min_icir is not None
        or args.catalog == "factors"
    )
    action = args.action or ("list" if registry_mode else "stats")
    if action == "list" or (registry_mode and action in ("info", "search")):
        db = root / (args.db or "data/registry/factors.sqlite")
        if not db.is_file():
            raise FileNotFoundError(db)
        factors = FactorRegistry(db_path=db).list_factors(
            status=args.status, market=args.market, min_icir=args.min_icir
        )
        result = [
            asdict(f)
            for f in factors
            if (not args.name or args.name == f.name)
            and args.query.lower() in f"{f.name} {f.canon_expr}".lower()
        ][: args.limit]
        if action == "info":
            if not args.name or not result:
                raise ValueError("请指定有效因子名称 --name")
            result = result[0]
    else:
        cat = FactorCatalog(panel_dir=root / args.panel_dir)
        if action == "context":
            result = cat.get_context()
        elif action == "stats":
            result = cat.stats(catalog=args.catalog)
        elif action == "search":
            result = cat.search(
                query=args.query, catalog=args.catalog, category=args.category, limit=args.limit
            )
        else:
            result = cat.get_entry(args.name, catalog=args.catalog) if args.name else None
            if result is None:
                raise ValueError(f"未找到目录条目 {args.name!r}")
    if args.format == "json":
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        import csv
        import sys

        rows = result if isinstance(result, list) else [result]
        if rows:
            writer = csv.DictWriter(
                sys.stdout,
                fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                delimiter="\t",
            )
            writer.writeheader()
            writer.writerows(rows)
    return 0


def _load_panel(args: argparse.Namespace, root: Path, market: str) -> Panel:
    from factorlib.core.panel import Panel

    if market not in ("stocks", "futures"):
        raise ValueError(f"未知市场 {market}")
    if args.synthetic:
        return synthetic_panel(market)
    version = getattr(args, "version", None) or ("rq" if market == "stocks" else "v1")
    if market == "stocks":
        from factorlib.markets.profile import PanelSpec
        from factorlib.markets.stocks.profile import StocksProfile

        return StocksProfile(root=root).load_panel(
            PanelSpec(version=version, panel_dir=root / args.panel if args.panel else None)
        )
    return Panel.load(root / (args.panel or f"data/derived/futures/{version}"))


def _probe(args: argparse.Namespace, root: Path) -> int:
    from factorlib.core.probe import FactorDefinition, parse_postprocess_pipeline, probe_factor
    from factorlib.markets.stocks.alpha_pool import (
        get_reconciliation_fixture,
        list_reconciliation_fixtures,
    )

    try:
        if args.list_fixtures:
            print(json.dumps({"status": "ok", "fixtures": list_reconciliation_fixtures()}))
            return 0
        if args.compare_offline and not args.fixture:
            raise ValueError("--compare-offline 需要 --fixture")
        fixture = None
        if args.fixture:
            if args.market == "futures":
                raise ValueError("股票对账夹具不适用于期货")
            fixture = get_reconciliation_fixture(args.fixture)
            definition = fixture["definition"]
        elif args.factor_file:
            path = root / args.factor_file
            if path.suffix.lower() in (".txt", ".dsl"):
                definition = FactorDefinition(
                    name=path.stem, expression=path.read_text(encoding="utf-8").strip()
                )
            else:
                definition = FactorDefinition.from_file(path)
        else:
            definition = FactorDefinition(expression=args.factor)
        if args.market:
            definition.market = args.market
        if args.postprocess is not None:
            definition.postprocess = parse_postprocess_pipeline(args.postprocess)
        panel = _load_panel(args, root, definition.market)
        report = probe_factor(definition, panel=panel)
        if args.compare_offline and report["status"] == "ok":
            assert fixture is not None
            report["offline_comparison"] = _compare(panel, definition, fixture)
        output = json.dumps(report, ensure_ascii=False, allow_nan=False)
    except (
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
        SyntaxError,
    ) as exc:
        report = {"status": "error", "errors": [str(exc)]}
        output = json.dumps(report, ensure_ascii=False)
    print(output)
    return int(report["status"] != "ok")


def _compare(panel: Panel, definition: FactorDefinition, fixture: dict[str, Any]) -> dict[str, Any]:
    import math
    from datetime import datetime

    from factorlib.core.evaluate import evaluate_factor

    table = next(
        t for t in fixture["offline_summary"]["tables"] if t["id"] == "long_excess_metrics"
    )
    start, end = (datetime.strptime(d, "%Y%m%d").date().isoformat() for d in table["rows"][0][1:3])
    if panel.meta.get("synthetic"):
        start, end = str(panel.dates[0]), str(panel.dates[-1])
    result = evaluate_factor(
        panel, definition, horizons=[5], force_sign=1, splits={"full": (start, end)}
    )
    metric = next(m for m in result.all_metrics if m.horizon == 5 and m.split == "full")
    snapshot = fixture["offline_summary"]["metrics"]
    local = {"rankic": metric.ic_mean, "rankicIR": metric.ic_ir, "rankicWR": metric.ic_win_rate}
    if not all(math.isfinite(v) for v in local.values()):
        raise ValueError("本地 RankIC 样本不足")
    return {
        "run_id": fixture["run_id"],
        "synthetic": bool(panel.meta.get("synthetic")),
        "split": metric.split,
        "date_range": [start, end],
        "local": local,
        "offline": snapshot,
        "delta": {k: v - snapshot[k] for k, v in local.items() if k in snapshot},
    }


def _init_seeds(args: argparse.Namespace, root: Path) -> int:
    from factorlib.core.evaluate import evaluate_factor, get_seed_factors
    from factorlib.core.registry import ExperimentRunRecord, FactorRegistry

    panel = _load_panel(args, root, args.market)
    db = root / (
        args.db
        or ("data/registry/synthetic.sqlite" if args.synthetic else "data/registry/factors.sqlite")
    )
    registry = FactorRegistry(db_path=db)
    version = str(panel.meta.get("panel_version", "v1"))
    registry.record_run(
        ExperimentRunRecord(
            run_id=args.run_id,
            kind="eval",
            config_yaml="seed_factors_initialization",
            data_version=version,
            git_sha="p3_seed_init",
            market=args.market,
        )
    )
    seeds = get_seed_factors()
    if args.market == "stocks":
        # 仓单、会员持仓和展期收益只适用于期货。
        seeds = [
            {**s, "expr": "pct_change(close_hfq, 20)"} for s in seeds if s["name"] == "momentum_20d"
        ]
    count = 0
    print("名称\t方向\t表达式\tIC均值\tICIR\t多空年化\t换手率")
    status = "failed"
    try:
        for seed in seeds:
            res = evaluate_factor(panel, seed["expr"], force_sign=seed["sign"])
            rec = res.to_factor_record(
                source="seed",
                source_run=args.run_id,
                status="accepted",
                market=args.market,
                data_version=version,
                name=seed["name"],
            )
            registry.register_factor(rec, run_id=args.run_id, upsert=True)
            count += 1
            m = next((m for m in res.all_metrics if m.horizon == 5), None)
            if m is None and res.all_metrics:
                m = res.all_metrics[0]
            stats = (
                f"{m.ic_mean:+.4f}\t{m.ic_ir:+.2f}\t{m.ls_annual_ret:+.2%}\t{m.turnover:.2%}"
                if m
                else "N/A"
            )
            print(seed["name"], seed["sign"], seed["expr"], stats, sep="\t")
        status = "completed"
    finally:
        registry.finish_run(args.run_id, status=status, n_evaluated=count)
    return 0


def _xray(args: argparse.Namespace, root: Path) -> int:
    from factorlib.core.io import write_json_atomic
    from factorlib.core.panel_utils import to_json_safe
    from factorlib.markets.profile import PanelSpec
    from factorlib.markets.stocks.anon400.cube import open_anon400_cube
    from factorlib.markets.stocks.anon400.xray import BarraXRayConfig, run_barra_xray
    from factorlib.markets.stocks.ares_bridge import BARRA_STYLE_FACTORS
    from factorlib.markets.stocks.profile import StocksProfile
    from factorlib.ml.dataset import peak_rss_mb
    from factorlib.research.anon400_suite import (
        align_cube_and_barra_panel,
        build_synthetic_anon400_workspace,
        get_git_sha_lightweight,
    )

    out_pq = args.output if args.output.is_absolute() else (root / args.output)
    manifest_path = out_pq.parent / "manifest.json"

    if args.synthetic:
        ws = build_synthetic_anon400_workspace(n_days=60, n_stocks=36, n_anon_factors=4)
        cfg = BarraXRayConfig(
            weight_scheme=args.weight_scheme,
            min_obs=min(args.min_obs, 12),
            min_ic_names=5,
            min_valid_days=5,
            max_lag=min(args.max_lag, 8),
            primary_horizon=args.primary_horizon,
            factor_chunk_size=args.factor_chunk_size,
            date_chunk_size=args.date_chunk_size,
            dev_end_date=args.dev_end_date or ws.dev_end_date,
        )
        report = run_barra_xray(
            cube=ws.anon_cube,
            style_exposures=ws.style_exposures,
            industry=ws.industry,
            mkt_cap=ws.mkt_cap,
            base_mask=ws.barra_panel.mask,
            labels=ws.labels,
            dates=ws.dates,
            symbols=ws.symbols,
            factor_names=ws.factor_names,
            config=cfg,
            output_path=out_pq,
        )
        fingerprint = ws.data_fingerprint
    else:
        cube_dir = args.cube_dir if args.cube_dir.is_absolute() else (root / args.cube_dir)
        barra_dir = (
            args.barra_panel if args.barra_panel.is_absolute() else (root / args.barra_panel)
        )
        cube = open_anon400_cube(cube_dir)
        try:
            barra_panel = StocksProfile(root=root).load_panel(
                PanelSpec(version="barra", panel_dir=barra_dir)
            )
            aligned_cube, aligned_barra, *_ = align_cube_and_barra_panel(cube, barra_panel)
            styles = {
                s: aligned_barra.fields[f"barra_{s.lower()}"]
                for s in BARRA_STYLE_FACTORS
                if f"barra_{s.lower()}" in aligned_barra.fields
            }
            cfg = BarraXRayConfig(
                weight_scheme=args.weight_scheme,
                min_obs=args.min_obs,
                primary_horizon=args.primary_horizon,
                max_lag=args.max_lag,
                factor_chunk_size=args.factor_chunk_size,
                date_chunk_size=args.date_chunk_size,
                dev_end_date=args.dev_end_date,
            )
            report = run_barra_xray(
                cube=aligned_cube,
                style_exposures=styles,
                industry=aligned_barra.fields["barra_industry"],
                mkt_cap=aligned_barra.fields.get("mkt_cap"),
                base_mask=aligned_barra.mask,
                labels=aligned_barra.labels,
                config=cfg,
                output_path=out_pq,
            )
            fingerprint = cube.manifest_fingerprint
        finally:
            cube.close()

    manifest = to_json_safe(
        {
            "command": "factor xray",
            "exit_status": "completed",
            "code_version": get_git_sha_lightweight(),
            "data_fingerprint": fingerprint,
            "calendar": {
                "start": report.dates[0] if report.dates else None,
                "end": report.dates[-1] if report.dates else None,
                "n_days": len(report.dates),
                "dev_end_date": cfg.dev_end_date,
            },
            "seeds": [],
            "params": {
                "weight_scheme": cfg.weight_scheme,
                "primary_horizon": cfg.primary_horizon,
                "max_lag": cfg.max_lag,
                "min_obs": cfg.min_obs,
            },
            "actual_device": "cpu",
            "peak_ram_mb": peak_rss_mb(),
            "peak_vram_mb": 0.0,
            "wrote_formal_registry": False,
            "output_parquet": str(out_pq),
            "summary": report.summary,
        }
    )
    write_json_atomic(manifest_path, manifest, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, allow_nan=False))
    return 0


def _decode(args: argparse.Namespace, root: Path) -> int:
    from factorlib.core.io import write_json_atomic
    from factorlib.core.panel_utils import to_json_safe
    from factorlib.markets.stocks.anon400.cube import open_anon400_cube
    from factorlib.markets.stocks.anon400.decoder import (
        PURE_RQ_CAUSAL_FIELDS,
        DecoderConfig,
        assert_pure_rq_fields,
        build_whitebox_dictionary,
        deduplicate_numerical_near_duplicates,
        load_pure_rq_panel,
        run_whitebox_decoder,
    )
    from factorlib.ml.dataset import peak_rss_mb
    from factorlib.research.anon400_suite import (
        build_synthetic_anon400_workspace,
        get_git_sha_lightweight,
    )

    out_dir = args.output_dir if args.output_dir.is_absolute() else (root / args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    dict_manifest_path = out_dir / "dictionary_manifest.json"

    if args.synthetic:
        ws = build_synthetic_anon400_workspace(n_days=60, n_stocks=36, n_anon_factors=4)
        assert_pure_rq_fields(list(ws.rq_panel.fields.keys()))
        dictionary = build_whitebox_dictionary(
            allowed_fields=[f for f in PURE_RQ_CAUSAL_FIELDS if f in ws.rq_panel.fields],
            min_candidates=args.min_candidates,
        )
        if args.dedup_near_duplicates:
            dictionary = deduplicate_numerical_near_duplicates(
                dictionary, ws.rq_panel, sample_dates=min(30, ws.rq_panel.T)
            )
        cfg = DecoderConfig(
            min_names=5,
            min_valid_days=5,
            date_chunk_size=min(args.date_chunk_size, 32),
            candidate_batch_size=args.candidate_batch_size,
            factor_chunk_size=args.factor_chunk_size,
            cache_mb=args.cache_mb,
            dev_end_date=args.dev_end_date or ws.dev_end_date,
            fdr_alpha=args.fdr_alpha,
            high_fidelity_threshold=args.high_fidelity_threshold,
            partial_threshold=args.partial_threshold,
        )
        report = run_whitebox_decoder(
            cube=ws.anon_cube,
            panel=ws.rq_panel,
            dictionary=dictionary,
            dates=ws.dates,
            symbols=ws.symbols,
            factor_names=ws.factor_names,
            config=cfg,
            output_dir=out_dir,
        )
        fingerprint = ws.data_fingerprint
        date_range = [ws.dates[0], ws.dates[-1]]
    else:
        cube_dir = args.cube_dir if args.cube_dir.is_absolute() else (root / args.cube_dir)
        rq_dir = args.rq_panel if args.rq_panel.is_absolute() else (root / args.rq_panel)
        cube = open_anon400_cube(cube_dir)
        try:
            rq_panel = load_pure_rq_panel(root=root, panel_dir=rq_dir)
            assert_pure_rq_fields(list(rq_panel.fields.keys()))
            dictionary = build_whitebox_dictionary(
                allowed_fields=[f for f in PURE_RQ_CAUSAL_FIELDS if f in rq_panel.fields],
                min_candidates=args.min_candidates,
            )
            if args.dedup_near_duplicates:
                dictionary = deduplicate_numerical_near_duplicates(dictionary, rq_panel)
            cfg = DecoderConfig(
                date_chunk_size=args.date_chunk_size,
                candidate_batch_size=args.candidate_batch_size,
                factor_chunk_size=args.factor_chunk_size,
                cache_mb=args.cache_mb,
                dev_end_date=args.dev_end_date,
                fdr_alpha=args.fdr_alpha,
                high_fidelity_threshold=args.high_fidelity_threshold,
                partial_threshold=args.partial_threshold,
            )
            report = run_whitebox_decoder(
                cube=cube,
                panel=rq_panel,
                dictionary=dictionary,
                config=cfg,
                output_dir=out_dir,
            )
            fingerprint = cube.manifest_fingerprint
            date_range = [cube.dates[0], cube.dates[-1]]
        finally:
            cube.close()

    write_json_atomic(dict_manifest_path, to_json_safe(dictionary.to_manifest()), indent=2)
    manifest = to_json_safe(
        {
            "command": "factor decode",
            "exit_status": "completed",
            "code_version": get_git_sha_lightweight(),
            "data_fingerprint": fingerprint,
            "calendar": {
                "start": date_range[0],
                "end": date_range[-1],
                "n_dates_evaluated": report.n_dates_evaluated,
                "dev_end_date": cfg.dev_end_date,
            },
            "seeds": [],
            "params": {
                "min_candidates": args.min_candidates,
                "fdr_alpha": cfg.fdr_alpha,
                "high_fidelity_threshold": cfg.high_fidelity_threshold,
                "partial_threshold": cfg.partial_threshold,
                "dictionary_effective_count": dictionary.stats.effective_count,
                "dictionary_hash": dictionary.stats.dictionary_hash,
            },
            "actual_device": "cpu",
            "peak_ram_mb": peak_rss_mb(),
            "peak_vram_mb": 0.0,
            "wrote_formal_registry": False,
            "artifacts": {
                "decode_parquet": str(out_dir / "anon400_decode.parquet"),
                "decode_summary_json": str(out_dir / "anon400_decode_summary.json"),
                "dictionary_manifest_json": str(dict_manifest_path),
                "manifest_json": str(manifest_path),
            },
            "summary": report.summary,
        }
    )
    write_json_atomic(manifest_path, manifest, indent=2)
    print(json.dumps(manifest, ensure_ascii=False, allow_nan=False))
    return 0
