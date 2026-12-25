"""数据构建与派生面板校验。"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import yaml
from polars.exceptions import PolarsError

from factorlib.core.errors import FactorLibError
from factorlib.core.io import write_json_atomic, write_parquet_atomic

if TYPE_CHECKING:
    from factorlib.core.panel import Panel
    from factorlib.markets.futures.config import DataConfig
    from factorlib.markets.stocks.config import StockDataConfig


def register_data_subparser(subparsers: argparse._SubParsersAction) -> None:
    domain = subparsers.add_parser("data", help="数据构建与校验")
    commands = domain.add_subparsers(dest="command", required=True)
    dates = argparse.ArgumentParser(add_help=False)
    dates.add_argument("--start-date", type=date.fromisoformat)
    dates.add_argument("--end-date", type=date.fromisoformat)
    dates.add_argument("--config", type=Path)
    build = argparse.ArgumentParser(add_help=False, parents=[dates])
    build.add_argument("--quick", action="store_true", help="仅构建 2024-02 至 2024-03")
    build.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    build.set_defaults(handler=_build)

    futures = commands.add_parser("build-futures", parents=[build], help="期货面板")
    futures.add_argument("--version")
    futures.add_argument("--universe", type=Path)
    futures.add_argument("--no-verify", action="store_true")
    rq = commands.add_parser("build-stocks-rq", parents=[build], help="米筐股票面板")
    rq.add_argument("--version", default="rq")
    rq.add_argument("--extended-fields", action=argparse.BooleanOptionalAction, default=None)
    for parser in (futures, rq):
        parser.add_argument("--output-dir", type=Path, help="指定面板目录")
        parser.add_argument(
            "--synthetic", action="store_true", help="生成小型模拟面板，仅显式指定输出目录时保存"
        )
    barra = commands.add_parser("build-stocks-barra", parents=[build], help="Barra 股票面板")
    barra.add_argument("--version", "--dataset", default="barra")
    barra.add_argument("--raw-dir", type=Path)
    barra.add_argument("--derived-dir", type=Path)
    barra.add_argument("--benchmark-csv", type=Path)
    barra.add_argument(
        "--skip-risk-store", "--skip-cov", action="store_true", help="跳过协方差打包"
    )
    for parser in (rq, barra):
        parser.add_argument("--output-version")
    member = commands.add_parser("build-member-ext", parents=[dates], help="期货会员持仓扩展包")
    member.set_defaults(handler=_member)
    member.add_argument("--exports-dir", "--raw-dir", type=Path)
    member.add_argument("--panel-dir", type=Path)
    member.add_argument(
        "--output-dir", type=Path, default=Path("data/extensions/futures/member_crowd_consist")
    )
    member.add_argument("--windows", default="20,60,120")
    member.add_argument("--camp-size", type=int, default=5)
    member.add_argument("--lag-days", type=int, default=0)

    download = commands.add_parser(
        "download-rq", help="米筐整年断点续传", argument_default=argparse.SUPPRESS
    )
    download.set_defaults(handler=_download)
    download.add_argument("--raw-dir", type=Path)
    download.add_argument("--start-year", type=int)
    download.add_argument("--end-date")
    download.add_argument("--safety-margin-mb", type=float)
    download.add_argument("--batch-size", type=int)
    download.add_argument("--years", help="逗号分隔年份")
    for flag in ("include-bjse", "status", "ignore-quota-guard", "force"):
        download.add_argument("--" + flag, action="store_true")
    download.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    audit = commands.add_parser("audit", help="期货数据审计")
    audit.set_defaults(handler=_audit)
    audit.add_argument("--config", type=Path)
    audit.add_argument("--exports-dir", type=Path)
    audit.add_argument("--output", type=Path)
    audit.add_argument("--quick", action="store_true")
    audit.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True)

    validate = commands.add_parser("validate", help="校验面板、字段、日期与配置指纹")
    validate.set_defaults(handler=_validate)
    validate.add_argument("--market", choices=["all", "stocks", "futures"], default="all")
    validate.add_argument("--version")
    validate.add_argument("--panel-dir", type=Path)
    validate.add_argument("--json", action="store_true")

    anon = commands.add_parser("build-anon400", help="构建 anon400 独立 float32 memmap 立方体")
    anon.set_defaults(handler=_build_anon400)
    anon.add_argument("--raw-dir", type=Path, default=Path("data/raw/stocks/anon400"))
    anon.add_argument("--output-dir", type=Path, default=None, help="立方体派生目录")
    anon.add_argument("--rq-panel", type=Path, default=None, help="可选 rq 参考面板目录")
    anon.add_argument("--barra-panel", type=Path, default=None, help="可选 barra 参考面板目录")
    anon.add_argument("--min-feature-coverage", type=float, default=0.5)
    anon.add_argument("--verify-sha256", action=argparse.BooleanOptionalAction, default=True)
    anon.add_argument("--strict-order", action=argparse.BooleanOptionalAction, default=True)
    anon.add_argument("--batch-size", type=int, default=500_000)
    anon.add_argument("--force", action="store_true")
    anon.add_argument("--keep-previous", action="store_true")
    anon.add_argument(
        "--synthetic", action="store_true", help="使用小型合成原始分列 Parquet 构建立方体"
    )
    anon.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])


def _download(args: argparse.Namespace, root: Path) -> int:
    from factorlib.markets.stocks.download_rq import run_download_rq

    from .main import forwarded_options

    return run_download_rq(forwarded_options(args), root=root)


def _audit(args: argparse.Namespace, root: Path) -> int:
    from factorlib.markets.futures.audit import run_futures_data_audit
    from factorlib.markets.futures.config import load_data_config

    exports = args.exports_dir
    if args.config and not exports:
        exports = load_data_config(root / args.config, root=root).raw_dir
    options = ["--quick"] if args.quick else []
    if not args.verbose:
        options.append("--no-verbose")
    return run_futures_data_audit(options, root=root, exports_dir=exports, output_file=args.output)


def _member(args: argparse.Namespace, root: Path) -> int:
    from factorlib.markets.futures.config import load_data_config
    from factorlib.markets.futures.member_signals import build_member_crowd_consist_pack

    windows = tuple(int(x) for x in args.windows.split(",") if x.strip())
    if not windows or min(windows) <= 0 or args.camp_size <= 0 or args.lag_days < 0:
        raise ValueError("窗口和阵营大小必须为正数，滞后天数不得为负")
    cfg = load_data_config(root / args.config, root=root) if args.config else None
    meta = build_member_crowd_consist_pack(
        output_dir=root / args.output_dir,
        raw_dir=root / (args.exports_dir or (cfg.raw_dir if cfg else "exports")),
        panel_dir=root / (args.panel_dir or (cfg.panel_dir if cfg else "data/derived/futures/v2")),
        windows=windows,
        camp_size=args.camp_size,
        lag_days=args.lag_days,
        start_date=args.start_date or (cfg.start_date if cfg else None),
        end_date=args.end_date or (cfg.end_date if cfg else None),
    )
    print(meta.qualified_id, len(meta.fields), meta.coverage)
    return 0


def _build(args: argparse.Namespace, root: Path) -> int:
    from factorlib.markets.futures.config import DataConfig, load_data_config, load_universe_config
    from factorlib.markets.stocks.config import StockDataConfig, load_stock_data_config

    futures = args.command == "build-futures"
    market = "futures" if futures else "stocks"
    config = root / (args.config or f"configs/{market}/data.yaml")
    synthetic = getattr(args, "synthetic", False)
    if synthetic and not args.config and not config.exists():
        cls = DataConfig if futures else StockDataConfig
        cfg = cls(root / "synthetic", root / "synthetic")
    elif futures:
        cfg = load_data_config(config, root=root)
    else:
        cfg = load_stock_data_config(config, root=root, dataset=args.version)
        if (cfg.source in ("barra", "local_backtest")) != (args.command == "build-stocks-barra"):
            raise ValueError("数据集来源与构建命令不一致")
    overrides = {
        key: value
        for key, value in vars(args).items()
        if value is not None and key in ("start_date", "end_date", "extended_fields")
    }
    if args.quick:
        overrides.update(start_date=date(2024, 2, 1), end_date=date(2024, 3, 31))
    for key in ("raw_dir", "derived_dir", "benchmark_csv"):
        if value := getattr(args, key, None):
            overrides[key] = root / value
    if version := (args.version if futures else args.output_version):
        overrides["panel_version"] = version
    if output := getattr(args, "output_dir", None):
        target = (root / output).resolve()
        overrides.update(derived_dir=target.parent, panel_version=target.name)
    cfg = replace(cfg, **overrides)
    if cfg.start_date > cfg.end_date:
        raise ValueError("起始日期晚于结束日期")
    if synthetic:
        panel = synthetic_panel(market, cfg)
        if args.output_dir:
            _save_synthetic(panel, cfg)
        print(json.dumps(panel.meta, default=str))
        return 0
    if isinstance(cfg, DataConfig):
        from factorlib.markets.futures.etl.build import build_panel

        universe = root / (args.universe or "configs/futures/universe.yaml")
        ucfg = load_universe_config(universe) if args.universe or universe.exists() else None
        _, _, meta = build_panel(
            cfg=cfg,
            ucfg=ucfg,
            universe_path=universe,
            verify_adjust=not args.no_verify,
            show_progress=True,
        )
    elif args.command == "build-stocks-rq":
        from factorlib.markets.stocks.panel_loader import build_stock_panel

        _, _, meta = build_stock_panel(cfg=cfg, show_progress=True)
    else:
        from factorlib.markets.stocks.ares_bridge import build_lb_barra_panel

        _, _, meta = build_lb_barra_panel(
            cfg=cfg, pack_cov=not args.skip_risk_store, show_progress=True
        )
    print(json.dumps({"panel_dir": cfg.panel_dir, **meta}, ensure_ascii=False, default=str))
    return 0


def synthetic_panel(market: str, cfg: DataConfig | StockDataConfig | None = None) -> Panel:
    """固定随机种子，标签从下一交易日开始计算，尾部未成熟值留空。"""
    import numpy as np

    from factorlib.core.panel import Panel

    start = cfg.start_date if cfg else date(2024, 1, 1)
    end = cfg.end_date if cfg else date(2024, 12, 31)
    dates = np.arange(np.datetime64(start), np.datetime64(end) + np.timedelta64(1, "D"))
    dates = dates[np.is_busday(dates)][:192].astype(object)
    if not len(dates):
        raise ValueError("日期范围内没有工作日")
    rng = np.random.default_rng(42)
    shape = (len(dates), 32)
    ret = rng.normal(0, 0.01, shape)
    close = 100 * np.cumprod(1 + ret, axis=0)
    amount = rng.lognormal(15, 1, shape)
    fields = {
        "close": close,
        "open": close * 0.999,
        "high": close * 1.01,
        "low": close * 0.99,
        "volume": amount / close,
        "amount": amount,
        "log_amount": np.log(amount),
        "c2c_ret": ret,
        "sector": np.broadcast_to(np.arange(32) % 4, shape).astype(float),
        "listed_days": np.full(shape, 200.0),
        "in_universe_mask": np.ones(shape),
        "limit_mask": np.ones(shape),
    }
    if market == "stocks":
        fields.update(
            close_hfq=close,
            close_adj=close,
            low_adj=fields["low"],
            high_adj=fields["high"],
            open_adj=fields["open"],
        )
    else:
        for name in ("ry_main_sub", "wh_chg5", "mr_net_ratio_chg5"):
            fields[name] = rng.normal(size=shape)
    labels = {}
    for h in cfg.label_horizons if cfg else (1, 2, 5, 10, 20):
        y = np.full(shape, np.nan)
        y[: -h - 1] = close[h + 1 :] / close[1:-h] - 1
        labels[f"y_{h}"] = y
    meta = {
        "synthetic": True,
        "market": market,
        "panel_version": cfg.panel_version if cfg else "synthetic",
        "total_records": close.size,
        "total_symbols": shape[1],
        "total_trading_days": shape[0],
        "date_range": [str(dates[0]), str(dates[-1])],
        "fields": list(fields),
    }
    if cfg:
        meta.update(config=cfg.to_dict(), config_hash=cfg.hash())
    return Panel(
        dates,
        [f"S{i:03}" for i in range(32)],
        fields,
        np.ones(shape, dtype=bool),
        labels=labels,
        meta=meta,
    )


def _save_synthetic(panel: Panel, cfg: DataConfig | StockDataConfig) -> None:
    import numpy as np
    import polars as pl

    from factorlib.markets.stocks.config import StockDataConfig
    from factorlib.markets.stocks.panel_loader import write_stock_panel

    target = cfg.panel_dir
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    keys = {
        "trading_date": np.repeat(panel.dates, panel.N).tolist(),
        "symbol": panel.symbols * panel.T,
    }
    daily = pl.DataFrame(
        {
            **keys,
            "in_universe": panel.mask.ravel(),
            **{k: v.ravel() for k, v in panel.fields.items()},
        }
    )
    labels = pl.DataFrame({**keys, **{k: v.ravel() for k, v in panel.labels.items()}})
    meta = panel.meta
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "panel"
        staged.mkdir()
        if meta["market"] == "stocks":
            assert isinstance(cfg, StockDataConfig)
            meta.update(
                benchmark_id=cfg.benchmark_id,
                source=cfg.source,
                dataset_id=cfg.dataset_id,
                labels_clock=cfg.exec_price_mode,
            )
            labels = labels.with_columns(pl.col("y_1").alias("r_exec_next"))
            fields_doc = {"fields": [{"name": key} for key in panel.fields]}
            write_stock_panel(staged, cfg, daily, labels, fields_doc, meta)
        else:
            write_parquet_atomic(staged / "panel_daily.parquet", daily)
            write_parquet_atomic(staged / "labels.parquet", labels)
            write_json_atomic(staged / "meta.json", meta)
        staged.rename(target)


def _targets(args: argparse.Namespace, root: Path) -> list[tuple[str, Path, Any]]:
    from factorlib.markets.futures.config import load_data_config
    from factorlib.markets.stocks.config import load_stock_datasets_config

    if args.panel_dir:
        return [(args.market, root / args.panel_dir, None)]
    targets = []
    for market in ("futures", "stocks"):
        if args.market not in ("all", market):
            continue
        path = root / f"configs/{market}/data.yaml"
        if path.exists():
            configs = (
                [load_data_config(path, root=root)]
                if market == "futures"
                else list(load_stock_datasets_config(path, root=root)[1].values())
            )
        else:
            configs = []
        for cfg in configs:
            if args.version and cfg.panel_version != args.version:
                continue
            if cfg.panel_dir.exists() or (args.market == market and args.version):
                targets.append((market, cfg.panel_dir, cfg))
        if not configs or (
            args.version and not any(c.panel_version == args.version for c in configs)
        ):
            directory = root / "data" / "derived" / market
            for version in (
                [args.version]
                if args.version
                else (["v1"] if market == "futures" else ["rq", "barra"])
            ):
                if (directory / version).exists() or (args.market == market and args.version):
                    targets.append((market, directory / version, None))
    return targets


def _check_panel(market: str, path: Path, cfg: Any, version: str | None) -> dict[str, Any]:
    import polars as pl

    from factorlib.core.panel import Panel
    from factorlib.markets.stocks.panel_loader import stock_config_hash, validate_stock_panel

    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    config = meta["config"]
    actual = meta.get("market") or ("stocks" if "source" in config else "futures")
    if actual not in ("stocks", "futures") or market not in ("all", actual):
        raise ValueError("市场不匹配")
    if meta["panel_version"] != config["panel_version"] or (
        version and meta["panel_version"] != version
    ):
        raise ValueError("版本不匹配")
    if actual == "stocks":
        validate_stock_panel(path, cfg)
    else:
        if (
            not config
            or stock_config_hash(config) != meta["config_hash"]
            or (cfg and cfg.hash() != meta["config_hash"])
        ):
            raise ValueError("配置指纹不匹配")

    daily = pl.scan_parquet(path / "panel_daily.parquet")
    columns = daily.collect_schema().names()
    fields = meta.get("fields") or meta.get("dsl_fields") or ["close"]
    names = {f["name"] if isinstance(f, dict) else f for f in fields}
    missing = names - set(columns)
    if missing:
        raise ValueError(f"缺少字段 {sorted(missing)}")
    keys = daily.select("symbol", "trading_date").collect()
    if (
        keys.is_empty()
        or keys["trading_date"].null_count()
        or keys["symbol"].null_count()
        or keys.select(
            (pl.col("trading_date") <= pl.col("trading_date").shift().over("symbol")).any()
        ).item()
    ):
        raise ValueError("日期非单调、键缺失或重复")
    if meta.get("total_records", keys.height) != keys.height:
        raise ValueError("记录数与元数据不符")
    if actual == "futures":
        panel = Panel.load(path)
        if not panel.fields or not panel.T or not panel.N:
            raise ValueError("空面板")
        if any(f"y_{h}" not in panel.labels for h in config.get("label_horizons", ())):
            raise ValueError("预测标签不完整")
    return {
        "market": actual,
        "version": meta["panel_version"],
        "records": keys.height,
        "status": "ok",
    }


def _validate(args: argparse.Namespace, root: Path) -> int:
    reports = []
    try:
        targets = _targets(args, root)
        if not targets:
            raise FileNotFoundError("未找到匹配的派生面板")
    except (FactorLibError, ValueError, TypeError, KeyError, OSError, yaml.YAMLError) as exc:
        reports.append({"status": "error", "error": str(exc)})
        targets = []
    for market, path, cfg in targets:
        try:
            result = _check_panel(market, path, cfg, args.version)
        except (
            FactorLibError,
            ValueError,
            TypeError,
            LookupError,
            OSError,
            RuntimeError,
            MemoryError,
            PolarsError,
        ) as exc:
            result = {"status": "error", "error": str(exc)}
        reports.append({"panel_dir": str(path), **result})
    ok = all(r["status"] == "ok" for r in reports)
    if args.json:
        print(
            json.dumps({"status": "ok" if ok else "error", "panels": reports}, ensure_ascii=False)
        )
    else:
        for report in reports:
            print(report["status"], report.get("panel_dir", ""), report.get("error", ""))
    return int(not ok)


def _create_synthetic_anon400_raw(raw_dir: Path) -> None:
    import hashlib

    import numpy as np
    import polars as pl

    rng = np.random.default_rng(42)
    dates_int = [20240102, 20240103, 20240104, 20240105, 20240108, 20240109]
    stocks = [f"{i + 1:06d}" for i in range(12)]
    n_t, n_n, n_f = len(dates_int), len(stocks), 4
    rows = n_t * n_n
    date_col = np.repeat(np.array(dates_int, dtype=np.int32), n_n)
    stock_col = stocks * n_t

    train_dir = raw_dir / "train"
    label_dir = raw_dir / "label"
    train_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    files_meta: list[dict[str, Any]] = []
    for fi in range(n_f):
        col = f"factor{fi + 1:03d}"
        vals = rng.normal(0.0, 1.0, rows).astype(np.float64)
        vals[::17] = np.nan
        rel = f"train/{col}.parquet"
        full = raw_dir / rel
        pl.DataFrame({"date": date_col, "stock": stock_col, col: vals}).write_parquet(full)
        sha = hashlib.sha256(full.read_bytes()).hexdigest()
        fin = int(np.count_nonzero(np.isfinite(vals)))
        files_meta.append(
            {
                "file": rel,
                "column": col,
                "rows": rows,
                "bytes": full.stat().st_size,
                "sha256": sha,
                "finite_values": fin,
                "nan_values": rows - fin,
                "positive_infinity": 0,
                "negative_infinity": 0,
            }
        )

    lbl_vals = rng.normal(0.0, 0.01, rows).astype(np.float64)
    lbl_vals[-n_n:] = np.nan
    lbl_rel = "label/label.parquet"
    lbl_full = raw_dir / lbl_rel
    pl.DataFrame({"date": date_col, "stock": stock_col, "label": lbl_vals}).write_parquet(lbl_full)
    lbl_fin = int(np.count_nonzero(np.isfinite(lbl_vals)))
    files_meta.append(
        {
            "file": lbl_rel,
            "column": "label",
            "rows": rows,
            "bytes": lbl_full.stat().st_size,
            "sha256": hashlib.sha256(lbl_full.read_bytes()).hexdigest(),
            "finite_values": lbl_fin,
            "nan_values": rows - lbl_fin,
            "positive_infinity": 0,
            "negative_infinity": 0,
        }
    )

    manifest = {
        "dataset": "anon400_synthetic",
        "start_date": dates_int[0],
        "end_date": dates_int[-1],
        "trading_days": n_t,
        "stocks": n_n,
        "factors": n_f,
        "rows_per_file": rows,
        "files": files_meta,
    }
    write_json_atomic(raw_dir / "manifest.json", manifest, indent=2)


def _build_anon400(args: argparse.Namespace, root: Path) -> int:
    from factorlib.markets.stocks.anon400.cube import build_anon400_cube
    from factorlib.ml.dataset import peak_rss_mb
    from factorlib.research.anon400_suite import get_git_sha_lightweight

    rq_ref = (root / args.rq_panel) if args.rq_panel is not None else None
    barra_ref = (root / args.barra_panel) if args.barra_panel is not None else None

    if args.synthetic:
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw_anon400"
            _create_synthetic_anon400_raw(raw_dir)
            out_dir = (
                (root / args.output_dir)
                if args.output_dir is not None
                else (tmp_path / "derived_anon400")
            )
            cube = build_anon400_cube(
                raw_dir=raw_dir,
                output_dir=out_dir,
                rq_panel=rq_ref,
                barra_panel=barra_ref,
                min_feature_coverage=args.min_feature_coverage,
                verify_sha256=args.verify_sha256,
                strict_order=args.strict_order,
                batch_size=args.batch_size,
                force=args.force,
                keep_previous=args.keep_previous,
            )
            try:
                payload = {
                    "exit_status": "completed",
                    "synthetic": True,
                    "cube_dir": str(out_dir),
                    "version": cube.version,
                    "shape": list(cube.shape),
                    "dtype": str(cube.dtype),
                    "layout": cube.layout,
                    "manifest_fingerprint": cube.manifest_fingerprint,
                    "code_version": get_git_sha_lightweight(),
                    "peak_ram_mb": peak_rss_mb(),
                    "alignment_summary": cube.alignment_summary,
                }
            finally:
                cube.close()
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
        return 0

    raw_dir = args.raw_dir if args.raw_dir.is_absolute() else (root / args.raw_dir)
    out_dir = (
        (args.output_dir if args.output_dir.is_absolute() else (root / args.output_dir))
        if args.output_dir is not None
        else (root / "data/derived/stocks/anon400")
    )
    cube = build_anon400_cube(
        raw_dir=raw_dir,
        output_dir=out_dir,
        rq_panel=rq_ref,
        barra_panel=barra_ref,
        min_feature_coverage=args.min_feature_coverage,
        verify_sha256=args.verify_sha256,
        strict_order=args.strict_order,
        batch_size=args.batch_size,
        force=args.force,
        keep_previous=args.keep_previous,
    )
    try:
        payload = {
            "exit_status": "completed",
            "synthetic": False,
            "cube_dir": str(out_dir),
            "version": cube.version,
            "shape": list(cube.shape),
            "dtype": str(cube.dtype),
            "layout": cube.layout,
            "manifest_fingerprint": cube.manifest_fingerprint,
            "code_version": get_git_sha_lightweight(),
            "peak_ram_mb": peak_rss_mb(),
            "alignment_summary": cube.alignment_summary,
        }
    finally:
        cube.close()
    print(json.dumps(payload, ensure_ascii=False, allow_nan=False))
    return 0
