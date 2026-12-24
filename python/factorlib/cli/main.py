"""统一命令入口。所有相对路径均基于项目根目录。"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from collections.abc import Sequence
from pathlib import Path

import yaml
from polars.exceptions import PolarsError

from factorlib.core.errors import ConfigError, FactorLibError

from .audit import register_audit_subparser
from .backtest import register_backtest_subparser
from .data import register_data_subparser
from .factor import register_factor_subparser
from .research import register_research_subparser
from .train import register_train_subparser

_REGISTRARS = (
    register_data_subparser,
    register_factor_subparser,
    register_train_subparser,
    register_backtest_subparser,
    register_audit_subparser,
    register_research_subparser,
)


def resolve_root(args: argparse.Namespace, root_dir: Path | None = None) -> Path:
    return (root_dir or getattr(args, "root", None) or Path.cwd()).expanduser().resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="factorlib", description="FactorLibrary 量化研究工具")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="项目根目录，默认当前目录")
    commands = parser.add_subparsers(dest="domain", required=True)
    for register in _REGISTRARS:
        register(commands)
    return parser


def main(argv: Sequence[str] | None = None, *, root_dir: Path | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(args, "log_level", "INFO"), stream=sys.stderr)
    try:
        return args.handler(args, resolve_root(args, root_dir))
    except ConfigError as exc:
        print(f"{args.domain} {args.command} 配置错误: {exc}", file=sys.stderr)
        return 1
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
        sqlite3.Error,
    ) as exc:
        logging.error("%s %s 失败: %s", args.domain, args.command, exc)
        return 1


def forwarded_options(args: argparse.Namespace) -> list[str]:
    """仅转发显式传入的叶子选项，默认值由市场适配器管理。"""
    options = []
    for key, value in vars(args).items():
        if key in {"root", "domain", "command", "handler"}:
            continue
        options.append("--" + key.replace("_", "-"))
        if value is not True:
            options.append(str(value))
    return options
