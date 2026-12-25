"""研究套件参数由各市场的解析器定义。"""

from __future__ import annotations

import argparse
from pathlib import Path

from factorlib.research import anon400_suite, futures_suite, stocks_suite


def register_research_subparser(commands: argparse._SubParsersAction) -> None:
    domain = commands.add_parser("research", help="运行分市场研究套件")
    leaves = domain.add_subparsers(dest="command", required=True)
    for name, suite in (
        ("stocks", stocks_suite),
        ("futures", futures_suite),
        ("anon400", anon400_suite),
    ):
        parser = suite.build_parser()
        leaf = leaves.add_parser(name, parents=[parser], add_help=False, help=parser.description)
        leaf.set_defaults(handler=_run_suite)


def _run_suite(args: argparse.Namespace, root: Path) -> int:
    from .main import forwarded_options

    options = argparse.Namespace(
        **{k: v for k, v in vars(args).items() if v is not False and v is not None}
    )
    if args.command == "stocks":
        run = stocks_suite.run_stocks_suite_cli
    elif args.command == "futures":
        run = futures_suite.run_futures_suite_cli
    else:
        run = anon400_suite.run_anon400_suite_cli
    return run(forwarded_options(options), root=root)
