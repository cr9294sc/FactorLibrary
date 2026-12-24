"""跨市场研究流水线与实验套件。"""

from .futures_suite import run_futures_research_suite, run_futures_suite_cli
from .pipeline import build_pipeline_parser, run_pipeline, run_pipeline_cli
from .stocks_suite import run_stocks_research_suite, run_stocks_suite_cli

__all__ = [
    "build_pipeline_parser",
    "run_futures_research_suite",
    "run_futures_suite_cli",
    "run_pipeline",
    "run_pipeline_cli",
    "run_stocks_research_suite",
    "run_stocks_suite_cli",
]
