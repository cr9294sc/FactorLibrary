"""离线构建期货会员持仓拥挤度与一致性扩展特征包 CLI 工具 (scripts/build_member_extension.py)。"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY_SRC = PROJECT_ROOT / "python"
if str(PY_SRC) not in sys.path:
    sys.path.insert(0, str(PY_SRC))

from factorlib.markets.futures.member_signals import (  # noqa: E402
    MEMBER_CAMP_SIZE,
    MEMBER_CONSIST_WINDOWS,
    build_member_crowd_consist_pack,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("build_member_extension")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="离线构建期货会员持仓拥挤度与一致性日频扩展特征包 (member_crowd_consist)",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("exports"),
        help="原始米筐 Parquet 数据目录（默认 exports）",
    )
    parser.add_argument(
        "--panel-dir",
        type=Path,
        default=Path("data/derived/futures/v2"),
        help="期货主面板目录（默认 data/derived/futures/v2）",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/extensions/futures/member_crowd_consist"),
        help="扩展特征包输出目录（默认 data/extensions/futures/member_crowd_consist）",
    )
    parser.add_argument(
        "--windows",
        type=str,
        default=",".join(str(w) for w in MEMBER_CONSIST_WINDOWS),
        help="一致性指标预计算回看窗口列表，逗号分隔（默认 20,60,120）",
    )
    parser.add_argument(
        "--camp-size",
        type=int,
        default=MEMBER_CAMP_SIZE,
        help=f"多空阵营各自选取的头部会员数量 N（默认 {MEMBER_CAMP_SIZE}）",
    )
    parser.add_argument(
        "--lag-days",
        type=int,
        default=0,
        help="另类数据额外滞后交易日数（默认 0，即 T 日收盘后公布于 T+1 开盘可见）",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    windows = tuple(int(x.strip()) for x in str(args.windows).split(",") if x.strip())
    if not windows:
        parser.error("--windows 至少需要指定一个正整数窗口")

    raw_dir = args.raw_dir if args.raw_dir.is_absolute() else (PROJECT_ROOT / args.raw_dir)
    panel_dir = args.panel_dir if args.panel_dir.is_absolute() else (PROJECT_ROOT / args.panel_dir)
    output_dir = (
        args.output_dir if args.output_dir.is_absolute() else (PROJECT_ROOT / args.output_dir)
    )

    t0 = time.perf_counter()
    logger.info(
        "开始构建会员持仓拥挤度与一致性扩展包: panel=%s, windows=%s, camp_size=%d -> %s",
        panel_dir,
        windows,
        args.camp_size,
        output_dir,
    )
    meta = build_member_crowd_consist_pack(
        output_dir=output_dir,
        raw_dir=raw_dir,
        panel_dir=panel_dir,
        windows=windows,
        camp_size=int(args.camp_size),
        lag_days=int(args.lag_days),
    )
    elapsed = time.perf_counter() - t0
    logger.info(
        "扩展包构建完成: pack=%s, fields=%d, 耗时=%.2fs, coverage=%s",
        meta.qualified_id,
        len(meta.fields),
        elapsed,
        meta.coverage,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
