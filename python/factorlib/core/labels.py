"""以交易日历行号定义 T+1 入场标签的期限、成熟日和时钟。"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Mapping
from datetime import date
from itertools import pairwise
from operator import index

from factorlib.core.errors import ConfigError, DataAlignmentError, LookaheadViolationError

STOCK_LABEL_HORIZONS = (1, 2, 5, 10, 20)
LEGACY_LABEL_ALIASES = {"r_exec_next": 1}
_LABEL = re.compile(r"^y_(?:idio_)?([1-9][0-9]*)$")


def parse_label_horizon(label: str) -> int:
    if isinstance(label, str):
        if label in LEGACY_LABEL_ALIASES:
            return LEGACY_LABEL_ALIASES[label]
        if match := _LABEL.fullmatch(label):
            return int(match[1])
    raise ConfigError(f"未知或非法预测标签 {label!r}")


def require_label_horizon(labels: Collection[str], label: str) -> int:
    horizon = parse_label_horizon(label)
    if label not in labels:
        hint = "，请使用 Barra 数据集或先挂载 RiskView" if label.startswith("y_idio_") else ""
        raise KeyError(f"面板缺少目标标签 {label!r}{hint}")
    return horizon


def validate_trading_dates(dates: Iterable[object]) -> list[date]:
    """允许跨年和休市间隔，重复或倒序交易日会使行号失真。"""
    calendar = [date.fromisoformat(str(d).strip()[:10]) for d in dates]
    if any(day <= prev for prev, day in pairwise(calendar)):
        raise ConfigError("交易日必须严格递增且无重复")
    return calendar


def label_maturity_idx(t: int, horizon: int) -> int:
    """总收益使用 T+1 和 T+1+h 的价格，特质收益复合区间为 [T+2, T+1+h]。"""
    if isinstance(t, bool) or isinstance(horizon, bool):
        raise ConfigError("交易日下标和持有期必须为整数")
    try:
        t, horizon = index(t), index(horizon)
    except TypeError as exc:
        raise ConfigError("交易日下标和持有期必须为整数") from exc
    if horizon <= 0 or t < 0:
        raise ConfigError(f"非法标签起点或持有期 {t=}, {horizon=}")
    return t + 1 + horizon


def assert_label_maturity(t_max: int, freeze_idx: int, horizon: int) -> None:
    maturity = label_maturity_idx(t_max, horizon)
    if maturity >= index(freeze_idx):
        raise LookaheadViolationError(
            f"标签成熟日 {maturity} 必须严格早于冻结日 {freeze_idx} ({t_max=}, {horizon=})"
        )


def validate_label_clocks(labels: Iterable[str], label_clocks: Mapping[str, str]) -> None:
    """总收益（含旧别名）和特质收益各自只允许一个时钟。"""
    if not isinstance(label_clocks, Mapping) or set(labels) != set(label_clocks):
        raise DataAlignmentError("label_clocks 与实际标签列不一致")
    clocks: dict[str, str] = {}
    for name, clock in label_clocks.items():
        try:
            parse_label_horizon(name)
        except ConfigError as exc:
            raise DataAlignmentError(str(exc)) from exc
        family = "y_idio" if name.startswith("y_idio_") else "y"
        if not isinstance(clock, str) or not clock.strip():
            raise DataAlignmentError(f"{name} 缺少标签时钟")
        if clocks.setdefault(family, clock) != clock:
            raise DataAlignmentError(f"{family} 同族标签时钟冲突 {clocks[family]} / {clock}")
