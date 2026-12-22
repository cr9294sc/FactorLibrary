"""日线基础量价清洗 (etl/daily.py)。

以主力映射 (symbol, T, c_T) 为骨架, 左连接 ``bar_1d`` 中合约 c_T 在 T 日的量价, 并附加静态
合约规格与板块。本阶段保留**原始 (未复权) 价格**, 复权由 :mod:`.adjust` 完成。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl

from .io import scan_dataset

_BAR_COLUMNS = (
    "order_book_id",
    "trading_date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "total_turnover",
    "open_interest",
    "settlement",
    "prev_settlement",
    "limit_up",
    "limit_down",
    "is_unilateral",
)


def load_bars_1d(raw_dir: Path, contracts: Sequence[str]) -> pl.DataFrame:
    """读取给定合约集合的日线, 键 (contract, trading_date), 价量列统一转 Float64。

    额外计算 ``oi_prev`` (同一合约上一有效交易日持仓量), 只回看同合约历史, 不含任何未来信息;
    换月日用它计算 ``oi_chg`` 可避免跨合约持仓量作差。
    """
    bars = (
        scan_dataset(raw_dir, "bar_1d", _BAR_COLUMNS)
        .filter(pl.col("order_book_id").is_in(pl.Series(list(contracts)).implode()))
        .collect()
    )
    bars = (
        bars.rename({"order_book_id": "contract"})
        .with_columns(
            pl.col(
                [
                    "open",
                    "high",
                    "low",
                    "close",
                    "settlement",
                    "prev_settlement",
                    "limit_up",
                    "limit_down",
                ]
            ).cast(pl.Float64),
        )
        .sort(["contract", "trading_date"])
        .with_columns(oi_prev=pl.col("open_interest").shift(1).over("contract"))
    )
    if bars.select(["contract", "trading_date"]).is_duplicated().any():
        raise ValueError("bar_1d 在 (order_book_id, trading_date) 上存在重复记录")
    return bars


def _physical_limit_lock_expr(
    high_col: str,
    low_col: str,
    close_col: str,
    lu_col: str,
    ld_col: str,
) -> pl.Expr:
    """基于物理 OHLC 一字封板判定单边市 (`high == low` 且收盘封死涨停或跌停)."""
    return (
        (pl.col(high_col) > 0.0)
        & (pl.col(low_col) > 0.0)
        & ((pl.col(high_col) - pl.col(low_col)).abs() <= 1e-6)
        & (
            ((pl.col(lu_col) > 0.0) & (pl.col(close_col) >= pl.col(lu_col) - 1e-4))
            | ((pl.col(ld_col) > 0.0) & (pl.col(close_col) <= pl.col(ld_col) + 1e-4))
        )
    ).fill_null(False)


def build_daily(
    dominant: pl.DataFrame,
    bars: pl.DataFrame,
    instruments: pl.DataFrame,
    sectors: pl.DataFrame,
) -> pl.DataFrame:
    """组装日频基础表 (未复权)。

    成交额口径: 优先使用 ``total_turnover``; 若出现 ``volume>0`` 但成交额为 0 (郑商所历史异常,
    审计 R3 在分钟线上确认, 日线主力合约上实测为 0 例) 则以 ``volume × settlement × multiplier`` 近似。

    物理单边市口径: 鉴于源表 ``bar_1d.is_unilateral`` 实为成交量单边统计归一化标记 (非一字封板),
    统一由 OHLC 与涨跌停价物理计算 ``is_unilateral`` 与 ``is_unilateral_old``。

    同时关联旧合约 ``prev_contract`` 的乘数 (``prev_multiplier``) 与 T 日日线行情
    (``settle_raw_old``, ``open_raw_old``, ``limit_up_old``, ``limit_down_old``, ``is_unilateral_old``),
    供换月跨乘数与换月单边市阻断延迟平旧仓使用, 严禁混用新合约价格。
    """
    spec = instruments.select(["contract", "multiplier", "margin_rate", "maturity_date"])
    spec_prev = instruments.select(
        pl.col("contract").alias("prev_contract"),
        pl.col("multiplier").alias("_prev_contract_mult"),
    )
    old_bars = bars.select(
        pl.col("contract").alias("prev_contract"),
        "trading_date",
        pl.col("open").alias("_old_open"),
        pl.col("high").alias("_old_high"),
        pl.col("low").alias("_old_low"),
        pl.col("close").alias("_old_close"),
        pl.col("settlement").alias("_old_settle"),
        pl.col("prev_settlement").alias("_old_prev_settle"),
        pl.col("limit_up").alias("_old_limit_up"),
        pl.col("limit_down").alias("_old_limit_down"),
    )
    df = (
        dominant.join(bars, on=["contract", "trading_date"], how="left")
        .join(spec, on="contract", how="left")
        .join(spec_prev, on="prev_contract", how="left")
        .join(old_bars, on=["prev_contract", "trading_date"], how="left")
        .join(sectors, on="symbol", how="left")
        .sort(["symbol", "trading_date"])
    )
    est_turnover = pl.col("volume") * pl.col("settlement") * pl.col("multiplier")
    cur_unilat = _physical_limit_lock_expr("high", "low", "close", "limit_up", "limit_down")
    old_unilat = _physical_limit_lock_expr(
        "_old_high", "_old_low", "_old_close", "_old_limit_up", "_old_limit_down"
    )
    df = df.with_columns(
        turnover_fallback=(pl.col("volume") > 0) & (pl.col("total_turnover").fill_null(0.0) <= 0),
        _prev_sym_settle=pl.col("settlement").shift(1).over("symbol"),
        _phys_unilateral=cur_unilat,
        _phys_old_unilateral=old_unilat,
    ).with_columns(
        turnover=pl.when(pl.col("turnover_fallback"))
        .then(est_turnover)
        .otherwise(pl.col("total_turnover").cast(pl.Float64)),
        oi_chg=pl.col("open_interest") - pl.col("oi_prev"),
        traded=pl.col("volume").fill_null(0.0) > 0,
        prev_multiplier=pl.when(pl.col("is_roll"))
        .then(pl.col("_prev_contract_mult").fill_null(pl.col("multiplier")))
        .otherwise(pl.col("multiplier")),
        settle_raw_old=pl.when(pl.col("is_roll"))
        .then(
            pl.when(pl.col("_old_settle") > 0)
            .then(pl.col("_old_settle"))
            .otherwise(
                pl.when(pl.col("_old_prev_settle") > 0)
                .then(pl.col("_old_prev_settle"))
                .otherwise(pl.col("_prev_sym_settle"))
            )
        )
        .otherwise(pl.col("settlement")),
        open_raw_old=pl.when(pl.col("is_roll"))
        .then(pl.when(pl.col("_old_open") > 0).then(pl.col("_old_open")).otherwise(None))
        .otherwise(pl.col("open")),
        limit_up_old=pl.when(pl.col("is_roll"))
        .then(pl.col("_old_limit_up"))
        .otherwise(pl.col("limit_up")),
        limit_down_old=pl.when(pl.col("is_roll"))
        .then(pl.col("_old_limit_down"))
        .otherwise(pl.col("limit_down")),
        is_unilateral=pl.col("_phys_unilateral"),
        is_unilateral_old=pl.when(pl.col("is_roll"))
        .then(pl.col("_phys_old_unilateral"))
        .otherwise(pl.col("_phys_unilateral")),
    )
    df = df.select(
        "trading_date",
        "symbol",
        "contract",
        "prev_contract",
        "is_roll",
        "date_idx",
        "sector",
        "multiplier",
        "prev_multiplier",
        "margin_rate",
        "maturity_date",
        pl.col("open").alias("open_raw"),
        pl.col("high").alias("high_raw"),
        pl.col("low").alias("low_raw"),
        pl.col("close").alias("close_raw"),
        pl.col("settlement").alias("settle_raw"),
        pl.col("prev_settlement").alias("prev_settle_raw"),
        "settle_raw_old",
        "open_raw_old",
        pl.col("volume").cast(pl.Float64),
        "turnover",
        pl.col("open_interest").cast(pl.Float64),
        "oi_chg",
        "limit_up",
        "limit_down",
        "is_unilateral",
        "limit_up_old",
        "limit_down_old",
        "is_unilateral_old",
        "traded",
        "turnover_fallback",
    ).sort(["trading_date", "symbol"])
    return df
