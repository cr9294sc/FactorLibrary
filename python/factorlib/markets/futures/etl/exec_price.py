"""分钟级双执行时钟开盘 30m 执行价 (etl/exec_price.py)。

执行价定义 (白皮书 4.1 / 审计 R3):

    P_exec(c, T) = sum(close_m * volume_m) / sum(volume_m),   m ∈ 合约 c 在交易日 T 开盘后 30 分钟窗口

支持双执行时钟并行聚合:
- **交易日首开盘 30m (`session_open_30m`)**: 取该品种当日所有分钟 bar 的最早时间起算 30 分钟
  (夜盘品种为 21:01 标签起算, 日盘品种为 09:01/09:31 标签起算);
- **统一日盘开盘 30m (`day_open_30m`)**: 剔除夜盘 bar 后取该品种当日盘分钟 bar 的最早时间起算
  30 分钟 (商品 09:01 起算, 金融 09:31 起算), 实现全品种截面同步撮合, 消除 12 小时夜盘/日盘错位。

- **严禁**使用 ``total_turnover / volume``: 郑商所历史成交额大量置零 (审计 R3), 会得到 0 价格;
- 窗口内总成交量为 0 时执行价记为 null (无成交, 不可执行)。

本模块的聚合函数与 :mod:`.minute_features` 共用同一次按月分钟线流式遍历。
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .io import iter_minute_months

_EMPTY_EXEC_SCHEMA: dict[str, pl.DataType] = {
    "order_book_id": pl.String(),
    "trading_date": pl.Date(),
    "exec_vwap_session_open": pl.Float64(),
    "exec_volume_session_open": pl.Float64(),
    "exec_nbars_session_open": pl.Int64(),
    "exec_vwap_day_open": pl.Float64(),
    "exec_volume_day_open": pl.Float64(),
    "exec_nbars_day_open": pl.Int64(),
    "exec_vwap": pl.Float64(),
    "exec_volume": pl.Float64(),
    "exec_nbars": pl.Int64(),
}


def minute_pairs(daily: pl.DataFrame, bars: pl.DataFrame) -> pl.DataFrame:
    """确定需要读取分钟线的 (合约, 交易日) 集合。

    - 当日主力合约 ``c_T`` 在 T 日: 用于 ``exec_vwap`` 与微观结构特征;
    - 换月日的旧合约 ``c_{T-1}`` 在 T 日: 用于 ``exec_vwap_old`` (旧合约平仓价, 链式收益用);
    - 仅保留日线成交量 > 0 的合约-日, 避免扫描无成交的死品种。

    返回列: ``order_book_id, trading_date, symbol, prev_settlement``。
    """
    cur = daily.select(pl.col("contract").alias("order_book_id"), "trading_date", "symbol")
    old = daily.filter(pl.col("is_roll")).select(
        pl.col("prev_contract").alias("order_book_id"), "trading_date", "symbol"
    )
    pairs = (
        pl.concat([cur, old])
        .sort(["order_book_id", "trading_date", "symbol"])
        .unique(subset=["order_book_id", "trading_date"], keep="last", maintain_order=True)
    )
    traded = bars.filter(pl.col("volume") > 0).select(
        pl.col("contract").alias("order_book_id"),
        "trading_date",
        pl.col("prev_settlement"),
    )
    return pairs.join(traded, on=["order_book_id", "trading_date"], how="inner").sort(
        ["trading_date", "order_book_id"]
    )


def _agg_window_vwap(
    df: pl.DataFrame,
    window_minutes: int,
    *,
    vwap_col: str,
    vol_col: str,
    nbars_col: str,
) -> pl.DataFrame:
    """对给定切片 df 按品种当日最早 bar 起算 ``window_minutes`` 聚合开盘 VWAP。"""
    if df.is_empty():
        return pl.DataFrame(
            schema={
                "order_book_id": pl.String(),
                "trading_date": pl.Date(),
                vwap_col: pl.Float64(),
                vol_col: pl.Float64(),
                nbars_col: pl.Int64(),
            }
        )

    anchor = df.group_by(["symbol", "trading_date"]).agg(
        pl.col("datetime").min().alias("_win_open")
    )
    window = df.join(anchor, on=["symbol", "trading_date"], how="inner").filter(
        pl.col("datetime") < pl.col("_win_open") + pl.duration(minutes=window_minutes)
    )
    out = window.group_by(["order_book_id", "trading_date"]).agg(
        (pl.col("close") * pl.col("volume")).sum().cast(pl.Float64).alias("_pv"),
        pl.col("volume").sum().cast(pl.Float64).alias(vol_col),
        pl.len().cast(pl.Int64).alias(nbars_col),
    )
    return out.select(
        pl.col("order_book_id").cast(pl.String),
        pl.col("trading_date").cast(pl.Date),
        pl.when(pl.col(vol_col) > 0)
        .then(pl.col("_pv") / pl.col(vol_col))
        .otherwise(None)
        .cast(pl.Float64)
        .alias(vwap_col),
        pl.col(vol_col).cast(pl.Float64),
        pl.col(nbars_col).cast(pl.Int64),
    )


def aggregate_exec(
    df: pl.DataFrame,
    window_minutes: int,
    *,
    night_start_hour: int = 18,
    night_end_hour: int = 3,
) -> pl.DataFrame:
    """对单月分钟 bar 同步聚合双时钟开盘窗口执行价。

    ``df`` 需含 ``symbol, order_book_id, trading_date, datetime, close, volume``。
    同时产出:
    - ``exec_vwap_session_open``, ``exec_volume_session_open``, ``exec_nbars_session_open``
    - ``exec_vwap_day_open``, ``exec_volume_day_open``, ``exec_nbars_day_open``
    并保留兼容别名 ``exec_vwap`` / ``exec_volume`` / ``exec_nbars`` (指向 ``session_open``)。
    """
    if df.is_empty():
        return pl.DataFrame(schema=_EMPTY_EXEC_SCHEMA)

    out_session = _agg_window_vwap(
        df,
        window_minutes,
        vwap_col="exec_vwap_session_open",
        vol_col="exec_volume_session_open",
        nbars_col="exec_nbars_session_open",
    )

    hour = pl.col("datetime").dt.hour()
    day_df = df.filter(~((hour >= night_start_hour) | (hour < night_end_hour)))
    out_day = _agg_window_vwap(
        day_df,
        window_minutes,
        vwap_col="exec_vwap_day_open",
        vol_col="exec_volume_day_open",
        nbars_col="exec_nbars_day_open",
    )

    merged = out_session.join(
        out_day,
        on=["order_book_id", "trading_date"],
        how="full",
        coalesce=True,
    )
    return merged.with_columns(
        pl.col("exec_vwap_session_open").alias("exec_vwap"),
        pl.col("exec_volume_session_open").alias("exec_volume"),
        pl.col("exec_nbars_session_open").alias("exec_nbars"),
    )


def compute_exec_prices(
    raw_dir: Path,
    pairs: pl.DataFrame,
    window_minutes: int = 30,
    *,
    night_start_hour: int = 18,
    night_end_hour: int = 3,
) -> pl.DataFrame:
    """独立遍历分钟线, 仅计算双时钟执行价 (主要用于测试与单独重算)。"""
    parts = [
        aggregate_exec(
            df,
            window_minutes,
            night_start_hour=night_start_hour,
            night_end_hour=night_end_hour,
        )
        for _, df in iter_minute_months(raw_dir, pairs)
    ]
    if not parts:
        return pl.DataFrame(schema=_EMPTY_EXEC_SCHEMA)
    return pl.concat(parts, how="diagonal")
