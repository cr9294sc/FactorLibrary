"""期货可交易品种池 (markets/futures/universe.py)。

按 ``configs/futures/universe.yaml`` 构造因果的逐日品种池掩码 ``in_universe`` (T 日是否在池):

1. 当日有成交 (日线 volume > 0) 且收盘价有效;
2. 过去 20 个交易日 (含 T) 日均成交额 ``adv20_turnover >= min_adv20_turnover``, 窗口需满 20 个有效日;
3. 品种上市天数 ``listed_days >= min_listed_days`` (自品种最早合约上市日起算的交易日数);
4. 当日主力合约距到期日历天数 ``days_to_expiry >= min_days_to_expiry`` (避开交割月流动性枯竭);
5. 若配置了 ``sectors`` / 资产大类白名单, 当日品种一级板块须位于白名单内。

所有条件只使用 <=T 的数据 (T 日主力合约与到期日在 T 日开盘前已知)。
截面最少品种数 ``min_names_per_day`` 属于评估阶段规则, 不在掩码中施加, 仅在审计中统计。
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from factorlib.markets.futures.config import UniverseConfig

from .etl.calendar import asof_date_idx

ADV_WINDOW = 20

ALL_FUTURES_SECTORS: tuple[str, ...] = (
    "农产品",
    "能源化工",
    "有色金属",
    "黑色金属",
    "贵金属",
    "金融",
    "国债",
)

ASSET_CLASS_SECTORS: dict[str, tuple[str, ...] | None] = {
    "all": None,
    "commodities": ("农产品", "能源化工", "有色金属", "黑色金属", "贵金属"),
    "commodities_and_index": ("农产品", "能源化工", "有色金属", "黑色金属", "贵金属", "金融"),
    "financial": ("金融", "国债"),
    "industrial": ("能源化工", "有色金属", "黑色金属"),
    "agriculture": ("农产品",),
}


def resolve_sectors(asset_class_or_sectors: str | Sequence[str] | None) -> tuple[str, ...] | None:
    """将资产大类名称或板块列表规范化为一级板块白名单元组 (None 表示全市场)。"""
    if asset_class_or_sectors is None:
        return None
    if isinstance(asset_class_or_sectors, str):
        key = asset_class_or_sectors.strip()
        if not key:
            return None
        lower = key.lower()
        if lower in ASSET_CLASS_SECTORS:
            return ASSET_CLASS_SECTORS[lower]
        items = tuple(s.strip() for s in key.split(",") if s.strip())
        return items or None
    items = tuple(str(s).strip() for s in asset_class_or_sectors if str(s).strip())
    return items or None


def build_universe(
    daily: pl.DataFrame,
    first_listed: pl.DataFrame,
    cal: pl.DataFrame,
    ucfg: UniverseConfig,
) -> pl.DataFrame:
    """返回 ``symbol, trading_date, adv20_turnover, listed_days, days_to_expiry, in_universe``。

    Parameters
    ----------
    daily:
        日频基础表, 需含 ``symbol, trading_date, date_idx, turnover, traded, close_raw, maturity_date``
        (当 ``ucfg.sectors`` 非空时需含 ``sector`` 列)。
    first_listed:
        ``symbol, first_listed_date`` (见 :func:`etl.instruments.first_listed_dates`)。
    """
    anchor = first_listed.with_columns(
        _anchor_idx=asof_date_idx(first_listed["first_listed_date"], cal)
    ).select(["symbol", "_anchor_idx"])

    has_sector = "sector" in daily.columns
    sel_cols = [
        "symbol",
        "trading_date",
        "date_idx",
        "turnover",
        "traded",
        "close_raw",
        "maturity_date",
    ] + (["sector"] if has_sector else [])

    df = (
        daily.select(sel_cols)
        .sort(["symbol", "date_idx"])
        .join(anchor, on="symbol", how="left")
        .with_columns(
            pl.col("_anchor_idx").fill_null(pl.col("date_idx").min().over("symbol")),
            adv20_turnover=pl.col("turnover")
            .rolling_mean_by(
                "date_idx", window_size=f"{ADV_WINDOW}i", min_samples=ADV_WINDOW, closed="right"
            )
            .over("symbol"),
            days_to_expiry=(pl.col("maturity_date") - pl.col("trading_date")).dt.total_days(),
        )
        .with_columns(listed_days=pl.col("date_idx") - pl.col("_anchor_idx"))
    )

    cond = (
        pl.col("traded")
        & (pl.col("close_raw") > 0)
        & (pl.col("adv20_turnover") >= ucfg.min_adv20_turnover)
        & (pl.col("listed_days") >= ucfg.min_listed_days)
        & (pl.col("days_to_expiry") >= ucfg.min_days_to_expiry)
    )
    if ucfg.sectors is not None and has_sector:
        cond = cond & pl.col("sector").is_in(list(ucfg.sectors))

    df = df.with_columns(in_universe=cond.fill_null(False))
    return df.select(
        ["symbol", "trading_date", "adv20_turnover", "listed_days", "days_to_expiry", "in_universe"]
    )
