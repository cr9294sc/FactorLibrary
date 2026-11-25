"""期货会员持仓拥挤度与一致性特征构建器 (markets/futures/member_signals.py)。

基于交易所每日盘后公布的期货公司席位排名数据（`exports/member_rank/full/`），按严格因果口径
（仅取主力合约 `rule=3, rank=1` 与同合约 `volume_change`）构建如下 18 个 `(T, N)` 日频特征：
1. 拥挤度 3 指标（全部基于当前主力合约的投机型席位筛选）：
   - `mr_crowd1`: 席位换手率 >= 全市场换手阈值 `Vol / (2 * OI)` 的投机净多头占比
   - `mr_crowd2`: 席位持仓变动匹配率 `(|ΔL|+|ΔS|)/Vol_i` >= 市场阈值 `2*|ΔOI|/Vol` 的净多头占比
   - `mr_crowd3`: `W=4` 日滚动匹配率 & 至少上榜 2 次筛选的投机净多头占比
2. 一致性 15 指标（多空净头寸前 `N=5` 席位阵营，预计算 `T ∈ {20, 60, 120}` 三档回看窗口）：
   - `mr_c1_long_{T}`, `mr_c1_short_{T}`: 多头/空头阵营内部净头寸两两 Pearson 相关均值
   - `mr_slope_long_{T}`, `mr_slope_short_{T}`: 多头/空头阵营净头寸总和一元线性回归斜率
   - `mr_c3_{T}`: 正部防护多空合力净值 `max(c1_L,0)*max(slope_L,0) - max(c1_S,0)*max(-slope_S,0)`
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl

from factorlib.core.extensions import ExtensionPackMeta, save_extension_pack
from factorlib.markets.futures.etl.io import scan_dataset

MEMBER_CONSIST_WINDOWS: tuple[int, ...] = (20, 60, 120)
MEMBER_CAMP_SIZE: int = 5

CROWDING_FIELDS: tuple[str, ...] = ("mr_crowd1", "mr_crowd2", "mr_crowd3")


def consistency_fields_for_windows(
    windows: Sequence[int] = MEMBER_CONSIST_WINDOWS,
) -> tuple[str, ...]:
    cols: list[str] = []
    for w in windows:
        w_int = int(w)
        cols.extend(
            [
                f"mr_c1_long_{w_int}",
                f"mr_c1_short_{w_int}",
                f"mr_slope_long_{w_int}",
                f"mr_slope_short_{w_int}",
                f"mr_c3_{w_int}",
            ]
        )
    return tuple(cols)


CONSISTENCY_FIELDS: tuple[str, ...] = consistency_fields_for_windows(MEMBER_CONSIST_WINDOWS)
ALL_MEMBER_SIGNAL_FIELDS: tuple[str, ...] = CROWDING_FIELDS + CONSISTENCY_FIELDS

MEMBER_SIGNAL_DESCRIPTIONS: dict[str, str] = {
    "mr_crowd1": "席位换手率识别短线投机净多头占比 (Crowding 1)",
    "mr_crowd2": "单日成交转化持仓匹配率识别投机净多头占比 (Crowding 2)",
    "mr_crowd3": "4日滚动成交持仓匹配率识别投机净多头占比 (Crowding 3)",
    **{
        col: desc
        for w in MEMBER_CONSIST_WINDOWS
        for col, desc in (
            (f"mr_c1_long_{w}", f"{w}日多头头部5席位净头寸平均相关系数 (Consist1 Long)"),
            (f"mr_c1_short_{w}", f"{w}日空头头部5席位净头寸平均相关系数 (Consist1 Short)"),
            (f"mr_slope_long_{w}", f"{w}日多头头部5席位净头寸加总线性斜率 (Slope Long)"),
            (f"mr_slope_short_{w}", f"{w}日空头头部5席位净头寸加总线性斜率 (Slope Short)"),
            (f"mr_c3_{w}", f"{w}日多空一致性合力净值 (Consist3 Power)"),
        )
    },
}


def _trailing_sum_1d(arr: np.ndarray, window: int) -> np.ndarray:
    """对一维数组计算严格因果尾部窗口和 (不足 window 日置 0)。"""
    n = arr.shape[0]
    out = np.zeros(n, dtype=np.float64)
    if n < window or window <= 0:
        return out
    cs = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(arr, dtype=np.float64)])
    idx = np.arange(window - 1, n)
    out[idx] = cs[idx + 1] - cs[idx + 1 - window]
    return out


def _trailing_sum_2d(mat: np.ndarray, window: int) -> np.ndarray:
    """对二维数组按 axis=0 计算严格因果尾部窗口和。"""
    m, k = mat.shape
    out = np.zeros((m, k), dtype=mat.dtype)
    if m < window or window <= 0:
        return out
    cs = np.vstack([np.zeros((1, k), dtype=mat.dtype), np.cumsum(mat, axis=0)])
    idx = np.arange(window - 1, m)
    out[idx, :] = cs[idx + 1, :] - cs[idx + 1 - window, :]
    return out


def _camp_corr_and_slope(
    sub: np.ndarray,
    tau_c: np.ndarray,
    tau_ss: float,
) -> tuple[float, float]:
    """计算单一阵营 `(T, N)` 净头寸窗口的内部两两 Pearson 相关均值与总和线性斜率。"""
    t_len, n_camp = sub.shape
    total_series = np.sum(sub, axis=1)
    slope = float(np.dot(tau_c, total_series) / tau_ss) if tau_ss > 0.0 else float("nan")

    if n_camp < 2 or t_len < 2:
        return float("nan"), slope

    centered = sub - np.mean(sub, axis=0, keepdims=True)
    norms = np.sqrt(np.sum(centered * centered, axis=0))
    valid_cols = norms > 1e-12
    n_valid = int(np.sum(valid_cols))
    if n_valid < 2:
        return float("nan"), slope

    c_v = centered[:, valid_cols] / norms[valid_cols][None, :]
    corr_mat = c_v.T @ c_v
    tri_idx = np.triu_indices(n_valid, k=1)
    mean_corr = float(np.mean(corr_mat[tri_idx]))
    if not math.isfinite(mean_corr):
        mean_corr = float("nan")
    else:
        mean_corr = max(-1.0, min(1.0, mean_corr))
    return mean_corr, slope


def _compute_symbol_member_signals(
    *,
    m_days: int,
    mkt_vol: np.ndarray,
    mkt_oi: np.ndarray,
    abs_oi_chg: np.ndarray,
    vol_m: np.ndarray,
    long_m: np.ndarray,
    short_m: np.ndarray,
    dlong_m: np.ndarray,
    dshort_m: np.ndarray,
    windows: Sequence[int],
    camp_size: int,
    crowd3_window: int,
    crowd3_min_appearances: int,
) -> dict[str, np.ndarray]:
    """针对单品种构建全部拥挤度与多窗口一致性日频特征向量。"""
    net_m = long_m - short_m
    tot_ls_m = long_m + short_m
    on_ls_m = (long_m > 0.0) | (short_m > 0.0)
    on_any_m = (on_ls_m | (vol_m > 0.0)).astype(np.int32)
    chg_sum_m = dlong_m + dshort_m

    out: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # 1. 拥挤度指标 1: 换手率阈值识别投机席位
    # ------------------------------------------------------------------
    with np.errstate(invalid="ignore", divide="ignore"):
        th1 = np.where(
            (mkt_oi > 0.0) & np.isfinite(mkt_vol) & np.isfinite(mkt_oi),
            mkt_vol / (2.0 * mkt_oi),
            np.nan,
        )
    has_both_1 = (tot_ls_m > 0.0) & (vol_m > 0.0)
    ratio1 = np.where(has_both_1, vol_m / np.maximum(tot_ls_m, 1e-12), -1.0)
    s1 = has_both_1 & np.isfinite(th1[:, None]) & (ratio1 >= th1[:, None])
    denom1 = np.sum(np.where(s1, tot_ls_m, 0.0), axis=1)
    num1 = np.sum(np.where(s1, net_m, 0.0), axis=1)
    out["mr_crowd1"] = np.where(denom1 > 0.0, num1 / np.maximum(denom1, 1e-12), np.nan)

    # ------------------------------------------------------------------
    # 2. 拥挤度指标 2: 单日持仓变化匹配成交量比率识别投机席位
    # ------------------------------------------------------------------
    with np.errstate(invalid="ignore", divide="ignore"):
        th2 = np.where(
            (mkt_vol > 0.0) & np.isfinite(mkt_vol),
            (2.0 * abs_oi_chg) / mkt_vol,
            np.nan,
        )
    ratio2 = np.where(has_both_1, chg_sum_m / np.maximum(vol_m, 1e-12), -1.0)
    s2 = has_both_1 & np.isfinite(th2[:, None]) & (ratio2 >= th2[:, None])
    denom2 = np.sum(np.where(s2, tot_ls_m, 0.0), axis=1)
    num2 = np.sum(np.where(s2, net_m, 0.0), axis=1)
    out["mr_crowd2"] = np.where(denom2 > 0.0, num2 / np.maximum(denom2, 1e-12), np.nan)

    # ------------------------------------------------------------------
    # 3. 拥挤度指标 3: 多日滚动匹配率 + 至少上榜次数要求
    # ------------------------------------------------------------------
    w3 = max(1, int(crowd3_window))
    win_oi3 = _trailing_sum_1d(abs_oi_chg, w3)
    win_vol3 = _trailing_sum_1d(np.where(np.isfinite(mkt_vol), mkt_vol, 0.0), w3)
    with np.errstate(invalid="ignore", divide="ignore"):
        th3 = np.where(win_vol3 > 0.0, (2.0 * win_oi3) / win_vol3, np.nan)
    th3[: max(0, w3 - 1)] = np.nan

    win_m_chg = _trailing_sum_2d(chg_sum_m, w3)
    win_m_vol = _trailing_sum_2d(vol_m, w3)
    win_appear = _trailing_sum_2d(on_any_m, w3)
    ratio3 = np.where(win_m_vol > 0.0, win_m_chg / np.maximum(win_m_vol, 1e-12), -1.0)
    s3 = (
        (tot_ls_m > 0.0)
        & (win_appear >= int(crowd3_min_appearances))
        & (win_m_vol > 0.0)
        & np.isfinite(th3[:, None])
        & (ratio3 >= th3[:, None])
    )
    if w3 > 1:
        s3[: w3 - 1, :] = False
    denom3 = np.sum(np.where(s3, tot_ls_m, 0.0), axis=1)
    num3 = np.sum(np.where(s3, net_m, 0.0), axis=1)
    out["mr_crowd3"] = np.where(denom3 > 0.0, num3 / np.maximum(denom3, 1e-12), np.nan)

    # ------------------------------------------------------------------
    # 4. 一致性指标: 多空前 N 席位阵营内部相关性、方向斜率与合力净值
    # ------------------------------------------------------------------
    k_members = net_m.shape[1]
    on_ls_int = on_ls_m.astype(np.int32)
    on_ls_csum = np.vstack([np.zeros((1, k_members), dtype=np.int32), np.cumsum(on_ls_int, axis=0)])

    for raw_w in windows:
        w = max(2, int(raw_w))
        c1_l = np.full(m_days, np.nan, dtype=np.float64)
        c1_s = np.full(m_days, np.nan, dtype=np.float64)
        slp_l = np.full(m_days, np.nan, dtype=np.float64)
        slp_s = np.full(m_days, np.nan, dtype=np.float64)
        c3 = np.full(m_days, np.nan, dtype=np.float64)

        if m_days >= w and k_members >= 2 * camp_size:
            tau_c = np.arange(w, dtype=np.float64) - 0.5 * float(w - 1)
            tau_ss = float(np.dot(tau_c, tau_c))
            min_fallback_cnt = max(2, int(math.ceil(0.80 * float(w))))

            for t in range(w - 1, m_days):
                win_cnt = on_ls_csum[t + 1, :] - on_ls_csum[t + 1 - w, :]
                elig = np.flatnonzero(win_cnt == w)
                if elig.size < 2 * camp_size:
                    elig = np.flatnonzero(on_ls_m[t, :] & (win_cnt >= min_fallback_cnt))
                if elig.size < 2 * camp_size:
                    continue

                # 按当日净头寸升序稳定排序（相同净头寸按索引固定顺序保证确定性）
                order = np.argsort(net_m[t, elig], kind="mergesort")
                sorted_elig = elig[order]
                short_camp = sorted_elig[:camp_size]
                long_camp = sorted_elig[-camp_size:]

                w_slice = slice(t + 1 - w, t + 1)
                cl, sl = _camp_corr_and_slope(net_m[w_slice, :][:, long_camp], tau_c, tau_ss)
                cs_v, ss_v = _camp_corr_and_slope(net_m[w_slice, :][:, short_camp], tau_c, tau_ss)
                c1_l[t] = cl
                c1_s[t] = cs_v
                slp_l[t] = sl
                slp_s[t] = ss_v
                if (
                    math.isfinite(cl)
                    and math.isfinite(cs_v)
                    and math.isfinite(sl)
                    and math.isfinite(ss_v)
                ):
                    pwr_l = max(cl, 0.0) * max(sl, 0.0)
                    pwr_s = max(cs_v, 0.0) * max(-ss_v, 0.0)
                    c3[t] = pwr_l - pwr_s

        out[f"mr_c1_long_{w}"] = c1_l
        out[f"mr_c1_short_{w}"] = c1_s
        out[f"mr_slope_long_{w}"] = slp_l
        out[f"mr_slope_short_{w}"] = slp_s
        out[f"mr_c3_{w}"] = c3

    return out


def compute_member_crowd_consist_from_frames(
    daily_df: pl.DataFrame,
    member_df: pl.DataFrame,
    *,
    windows: Sequence[int] = MEMBER_CONSIST_WINDOWS,
    camp_size: int = MEMBER_CAMP_SIZE,
    crowd3_window: int = 4,
    crowd3_min_appearances: int = 2,
    top_n: int = 20,
) -> pl.DataFrame:
    """从主力日线表与席位排名原始表严格因果计算拥挤度与一致性特征长表。"""
    req_daily = {"trading_date", "symbol", "contract", "volume", "open_interest"}
    missing_d = req_daily - set(daily_df.columns)
    if missing_d:
        raise ValueError(f"daily_df 缺少必要列: {sorted(missing_d)}")

    d_df = daily_df
    if "oi_chg" not in d_df.columns:
        d_df = d_df.sort(["symbol", "trading_date"]).with_columns(
            (pl.col("open_interest") - pl.col("open_interest").shift(1).over("symbol")).alias(
                "oi_chg"
            )
        )
    d_df = (
        d_df.select(["trading_date", "symbol", "contract", "volume", "open_interest", "oi_chg"])
        .unique(subset=["symbol", "trading_date"], keep="last")
        .sort(["symbol", "trading_date"])
    )

    m_cols = set(member_df.columns)
    has_rank = "member_rank" in m_cols
    has_chg = "volume_change" in m_cols

    m_clean = member_df.filter(pl.col("rank_by").is_in(["volume", "long", "short"]))
    if has_rank:
        m_clean = m_clean.filter(pl.col("member_rank") <= int(top_n))

    pairs = d_df.select(["trading_date", "symbol", pl.col("contract").alias("order_book_id")])
    m_joined = m_clean.join(pairs, on=["trading_date", "order_book_id"], how="inner")

    sort_cols = ["trading_date", "order_book_id", "rank_by"]
    if has_rank:
        sort_cols.append("member_rank")
    sort_cols.append("volume")
    m_joined = m_joined.sort(sort_cols).unique(
        subset=["trading_date", "order_book_id", "rank_by", "member_name"],
        keep="last",
        maintain_order=True,
    )

    if not has_chg:
        m_joined = m_joined.with_columns(pl.lit(0.0, dtype=pl.Float64).alias("volume_change"))

    out_cols = [
        "trading_date",
        "symbol",
        *CROWDING_FIELDS,
        *consistency_fields_for_windows(windows),
    ]
    m_by_sym = m_joined.partition_by("symbol", as_dict=True, maintain_order=True)
    d_by_sym = d_df.partition_by("symbol", as_dict=True, maintain_order=True)

    result_frames: list[pl.DataFrame] = []
    for sym_key, sym_daily in d_by_sym.items():
        sym = sym_key[0] if isinstance(sym_key, tuple) else sym_key
        dates_list = sym_daily["trading_date"].to_list()
        m_days = len(dates_list)
        if m_days == 0:
            continue

        sym_member = m_by_sym.get(sym_key)
        if sym_member is None or sym_member.is_empty():
            empty_dict: dict[str, object] = {"trading_date": dates_list, "symbol": [sym] * m_days}
            for col in out_cols[2:]:
                empty_dict[col] = np.full(m_days, np.nan, dtype=np.float64)
            result_frames.append(pl.DataFrame(empty_dict))
            continue

        date_to_idx = {d: i for i, d in enumerate(dates_list)}
        members = sorted(sym_member["member_name"].drop_nulls().unique().to_list())
        k_members = len(members)
        if k_members == 0:
            continue
        mem_to_idx = {name: idx for idx, name in enumerate(members)}

        vol_m = np.zeros((m_days, k_members), dtype=np.float64)
        long_m = np.zeros((m_days, k_members), dtype=np.float64)
        short_m = np.zeros((m_days, k_members), dtype=np.float64)
        dlong_m = np.zeros((m_days, k_members), dtype=np.float64)
        dshort_m = np.zeros((m_days, k_members), dtype=np.float64)

        t_arr = np.fromiter(
            (date_to_idx.get(d, -1) for d in sym_member["trading_date"].to_list()),
            dtype=np.int64,
        )
        j_arr = np.fromiter(
            (mem_to_idx.get(m, -1) for m in sym_member["member_name"].to_list()),
            dtype=np.int64,
        )
        rb_arr = np.asarray(sym_member["rank_by"].to_list(), dtype=object)
        val_arr = np.nan_to_num(
            sym_member["volume"].to_numpy().astype(np.float64, copy=False), nan=0.0
        )
        chg_arr = np.abs(
            np.nan_to_num(
                sym_member["volume_change"].to_numpy().astype(np.float64, copy=False), nan=0.0
            )
        )

        valid_rc = (t_arr >= 0) & (j_arr >= 0)
        if np.any(valid_rc):
            tv = t_arr[valid_rc]
            jv = j_arr[valid_rc]
            rbv = rb_arr[valid_rc]
            vv = val_arr[valid_rc]
            cv = chg_arr[valid_rc]

            is_v = rbv == "volume"
            is_l = rbv == "long"
            is_s = rbv == "short"
            if np.any(is_v):
                vol_m[tv[is_v], jv[is_v]] = vv[is_v]
            if np.any(is_l):
                long_m[tv[is_l], jv[is_l]] = vv[is_l]
                dlong_m[tv[is_l], jv[is_l]] = cv[is_l]
            if np.any(is_s):
                short_m[tv[is_s], jv[is_s]] = vv[is_s]
                dshort_m[tv[is_s], jv[is_s]] = cv[is_s]

        mkt_vol = sym_daily["volume"].to_numpy().astype(np.float64, copy=False)
        mkt_oi = sym_daily["open_interest"].to_numpy().astype(np.float64, copy=False)
        abs_oi_chg = np.abs(
            np.nan_to_num(sym_daily["oi_chg"].to_numpy().astype(np.float64, copy=False), nan=0.0)
        )

        feats = _compute_symbol_member_signals(
            m_days=m_days,
            mkt_vol=mkt_vol,
            mkt_oi=mkt_oi,
            abs_oi_chg=abs_oi_chg,
            vol_m=vol_m,
            long_m=long_m,
            short_m=short_m,
            dlong_m=dlong_m,
            dshort_m=dshort_m,
            windows=windows,
            camp_size=camp_size,
            crowd3_window=crowd3_window,
            crowd3_min_appearances=crowd3_min_appearances,
        )
        sym_out: dict[str, object] = {"trading_date": dates_list, "symbol": [sym] * m_days}
        for col in out_cols[2:]:
            sym_out[col] = feats[col]
        result_frames.append(pl.DataFrame(sym_out))

    if not result_frames:
        return pl.DataFrame(
            {
                "trading_date": pl.Series([], dtype=pl.Date),
                "symbol": pl.Series([], dtype=pl.String),
                **{c: pl.Series([], dtype=pl.Float64) for c in out_cols[2:]},
            }
        )
    return (
        pl.concat(result_frames, how="vertical").select(out_cols).sort(["symbol", "trading_date"])
    )


def build_member_crowd_consist_pack(
    output_dir: Path,
    *,
    raw_dir: Path = Path("exports"),
    panel_dir: Path = Path("data/derived/futures/v2"),
    pack_id: str = "member_crowd_consist",
    version: str = "v1",
    lag_days: int = 0,
    windows: Sequence[int] = MEMBER_CONSIST_WINDOWS,
    camp_size: int = MEMBER_CAMP_SIZE,
    start_date: date | None = None,
    end_date: date | None = None,
) -> ExtensionPackMeta:
    """从原始 `member_rank` 与期货派生主面板离线构建 `member_crowd_consist` 扩展包。"""
    panel_parquet = Path(panel_dir) / "panel_daily.parquet"
    if not panel_parquet.exists():
        raise FileNotFoundError(f"期货面板文件不存在: {panel_parquet}")

    avail_cols = set(pl.read_parquet_schema(panel_parquet).keys())
    read_cols = ["trading_date", "symbol", "contract", "volume", "open_interest"]
    if "oi_chg" in avail_cols:
        read_cols.append("oi_chg")
    daily_df = pl.read_parquet(panel_parquet, columns=read_cols)
    if start_date is not None:
        daily_df = daily_df.filter(pl.col("trading_date") >= start_date)
    if end_date is not None:
        daily_df = daily_df.filter(pl.col("trading_date") <= end_date)

    d_min = daily_df["trading_date"].min()
    d_max = daily_df["trading_date"].max()
    pairs = daily_df.select(["trading_date", pl.col("contract").alias("order_book_id")]).unique()

    member_lf = scan_dataset(
        Path(raw_dir),
        "member_rank",
        [
            "trading_date",
            "order_book_id",
            "rank_by",
            "member_name",
            "member_rank",
            "volume",
            "volume_change",
        ],
    ).filter(pl.col("rank_by").is_in(["volume", "long", "short"]) & (pl.col("member_rank") <= 20))
    if d_min is not None and d_max is not None:
        member_lf = member_lf.filter(pl.col("trading_date").is_between(d_min, d_max))
    member_df = member_lf.join(
        pairs.lazy(), on=["trading_date", "order_book_id"], how="inner"
    ).collect()

    feat_df = compute_member_crowd_consist_from_frames(
        daily_df,
        member_df,
        windows=windows,
        camp_size=camp_size,
    )
    feature_cols = tuple(c for c in feat_df.columns if c not in ("trading_date", "symbol"))
    meta = ExtensionPackMeta(
        pack_id=pack_id,
        market="futures",
        version=version,
        kind="daily_features",
        fields=feature_cols,
        lag_days=int(lag_days),
        asof_rule="T_close",
        description=(
            f"期货会员持仓拥挤度 (Crowd 1/2/3) 与多空阵营一致性 (N={camp_size}, "
            f"T={list(windows)}) 扩展特征包（主力合约口径）"
        ),
    )
    return save_extension_pack(Path(output_dir), meta, feat_df)


__all__ = [
    "ALL_MEMBER_SIGNAL_FIELDS",
    "CONSISTENCY_FIELDS",
    "CROWDING_FIELDS",
    "MEMBER_CAMP_SIZE",
    "MEMBER_CONSIST_WINDOWS",
    "MEMBER_SIGNAL_DESCRIPTIONS",
    "build_member_crowd_consist_pack",
    "compute_member_crowd_consist_from_frames",
    "consistency_fields_for_windows",
]
