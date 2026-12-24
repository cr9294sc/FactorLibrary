"""链式未来多期标签构建 (etl/labels.py)。

**标签仅用于训练与评估, 严禁作为 DSL 特征**, 因此写入独立的 ``labels.parquet``,
不进入 ``panel_daily.parquet``。

时空约定 (Q7): T 日 15:00 收盘后生成信号, **在 T+1 开盘 30 分钟 VWAP 建仓**, 持有 h 日,
在 T+1+h 日同窗口 VWAP 平仓。

支持双执行时钟并行生成标签:
- 主别名 ``r_exec_next``, ``y_{h}``: 使用面板默认时钟 ``exec_vwap`` / ``exec_vwap_old``;
- 统一日盘时钟 ``r_exec_next_day``, ``y_day_{h}``: 若存在 ``exec_vwap_day_open`` / ``exec_vwap_old_day_open``;
- 交易日首开盘时钟 ``r_exec_next_session``, ``y_session_{h}``: 若存在 ``exec_vwap_session_open`` / ``exec_vwap_old_session_open``。

按重构架构 M1.3：
- 保留换月链式单步执行收益 ``r_{d->d+1} = exec_vwap_old[d+1] / exec_vwap[d] - 1`` 的 Polars 稠密网格计算；
- ``r_exec_next`` 平移与 h 期复合标签计算统一下沉至 Rust 内核 ``factorlib_core.compound_forward_labels``。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import factorlib_core
import numpy as np
import polars as pl

from .calendar import dense_grid


def _compute_clock_labels(
    panel: pl.DataFrame,
    cal: pl.DataFrame,
    h_list: list[int],
    *,
    exec_col: str,
    exec_old_col: str,
    suffix: str,
) -> dict[str, pl.Series]:
    """针对指定执行时钟列计算严格防前视的多期复合收益标签。"""
    grid = (
        dense_grid(panel.select(["symbol", "date_idx"]), cal)
        .join(
            panel.select(["symbol", "date_idx", exec_col, exec_old_col]),
            on=["symbol", "date_idx"],
            how="left",
        )
        .sort(["symbol", "date_idx"])
    )

    # r_{d->d+1}: 分子取下一交易日行的 exec_vwap_old (即 c_d 在 d+1 日的价格)
    grid = grid.with_columns(
        _old_next=pl.col(exec_old_col).shift(-1).over("symbol"),
    ).with_columns(
        _r_step=pl.when((pl.col(exec_col) > 0) & (pl.col("_old_next") > 0))
        .then(pl.col("_old_next") / pl.col(exec_col) - 1.0)
        .otherwise(None)
    )

    min_idx = int(cast(int, grid["date_idx"].min()))
    max_idx = int(cast(int, grid["date_idx"].max()))
    t_span = max_idx - min_idx + 1
    unique_syms = sorted(grid["symbol"].unique().to_list())
    n_syms = len(unique_syms)
    sym_map = {s: idx for idx, s in enumerate(unique_syms)}

    g_r = (grid["date_idx"].to_numpy() - min_idx).astype(np.int64)
    g_c = grid["symbol"].replace_strict(sym_map).to_numpy().astype(np.int64)
    step_mat = np.full((t_span, n_syms), np.nan, dtype=np.float64, order="F")
    step_mat[g_r, g_c] = grid["_r_step"].cast(pl.Float64).to_numpy()

    rust_labels = factorlib_core.compound_forward_labels(step_mat, h_list)

    p_base = panel.select(["symbol", "date_idx"])
    p_r = (p_base["date_idx"].to_numpy() - min_idx).astype(np.int64)
    p_c = p_base["symbol"].replace_strict(sym_map).to_numpy().astype(np.int64)

    r_name = f"r_exec_next{suffix}"
    out: dict[str, pl.Series] = {
        r_name: pl.Series(r_name, np.asarray(rust_labels["r_exec_next"])[p_r, p_c])
    }
    for h in h_list:
        src_key = f"y_{h}"
        dst_key = f"y{suffix}_{h}" if suffix else src_key
        out[dst_key] = pl.Series(dst_key, np.asarray(rust_labels[src_key])[p_r, p_c])
    return out


def build_labels(
    panel: pl.DataFrame,
    cal: pl.DataFrame,
    horizons: Sequence[int],
) -> pl.DataFrame:
    """返回 ``trading_date, symbol, r_exec_next, y_{h}...``（含双执行时钟标签）。

    ``panel`` 需含 ``symbol, trading_date, date_idx, exec_vwap, exec_vwap_old``;
    若同时包含 ``exec_vwap_day_open`` / ``exec_vwap_session_open`` 及对应的 ``_old`` 列,
    将同步生成 ``r_exec_next_day, y_day_{h}`` 与 ``r_exec_next_session, y_session_{h}``。
    在品种稠密交易日网格上计算, 使得 T+k 严格对应第 k 个交易日而非第 k 行。
    """
    h_list = [int(h) for h in horizons]
    has_day = "exec_vwap_day_open" in panel.columns and "exec_vwap_old_day_open" in panel.columns
    has_session = (
        "exec_vwap_session_open" in panel.columns and "exec_vwap_old_session_open" in panel.columns
    )

    if panel.is_empty():
        schema: dict[str, Any] = {
            "trading_date": panel.schema.get("trading_date", pl.Date),
            "symbol": pl.String,
            "r_exec_next": pl.Float64,
        }
        for h in h_list:
            schema[f"y_{h}"] = pl.Float64
        if has_day:
            schema["r_exec_next_day"] = pl.Float64
            for h in h_list:
                schema[f"y_day_{h}"] = pl.Float64
        if has_session:
            schema["r_exec_next_session"] = pl.Float64
            for h in h_list:
                schema[f"y_session_{h}"] = pl.Float64
        return pl.DataFrame(schema=schema)

    p_base = panel.select(["trading_date", "symbol"])
    cols: dict[str, pl.Series] = {
        "trading_date": p_base["trading_date"],
        "symbol": p_base["symbol"],
    }
    cols.update(
        _compute_clock_labels(
            panel,
            cal,
            h_list,
            exec_col="exec_vwap",
            exec_old_col="exec_vwap_old",
            suffix="",
        )
    )
    if has_day:
        cols.update(
            _compute_clock_labels(
                panel,
                cal,
                h_list,
                exec_col="exec_vwap_day_open",
                exec_old_col="exec_vwap_old_day_open",
                suffix="_day",
            )
        )
    if has_session:
        cols.update(
            _compute_clock_labels(
                panel,
                cal,
                h_list,
                exec_col="exec_vwap_session_open",
                exec_old_col="exec_vwap_old_session_open",
                suffix="_session",
            )
        )

    return pl.DataFrame(cols).sort(["trading_date", "symbol"])
