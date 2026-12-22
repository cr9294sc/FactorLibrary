"""探针 4 校验：用 000905.SH 日期对齐的收盘-收盘收益重算超额，并检查回测内置 benchmark_returns 对齐。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]


def main(names: list[str]) -> None:
    bm = pl.read_csv(ROOT / "data/raw/stocks/barra/benchmark_000905_SH.csv").with_columns(
        pl.col("trade_date").cast(pl.Utf8)
    )
    bm = bm.with_columns(
        (
            pl.col("trade_date").str.slice(0, 4)
            + "-"
            + pl.col("trade_date").str.slice(4, 2)
            + "-"
            + pl.col("trade_date").str.slice(6, 2)
        ).alias("trading_date"),
        (pl.col("close") / pl.col("close").shift(1) - 1).alias("bm_c2c"),
    ).select("trading_date", "bm_c2c")
    for n in names:
        d = pl.read_csv(ROOT / f"runs/probes/p4_{n}/daily_equity.csv").join(
            bm, on="trading_date", how="left"
        )
        r, b = d["returns"].to_numpy(), d["bm_c2c"].to_numpy()
        ok = np.isfinite(b)
        print(f"\n[{n}] 日期对齐 corr(r, CSI500_c2c) = {np.corrcoef(r[ok], b[ok])[0, 1]:.3f}")
        for k in (-1, 1):
            rr, bb = (r[1:], b[:-1]) if k == 1 else (r[:-1], b[1:])
            m = np.isfinite(bb)
            print(f"   lag{k:+d} corr = {np.corrcoef(rr[m], bb[m])[0, 1]:.3f}")
        ex = (r - b)[ok]
        yr = d["trading_date"].str.slice(0, 4).to_numpy()[ok]
        print(
            f"   真实超额: 年化(均值×252)={ex.mean() * 252:.3f} TE={ex.std() * 252**0.5:.3f} "
            f"IR={ex.mean() / ex.std() * 252**0.5:.2f}"
        )
        for y in ("2023", "2024"):
            e = ex[yr == y]
            print(
                f"   {y}: 超额={e.mean() * 252:.3f} IR={e.mean() / e.std() * 252**0.5:.2f} "
                f"组合={np.prod(1 + r[ok][yr == y]) - 1:.3f} 基准={np.prod(1 + b[ok][yr == y]) - 1:.3f}"
            )


if __name__ == "__main__":
    main(sys.argv[1:] or ["barra_qp_flat", "barra_qp_asymmetric"])
