"""探针 4 汇总：读取 runs/probes/p4_*/daily_equity.csv，输出毛/净/超额/换手/成本对照。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    rows = []
    for d in sorted((ROOT / "runs/probes").glob("p4_*")):
        f = d / "daily_equity.csv"
        if not f.exists():
            continue
        df = pl.read_csv(f)
        n = df.height
        eq0 = df["equity"][0]
        r = df["returns"].to_numpy()
        ex = df["excess_returns"].to_numpy()
        bm = df["benchmark_returns"].to_numpy()
        cost = (df["fee"] + df["slippage"] + df["tax"]).to_numpy() / eq0
        gross = df["gross_pnl"].to_numpy() / eq0
        k = 252 / n
        rows.append(
            {
                "run": d.name.removeprefix("p4_"),
                "ann_net": (np.prod(1 + r)) ** k - 1,
                "ann_bench": (np.prod(1 + bm)) ** k - 1,
                "ann_excess_sum": ex.mean() * 252,
                "IR_excess": ex.mean() / ex.std() * np.sqrt(252),
                "ann_gross_pnl": gross.sum() * k,
                "ann_cost": cost.sum() * k,
                "daily_turnover": df["turnover"].mean(),
                "blocked_limit_days_avg": df["blocked_limit"].mean(),
            }
        )
    out = pl.DataFrame(rows)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_float_precision(4)
    print(out)


if __name__ == "__main__":
    main()
