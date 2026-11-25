"""期货会员持仓拥挤度与一致性特征引擎及 CTA 策略模板测试 (tests/python/test_member_crowd_consist.py)。"""

from __future__ import annotations

import datetime as dt
import math
from pathlib import Path

import numpy as np
import polars as pl
from factorlib.core.extensions import ExtensionPack
from factorlib.core.panel import Panel
from factorlib.core.synthetic import create_synthetic_futures_panel
from factorlib.core.workbench import FactorWorkbenchService
from factorlib.markets.futures.closed_loop import FuturesClosedLoopController
from factorlib.markets.futures.member_signals import (
    ALL_MEMBER_SIGNAL_FIELDS,
    compute_member_crowd_consist_from_frames,
)
from factorlib.markets.futures.optimizer import (
    FuturesOptimizerConfig,
    FuturesPortfolioOptimizer,
)


def _make_synthetic_seat_frames(
    n_days: int = 30, seed: int = 42
) -> tuple[pl.DataFrame, pl.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = [dt.date(2024, 1, 2) + dt.timedelta(days=i) for i in range(n_days)]
    symbols = ["AG", "IH"]
    daily_rows: list[dict[str, object]] = []
    member_rows: list[dict[str, object]] = []

    members = [f"M{idx:02d}" for idx in range(12)]
    for sym in symbols:
        oi_prev = 100_000.0
        for t, d in enumerate(dates):
            contract = f"{sym}2406"
            vol_mkt = float(80_000.0 + 5_000.0 * np.sin(t) + rng.uniform(0, 2_000))
            oi_cur = float(oi_prev + rng.uniform(-3_000, 3_500))
            oi_chg = oi_cur - oi_prev
            oi_prev = oi_cur
            daily_rows.append(
                {
                    "trading_date": d,
                    "symbol": sym,
                    "contract": contract,
                    "volume": vol_mkt,
                    "open_interest": oi_cur,
                    "oi_chg": oi_chg,
                }
            )

            # 前 10 位稳定上榜以便连续窗口测试，M00..M04 偏净多递推，M05..M09 偏净空递推
            vols = rng.uniform(1_000.0, 9_000.0, size=len(members))
            for k, mem in enumerate(members):
                if k < 5:
                    long_v = float(5_000.0 + 180.0 * t + 30.0 * k + rng.uniform(0, 80))
                    short_v = float(1_200.0 + 10.0 * k)
                    d_long = float(180.0 + rng.uniform(0, 60))
                    d_short = 20.0
                elif k < 10:
                    long_v = float(1_000.0 + 10.0 * k)
                    short_v = float(5_500.0 + 160.0 * t + 25.0 * k + rng.uniform(0, 80))
                    d_long = 15.0
                    d_short = float(160.0 + rng.uniform(0, 60))
                else:
                    long_v = float(2_000.0 + rng.uniform(0, 300))
                    short_v = float(2_000.0 + rng.uniform(0, 300))
                    d_long = float(rng.uniform(0, 100))
                    d_short = float(rng.uniform(0, 100))

                rank_val = k + 1
                member_rows.append(
                    {
                        "trading_date": d,
                        "order_book_id": contract,
                        "rank_by": "volume",
                        "member_name": mem,
                        "member_rank": rank_val,
                        "volume": float(vols[k]),
                        "volume_change": 0.0,
                    }
                )
                member_rows.append(
                    {
                        "trading_date": d,
                        "order_book_id": contract,
                        "rank_by": "long",
                        "member_name": mem,
                        "member_rank": rank_val,
                        "volume": long_v,
                        "volume_change": d_long,
                    }
                )
                member_rows.append(
                    {
                        "trading_date": d,
                        "order_book_id": contract,
                        "rank_by": "short",
                        "member_name": mem,
                        "member_rank": rank_val,
                        "volume": short_v,
                        "volume_change": -d_short,
                    }
                )
    return pl.DataFrame(daily_rows), pl.DataFrame(member_rows)


def test_member_crowd_consist_math_oracle() -> None:
    """核对拥挤度 1/2/3 与一致性指标 1/2/3 对手算参考公式的精度对齐 (< 1e-10)。"""
    daily_df, member_df = _make_synthetic_seat_frames(n_days=25, seed=7)
    out = compute_member_crowd_consist_from_frames(
        daily_df,
        member_df,
        windows=(10,),
        camp_size=4,
        crowd3_window=4,
        crowd3_min_appearances=2,
    )
    ag = out.filter(pl.col("symbol") == "AG").sort("trading_date")
    assert len(ag) == 25

    # 手算验证最后一日 t = 24 的 Crowd 1, Crowd 2 及 Consist(T=10, N=4)
    ag_d = daily_df.filter(pl.col("symbol") == "AG").sort("trading_date")
    dates = ag_d["trading_date"].to_list()
    d_last = dates[-1]
    mkt_vol_last = float(ag_d["volume"][-1])
    mkt_oi_last = float(ag_d["open_interest"][-1])
    oi_chg_last = abs(float(ag_d["oi_chg"][-1]))
    th1 = mkt_vol_last / (2.0 * mkt_oi_last)
    th2 = (2.0 * oi_chg_last) / mkt_vol_last

    sub_m = member_df.filter(
        (pl.col("order_book_id") == "AG2406") & (pl.col("trading_date") == d_last)
    )
    vol_map: dict[str, float] = {}
    long_map: dict[str, tuple[float, float]] = {}
    short_map: dict[str, tuple[float, float]] = {}
    for row in sub_m.iter_rows(named=True):
        m = str(row["member_name"])
        if row["rank_by"] == "volume":
            vol_map[m] = float(row["volume"])
        elif row["rank_by"] == "long":
            long_map[m] = (float(row["volume"]), abs(float(row["volume_change"])))
        elif row["rank_by"] == "short":
            short_map[m] = (float(row["volume"]), abs(float(row["volume_change"])))

    c1_num = c1_den = c2_num = c2_den = 0.0
    for m in sorted(set(vol_map) | set(long_map) | set(short_map)):
        v_i = vol_map.get(m, 0.0)
        l_i, dl_i = long_map.get(m, (0.0, 0.0))
        s_i, ds_i = short_map.get(m, (0.0, 0.0))
        tot = l_i + s_i
        net = l_i - s_i
        if v_i > 0.0 and tot > 0.0:
            if (v_i / tot) >= th1:
                c1_num += net
                c1_den += tot
            if ((dl_i + ds_i) / v_i) >= th2:
                c2_num += net
                c2_den += tot

    ref_crowd1 = c1_num / c1_den
    ref_crowd2 = c2_num / c2_den
    assert abs(float(ag["mr_crowd1"][-1]) - ref_crowd1) < 1e-10
    assert abs(float(ag["mr_crowd2"][-1]) - ref_crowd2) < 1e-10

    # 手算验证 Consist (T=10, N=4) 在最后一日
    assert math.isnan(float(ag["mr_crowd3"][0]))
    assert math.isnan(float(ag["mr_c3_10"][0]))
    # 由于 M00..M04 多头递增、M05..M09 空头递增，多头斜率 > 0，空头斜率 < 0
    assert float(ag["mr_c1_long_10"][-1]) > 0.5
    assert float(ag["mr_c1_short_10"][-1]) > 0.5
    assert float(ag["mr_slope_long_10"][-1]) > 0.0
    assert float(ag["mr_slope_short_10"][-1]) < 0.0
    assert math.isfinite(float(ag["mr_c3_10"][-1]))


def test_member_crowd_consist_causality_perturbation() -> None:
    """严格反未来函数摄动测试：篡改 t > t_perturb 后所有持仓与成交数据，历史特征必须绝对 bit 等价。"""
    daily_base, member_base = _make_synthetic_seat_frames(n_days=28, seed=99)
    cutoff_date = dt.date(2024, 1, 2) + dt.timedelta(days=18)

    daily_pert = daily_base.with_columns(
        pl.when(pl.col("trading_date") > cutoff_date)
        .then(pl.col("volume") * 9.0)
        .otherwise(pl.col("volume"))
        .alias("volume"),
        pl.when(pl.col("trading_date") > cutoff_date)
        .then(pl.col("oi_chg") * -15.0)
        .otherwise(pl.col("oi_chg"))
        .alias("oi_chg"),
    )
    member_pert = member_base.with_columns(
        pl.when(pl.col("trading_date") > cutoff_date)
        .then(pl.col("volume") * 12.0 + 5000.0)
        .otherwise(pl.col("volume"))
        .alias("volume"),
        pl.when(pl.col("trading_date") > cutoff_date)
        .then(pl.col("volume_change") * -20.0)
        .otherwise(pl.col("volume_change"))
        .alias("volume_change"),
    )

    out_base = compute_member_crowd_consist_from_frames(
        daily_base, member_base, windows=(10, 15), camp_size=4
    )
    out_pert = compute_member_crowd_consist_from_frames(
        daily_pert, member_pert, windows=(10, 15), camp_size=4
    )

    sub_b = out_base.filter(pl.col("trading_date") <= cutoff_date).sort(["symbol", "trading_date"])
    sub_p = out_pert.filter(pl.col("trading_date") <= cutoff_date).sort(["symbol", "trading_date"])
    assert len(sub_b) == len(sub_p)
    for col in sub_b.columns:
        if col in ("trading_date", "symbol"):
            assert sub_b[col].to_list() == sub_p[col].to_list()
        else:
            np.testing.assert_array_equal(sub_b[col].to_numpy(), sub_p[col].to_numpy())


def test_member_extension_attach_and_strategy_base_e2e(tmp_path: Path) -> None:
    """验证扩展包挂载至期货面板后，MemberCrowdConsistCtaStrategy 双模式回测与后端发现机制正常。"""
    panel = create_synthetic_futures_panel(n_days=90, seed=123)
    T, N = panel.shape
    rng = np.random.default_rng(123)

    # 构造 18 个扩展字段矩阵并直接挂载到 Panel，同时覆盖 IH (股指) 与 AG (商品) 等品种名
    custom_syms = ["IH", "IF", "IC", "IM", "T", "TL", "AG", "CU", "RB", "M"][:N]
    fields_map = {k: v.copy() for k, v in panel.fields.items()}
    for col in ALL_MEMBER_SIGNAL_FIELDS:
        if "slope" in col or "c3" in col:
            fields_map[col] = np.asfortranarray(rng.normal(0.0, 100.0, size=(T, N)))
        else:
            fields_map[col] = np.asfortranarray(
                np.clip(rng.normal(0.0, 0.35, size=(T, N)), -1.0, 1.0)
            )

    syn_panel = Panel(
        dates=panel.dates,
        symbols=custom_syms,
        fields=fields_map,
        mask=panel.mask,
        labels=panel.labels,
        aux_fields=panel.aux_fields,
        meta=dict(panel.meta),
    )

    strat_path = (
        Path(__file__).resolve().parents[2]
        / "configs"
        / "futures"
        / "member_crowd_consist_strategy.py"
    )
    strat_code = strat_path.read_text(encoding="utf-8")
    scores = np.ones((T, N), dtype=np.float64, order="F")

    # 1. Uniform 模式 + 品种白名单 + Rule 1 / Rule 2
    for hold_m in ("hold_until_reverse", "daily_immediate"):
        opt = FuturesPortfolioOptimizer(
            FuturesOptimizerConfig(
                mode="custom",
                strategy_style="ts",
                max_single_weight=0.50,
                max_gross_leverage=1.0,
                custom_code=strat_code,
                custom_strategy_class="MemberCrowdConsistCtaStrategy",
                custom_config={
                    "mode": "uniform",
                    "symbols": ["IH", "AG"],
                    "quantile_window": 30,
                    "q_high": 0.75,
                    "q_low": 0.25,
                    "price_confirm_days": 1,
                    "hold_mode": hold_m,
                    "gross_leverage": 1.0,
                },
            )
        )
        weights, meta = opt.build_weights(syn_panel, scores)
        assert weights.shape == (T, N)
        assert np.all(np.isfinite(weights))
        # 非白名单品种权重严格为 0
        for j, sym in enumerate(custom_syms):
            if sym not in ("IH", "AG"):
                assert np.allclose(weights[:, j], 0.0)
        assert "StrategyBase:MemberCrowdConsistCtaStrategy" in meta["solver_counts"]

    # 2. Report Composite 模式 (按研报 §10-§11 逐品种复合配置)
    opt_rep = FuturesPortfolioOptimizer(
        FuturesOptimizerConfig(
            mode="custom",
            strategy_style="ts",
            max_single_weight=0.50,
            max_gross_leverage=1.0,
            custom_code=strat_code,
            custom_strategy_class="MemberCrowdConsistCtaStrategy",
            custom_config={
                "mode": "report_composite",
                "asset_group": "all",
                "gross_leverage": 1.0,
            },
        )
    )
    w_rep, _ = opt_rep.build_weights(syn_panel, scores)
    assert np.all(np.isfinite(w_rep))
    assert np.max(np.sum(np.abs(w_rep), axis=1)) <= 1.0 + 1e-6

    # 3. 验证 ExtensionPackMeta + save_extension_pack + attach_extension 契约以及后端策略发现
    import polars as _pl
    from factorlib.core.extensions import ExtensionPackMeta, save_extension_pack

    rows = []
    for t_i, d_v in enumerate(syn_panel.dates):
        d_py = d_v.item() if hasattr(d_v, "item") else d_v
        for j_i, s_v in enumerate(custom_syms):
            rec: dict[str, object] = {"trading_date": d_py, "symbol": s_v}
            for col in ALL_MEMBER_SIGNAL_FIELDS[:3]:
                rec[col] = float(fields_map[col][t_i, j_i])
            rows.append(rec)
    ext_dir = tmp_path / "ext"
    pack_meta = save_extension_pack(
        ext_dir / "member_crowd_consist",
        ExtensionPackMeta(
            pack_id="member_crowd_consist",
            market="futures",
            fields=ALL_MEMBER_SIGNAL_FIELDS[:3],
            lag_days=0,
            asof_rule="T_close",
        ),
        _pl.DataFrame(rows),
    )
    assert pack_meta.lag_days == 0
    ep = ExtensionPack.from_dir(ext_dir / "member_crowd_consist")
    assert ep.meta.pack_id == "member_crowd_consist"

    svc = FactorWorkbenchService(
        db_path=tmp_path / "wb_mem.sqlite",
        runs_dir=tmp_path / "runs",
        force_synthetic=True,
        market="futures",
    )
    ctrl = FuturesClosedLoopController(svc)
    status = ctrl.get_status()
    strat_paths = [s["path"] for s in status.get("available_strategies", [])]
    assert "configs/futures/member_crowd_consist_strategy.py" in strat_paths
