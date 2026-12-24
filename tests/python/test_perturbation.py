"""未来数据扰动测试 (tests/python/test_perturbation.py)。

按技术白皮书 14.1 节规范:
- 针对期货标准研究面板 ETL 管道执行未来数据扰动验收测试 (Perturbation Test);
- 随机或显著篡改 T_0 日之后的所有原始行情与特征数据;
- 重新运行全量 ETL 计算, 严格断言在 T <= T_0 时刻的所有面板特征逐比特 (Bit-for-Bit) 完全一致,
  绝对杜绝未来函数 (Look-Ahead Bias) 与因果漂移;
- 同时断言 T > T_0 的特征发生显著变化 (证明扰动非空且实际生效),
  以及 T_0 处的未来预测标签 (y_1) 因前向持有跨入 T > T_0 而发生变化 (因果隔离验证)。
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from factorlib.core.panel import Panel
from factorlib.markets.futures.config import (
    DataConfig,
    DominantConfig,
    UniverseConfig,
    load_data_config,
    load_universe_config,
)
from factorlib.markets.futures.etl.build import build_panel


def _generate_synthetic_raw(
    raw_dir: Path,
    dates: list[date],
    perturb_from: date | None = None,
) -> None:
    """生成包含主力合约换月、日线量价、分钟高频、期限结构、仓单与会员龙虎榜的自包含微型原始数据集。

    若指定 ``perturb_from``, 则在 ``trading_date > perturb_from`` 的记录上注入扰动。
    """
    raw_dir.mkdir(parents=True, exist_ok=True)

    # 1. calendar
    cal = pl.DataFrame({"trading_date": dates})
    (raw_dir / "calendar").mkdir(parents=True, exist_ok=True)
    cal.write_parquet(raw_dir / "calendar" / "calendar.parquet")

    # 2. instruments_info (RB 涉及 RB2405 与 RB2410 两个合约; CU 为单合约 CU2405)
    inst = pl.DataFrame(
        {
            "order_book_id": ["RB2405", "RB2410", "CU2405"],
            "underlying_symbol": ["RB", "RB", "CU"],
            "exchange": ["SHFE", "SHFE", "SHFE"],
            "contract_multiplier": [10.0, 10.0, 5.0],
            "margin_rate": [0.1, 0.1, 0.1],
            "listed_date": ["2023-01-01", "2023-06-01", "2023-01-01"],
            "maturity_date": ["2024-05-15", "2024-10-15", "2024-05-15"],
        }
    )
    (raw_dir / "instruments_info").mkdir(parents=True, exist_ok=True)
    inst.write_parquet(raw_dir / "instruments_info" / "instruments_info.parquet")

    # 3. industry_mapping
    ind = pl.DataFrame(
        {
            "underlying_symbol": ["RB", "CU"],
            "level1_industry": ["Black", "Nonferrous"],
        }
    )
    (raw_dir / "industry_mapping").mkdir(parents=True, exist_ok=True)
    ind.write_parquet(raw_dir / "industry_mapping" / "industry_mapping.parquet")

    # 4. dominant_mapping (RB 在 dates[5] 换月由 RB2405 切换为 RB2410)
    rb_contracts = ["RB2405"] * 5 + ["RB2410"] * 5
    cu_contracts = ["CU2405"] * 10
    dm = pl.DataFrame(
        {
            "date": dates + dates,
            "underlying_symbol": ["RB"] * 10 + ["CU"] * 10,
            "order_book_id": rb_contracts + cu_contracts,
            "rule": [3] * 20,
            "rank": [1] * 20,
        }
    )
    (raw_dir / "dominant_mapping").mkdir(parents=True, exist_ok=True)
    dm.write_parquet(raw_dir / "dominant_mapping" / "dominant_mapping.parquet")

    # 5. bar_1d
    rows_1d = []
    for d in dates:
        is_pert = (perturb_from is not None) and (d > perturb_from)
        price_scale = (1.5 + (d.day - 5) * 0.2) if is_pert else 1.0
        price_offset = 500.0 if is_pert else 0.0
        vol_scale = 3.0 if is_pert else 1.0

        # CU2405
        cu_close = (68200.0 + (d.day - 1) * 20.0) * price_scale + price_offset
        rows_1d.append(
            {
                "order_book_id": "CU2405",
                "trading_date": d,
                "open": cu_close - 50.0,
                "high": cu_close + 100.0,
                "low": cu_close - 100.0,
                "close": cu_close,
                "settlement": cu_close,
                "volume": 50000.0 * vol_scale,
                "total_turnover": 1.7e9 * vol_scale,
                "open_interest": 100000.0,
                "prev_settlement": cu_close - 20.0,
                "limit_up": cu_close * 1.08,
                "limit_down": cu_close * 0.92,
                "is_unilateral": 0,
            }
        )

        # RB2405 (前 6 天交易, 并在 dates[5] 换月日与 RB2410 重叠交易)
        if d <= dates[5]:
            rb5_close = (3820.0 + (d.day - 1) * 10.0) * price_scale + price_offset
            rows_1d.append(
                {
                    "order_book_id": "RB2405",
                    "trading_date": d,
                    "open": rb5_close - 10.0,
                    "high": rb5_close + 20.0,
                    "low": rb5_close - 20.0,
                    "close": rb5_close,
                    "settlement": rb5_close,
                    "volume": 200000.0 * vol_scale,
                    "total_turnover": 7.6e9 * vol_scale,
                    "open_interest": 500000.0,
                    "prev_settlement": rb5_close - 10.0,
                    "limit_up": rb5_close * 1.08,
                    "limit_down": rb5_close * 0.92,
                    "is_unilateral": 0,
                }
            )

        # RB2410 (从 dates[4] 之前就上市交易, 在 dates[5] 成为主力)
        if d >= dates[4]:
            rb10_close = (3720.0 + (d.day - 1) * 10.0) * price_scale + price_offset
            rows_1d.append(
                {
                    "order_book_id": "RB2410",
                    "trading_date": d,
                    "open": rb10_close - 10.0,
                    "high": rb10_close + 20.0,
                    "low": rb10_close - 20.0,
                    "close": rb10_close,
                    "settlement": rb10_close,
                    "volume": 150000.0 * vol_scale,
                    "total_turnover": 5.5e9 * vol_scale,
                    "open_interest": 400000.0,
                    "prev_settlement": rb10_close - 10.0,
                    "limit_up": rb10_close * 1.08,
                    "limit_down": rb10_close * 0.92,
                    "is_unilateral": 0,
                }
            )

    b1d = pl.DataFrame(rows_1d)
    (raw_dir / "bar_1d" / "full").mkdir(parents=True, exist_ok=True)
    b1d.write_parquet(raw_dir / "bar_1d" / "full" / "bar_1d_2024_01.parquet")

    # 6. bar_1m (每个合约每个交易日 2 根早盘分钟线)
    rows_1m = []
    for r in rows_1d:
        d = r["trading_date"]
        dt0 = datetime(d.year, d.month, d.day, 9, 1)
        dt1 = datetime(d.year, d.month, d.day, 9, 2)
        rows_1m.append(
            {
                "order_book_id": r["order_book_id"],
                "trading_date": d,
                "datetime": dt0,
                "open": r["open"],
                "high": r["high"],
                "low": r["low"],
                "close": r["close"],
                "volume": 500.0,
            }
        )
        rows_1m.append(
            {
                "order_book_id": r["order_book_id"],
                "trading_date": d,
                "datetime": dt1,
                "open": r["open"],
                "high": r["high"],
                "low": r["low"],
                "close": r["close"],
                "volume": 500.0,
            }
        )
    b1m = pl.DataFrame(rows_1m)
    (raw_dir / "bar_1m" / "full").mkdir(parents=True, exist_ok=True)
    b1m.write_parquet(raw_dir / "bar_1m" / "full" / "bar_1m_2024_01.parquet")

    # 7. roll_yield
    ry_rows = []
    for d in dates:
        is_pert = (perturb_from is not None) and (d > perturb_from)
        scale = 2.5 if is_pert else 1.0
        ry_rows.append(
            {
                "trading_date": d,
                "underlying_symbol": "RB",
                "roll_type": "main_sub",
                "rule": 3,
                "from_contract": "RB2405" if d < dates[5] else "RB2410",
                "to_contract": "RB2410" if d < dates[5] else "RB2501",
                "roll_yield": 0.02 * scale,
                "annualized_yield_trading": 0.08 * scale,
            }
        )
        ry_rows.append(
            {
                "trading_date": d,
                "underlying_symbol": "RB",
                "roll_type": "near_main",
                "rule": 3,
                "from_contract": "RB2403",
                "to_contract": "RB2405" if d < dates[5] else "RB2410",
                "roll_yield": 0.01 * scale,
                "annualized_yield_trading": 0.04 * scale,
            }
        )
    ry = pl.DataFrame(ry_rows)
    (raw_dir / "roll_yield" / "full").mkdir(parents=True, exist_ok=True)
    ry.write_parquet(raw_dir / "roll_yield" / "full" / "roll_yield_2024_01.parquet")

    # 8. warehouse_stocks
    wh_rows = []
    for d in dates:
        is_pert = (perturb_from is not None) and (d > perturb_from)
        offset = 50000.0 if is_pert else 0.0
        wh_rows.append(
            {"trading_date": d, "underlying_symbol": "RB", "on_warrant": 12000.0 + offset}
        )
        wh_rows.append(
            {"trading_date": d, "underlying_symbol": "CU", "on_warrant": 5000.0 + offset}
        )
    wh = pl.DataFrame(wh_rows)
    (raw_dir / "warehouse_stocks" / "full").mkdir(parents=True, exist_ok=True)
    wh.write_parquet(raw_dir / "warehouse_stocks" / "full" / "warehouse_stocks_2024_01.parquet")

    # 9. member_rank
    mr_rows = []
    for d in dates:
        is_pert = (perturb_from is not None) and (d > perturb_from)
        scale = 3.0 if is_pert else 1.0
        for rk in range(1, 6):
            mr_rows.append(
                {
                    "trading_date": d,
                    "order_book_id": "RB2405" if d < dates[5] else "RB2410",
                    "rank_by": "long",
                    "member_rank": rk,
                    "volume": 1000.0 * scale,
                }
            )
            mr_rows.append(
                {
                    "trading_date": d,
                    "order_book_id": "RB2405" if d < dates[5] else "RB2410",
                    "rank_by": "short",
                    "member_rank": rk,
                    "volume": 800.0 * scale,
                }
            )
    mr = pl.DataFrame(mr_rows)
    (raw_dir / "member_rank" / "full").mkdir(parents=True, exist_ok=True)
    mr.write_parquet(raw_dir / "member_rank" / "full" / "member_rank_2024_01.parquet")

    # 10. dominant_ex_factor 占位
    (raw_dir / "dominant_ex_factor" / "full").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "underlying_symbol": ["RB"],
            "trading_date": [dates[0]],
            "ex_cum_factor": [1.0],
        }
    ).write_parquet(raw_dir / "dominant_ex_factor" / "full" / "dummy.parquet")


def test_perturbation_synthetic(tmp_path: Path):
    """自包含微型合成数据集的未来数据扰动测试 (覆盖换月事件前后与全量清洗算子)"""
    dates = [date(2024, 1, i) for i in range(1, 11)]
    # 设定基准截断日 T0 为第 5 天 (2024-01-05), 换月事件在第 6 天发生
    cutoff_date = dates[4]
    cutoff_idx = 5  # 前 5 个交易日为 T <= T0

    raw_base = tmp_path / "synth_raw_base"
    raw_pert = tmp_path / "synth_raw_pert"

    _generate_synthetic_raw(raw_base, dates, perturb_from=None)
    _generate_synthetic_raw(raw_pert, dates, perturb_from=cutoff_date)

    cfg_base = DataConfig(
        raw_dir=raw_base,
        derived_dir=tmp_path / "panel_base",
        panel_version="synth_base",
        start_date=dates[0],
        end_date=dates[-1],
        dominant=DominantConfig(rule=3, rank=1),
    )
    cfg_pert = DataConfig(
        raw_dir=raw_pert,
        derived_dir=tmp_path / "panel_pert",
        panel_version="synth_pert",
        start_date=dates[0],
        end_date=dates[-1],
        dominant=DominantConfig(rule=3, rank=1),
    )
    ucfg = UniverseConfig(min_adv20_turnover=1000.0, min_listed_days=0, min_days_to_expiry=0)

    build_panel(cfg_base, ucfg, verify_adjust=False, show_progress=False)
    build_panel(cfg_pert, ucfg, verify_adjust=False, show_progress=False)

    p_base = Panel.load(cfg_base.panel_dir)
    p_pert = Panel.load(cfg_pert.panel_dir)

    # 1. 核心断言: T <= T0 的所有特征与辅助字段矩阵逐比特完全一致
    for map_label, base_map, pert_map in (
        ("字段", p_base.fields, p_pert.fields),
        ("辅助字段", p_base.aux_fields, p_pert.aux_fields),
    ):
        assert base_map.keys() == pert_map.keys(), f"合成数据 {map_label} 键集合不一致"
        for fname, base_mat in base_map.items():
            pert_mat = pert_map[fname]
            base_slice = base_mat[:cutoff_idx, :]
            pert_slice = pert_mat[:cutoff_idx, :]
            np.testing.assert_array_equal(
                base_slice,
                pert_slice,
                err_msg=f"合成数据未来扰动测试失败: {map_label} {fname!r} 在 T <= {cutoff_date} 存在差异!",
            )

    # 2. 掩码在 T <= T0 完全一致
    np.testing.assert_array_equal(p_base.mask[:cutoff_idx, :], p_pert.mask[:cutoff_idx, :])

    # 3. T > T0 确实发生变化
    close_diff = np.nanmax(
        np.abs(p_base.fields["close"][cutoff_idx:, :] - p_pert.fields["close"][cutoff_idx:, :])
    )
    assert close_diff > 100.0, "T > T0 预期发生显著变化"

    # 4. 因果边界验证: T0 处的 y_1 预测标签因未来行情扰动而改变
    y1_t0_base = p_base.labels["y_1"][cutoff_idx - 1, :]
    y1_t0_pert = p_pert.labels["y_1"][cutoff_idx - 1, :]
    y1_t0_diff = np.nanmax(np.abs(y1_t0_base - y1_t0_pert))
    assert y1_t0_diff > 0.001, "T0 处的 y_1 标签预期受未来扰动影响"


def test_perturbation_real_data(tmp_path: Path):
    """基于真实 exports 数据集的未来数据扰动端到端测试。"""
    root_dir = Path(__file__).resolve().parent.parent.parent
    exports_dir = root_dir / "exports"
    config_path = root_dir / "configs/futures/data.yaml"
    universe_path = root_dir / "configs/futures/universe.yaml"

    if not exports_dir.exists():
        pytest.skip("未检测到 exports 原始数据目录，跳过实盘未来扰动测试")

    start_d = date(2024, 2, 1)
    end_d = date(2024, 3, 31)
    cutoff_date_str = "2024-02-29"

    cfg_base = load_data_config(config_path, root=root_dir)
    cfg_base = replace(
        cfg_base,
        start_date=start_d,
        end_date=end_d,
        panel_version="test_perturb_base",
        derived_dir=tmp_path / "derived",
    )
    ucfg = load_universe_config(universe_path)

    # 构建未扰动的基准面板
    build_panel(cfg_base, ucfg, verify_adjust=False, show_progress=False)
    p_base = Panel.load(cfg_base.panel_dir)

    dates = [str(d) for d in p_base.dates]
    assert cutoff_date_str in dates, f"截断日 {cutoff_date_str} 必须在基准时间轴内"
    cutoff_idx = dates.index(cutoff_date_str) + 1  # 包含 cutoff_date 的切片长度 (15)

    # 构造扰动原始数据集
    tmp_raw = tmp_path / "raw_perturbed"
    tmp_raw.mkdir(parents=True)

    for item in exports_dir.iterdir():
        if not item.is_dir() or item.name.startswith("_"):
            continue
        if item.name not in ("bar_1d", "bar_1m"):
            (tmp_raw / item.name).symlink_to(item)

    # 针对 bar_1d: 软链接 2024-02, 篡改 2024-03
    (tmp_raw / "bar_1d" / "full").mkdir(parents=True)
    for f in (exports_dir / "bar_1d" / "full").glob("*.parquet"):
        if f.name == "bar_1d_2024_03.parquet":
            df_03 = pl.read_parquet(f)
            df_perturbed = df_03.with_columns(
                open=pl.col("open") * 2.0 + 500.0,
                high=pl.col("high") * 2.0 + 550.0,
                low=pl.col("low") * 2.0 + 450.0,
                close=pl.col("close") * 2.0 + 500.0,
                settlement=pl.col("settlement") * 2.0 + 500.0,
                volume=pl.col("volume") * 3.0 + 1000.0,
                total_turnover=pl.col("total_turnover") * 5.0 + 1000000.0,
            )
            df_perturbed.write_parquet(tmp_raw / "bar_1d" / "full" / f.name)
        else:
            (tmp_raw / "bar_1d" / "full" / f.name).symlink_to(f)

    # 针对 bar_1m: 软链接 2024-02, 篡改 2024-03
    (tmp_raw / "bar_1m" / "full").mkdir(parents=True)
    for f in (exports_dir / "bar_1m" / "full").glob("*.parquet"):
        if f.name == "bar_1m_2024_03.parquet":
            df_1m = pl.read_parquet(f)
            df_1m_pert = df_1m.with_columns(
                open=pl.col("open") * 2.0 + 500.0,
                high=pl.col("high") * 2.0 + 550.0,
                low=pl.col("low") * 2.0 + 450.0,
                close=pl.col("close") * 2.0 + 500.0,
                volume=pl.col("volume") * 3.0 + 1000.0,
            )
            df_1m_pert.write_parquet(tmp_raw / "bar_1m" / "full" / f.name)
        else:
            (tmp_raw / "bar_1m" / "full" / f.name).symlink_to(f)

    cfg_pert = replace(
        cfg_base,
        raw_dir=tmp_raw,
        panel_version="test_perturb_mod",
    )
    build_panel(cfg_pert, ucfg, verify_adjust=False, show_progress=False)
    p_pert = Panel.load(cfg_pert.panel_dir)

    # 断言 1: T <= T_0 特征与辅助字段逐比特一致
    for map_label, base_map, pert_map in (
        ("特征", p_base.fields, p_pert.fields),
        ("辅助字段", p_base.aux_fields, p_pert.aux_fields),
    ):
        assert base_map.keys() == pert_map.keys(), f"实盘 {map_label} 键集合不一致"
        for fname, base_mat in base_map.items():
            pert_mat = pert_map[fname]
            base_slice = base_mat[:cutoff_idx, :]
            pert_slice = pert_mat[:cutoff_idx, :]
            np.testing.assert_array_equal(
                base_slice,
                pert_slice,
                err_msg=f"实盘未来扰动测试失败: {map_label} {fname!r} 在 T <= {cutoff_date_str} 存在差异!",
            )

    # 断言 2: 品种池掩码一致
    np.testing.assert_array_equal(
        p_base.mask[:cutoff_idx, :],
        p_pert.mask[:cutoff_idx, :],
        err_msg="品种池掩码在 T <= T_0 存在差异!",
    )

    # 断言 3: T > T_0 发生变化
    close_diff = np.nanmax(
        np.abs(p_base.fields["close"][cutoff_idx:, :] - p_pert.fields["close"][cutoff_idx:, :])
    )
    assert close_diff > 100.0, (
        f"预期 T > T_0 的 close 字段发生明显变化，实际最大差异仅 {close_diff}"
    )

    # 断言 4: T0 处未来标签因跨入扰动期而改变
    y1_t0_base = p_base.labels["y_1"][cutoff_idx - 1, :]
    y1_t0_pert = p_pert.labels["y_1"][cutoff_idx - 1, :]
    y1_t0_diff = np.nanmax(np.abs(y1_t0_base - y1_t0_pert))
    assert y1_t0_diff > 0.001, f"T0 处的 y_1 预测标签预期受未来扰动影响，实际差异仅 {y1_t0_diff}"


def _generate_synthetic_stock_raw(
    raw_dir: Path,
    dates: list[date],
    perturb_from: date | None = None,
) -> None:
    """生成微型 A 股原始 Parquet 数据集（含 bar_1d / trade_status / ex_factor / industry_sw / instruments_info / benchmark）。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    symbols = ["000001.XSHE", "000002.XSHE", "600519.XSHG"]

    bar_rows = []
    ts_rows = []
    for d_idx, d in enumerate(dates):
        is_pert = perturb_from is not None and d > perturb_from
        for s_idx, sym in enumerate(symbols):
            base_p = 10.0 * (s_idx + 1) + d_idx * 0.2
            p = base_p * ((1.8 + 0.3 * d_idx) if is_pert else 1.0)
            susp = bool(is_pert and s_idx == 1)
            st_flag = bool(is_pert and s_idx == 2)
            bar_rows.append(
                {
                    "trading_date": d,
                    "order_book_id": sym,
                    "open": p * 0.99,
                    "high": p * 1.02,
                    "low": p * 0.98,
                    "close": p,
                    "prev_close": base_p,
                    "limit_up": p * 1.10,
                    "limit_down": p * 0.90,
                    "volume": 0.0 if susp else 100000.0 * (s_idx + 1),
                    "total_turnover": 0.0 if susp else 100000.0 * (s_idx + 1) * p,
                }
            )
            ts_rows.append(
                {
                    "trading_date": d,
                    "order_book_id": sym,
                    "is_st": st_flag,
                    "is_suspended": susp,
                }
            )

    (raw_dir / "bar_1d").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(bar_rows).write_parquet(raw_dir / "bar_1d" / "bar_1d_2024.parquet")

    (raw_dir / "trade_status").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(ts_rows).write_parquet(raw_dir / "trade_status" / "trade_status_2024.parquet")

    (raw_dir / "ex_factor").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "order_book_id": symbols,
            "ex_date": [dates[0]] * len(symbols),
            "ex_cum_factor": [1.0, 1.0, 1.0],
        }
    ).write_parquet(raw_dir / "ex_factor" / "ex_factor.parquet")

    (raw_dir / "industry_sw").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "snapshot_date": [dates[0]] * len(symbols),
            "order_book_id": symbols,
            "first_industry_name": ["Bank", "RealEstate", "Food"],
        }
    ).write_parquet(raw_dir / "industry_sw" / "industry_sw_2024.parquet")

    (raw_dir / "instruments_info").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "order_book_id": symbols,
            "listed_date": ["2010-01-01", "2010-01-01", "2010-01-01"],
            "de_listed_date": ["0000-00-00", "0000-00-00", "0000-00-00"],
        }
    ).write_parquet(raw_dir / "instruments_info" / "instruments_info.parquet")

    bench_rows = []
    for d_idx, d in enumerate(dates):
        is_pert = perturb_from is not None and d > perturb_from
        bp = 4000.0 + d_idx * 10.0 + (800.0 if is_pert else 0.0)
        bench_rows.append(
            {
                "order_book_id": "000985.XSHG",
                "trading_date": d,
                "open": bp,
                "close": bp + 5.0,
            }
        )
    (raw_dir / "benchmark").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(bench_rows).write_parquet(raw_dir / "benchmark" / "index_bar_1d.parquet")


def test_stock_perturbation_causality(tmp_path: Path):
    """M1.5 股票因果摄动测试：篡改 T > T_perturb 的行情、停牌、ST 与基准，T <= T_perturb 必须 bit 等价。"""
    from factorlib.core.probe import apply_postprocess_pipeline
    from factorlib.markets.stocks.panel_loader import StockPanelLoader
    from factorlib.markets.stocks.profile import StocksProfile

    dates = [date(2024, 1, i) for i in range(2, 12)]
    cutoff_date = dates[4]
    cutoff_idx = 5

    raw_base = tmp_path / "stock_raw_base"
    raw_pert = tmp_path / "stock_raw_pert"
    _generate_synthetic_stock_raw(raw_base, dates, perturb_from=None)
    _generate_synthetic_stock_raw(raw_pert, dates, perturb_from=cutoff_date)

    p_base = StockPanelLoader(raw_base).load(start_date=dates[0], end_date=dates[-1]).to_panel()
    p_pert = StockPanelLoader(raw_pert).load(start_date=dates[0], end_date=dates[-1]).to_panel()

    # 1. T <= T_perturb 特征矩阵与掩码严格 bit 等价
    for fname, base_mat in p_base.fields.items():
        np.testing.assert_array_equal(
            base_mat[:cutoff_idx, :],
            p_pert.fields[fname][:cutoff_idx, :],
            err_msg=f"股票特征 {fname!r} 在 T <= {cutoff_date} 存在未来泄露!",
        )
    np.testing.assert_array_equal(p_base.mask[:cutoff_idx, :], p_pert.mask[:cutoff_idx, :])

    # 除前向基准收益与未来标签外，T <= T_perturb 的状态/价格 aux_fields 亦必须 bit 等价
    for aname in (
        "open_raw",
        "close_raw",
        "is_suspended",
        "is_st",
        "can_buy_mask",
        "can_sell_mask",
    ):
        np.testing.assert_array_equal(
            p_base.aux_fields[aname][:cutoff_idx, :],
            p_pert.aux_fields[aname][:cutoff_idx, :],
            err_msg=f"股票辅助字段 {aname!r} 在 T <= {cutoff_date} 存在未来泄露!",
        )

    # 2. T <= T_perturb 的因果因子与后处理输出严格 bit 等价
    prof = StocksProfile()
    raw_f_base = np.asarray(p_base.to_rust_engine().eval("ts_mean(close_hfq, 3)"))
    raw_f_pert = np.asarray(p_pert.to_rust_engine().eval("ts_mean(close_hfq, 3)"))
    pp_base = apply_postprocess_pipeline(
        raw_f_base, prof.default_postprocess(), p_base, profile=prof
    )
    pp_pert = apply_postprocess_pipeline(
        raw_f_pert, prof.default_postprocess(), p_pert, profile=prof
    )
    np.testing.assert_array_equal(pp_base[:cutoff_idx, :], pp_pert[:cutoff_idx, :])

    # 3. 标签因果性断言: y_1[T] 仅依赖 [T+1, T+2]，因此 T <= cutoff_idx - 3 不受 > cutoff_date 扰动影响，
    #    而 T = cutoff_idx - 2 跨入 cutoff_idx (T0+1) 扰动期必然改变
    np.testing.assert_array_equal(
        p_base.labels["y_1"][: cutoff_idx - 2, :],
        p_pert.labels["y_1"][: cutoff_idx - 2, :],
    )
    assert (
        np.nanmax(
            np.abs(
                p_base.labels["y_1"][cutoff_idx - 2, :] - p_pert.labels["y_1"][cutoff_idx - 2, :]
            )
        )
        > 0.1
    )


def test_lb_barra_and_bridge_perturbation_causality(tmp_path: Path):
    """Phase 2 因果摄动测试：篡改 T > T_perturb 的 Barra 暴露/特质收益/市值，历史估计必须 0 差值。"""
    from factorlib.markets.profile import PanelSpec
    from factorlib.markets.stocks.ares_bridge import BARRA_STYLE_FACTORS, build_lb_barra_panel
    from factorlib.markets.stocks.barra import (
        compute_constrained_wls_idiosyncratic_returns,
        estimate_dynamic_specific_variance,
    )
    from factorlib.markets.stocks.bridge import RiskView, SignalBridge
    from factorlib.markets.stocks.config import StockDataConfig, StockUniverseFilterConfig
    from factorlib.markets.stocks.profile import StocksProfile

    from tests.python.test_stocks_lb_barra_phase1 import _make_synthetic_lb_assets

    T = 50
    t_perturb = 32  # 原始序列索引 32；切片首行全 NaN 后对应索引 31
    raw_base = tmp_path / "lb_raw_base"
    raw_pert = tmp_path / "lb_raw_pert"
    fx_base = _make_synthetic_lb_assets(raw_base, T=T, seed=101, perturb_from=None)
    _make_synthetic_lb_assets(raw_pert, T=T, seed=101, perturb_from=t_perturb)

    def _build_and_load(rdir: Path, pdir: Path) -> Panel:
        cfg = StockDataConfig(
            raw_dir=rdir,
            derived_dir=pdir,
            panel_version="barra",
            source="barra",
            entry_window="vwap_open_30m",
            exec_price_mode="vwap_open_30m_adj",
            start_date=fx_base["dates"][0],
            end_date=fx_base["dates"][-1],
            universe_filters=StockUniverseFilterConfig(
                use_source_base_univ_mask=True, exclude_bjse=False
            ),
            include_idiosyncratic_labels=True,
        )
        build_lb_barra_panel(cfg, pack_cov=False, show_progress=False)
        return StocksProfile(root=pdir.parent.parent).load_panel(
            PanelSpec(version="barra", panel_dir=cfg.panel_dir)
        )

    p_base = _build_and_load(raw_base, tmp_path / "derived_base")
    p_pert = _build_and_load(raw_pert, tmp_path / "derived_pert")
    t_cut = t_perturb - 1  # T <= t_cut-1 (含 t_perturb-1) 均不得受未来扰动影响

    for label in ("y_20", "y_idio_20"):
        np.testing.assert_array_equal(
            p_base.labels[label][: t_cut - 21], p_pert.labels[label][: t_cut - 21]
        )
        assert np.isnan(p_base.labels[label][-21:]).all()
        assert np.any(np.isfinite(p_base.labels[label][: t_cut - 21]))

    # 1. 因果 Constrained WLS 输出在 T <= T_perturb 绝对 0 差值
    styles_base = {s: p_base.fields[f"barra_{s.lower()}"] for s in BARRA_STYLE_FACTORS}
    styles_pert = {s: p_pert.fields[f"barra_{s.lower()}"] for s in BARRA_STYLE_FACTORS}
    wls_base = compute_constrained_wls_idiosyncratic_returns(
        p_base.fields["vwap30_ret"],
        styles_base,
        p_base.fields["barra_industry"],
        p_base.fields["mkt_cap"],
        valid_mask=p_base.mask,
        exposure_lag_days=2,
        min_obs=3,
        industry_codes=(1, 2, 3, 4, 5),
    )
    wls_pert = compute_constrained_wls_idiosyncratic_returns(
        p_pert.fields["vwap30_ret"],
        styles_pert,
        p_pert.fields["barra_industry"],
        p_pert.fields["mkt_cap"],
        valid_mask=p_pert.mask,
        exposure_lag_days=2,
        min_obs=3,
        industry_codes=(1, 2, 3, 4, 5),
    )
    np.testing.assert_array_equal(
        wls_base.spec_returns[:t_cut, :], wls_pert.spec_returns[:t_cut, :]
    )
    np.testing.assert_array_equal(
        wls_base.factor_returns[:t_cut, :], wls_pert.factor_returns[:t_cut, :]
    )

    # 2. 动态特质方差 Δ_t (EWMA + NW + 贝叶斯收缩 + VRA) 在 T <= T_perturb 绝对 0 差值
    sv_base = estimate_dynamic_specific_variance(
        p_base.fields["spec_ret_vwap30"],
        p_base.fields["mkt_cap"],
        valid_mask=p_base.mask,
        window_days=20,
        half_life_days=10.0,
        min_obs=5,
    )
    sv_pert = estimate_dynamic_specific_variance(
        p_pert.fields["spec_ret_vwap30"],
        p_pert.fields["mkt_cap"],
        valid_mask=p_pert.mask,
        window_days=20,
        half_life_days=10.0,
        min_obs=5,
    )
    np.testing.assert_array_equal(sv_base[:t_cut, :], sv_pert[:t_cut, :])

    # 3. SignalBridge 投影与 RiskView 挂载在 T <= T_perturb 绝对 0 差值
    proj_base, _ = SignalBridge.from_panel(
        p_base, p_base.fields["spec_ret_vwap30"], p_base, input_signal_alignment="T_close"
    )
    proj_pert, _ = SignalBridge.from_panel(
        p_pert, p_pert.fields["spec_ret_vwap30"], p_pert, input_signal_alignment="T_close"
    )
    np.testing.assert_array_equal(proj_base[:t_cut, :], proj_pert[:t_cut, :])

    rq_clone_a = Panel(
        dates=p_base.dates.copy(),
        symbols=list(p_base.symbols),
        fields={"c2c_ret": p_base.fields["c2c_ret"][:, :].copy()},
        mask=p_base.mask.copy(),
        meta={"market": "stocks"},
    )
    rq_clone_b = Panel(
        dates=p_pert.dates.copy(),
        symbols=list(p_pert.symbols),
        fields={"c2c_ret": p_pert.fields["c2c_ret"][:, :].copy()},
        mask=p_pert.mask.copy(),
        meta={"market": "stocks"},
    )
    RiskView.attach(rq_clone_a, p_base)
    RiskView.attach(rq_clone_b, p_pert)
    prof = StocksProfile()
    st_a = prof.style_factors(rq_clone_a)
    st_b = prof.style_factors(rq_clone_b)
    for s_name in BARRA_STYLE_FACTORS:
        np.testing.assert_array_equal(st_a[s_name][:t_cut, :], st_b[s_name][:t_cut, :])


def test_futures_dual_clock_perturbation(tmp_path: Path):
    """验证 M1: 含夜盘/日盘双执行时钟与历史合约乘数变更的期货 ETL 严格无未来泄露。"""
    dates = [date(2024, 1, i) for i in range(1, 11)]
    cutoff_date = dates[4]
    cutoff_idx = 5

    raw_base = tmp_path / "dual_raw_base"
    raw_pert = tmp_path / "dual_raw_pert"
    _generate_synthetic_raw(raw_base, dates, perturb_from=None)
    _generate_synthetic_raw(raw_pert, dates, perturb_from=cutoff_date)

    # 覆盖写入包含夜盘 + 日盘分钟线与跨换月乘数变化 (RB2405:10 -> RB2410:20)
    for rdir, is_pert_run in ((raw_base, False), (raw_pert, True)):
        inst = pl.read_parquet(rdir / "instruments_info" / "instruments_info.parquet").with_columns(
            pl.when(pl.col("order_book_id") == "RB2410")
            .then(20.0)
            .otherwise(pl.col("contract_multiplier"))
            .alias("contract_multiplier")
        )
        inst.write_parquet(rdir / "instruments_info" / "instruments_info.parquet")

        b1d = pl.read_parquet(rdir / "bar_1d" / "full" / "bar_1d_2024_01.parquet")
        m1_rows = []
        for row in b1d.iter_rows(named=True):
            d = row["trading_date"]
            pert_shift = 200.0 if (is_pert_run and d > cutoff_date) else 0.0
            # 夜盘 bar (前一晚 21:01, 归属 trading_date=d) 与日盘 bar (d 当日 09:01) 价差明显区分
            from datetime import timedelta

            for bar_dt, offset in (
                (datetime(d.year, d.month, d.day, 21, 1) - timedelta(days=1), -25.0),
                (datetime(d.year, d.month, d.day, 9, 1), 15.0),
            ):
                m1_rows.append(
                    {
                        "order_book_id": row["order_book_id"],
                        "trading_date": d,
                        "datetime": bar_dt,
                        "open": row["open"] + offset + pert_shift,
                        "high": row["high"] + offset + pert_shift,
                        "low": row["low"] + offset + pert_shift,
                        "close": row["close"] + offset + pert_shift,
                        "volume": 500.0,
                    }
                )
        pl.DataFrame(m1_rows).write_parquet(rdir / "bar_1m" / "full" / "bar_1m_2024_01.parquet")

    from factorlib.markets.futures.config import ExecPriceConfig

    cfg_base = DataConfig(
        raw_dir=raw_base,
        derived_dir=tmp_path / "dual_panel_base",
        panel_version="v2_base",
        start_date=dates[0],
        end_date=dates[-1],
        dominant=DominantConfig(rule=3, rank=1),
        exec_price=ExecPriceConfig(window_minutes=30, default_clock="day_open_30m"),
    )
    cfg_pert = DataConfig(
        raw_dir=raw_pert,
        derived_dir=tmp_path / "dual_panel_pert",
        panel_version="v2_pert",
        start_date=dates[0],
        end_date=dates[-1],
        dominant=DominantConfig(rule=3, rank=1),
        exec_price=ExecPriceConfig(window_minutes=30, default_clock="day_open_30m"),
    )
    ucfg = UniverseConfig(min_adv20_turnover=1000.0, min_listed_days=0, min_days_to_expiry=0)

    build_panel(cfg_base, ucfg, verify_adjust=False, show_progress=False)
    build_panel(cfg_pert, ucfg, verify_adjust=False, show_progress=False)

    p_base = Panel.load(cfg_base.panel_dir)
    p_pert = Panel.load(cfg_pert.panel_dir)

    # 1. 双执行时钟价与旧合约列均物理隔离于 aux_fields 中, 不得污染 DSL fields
    for aux_col in (
        "exec_vwap_day_open",
        "exec_vwap_old_day_open",
        "exec_vwap_session_open",
        "exec_vwap_old_session_open",
        "prev_multiplier",
        "settle_raw_old",
        "is_unilateral_old",
    ):
        assert aux_col in p_base.aux_fields
        assert aux_col not in p_base.fields

    # 2. 日盘时钟与首开盘时钟在夜盘构造下确实分离
    assert not np.allclose(
        p_base.aux_fields["exec_vwap_day_open"], p_base.aux_fields["exec_vwap_session_open"]
    )
    np.testing.assert_array_equal(
        p_base.aux_fields["exec_vwap"], p_base.aux_fields["exec_vwap_day_open"]
    )

    # 3. T <= cutoff_date 全量字段与辅助字段绝对 bit 等价
    for fname, base_mat in p_base.fields.items():
        np.testing.assert_array_equal(
            base_mat[:cutoff_idx, :],
            p_pert.fields[fname][:cutoff_idx, :],
            err_msg=f"字段 {fname} 存在未来泄露",
        )
    for fname, base_mat in p_base.aux_fields.items():
        np.testing.assert_array_equal(
            base_mat[:cutoff_idx, :],
            p_pert.aux_fields[fname][:cutoff_idx, :],
            err_msg=f"辅助字段 {fname} 存在未来泄露",
        )

    # 4. 换月日 (index=5) RB 旧合约乘数为 10, 新合约乘数为 20
    rb_idx = p_base.symbols.index("RB")
    assert p_base.aux_fields["prev_multiplier"][5, rb_idx] == 10.0
    assert p_base.aux_fields["multiplier"][5, rb_idx] == 20.0

    # 5. T0 处的双时钟标签均受未来扰动影响, 验证前向边界清晰
    for lbl in ("y_1", "y_day_1", "y_session_1"):
        diff = np.nanmax(
            np.abs(p_base.labels[lbl][cutoff_idx - 1, :] - p_pert.labels[lbl][cutoff_idx - 1, :])
        )
        assert diff > 0.001, f"{lbl} 在 T0 处应响应未来行情变化"


def test_futures_closed_loop_full_pipeline_perturbation(tmp_path: Path):
    """M5 期货双时钟全链路因果摄动测试：ETL -> 6风格 -> 14因子风险模型 -> 组合优化 -> Rust futures.rs v2。"""
    from datetime import timedelta

    from factorlib.core.config import CapitalConfig
    from factorlib.markets.futures.adapter import FuturesMarketAdapter
    from factorlib.markets.futures.backtest import run_futures_backtest_pipeline
    from factorlib.markets.futures.config import (
        BacktestConfig,
        ExecPriceConfig,
        ExecutionConfig,
        PortfolioConfig,
    )
    from factorlib.markets.futures.etl.fields import AUX_BACKTEST_FIELDS
    from factorlib.markets.futures.optimizer import (
        FuturesOptimizerConfig,
        FuturesPortfolioOptimizer,
    )
    from factorlib.markets.futures.risk_model import FuturesRiskModel
    from factorlib.markets.futures.styles import compute_futures_styles

    n_days = 40
    dates = [date(2024, 1, 2) + timedelta(days=i) for i in range(n_days)]
    cutoff_idx = 28
    cutoff_date = dates[cutoff_idx - 1]

    symbols_meta = [
        ("RB", "黑色金属", 10.0, 3800.0),
        ("HC", "黑色金属", 10.0, 3950.0),
        ("SC", "能源化工", 1000.0, 560.0),
        ("MA", "能源化工", 10.0, 2450.0),
        ("M", "农产品", 10.0, 3100.0),
        ("CF", "农产品", 5.0, 15400.0),
    ]

    def _build_multi_raw(raw_dir: Path, perturb_from: date | None) -> None:
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / "calendar").mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"trading_date": dates}).write_parquet(
            raw_dir / "calendar" / "calendar.parquet"
        )

        inst_rows = []
        ind_rows = []
        dm_rows = []
        b1d_rows = []
        b1m_rows = []
        ry_rows = []
        wh_rows = []
        mr_rows = []

        for sym, sec, mult, base_px in symbols_meta:
            ind_rows.append({"underlying_symbol": sym, "level1_industry": sec})
            c1 = f"{sym}2405"
            c2 = f"{sym}2409"
            inst_rows.append(
                {
                    "order_book_id": c1,
                    "underlying_symbol": sym,
                    "exchange": "SHFE",
                    "contract_multiplier": mult,
                    "margin_rate": 0.10,
                    "listed_date": "2023-01-01",
                    "maturity_date": "2024-05-15",
                }
            )
            inst_rows.append(
                {
                    "order_book_id": c2,
                    "underlying_symbol": sym,
                    "exchange": "SHFE",
                    "contract_multiplier": mult,
                    "margin_rate": 0.12,
                    "listed_date": "2023-05-01",
                    "maturity_date": "2024-09-15",
                }
            )

            for d_i, d in enumerate(dates):
                is_pert = perturb_from is not None and d > perturb_from
                # RB 在 d_i==15 正常换月；MA 仅在扰动端于 d_i==32 额外换月
                if sym == "RB" and d_i >= 15:
                    dom_c = c2
                elif sym == "MA" and is_pert and d_i >= 32:
                    dom_c = c2
                else:
                    dom_c = c1
                dm_rows.append(
                    {
                        "date": d,
                        "underlying_symbol": sym,
                        "order_book_id": dom_c,
                        "rule": 3,
                        "rank": 1,
                    }
                )

                # 为保证差异性：给各品种注入周期性波浪走势与扰动放大
                wave = np.sin(0.35 * d_i + len(sym)) * 0.02
                scale = (1.6 + 0.05 * (d_i - cutoff_idx)) if is_pert else 1.0
                vol_mult = 2.8 if is_pert else 1.0

                for cid, spread in ((c1, 0.0), (c2, -0.025)):
                    if cid == c1 or d_i >= 12:
                        px = base_px * (1.0 + 0.002 * d_i + wave + spread) * scale
                        b1d_rows.append(
                            {
                                "order_book_id": cid,
                                "trading_date": d,
                                "open": px * 0.996,
                                "high": px * 1.012,
                                "low": px * 0.988,
                                "close": px,
                                "settlement": px * 1.001,
                                "volume": 80000.0 * vol_mult,
                                "total_turnover": 80000.0 * vol_mult * px * mult,
                                "open_interest": 160000.0 + d_i * 500.0 * vol_mult,
                                "prev_settlement": px * 0.998,
                                "limit_up": px * 1.15,
                                "limit_down": px * 0.85,
                                "is_unilateral": 0,
                            }
                        )
                        for bar_dt, shift in (
                            (datetime(d.year, d.month, d.day, 21, 1) - timedelta(days=1), -0.004),
                            (datetime(d.year, d.month, d.day, 9, 1), 0.003),
                        ):
                            m_px = px * (1.0 + shift)
                            b1m_rows.append(
                                {
                                    "order_book_id": cid,
                                    "trading_date": d,
                                    "datetime": bar_dt,
                                    "open": m_px,
                                    "high": m_px * 1.002,
                                    "low": m_px * 0.998,
                                    "close": m_px,
                                    "volume": 1000.0 * vol_mult,
                                }
                            )

                ry_val = (0.04 * np.cos(0.2 * d_i + base_px)) * (2.5 if is_pert else 1.0)
                ry_rows.append(
                    {
                        "trading_date": d,
                        "underlying_symbol": sym,
                        "roll_type": "main_sub",
                        "rule": 3,
                        "from_contract": dom_c,
                        "to_contract": c2,
                        "roll_yield": float(ry_val * 0.25),
                        "annualized_yield_trading": float(ry_val),
                    }
                )
                wh_rows.append(
                    {
                        "trading_date": d,
                        "underlying_symbol": sym,
                        "on_warrant": float(10000.0 + d_i * 100.0 + (25000.0 if is_pert else 0.0)),
                    }
                )
                for rk in range(1, 4):
                    mr_rows.append(
                        {
                            "trading_date": d,
                            "order_book_id": dom_c,
                            "rank_by": "long",
                            "member_rank": rk,
                            "volume": float((1200.0 + d_i * 15.0) * (2.2 if is_pert else 1.0)),
                        }
                    )
                    mr_rows.append(
                        {
                            "trading_date": d,
                            "order_book_id": dom_c,
                            "rank_by": "short",
                            "member_rank": rk,
                            "volume": float((900.0 + d_i * 10.0) * (1.5 if is_pert else 1.0)),
                        }
                    )

        (raw_dir / "instruments_info").mkdir(parents=True, exist_ok=True)
        pl.DataFrame(inst_rows).write_parquet(
            raw_dir / "instruments_info" / "instruments_info.parquet"
        )
        (raw_dir / "industry_mapping").mkdir(parents=True, exist_ok=True)
        pl.DataFrame(ind_rows).write_parquet(
            raw_dir / "industry_mapping" / "industry_mapping.parquet"
        )
        (raw_dir / "dominant_mapping").mkdir(parents=True, exist_ok=True)
        pl.DataFrame(dm_rows).write_parquet(
            raw_dir / "dominant_mapping" / "dominant_mapping.parquet"
        )
        (raw_dir / "bar_1d" / "full").mkdir(parents=True, exist_ok=True)
        pl.DataFrame(b1d_rows).write_parquet(raw_dir / "bar_1d" / "full" / "bar_1d_2024.parquet")
        (raw_dir / "bar_1m" / "full").mkdir(parents=True, exist_ok=True)
        b1m_df = pl.DataFrame(b1m_rows).with_columns(
            pl.col("trading_date").dt.year().alias("_yr"),
            pl.col("trading_date").dt.month().alias("_mo"),
        )
        for (yr_v, mo_v), grp in b1m_df.group_by(["_yr", "_mo"], maintain_order=True):
            grp.drop(["_yr", "_mo"]).write_parquet(
                raw_dir / "bar_1m" / "full" / f"bar_1m_{int(yr_v)}_{int(mo_v):02d}.parquet"
            )
        (raw_dir / "roll_yield" / "full").mkdir(parents=True, exist_ok=True)
        pl.DataFrame(ry_rows).write_parquet(
            raw_dir / "roll_yield" / "full" / "roll_yield_2024.parquet"
        )
        (raw_dir / "warehouse_stocks" / "full").mkdir(parents=True, exist_ok=True)
        pl.DataFrame(wh_rows).write_parquet(
            raw_dir / "warehouse_stocks" / "full" / "warehouse_stocks_2024.parquet"
        )
        (raw_dir / "member_rank" / "full").mkdir(parents=True, exist_ok=True)
        pl.DataFrame(mr_rows).write_parquet(
            raw_dir / "member_rank" / "full" / "member_rank_2024.parquet"
        )
        (raw_dir / "dominant_ex_factor" / "full").mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            {
                "underlying_symbol": ["RB"],
                "trading_date": [dates[0]],
                "ex_cum_factor": [1.0],
            }
        ).write_parquet(raw_dir / "dominant_ex_factor" / "full" / "dummy.parquet")

    raw_base = tmp_path / "fut_cl_raw_base"
    raw_pert = tmp_path / "fut_cl_raw_pert"
    _build_multi_raw(raw_base, None)
    _build_multi_raw(raw_pert, cutoff_date)

    ucfg = UniverseConfig(min_adv20_turnover=1000.0, min_listed_days=0, min_days_to_expiry=0)
    cfg_base = DataConfig(
        raw_dir=raw_base,
        derived_dir=tmp_path / "fut_cl_panel_base",
        panel_version="v2_base",
        start_date=dates[0],
        end_date=dates[-1],
        dominant=DominantConfig(rule=3, rank=1),
        exec_price=ExecPriceConfig(window_minutes=30, default_clock="day_open_30m"),
    )
    cfg_pert = DataConfig(
        raw_dir=raw_pert,
        derived_dir=tmp_path / "fut_cl_panel_pert",
        panel_version="v2_pert",
        start_date=dates[0],
        end_date=dates[-1],
        dominant=DominantConfig(rule=3, rank=1),
        exec_price=ExecPriceConfig(window_minutes=30, default_clock="day_open_30m"),
    )

    build_panel(cfg_base, ucfg, verify_adjust=False, show_progress=False)
    build_panel(cfg_pert, ucfg, verify_adjust=False, show_progress=False)

    p_base = Panel.load(cfg_base.panel_dir, load_labels=True, aux_field_names=AUX_BACKTEST_FIELDS)
    p_pert = Panel.load(cfg_pert.panel_dir, load_labels=True, aux_field_names=AUX_BACKTEST_FIELDS)

    # 层 1: ETL 面板字段、辅助列与掩码在 T <= T0 严格 bit 等价
    for fname, base_mat in p_base.fields.items():
        np.testing.assert_array_equal(
            base_mat[:cutoff_idx, :], p_pert.fields[fname][:cutoff_idx, :]
        )
    for fname, base_mat in p_base.aux_fields.items():
        np.testing.assert_array_equal(
            base_mat[:cutoff_idx, :], p_pert.aux_fields[fname][:cutoff_idx, :]
        )
    np.testing.assert_array_equal(p_base.mask[:cutoff_idx, :], p_pert.mask[:cutoff_idx, :])

    # 层 2: 6 大期货风格因子在 T <= T0 严格 bit 等价
    st_base = compute_futures_styles(p_base)
    st_pert = compute_futures_styles(p_pert)
    assert len(st_base) == 6
    for s_name, s_mat in st_base.items():
        np.testing.assert_array_equal(
            s_mat[:cutoff_idx, :],
            st_pert[s_name][:cutoff_idx, :],
            err_msg=f"期货风格 {s_name} 在 T <= {cutoff_date} 存在未来泄露",
        )

    # 层 3~5: 覆盖 day_open_30m 与 session_open_30m 双执行时钟
    root_dir = Path(__file__).resolve().parent.parent.parent
    adapter = FuturesMarketAdapter(fees_config_path=root_dir / "configs" / "futures" / "fees.yaml")

    for clock in ("day_open_30m", "session_open_30m"):
        rm_base = FuturesRiskModel.fit(p_base, exec_clock=clock, min_obs=3)
        rm_pert = FuturesRiskModel.fit(p_pert, exec_clock=clock, min_obs=3)
        np.testing.assert_array_equal(
            rm_base.exposures[:cutoff_idx, :, :], rm_pert.exposures[:cutoff_idx, :, :]
        )
        np.testing.assert_array_equal(
            rm_base.factor_returns[:cutoff_idx, :], rm_pert.factor_returns[:cutoff_idx, :]
        )
        np.testing.assert_array_equal(
            rm_base.daily_returns[:cutoff_idx, :], rm_pert.daily_returns[:cutoff_idx, :]
        )

        # 层 4a: 规则模式权重在 T <= T0 bit 等价
        rule_cfg = FuturesOptimizerConfig(
            mode="rule",
            strategy_style="cs",
            target_volatility=0.12,
            vol_lookback=10,
            cov_shrink_lookback=15,
            max_single_weight=0.35,
            max_gross_leverage=1.5,
        )
        opt_rule_base = FuturesPortfolioOptimizer(rule_cfg, risk_model=rm_base, adapter=adapter)
        opt_rule_pert = FuturesPortfolioOptimizer(rule_cfg, risk_model=rm_pert, adapter=adapter)
        w_rule_base, _ = opt_rule_base.build_weights(
            p_base, p_base.fields["ry_ann"], exec_clock=clock
        )
        w_rule_pert, _ = opt_rule_pert.build_weights(
            p_pert, p_pert.fields["ry_ann"], exec_clock=clock
        )
        np.testing.assert_array_equal(w_rule_base[:cutoff_idx, :], w_rule_pert[:cutoff_idx, :])

        # 层 4b: 14 因子 QP 模式权重在 T <= T0 因果一致
        qp_cfg = FuturesOptimizerConfig(
            mode="qp",
            strategy_style="cs",
            max_single_weight=0.35,
            max_gross_leverage=1.5,
            max_margin_ratio=0.60,
            risk_aversion=1.0,
            turnover_penalty=0.002,
            mosek_license_file=None,
        )
        w_qp_base, _ = FuturesPortfolioOptimizer(
            qp_cfg, risk_model=rm_base, adapter=adapter
        ).build_weights(p_base, p_base.fields["ry_ann"], exec_clock=clock)
        w_qp_pert, _ = FuturesPortfolioOptimizer(
            qp_cfg, risk_model=rm_pert, adapter=adapter
        ).build_weights(p_pert, p_pert.fields["ry_ann"], exec_clock=clock)
        np.testing.assert_allclose(w_qp_base[:cutoff_idx, :], w_qp_pert[:cutoff_idx, :], atol=1e-10)

        # 层 5: Rust futures.rs v2 回测状态机全账本在 T <= T0 严格 bit 等价
        bt_cfg = BacktestConfig(
            capital=CapitalConfig(init_cash=20_000_000.0),
            portfolio=PortfolioConfig(mode="cs", max_single_weight=0.35, max_gross_leverage=1.5),
            execution=ExecutionConfig(
                exec_clock=clock,
                fee_mode="realistic",
                use_panel_specs=True,
                max_margin_ratio=0.60,
            ),
        )
        res_base = run_futures_backtest_pipeline(
            p_base, w_rule_base, config=bt_cfg, adapter=adapter
        )
        res_pert = run_futures_backtest_pipeline(
            p_pert, w_rule_pert, config=bt_cfg, adapter=adapter
        )
        for arr_name in (
            "equity",
            "cash",
            "margin_used",
            "gross_pnl",
            "fee",
            "slippage",
            "roll_cost",
        ):
            np.testing.assert_array_equal(
                getattr(res_base, arr_name)[:cutoff_idx],
                getattr(res_pert, arr_name)[:cutoff_idx],
                err_msg=f"时钟 {clock} 回测账本 {arr_name} 在 T <= {cutoff_date} 存在未来泄露",
            )
        np.testing.assert_array_equal(
            res_base.positions[:cutoff_idx, :], res_pert.positions[:cutoff_idx, :]
        )

        # 反向断言：T > T0 的行情、因子收益与回测净值必须发生实质变化
        assert (
            float(np.nanmax(np.abs(res_base.equity[cutoff_idx:] - res_pert.equity[cutoff_idx:])))
            > 100.0
        )
        assert (
            float(
                np.nanmax(
                    np.abs(
                        rm_base.factor_returns[cutoff_idx:, :]
                        - rm_pert.factor_returns[cutoff_idx:, :]
                    )
                )
            )
            > 1e-3
        )


def test_future_return_gaps_leave_selection_turnover_and_prediction_pool_unchanged() -> None:
    from factorlib.core.evaluate import evaluate_factor_v4_stats
    from factorlib.ml.dataset import MLDatasetBuilder

    scores = np.tile(np.arange(12, dtype=float), (5, 1))
    scores[3:] = scores[3:, ::-1]
    panel = Panel(
        dates=np.array([f"2024-01-0{day}" for day in range(1, 6)]),
        symbols=[f"S{i}" for i in range(12)],
        fields={"close": scores + 1},
        mask=np.ones_like(scores, dtype=bool),
        labels={"y_1": scores / 1000},
    )
    gaps = panel.labels["y_1"].copy()
    gaps[2:] = np.nan
    changed = replace(panel, labels={"y_1": gaps})

    def snapshot(source: Panel) -> tuple[dict, np.ndarray]:
        groups = evaluate_factor_v4_stats(scores, source, n_quantiles=3)["group_analysis"]
        builder = MLDatasetBuilder(source, {"score": scores}, target_label="y_1")
        ds = builder.build_slice(np.arange(5), require_target=False)
        pred = builder.reconstruct_panel(ds.X[:, 0], ds.date_indices, ds.symbol_indices)
        return groups, pred

    before, pred = snapshot(panel)
    after, perturbed = snapshot(changed)
    assert before["top_indices"] == after["top_indices"]
    assert before["top_turnover_series"][1:] == after["top_turnover_series"][1:] == [0, 0, 1, 0]
    assert after["return_missing_ratio"] == [0, 0, 1, 1, 1]
    assert np.isfinite(perturbed).all()
    np.testing.assert_array_equal(perturbed, pred)


def test_stock_ledger_feedback_perturbation() -> None:
    from factorlib.core.backtest import BacktestResult
    from factorlib.markets.stocks.backtest import run_stock_closed_loop_backtest
    from factorlib.markets.stocks.config import StockBacktestConfig, StockExecutionConfig
    from factorlib.markets.stocks.optimizer import BarraOptimizerConfig, BarraPortfolioOptimizer

    cutoff = 3
    future = slice(cutoff + 1, None)
    history = slice(None, cutoff + 1)
    shape = (8, 12)
    config = StockBacktestConfig(
        execution=StockExecutionConfig(
            entry_window="vwap_open_30m", price_basis="raw", reserve_cash=0.98
        )
    )
    cfg = BarraOptimizerConfig(
        solver_priority=("CLARABEL",),
        proxy_rank_range=(1, shape[1]),
        max_single_weight=0.15,
        max_active_weight=1.0,
        max_daily_turnover=1.0,
    )

    def run(perturb: bool) -> BacktestResult:
        rng = np.random.default_rng(31)
        scores = rng.normal(size=shape)
        close = rng.uniform(9.0, 11.0, size=shape)
        execution = close * 0.995
        buy = np.ones(shape)
        sell = np.ones(shape)
        suspended = np.zeros(shape)
        split = np.ones(shape)
        dividend = np.zeros(shape)
        if perturb:
            scores[future] *= -10
            execution[future] *= 0.6
            close[future] *= 0.7
            suspended[future, 0] = 1
            buy[future, 1] = sell[future, 2] = 0
            split[cutoff + 1] = 2.0
            dividend[cutoff + 2] = 0.2
        panel = Panel(
            dates=np.array([f"202401{i + 1:02d}" for i in range(shape[0])]),
            symbols=[f"S{i:03d}" for i in range(shape[1])],
            mask=np.ones(shape, dtype=bool),
            fields={
                "close_raw": close,
                "vwap_open_30m_raw": execution,
                "can_buy_mask": buy,
                "can_sell_mask": sell,
                "is_suspended": suspended,
                "split_ratio": split,
                "cash_dividend": dividend,
                "mkt_cap": rng.uniform(1e9, 1e10, size=shape),
                "barra_size": rng.normal(size=shape),
            },
        )
        result = run_stock_closed_loop_backtest(
            panel, scores, BarraPortfolioOptimizer(cfg), config, benchmark_mode="absolute"
        )
        assert result.extras["optimizer_diagnostics"]["solver_counts"] == {"CLARABEL": shape[0]}
        return result

    base, changed = run(False), run(True)
    for key in ("target_weights", "actual_weights"):
        assert np.max(np.abs(base.extras[key][history] - changed.extras[key][history])) < 1e-12, key
    for key in ("positions", "equity", "cash"):
        assert (
            np.max(np.abs(getattr(base, key)[history] - getattr(changed, key)[history])) < 1e-12
        ), key
    assert np.any(base.positions[cutoff] > 0)
    assert np.any(base.positions[future] != changed.positions[future])
    assert np.any(np.abs(base.equity[future] - changed.equity[future]) > 1.0)


@pytest.mark.parametrize("chunk_days", [None, 1, 7])
def test_shared_preprocessing_preserves_history(chunk_days: int | None) -> None:
    from factorlib.core.preprocess import causal_rolling_zscore, preprocess_feature_matrix

    rng = np.random.default_rng(3101)
    prices = rng.lognormal(mean=4, sigma=0.2, size=(39, 13))
    mask = rng.random(prices.shape) > 0.1
    cutoff = 17
    history = slice(None, cutoff + 1)
    future = slice(cutoff + 1, None)
    changed = prices.copy()
    changed[future] = rng.lognormal(mean=5, sigma=0.7, size=prices[future].shape)
    changed[future, :3] = [np.nan, np.inf, -np.inf]
    changed_mask = mask.copy()
    changed_mask[future, 3] = False

    def run(mat: np.ndarray, pool: np.ndarray) -> tuple[np.ndarray, ...]:
        cross, _ = preprocess_feature_matrix(mat, pool, chunk_days=chunk_days)
        rolling = causal_rolling_zscore(mat, pool, window=11, chunk_days=chunk_days)
        chained, _ = preprocess_feature_matrix(
            mat,
            pool,
            steps=("mad_winsorize", "rank_gauss", "causal_ts_zscore"),
            causal_ts_window=11,
            chunk_days=chunk_days,
        )
        return cross, rolling, chained

    for base, perturbed in zip(run(prices, mask), run(changed, changed_mask), strict=True):
        assert np.isfinite(base[cutoff]).any()
        assert base[history].tobytes() == perturbed[history].tobytes()
        assert np.isnan(perturbed[future, :4]).all()
        assert np.any(np.abs(base[future, 4:] - perturbed[future, 4:]) > 1e-4)
