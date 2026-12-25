"""anon400 独立派生立方体构建、对齐校验、原子发布与只读分块读取测试。"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from factorlib.core.errors import DataAlignmentError
from factorlib.core.panel import Panel
from factorlib.markets.stocks.anon400 import (
    CUBE_DTYPE,
    CUBE_LAYOUT,
    CUBE_SCHEMA_VERSION,
    Anon400Cube,
    build_anon400_cube,
    open_anon400_cube,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_parquet_entry(
    raw_dir: Path,
    rel_path: str,
    dates: list[int],
    stocks: list[str],
    values: list[float],
    column: str,
    *,
    date_type: pa.DataType = pa.int32(),
    drop_column: bool = False,
) -> dict[str, Any]:
    out = raw_dir / rel_path
    out.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, pa.Array] = {
        "date": pa.array(dates, type=date_type),
        "stock": pa.array(stocks, type=pa.string()),
    }
    if not drop_column:
        arrays[column] = pa.array(values, type=pa.float64())
    table = pa.table(arrays)
    pq.write_table(table, out)

    arr = np.asarray(values, dtype=np.float64)
    return {
        "file": rel_path,
        "column": column,
        "rows": len(dates),
        "bytes": out.stat().st_size,
        "sha256": _sha256_file(out),
        "finite_values": int(np.count_nonzero(np.isfinite(arr))),
        "nan_values": int(np.count_nonzero(np.isnan(arr))),
        "positive_infinity": int(np.count_nonzero(np.isposinf(arr))),
        "negative_infinity": int(np.count_nonzero(np.isneginf(arr))),
    }


def _make_synthetic_raw(
    raw_dir: Path,
    *,
    n_days: int = 5,
    stocks: list[str] | None = None,
    n_factors: int = 4,
    include_label: bool = True,
    value_overrides: dict[str, np.ndarray] | None = None,
    label_values: np.ndarray | None = None,
) -> tuple[list[int], list[str], dict[str, np.ndarray]]:
    """生成小型合成 anon400 包（含真实 manifest.json），默认含 A 股交易所顺序（非纯字典序）。"""
    if stocks is None:
        stocks = ["000001", "000002", "300001", "600000", "430017"]
    start = date(2024, 1, 2)
    dates_int = [int((start + timedelta(days=i)).strftime("%Y%m%d")) for i in range(n_days)]
    T, N = len(dates_int), len(stocks)

    row_dates = [d for d in dates_int for _ in stocks]
    row_stocks = [s for _ in dates_int for s in stocks]

    rng = np.random.default_rng(42)
    matrices: dict[str, np.ndarray] = {}
    entries: list[dict[str, Any]] = []

    if include_label:
        lbl = (
            label_values.astype(np.float64)
            if label_values is not None
            else rng.normal(0.0, 0.02, size=(T, N))
        )
        entries.append(
            _write_parquet_entry(
                raw_dir,
                "label/label.parquet",
                row_dates,
                row_stocks,
                lbl.reshape(-1).tolist(),
                "label",
            )
        )

    for fi in range(1, n_factors + 1):
        name = f"factor{fi:03d}"
        if value_overrides is not None and name in value_overrides:
            mat = value_overrides[name].astype(np.float64)
        else:
            mat = rng.normal(float(fi), 1.0, size=(T, N))
            if fi == 1:
                mat[0, 0] = np.nan
            if fi == 2:
                mat[0, 0] = np.nan
                if T > 2 and N > 4:
                    mat[2, 4] = np.nan
            if fi == 3:
                mat[0, 0] = np.nan
        matrices[name] = mat
        entries.append(
            _write_parquet_entry(
                raw_dir,
                f"train/{name}.parquet",
                row_dates,
                row_stocks,
                mat.reshape(-1).tolist(),
                name,
            )
        )

    manifest = {
        "dataset": "synthetic_anon400",
        "start_date": dates_int[0],
        "end_date": dates_int[-1],
        "trading_days": T,
        "stocks": N,
        "factors": n_factors,
        "rows_per_file": T * N,
        "date_type": "int32 YYYYMMDD",
        "stock_type": "string, six-digit stock code",
        "value_type": "float64",
        "missing_values": "IEEE NaN retained",
        "row_order": ["date ascending", "common stock axis"],
        "files": entries,
    }
    (raw_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dates_int, stocks, matrices


def _resign_manifest_file(raw_dir: Path, rel_path: str, *, force_zero_inf: bool = False) -> None:
    manifest_path = raw_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target = raw_dir / rel_path
    tbl = pq.read_table(target)
    for item in manifest["files"]:
        if item["file"] == rel_path:
            item["rows"] = tbl.num_rows
            item["bytes"] = target.stat().st_size
            item["sha256"] = _sha256_file(target)
            if item["column"] in tbl.column_names:
                vals = np.asarray(
                    tbl[item["column"]].to_numpy(zero_copy_only=False), dtype=np.float64
                )
                item["finite_values"] = int(np.count_nonzero(np.isfinite(vals)))
                item["nan_values"] = int(np.count_nonzero(np.isnan(vals)))
                if force_zero_inf:
                    # 模拟清单将 Inf 误计入 finite_values 以触发流式检查
                    item["finite_values"] = int(
                        np.count_nonzero(np.isfinite(vals)) + np.count_nonzero(np.isinf(vals))
                    )
                    item["positive_infinity"] = 0
                    item["negative_infinity"] = 0
                else:
                    item["positive_infinity"] = int(np.count_nonzero(np.isposinf(vals)))
                    item["negative_infinity"] = int(np.count_nonzero(np.isneginf(vals)))
            break
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_build_open_meta_readonly_and_cross_chunk_consistency(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cube_dir = tmp_path / "cube"
    dates_int, raw_stocks, matrices = _make_synthetic_raw(raw_dir, n_days=6, n_factors=4)
    canon_stocks = sorted(raw_stocks)
    canon_idx = [raw_stocks.index(s) for s in canon_stocks]

    with build_anon400_cube(raw_dir, cube_dir, batch_size=7) as cube:
        assert isinstance(cube, Anon400Cube)
        assert cube.shape == (4, 6, 5)
        assert cube.dtype == np.dtype(np.float32)
        assert cube.layout == CUBE_LAYOUT
        assert cube.stocks == tuple(canon_stocks)
        assert cube.factor_names == ("factor001", "factor002", "factor003", "factor004")
        assert len(cube.dates) == 6
        assert cube.dates[0] == "2024-01-02"
        assert cube.dates[-1] == "2024-01-07"
        assert len(dates_int) == 6

        meta = json.loads((cube_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["schema_version"] == CUBE_SCHEMA_VERSION
        assert meta["dtype"] == CUBE_DTYPE
        assert meta["layout"] == "(F, T, N)"
        assert meta["mask_rules"]["min_feature_coverage"] == 0.5
        assert len(meta["manifest_fingerprint"]) == 64
        assert meta["version"]
        assert "natural_coverage" in meta["alignment_summary"]

        # 确认所有对外视图只读
        assert cube.valid_counts.flags.writeable is False
        assert cube.daily_valid_counts.flags.writeable is False
        assert cube.stock_valid_counts.flags.writeable is False
        f0 = cube.read_factor("factor001")
        assert f0.flags.writeable is False
        with pytest.raises(ValueError, match="read-only"):
            f0[0, 0] = 999.0

        # 验证按键映射后的精确数值（含非字典序的 BJSE 代码 430017）
        expected_cube = np.stack(
            [matrices[f"factor{i:03d}"][:, canon_idx].astype(np.float32) for i in range(1, 5)],
            axis=0,
        )
        np.testing.assert_allclose(cube.read_factor_slice(0, 4), expected_cube, equal_nan=True)

        # 跨日期块与跨因子块拼接一致性
        date_chunks = list(cube.iter_date_chunks(chunk_size=2))
        assert [len(c.labels) for c in date_chunks] == [2, 2, 2]
        assert all(c.values.flags.writeable is False for c in date_chunks)
        from_date_chunks = np.concatenate([c.values for c in date_chunks], axis=1)
        np.testing.assert_allclose(from_date_chunks, expected_cube, equal_nan=True)

        factor_chunks = list(cube.iter_factor_chunks(chunk_size=3))
        assert [len(c.labels) for c in factor_chunks] == [3, 1]
        assert all(c.values.flags.writeable is False for c in factor_chunks)
        from_factor_chunks = np.concatenate([c.values for c in factor_chunks], axis=0)
        np.testing.assert_allclose(from_factor_chunks, expected_cube, equal_nan=True)

        # 单日 / 单因子 读取一致
        np.testing.assert_allclose(
            cube.read_date("2024-01-02"), expected_cube[:, 0, :], equal_nan=True
        )
        np.testing.assert_allclose(cube.read_factor(2), expected_cube[2, :, :], equal_nan=True)

        # valid_counts 与 signal_mask 精确一致（(0, 000001) 只有 1/4=0.25 有效，低于 0.5 门槛）
        expected_counts = np.sum(np.isfinite(expected_cube), axis=0, dtype=np.int32)
        np.testing.assert_array_equal(cube.valid_counts, expected_counts)
        sig = cube.build_signal_mask(min_feature_coverage=0.5)
        assert not sig[0, 0]
        assert sig[1, 0]
        np.testing.assert_array_equal(sig, expected_counts / 4.0 >= 0.5)

        # 超大 chunk_size 超过工作集预算必须拒绝
        with pytest.raises(ValueError, match="工作集上限"):
            list(cube.iter_date_chunks(chunk_size=10, max_chunk_bytes=100))

    # 幂等重跑（相同指纹直接复用版本）
    with open_anon400_cube(cube_dir) as before:
        prev_version = before.version
    with build_anon400_cube(raw_dir, cube_dir) as rebuilt:
        assert rebuilt.version == prev_version
    assert not list(tmp_path.glob(f".{cube_dir.name}.staging-*"))


def test_corrupt_manifest_rejected(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cube_dir = tmp_path / "cube"
    _make_synthetic_raw(raw_dir)
    manifest_path = raw_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][1]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(DataAlignmentError, match="SHA256"):
        build_anon400_cube(raw_dir, cube_dir)
    assert not cube_dir.exists()


def test_swapped_stocks_same_date_rejected_and_key_aligned_when_unordered(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cube_dir = tmp_path / "cube"
    dates_int, stocks, matrices = _make_synthetic_raw(raw_dir, n_days=3, n_factors=2)

    # 在 factor002 第 2 日交换前两只股票（值随键移动）
    row_dates = [d for d in dates_int for _ in stocks]
    row_stocks = [s for _ in dates_int for s in stocks]
    row_vals = matrices["factor002"].reshape(-1).tolist()
    swap_base = len(stocks)  # 第 2 日首行
    row_stocks[swap_base], row_stocks[swap_base + 1] = (
        row_stocks[swap_base + 1],
        row_stocks[swap_base],
    )
    row_vals[swap_base], row_vals[swap_base + 1] = row_vals[swap_base + 1], row_vals[swap_base]
    _write_parquet_entry(
        raw_dir, "train/factor002.parquet", row_dates, row_stocks, row_vals, "factor002"
    )
    _resign_manifest_file(raw_dir, "train/factor002.parquet")

    # T16: 默认严格顺序校验必须拒绝并拒绝发布立方体
    with pytest.raises(DataAlignmentError, match="股票轴错位"):
        build_anon400_cube(raw_dir, cube_dir)
    assert not cube_dir.exists()

    # 显式允许无序时，仍严格按 (date, stock) 键对齐，而非盲目 reshape
    canon_stocks = sorted(stocks)
    canon_idx = [stocks.index(s) for s in canon_stocks]
    with build_anon400_cube(raw_dir, cube_dir, strict_order=False) as cube:
        np.testing.assert_allclose(
            cube.read_factor("factor002"),
            matrices["factor002"][:, canon_idx].astype(np.float32),
            equal_nan=True,
        )


def test_missing_column_rejected(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cube_dir = tmp_path / "cube"
    dates_int, stocks, _ = _make_synthetic_raw(raw_dir, n_days=2, n_factors=2)
    row_dates = [d for d in dates_int for _ in stocks]
    row_stocks = [s for _ in dates_int for s in stocks]
    _write_parquet_entry(
        raw_dir,
        "train/factor002.parquet",
        row_dates,
        row_stocks,
        [0.0] * len(row_dates),
        "factor002",
        drop_column=True,
    )
    _resign_manifest_file(raw_dir, "train/factor002.parquet")

    with pytest.raises(DataAlignmentError, match="列名不匹配"):
        build_anon400_cube(raw_dir, cube_dir)
    assert not cube_dir.exists()


def test_missing_leading_zero_rejected(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cube_dir = tmp_path / "cube"
    _make_synthetic_raw(raw_dir, n_days=2, stocks=["1", "000002", "600000"], n_factors=2)

    with pytest.raises(DataAlignmentError, match="前导零"):
        build_anon400_cube(raw_dir, cube_dir)
    assert not cube_dir.exists()


def test_duplicate_keys_and_missing_rows_rejected(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cube_dir = tmp_path / "cube"
    dates_int, stocks, matrices = _make_synthetic_raw(raw_dir, n_days=2, n_factors=2)
    row_dates = [d for d in dates_int for _ in stocks]
    row_stocks = [s for _ in dates_int for s in stocks]
    row_vals = matrices["factor002"].reshape(-1).tolist()
    row_stocks[1] = row_stocks[0]  # 构造重复 (date, stock) 且缺失原 stocks[1]
    _write_parquet_entry(
        raw_dir, "train/factor002.parquet", row_dates, row_stocks, row_vals, "factor002"
    )
    _resign_manifest_file(raw_dir, "train/factor002.parquet")

    with pytest.raises(DataAlignmentError, match="重复"):
        build_anon400_cube(raw_dir, cube_dir, strict_order=False)
    assert not cube_dir.exists()

    with pytest.raises(DataAlignmentError, match="股票轴错位"):
        build_anon400_cube(raw_dir, cube_dir, strict_order=True)
    assert not cube_dir.exists()


def test_inf_and_float32_overflow_rejected(tmp_path: Path) -> None:
    raw_dir_inf = tmp_path / "raw_inf"
    dates_int, stocks, matrices = _make_synthetic_raw(raw_dir_inf, n_days=2, n_factors=2)
    row_dates = [d for d in dates_int for _ in stocks]
    row_stocks = [s for _ in dates_int for s in stocks]
    vals = matrices["factor002"].reshape(-1).tolist()
    vals[0] = float("inf")
    _write_parquet_entry(
        raw_dir_inf, "train/factor002.parquet", row_dates, row_stocks, vals, "factor002"
    )
    _resign_manifest_file(raw_dir_inf, "train/factor002.parquet", force_zero_inf=False)
    with pytest.raises(DataAlignmentError, match="无穷值"):
        build_anon400_cube(raw_dir_inf, tmp_path / "cube_inf")

    # 清单谎报 0 个 Inf 时，流式检查仍拦截
    _resign_manifest_file(raw_dir_inf, "train/factor002.parquet", force_zero_inf=True)
    with pytest.raises(DataAlignmentError, match="无穷值"):
        build_anon400_cube(raw_dir_inf, tmp_path / "cube_inf")

    # 有限 float64 但超过 float32 上限（溢出为 Inf）
    raw_dir_ovf = tmp_path / "raw_ovf"
    dates_int, stocks, matrices = _make_synthetic_raw(raw_dir_ovf, n_days=2, n_factors=2)
    row_dates = [d for d in dates_int for _ in stocks]
    row_stocks = [s for _ in dates_int for s in stocks]
    vals = matrices["factor002"].reshape(-1).tolist()
    vals[0] = 1e40
    _write_parquet_entry(
        raw_dir_ovf, "train/factor002.parquet", row_dates, row_stocks, vals, "factor002"
    )
    _resign_manifest_file(raw_dir_ovf, "train/factor002.parquet")
    with pytest.raises(DataAlignmentError, match="溢出"):
        build_anon400_cube(raw_dir_ovf, tmp_path / "cube_ovf")


def test_interrupted_rebuild_preserves_prior_valid_cube(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    cube_dir = tmp_path / "cube"
    _make_synthetic_raw(raw_dir, n_days=3, n_factors=2)

    with build_anon400_cube(raw_dir, cube_dir) as initial:
        initial_version = initial.version
        initial_data = initial.read_factor_slice(0, 2).copy()
    meta_bytes_before = (cube_dir / "meta.json").read_bytes()

    # 模拟发布 meta.json 阶段发生中断
    original_replace = os.replace

    def fail_meta_replace(src: str | Path, dst: str | Path) -> None:
        if Path(dst) == cube_dir / "meta.json":
            raise OSError("simulated crash during meta publish")
        original_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_meta_replace)
    with pytest.raises(OSError, match="simulated crash"):
        build_anon400_cube(raw_dir, cube_dir, force=True)

    # 确认旧有效立方体完整保留，且未残留 staging/未发布版本目录
    assert (cube_dir / "meta.json").read_bytes() == meta_bytes_before
    assert not list(tmp_path.glob(f".{cube_dir.name}.staging-*"))
    version_dirs = [p.name for p in cube_dir.iterdir() if p.is_dir()]
    assert version_dirs == [initial_version]

    with open_anon400_cube(cube_dir) as recovered:
        assert recovered.version == initial_version
        np.testing.assert_allclose(recovered.read_factor_slice(0, 2), initial_data, equal_nan=True)

    # 截断 memmap 后必须被 open_anon400_cube 拒绝
    meta_doc = json.loads((cube_dir / "meta.json").read_text(encoding="utf-8"))
    mmap_path = cube_dir / meta_doc["cube_file"]
    with mmap_path.open("r+b") as stream:
        stream.truncate(mmap_path.stat().st_size - 4)
    with pytest.raises(DataAlignmentError, match="字节数损坏"):
        open_anon400_cube(cube_dir)


def test_alignment_diagnostics_rq_and_barra(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cube_dir = tmp_path / "cube"
    stocks = ["000001", "000002", "300001", "430017"]
    f1 = np.array([[1.0, 2.0, np.nan, 4.0], [1.0, 2.0, 3.0, 4.0], [1.0, np.nan, 3.0, 4.0]])
    f2 = np.array([[1.0, np.nan, np.nan, 4.0], [1.0, 2.0, 3.0, 4.0], [1.0, np.nan, 3.0, 4.0]])
    _make_synthetic_raw(
        raw_dir,
        n_days=3,
        stocks=stocks,
        n_factors=2,
        value_overrides={"factor001": f1, "factor002": f2},
    )

    # 构造 rq Panel（含 .XSHE/.XSHG 后缀，缺 430017 北交所代码，多 600519）
    rq_panel = Panel(
        dates=np.array(["2024-01-02", "2024-01-03", "2024-01-05"], dtype="datetime64[D]"),
        symbols=["000001.XSHE", "000002.XSHE", "300001.XSHE", "600519.XSHG"],
        fields={"close": np.ones((3, 4), dtype=np.float64, order="F")},
        mask=np.array(
            [
                [True, True, True, True],
                [True, True, False, True],
                [True, True, True, True],
            ],
            dtype=bool,
        ),
    )

    # 构造 barra 派生目录（仅写 panel_daily.parquet 轻量列）
    barra_dir = tmp_path / "barra_panel"
    barra_dir.mkdir()
    barra_df = pl.DataFrame(
        {
            "trading_date": [date(2024, 1, 2)] * 4 + [date(2024, 1, 3)] * 4,
            "symbol": ["000001", "000002", "300001", "430017"] * 2,
            "in_universe": [True, True, False, True, True, True, True, True],
        }
    )
    barra_df.write_parquet(barra_dir / "panel_daily.parquet")

    with build_anon400_cube(
        raw_dir, cube_dir, rq_panel=rq_panel, barra_panel=barra_dir, min_feature_coverage=1.0
    ) as cube:
        summary = cube.alignment_summary
        rq_diag = summary["references"]["rq"]
        assert rq_diag["matched_dates"] == 2
        assert rq_diag["matched_stocks"] == 3
        assert rq_diag["unmatched_cube_stocks"]["reasons"] == {"bjse_code": 1}
        assert rq_diag["unmatched_ref_stocks"]["reasons"] == {"not_in_reference_universe": 1}
        assert rq_diag["common_universe"]["common_grid_cells"] == 6
        # common dates = [2024-01-02, 2024-01-03], common stocks = [000001, 000002, 300001]
        # rq in_universe = 5 cells; 2024-01-02/000002 below threshold (1/2), 2024-01-02/300001 missing (0/2)
        reasons = rq_diag["common_universe"]["unmatched_cell_reasons"]
        assert reasons["ref_in_univ_but_cube_missing"] == 1
        assert reasons["ref_in_univ_but_cube_below_threshold"] == 1

        barra_diag = summary["references"]["barra"]
        assert barra_diag["matched_dates"] == 2
        assert barra_diag["matched_stocks"] == 4
        assert barra_diag["stock_match_rate_vs_cube"] == 1.0
        # common day 0: both_valid=[T,F,F,T]=2; day 1: both_valid=[T,T,T,T]=4 -> 6/8
        assert barra_diag["common_universe"]["both_valid_rate"] == pytest.approx(6 / 8)


def test_future_label_perturbation_invariance(tmp_path: Path) -> None:
    raw_a = tmp_path / "raw_a"
    raw_b = tmp_path / "raw_b"
    cube_a_dir = tmp_path / "cube_a"
    cube_b_dir = tmp_path / "cube_b"

    _, stocks, matrices = _make_synthetic_raw(raw_a, n_days=5, n_factors=4)
    perturbed_label = np.full((5, len(stocks)), np.nan, dtype=np.float64)
    perturbed_label[:2, :] = 0.05  # 仅扰动标签，且末尾全 NaN
    _make_synthetic_raw(
        raw_b,
        n_days=5,
        stocks=stocks,
        n_factors=4,
        value_overrides=matrices,
        label_values=perturbed_label,
    )

    with (
        build_anon400_cube(raw_a, cube_a_dir) as cube_a,
        build_anon400_cube(raw_b, cube_b_dir) as cube_b,
    ):
        np.testing.assert_array_equal(cube_a.valid_counts, cube_b.valid_counts)
        np.testing.assert_array_equal(cube_a.build_signal_mask(), cube_b.build_signal_mask())
        np.testing.assert_allclose(
            cube_a.read_factor_slice(0, 4), cube_b.read_factor_slice(0, 4), equal_nan=True
        )


def test_corrupt_meta_and_missing_row_rejected(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    cube_dir = tmp_path / "cube"
    dates_int, stocks, matrices = _make_synthetic_raw(raw_dir, n_days=2, n_factors=2)

    # 截断/损坏 meta.json
    cube_dir.mkdir()
    (cube_dir / "meta.json").write_text("{broken json", encoding="utf-8")
    with pytest.raises(DataAlignmentError, match="无法解析"):
        open_anon400_cube(cube_dir)

    # 缺行（更新 manifest rows_per_file 不变，让 factor002 少一行）
    row_dates = [d for d in dates_int for _ in stocks][:-1]
    row_stocks = [s for _ in dates_int for s in stocks][:-1]
    row_vals = matrices["factor002"].reshape(-1).tolist()[:-1]
    _write_parquet_entry(
        raw_dir, "train/factor002.parquet", row_dates, row_stocks, row_vals, "factor002"
    )
    _resign_manifest_file(raw_dir, "train/factor002.parquet")
    with pytest.raises(DataAlignmentError, match="rows"):
        build_anon400_cube(raw_dir, tmp_path / "cube_missing_row")


def test_large_string_stock_column_and_unordered_first_factor(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_large"
    cube_dir = tmp_path / "cube_large"
    _, stocks, matrices = _make_synthetic_raw(raw_dir, n_days=3, n_factors=2)
    canon_stocks = sorted(stocks)
    canon_idx = [stocks.index(s) for s in canon_stocks]

    # 使用 pa.large_string() 重写全部 parquet 文件（模拟 Polars 默认输出）
    for rel_path, col in (
        ("label/label.parquet", "label"),
        ("train/factor001.parquet", "factor001"),
        ("train/factor002.parquet", "factor002"),
    ):
        tbl = pq.read_table(raw_dir / rel_path)
        new_tbl = pa.table(
            {
                "date": tbl["date"],
                "stock": tbl["stock"].cast(pa.large_string()),
                col: tbl[col],
            }
        )
        pq.write_table(new_tbl, raw_dir / rel_path)
        _resign_manifest_file(raw_dir, rel_path)

    with build_anon400_cube(raw_dir, cube_dir, strict_order=True) as cube:
        np.testing.assert_allclose(
            cube.read_factor("factor001"),
            matrices["factor001"][:, canon_idx].astype(np.float32),
            equal_nan=True,
        )

    # 打乱首个因子文件（跨日期交错）并在 strict_order=False 下验证按键对齐
    raw_unord = tmp_path / "raw_unord"
    cube_unord = tmp_path / "cube_unord"
    dates_u, stocks_u, mats_u = _make_synthetic_raw(raw_unord, n_days=3, n_factors=2)
    row_dates = [d for d in dates_u for _ in stocks_u]
    row_stocks = [s for _ in dates_u for s in stocks_u]
    row_vals = mats_u["factor001"].reshape(-1).tolist()
    perm = list(reversed(range(len(row_dates))))
    _write_parquet_entry(
        raw_unord,
        "train/factor001.parquet",
        [row_dates[i] for i in perm],
        [row_stocks[i] for i in perm],
        [row_vals[i] for i in perm],
        "factor001",
    )
    _resign_manifest_file(raw_unord, "train/factor001.parquet")

    canon_u = sorted(stocks_u)
    canon_u_idx = [stocks_u.index(s) for s in canon_u]
    with build_anon400_cube(raw_unord, cube_unord, strict_order=False) as cube:
        np.testing.assert_allclose(
            cube.read_factor("factor001"),
            mats_u["factor001"][:, canon_u_idx].astype(np.float32),
            equal_nan=True,
        )
