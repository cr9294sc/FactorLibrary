"""anon400 独立派生立方体（float32 memmap, layout=(F, T, N)）构建与只读分块读取。

设计约束：
- 绝不将 400 列注入 core.Panel 或 Rust Engine；
- 分列 Parquet 流式写入独立派生目录的 float32 memmap，顺序 ``(F, T, N)``；
- 暂存目录建于目标目录同级，校验完成且 fsync 后，最后以 ``write_json_atomic`` 发布 ``meta.json``；
- 逐块严格校验日期、六位零填充股票代码、顺序、重复、缺行、轴错位与无穷值（含 float32 溢出）；
- 所有写入均通过显式 ``(date, stock)`` 键映射定位，禁止仅凭 shape 相同直接 reshape；
- 所有对外 memmap 视图均为只读（``flags.writeable == False``），分块工作集默认 < 512 MiB（硬上限 < 2 GiB）。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from factorlib.core.errors import DataAlignmentError
from factorlib.core.io import write_json_atomic
from factorlib.core.preprocess import universe_mask as combine_universe_mask

_logger = logging.getLogger(__name__)

CUBE_SCHEMA_VERSION = "anon400_cube_v1"
CUBE_LAYOUT = "(F, T, N)"
CUBE_DTYPE = "float32"
DEFAULT_MIN_FEATURE_COVERAGE = 0.5
DEFAULT_MAX_CHUNK_BYTES = 512 * 1024 * 1024
HARD_MAX_CHUNK_BYTES = 2 * 1024 * 1024 * 1024 - 1
DEFAULT_BATCH_SIZE = 500_000

_VALUES_FILENAME = "values.mmap"
_VALID_COUNTS_FILENAME = "valid_counts.npy"
_META_FILENAME = "meta.json"
_HASH_CHUNK_BYTES = 4 * 1024 * 1024
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SYM6_RE = re.compile(r"^[0-9]{6}$")
_ISO_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAMPLE_LIMIT = 10

__all__ = [
    "CUBE_DTYPE",
    "CUBE_LAYOUT",
    "CUBE_SCHEMA_VERSION",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_CHUNK_BYTES",
    "DEFAULT_MIN_FEATURE_COVERAGE",
    "HARD_MAX_CHUNK_BYTES",
    "Anon400Cube",
    "Anon400CubeChunk",
    "build_anon400_cube",
    "open_anon400_cube",
]


@dataclass(frozen=True)
class Anon400CubeChunk:
    """只读分块切片视图。"""

    axis: Literal["date", "factor"]
    start: int
    stop: int
    labels: tuple[str, ...]
    values: np.ndarray


@dataclass(frozen=True)
class _ManifestFileEntry:
    rel_path: str
    full_path: Path
    column: str
    rows: int
    size_bytes: int
    sha256: str
    finite_values: int
    nan_values: int
    positive_infinity: int
    negative_infinity: int


@dataclass(frozen=True)
class _ValidatedManifest:
    fingerprint: str
    dataset: str
    start_date: int
    end_date: int
    trading_days: int
    stocks: int
    factors: int
    rows_per_file: int
    factor_entries: tuple[_ManifestFileEntry, ...]
    label_entries: tuple[_ManifestFileEntry, ...]


@dataclass(frozen=True)
class _ReferenceAxis:
    name: str
    dates_iso: tuple[str, ...]
    stocks_sym6: tuple[str, ...]
    mask: np.ndarray | None
    invalid_stock_codes: int


def _reject_json_constant(token: str) -> Any:
    raise DataAlignmentError(f"JSON 中存在非法常量: {token}")


def _load_json_dict(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise DataAlignmentError(f"缺少 {label}: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
        obj = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise DataAlignmentError(f"无法解析 {label} ({path}): {exc}") from exc
    if not isinstance(obj, dict):
        raise DataAlignmentError(f"{label} 顶层必须是 JSON 对象: {path}")
    return obj


def _require_non_bool_int(mapping: Mapping[str, Any], key: str, *, ctx: str) -> int:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise DataAlignmentError(f"{ctx} 字段 {key!r} 必须是整数，实际为 {val!r}")
    return val


def _require_str(mapping: Mapping[str, Any], key: str, *, ctx: str) -> str:
    val = mapping.get(key)
    if not isinstance(val, str) or not val:
        raise DataAlignmentError(f"{ctx} 字段 {key!r} 必须是非空字符串，实际为 {val!r}")
    return val


def _parse_yyyymmdd_int(val: int, *, ctx: str) -> date:
    if isinstance(val, bool) or val < 10000101 or val > 99991231:
        raise DataAlignmentError(f"{ctx} 日期整数非法: {val!r}")
    year, rem = divmod(int(val), 10000)
    month, day = divmod(rem, 100)
    try:
        return date(year, month, day)
    except ValueError as exc:
        raise DataAlignmentError(f"{ctx} 日期 {val} 不是有效日历日: {exc}") from exc


def _yyyymmdd_to_iso(val: int, *, ctx: str) -> str:
    return _parse_yyyymmdd_int(val, ctx=ctx).isoformat()


def _validate_iso_date(val: Any, *, ctx: str) -> str:
    if not isinstance(val, str) or not _ISO_DATE_RE.match(val):
        raise DataAlignmentError(f"{ctx} 日期格式必须是 YYYY-MM-DD，实际为 {val!r}")
    try:
        date.fromisoformat(val)
    except ValueError as exc:
        raise DataAlignmentError(f"{ctx} 日期 {val!r} 不是有效日历日: {exc}") from exc
    return val


def _validate_sym6(val: Any, *, ctx: str) -> str:
    if not isinstance(val, str):
        raise DataAlignmentError(f"{ctx} 股票代码必须是字符串，实际为 {val!r}")
    if _SYM6_RE.match(val):
        return val
    if val.isdigit() and 0 < len(val) < 6:
        raise DataAlignmentError(f"{ctx} 股票代码 {val!r} 不是六位数字（疑似丢失前导零）")
    raise DataAlignmentError(f"{ctx} 股票代码 {val!r} 不是合法六位数字字符串")


def _normalize_ref_date_to_iso(val: Any) -> str:
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    if isinstance(val, np.datetime64):
        return str(val.astype("datetime64[D]"))
    if isinstance(val, (int, np.integer)) and not isinstance(val, bool):
        return _yyyymmdd_to_iso(int(val), ctx="reference_date")
    s = str(val).strip()
    if len(s) == 8 and s.isdigit():
        return _yyyymmdd_to_iso(int(s), ctx="reference_date")
    return _validate_iso_date(s[:10], ctx="reference_date")


def _normalize_ref_sym6(val: Any) -> str | None:
    s = str(val).strip()
    if "." in s:
        s = s.split(".", 1)[0]
    if _SYM6_RE.match(s):
        return s
    return None


def _resolve_safe_relative(base_dir: Path, rel_path: str, *, ctx: str) -> Path:
    if not rel_path or rel_path.startswith("/") or "\\" in rel_path:
        raise DataAlignmentError(f"{ctx} 必须是安全相对路径: {rel_path!r}")
    rel = Path(rel_path)
    if rel.is_absolute() or ".." in rel.parts or not rel.name:
        raise DataAlignmentError(f"{ctx} 包含非法路径段: {rel_path!r}")
    base_resolved = base_dir.resolve()
    full_resolved = (base_resolved / rel).resolve()
    if not full_resolved.is_relative_to(base_resolved):
        raise DataAlignmentError(f"{ctx} 越出目录边界: {rel_path!r}")
    return full_resolved


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _sync_directory(directory: Path) -> None:
    if os.name != "posix":
        return
    try:
        fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        _logger.warning("无法同步目录 %s", directory, exc_info=True)


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _validate_manifest(raw_dir: Path, *, verify_sha256: bool) -> _ValidatedManifest:
    manifest_path = raw_dir / "manifest.json"
    doc = _load_json_dict(manifest_path, label="manifest.json")

    canonical_bytes = json.dumps(
        doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    fingerprint = hashlib.sha256(canonical_bytes).hexdigest()

    dataset = doc.get("dataset", "anon400")
    if not isinstance(dataset, str) or not dataset:
        raise DataAlignmentError(f"manifest.dataset 非法: {dataset!r}")

    start_date = _require_non_bool_int(doc, "start_date", ctx="manifest")
    end_date = _require_non_bool_int(doc, "end_date", ctx="manifest")
    start_dt = _parse_yyyymmdd_int(start_date, ctx="manifest.start_date")
    end_dt = _parse_yyyymmdd_int(end_date, ctx="manifest.end_date")
    if start_dt > end_dt:
        raise DataAlignmentError(f"manifest start_date ({start_date}) 大于 end_date ({end_date})")

    trading_days = _require_non_bool_int(doc, "trading_days", ctx="manifest")
    stocks = _require_non_bool_int(doc, "stocks", ctx="manifest")
    factors = _require_non_bool_int(doc, "factors", ctx="manifest")
    rows_per_file = _require_non_bool_int(doc, "rows_per_file", ctx="manifest")
    if trading_days <= 0 or stocks <= 0 or factors <= 0 or rows_per_file <= 0:
        raise DataAlignmentError("manifest 中 trading_days/stocks/factors/rows_per_file 必须 > 0")
    if trading_days * stocks != rows_per_file:
        raise DataAlignmentError(
            f"manifest rows_per_file ({rows_per_file}) != trading_days ({trading_days}) * stocks ({stocks})"
        )

    files_raw = doc.get("files")
    if not isinstance(files_raw, list) or not files_raw:
        raise DataAlignmentError("manifest.files 必须是非空列表")

    seen_files: set[str] = set()
    seen_columns: set[str] = set()
    factor_entries: list[_ManifestFileEntry] = []
    label_entries: list[_ManifestFileEntry] = []

    for idx, item in enumerate(files_raw):
        ctx = f"manifest.files[{idx}]"
        if not isinstance(item, dict):
            raise DataAlignmentError(f"{ctx} 必须是对象")
        rel_path = _require_str(item, "file", ctx=ctx)
        column = _require_str(item, "column", ctx=ctx)
        if rel_path in seen_files:
            raise DataAlignmentError(f"{ctx} 文件路径重复: {rel_path!r}")
        if column in seen_columns:
            raise DataAlignmentError(f"{ctx} 列名重复: {column!r}")
        seen_files.add(rel_path)
        seen_columns.add(column)

        full_path = _resolve_safe_relative(raw_dir, rel_path, ctx=ctx)
        if not full_path.is_file():
            raise DataAlignmentError(f"{ctx} 文件不存在: {full_path}")

        rows = _require_non_bool_int(item, "rows", ctx=ctx)
        size_bytes = _require_non_bool_int(item, "bytes", ctx=ctx)
        finite_values = _require_non_bool_int(item, "finite_values", ctx=ctx)
        nan_values = _require_non_bool_int(item, "nan_values", ctx=ctx)
        pos_inf = _require_non_bool_int(item, "positive_infinity", ctx=ctx)
        neg_inf = _require_non_bool_int(item, "negative_infinity", ctx=ctx)

        if rows != rows_per_file:
            raise DataAlignmentError(
                f"{ctx} rows ({rows}) != manifest.rows_per_file ({rows_per_file})"
            )
        if size_bytes < 0 or min(finite_values, nan_values, pos_inf, neg_inf) < 0:
            raise DataAlignmentError(f"{ctx} 计数/字节数不得为负")
        if finite_values + nan_values + pos_inf + neg_inf != rows:
            raise DataAlignmentError(
                f"{ctx} 数值计数之和 ({finite_values + nan_values + pos_inf + neg_inf}) != rows ({rows})"
            )
        if pos_inf > 0 or neg_inf > 0:
            raise DataAlignmentError(
                f"{ctx} ({rel_path}) 声明包含无穷值: +inf={pos_inf}, -inf={neg_inf}"
            )

        sha_expected = item.get("sha256", "")
        if verify_sha256:
            if not isinstance(sha_expected, str) or not _HEX64_RE.match(sha_expected):
                raise DataAlignmentError(f"{ctx} sha256 非法: {sha_expected!r}")
        elif not isinstance(sha_expected, str):
            raise DataAlignmentError(f"{ctx} sha256 必须是字符串")

        actual_size = full_path.stat().st_size
        if actual_size != size_bytes:
            raise DataAlignmentError(
                f"{ctx} ({rel_path}) 文件大小不匹配: 实际 {actual_size} != 清单 {size_bytes}"
            )
        if verify_sha256:
            actual_sha = _sha256_file(full_path)
            if actual_sha != sha_expected:
                raise DataAlignmentError(
                    f"{ctx} ({rel_path}) SHA256 不匹配: 实际 {actual_sha} != 清单 {sha_expected}"
                )

        entry = _ManifestFileEntry(
            rel_path=rel_path,
            full_path=full_path,
            column=column,
            rows=rows,
            size_bytes=size_bytes,
            sha256=sha_expected,
            finite_values=finite_values,
            nan_values=nan_values,
            positive_infinity=pos_inf,
            negative_infinity=neg_inf,
        )
        if column == "label":
            label_entries.append(entry)
        else:
            factor_entries.append(entry)

    if len(factor_entries) != factors:
        raise DataAlignmentError(
            f"manifest.factors ({factors}) 与实际因子文件数量 ({len(factor_entries)}) 不一致"
        )

    return _ValidatedManifest(
        fingerprint=fingerprint,
        dataset=dataset,
        start_date=start_date,
        end_date=end_date,
        trading_days=trading_days,
        stocks=stocks,
        factors=factors,
        rows_per_file=rows_per_file,
        factor_entries=tuple(factor_entries),
        label_entries=tuple(label_entries),
    )


def _open_and_check_schema(entry: _ManifestFileEntry) -> pq.ParquetFile:
    try:
        pf = pq.ParquetFile(entry.full_path)
    except (OSError, pa.ArrowException) as exc:
        raise DataAlignmentError(f"无法打开 Parquet 文件 {entry.rel_path}: {exc}") from exc

    schema = pf.schema_arrow
    expected_cols = ["date", "stock", entry.column]
    if schema.names != expected_cols:
        raise DataAlignmentError(
            f"{entry.rel_path} 列名不匹配: 实际 {schema.names} != 期望 {expected_cols}"
        )
    if pf.metadata.num_rows != entry.rows:
        raise DataAlignmentError(
            f"{entry.rel_path} 行数不匹配: 实际 {pf.metadata.num_rows} != 清单 {entry.rows}"
        )

    date_type = schema.field("date").type
    if not (pa.types.is_int32(date_type) or pa.types.is_int64(date_type)):
        raise DataAlignmentError(
            f"{entry.rel_path} date 列必须是 int32/int64 YYYYMMDD，实际为 {date_type}"
        )
    stock_type = schema.field("stock").type
    if not (pa.types.is_string(stock_type) or pa.types.is_large_string(stock_type)):
        raise DataAlignmentError(f"{entry.rel_path} stock 列必须是 string，实际为 {stock_type}")
    val_type = schema.field(entry.column).type
    if not pa.types.is_floating(val_type):
        raise DataAlignmentError(
            f"{entry.rel_path} 值列 {entry.column!r} 必须是浮点类型，实际为 {val_type}"
        )
    return pf


def _validate_stock_array_strict(stock_arr: pa.Array, *, ctx: str) -> list[str]:
    if stock_arr.null_count > 0:
        raise DataAlignmentError(f"{ctx} stock 列存在空值 ({stock_arr.null_count} 个)")
    uniques = list(dict.fromkeys(stock_arr.to_pylist()))
    for code in uniques:
        _validate_sym6(code, ctx=ctx)
    return [str(x) for x in uniques]


def _validate_date_array_strict(date_arr: pa.Array, *, ctx: str) -> np.ndarray:
    if date_arr.null_count > 0:
        raise DataAlignmentError(f"{ctx} date 列存在空值 ({date_arr.null_count} 个)")
    vals = np.asarray(date_arr.to_numpy(zero_copy_only=False), dtype=np.int64)
    for d in np.unique(vals):
        _parse_yyyymmdd_int(int(d), ctx=ctx)
    return vals


def _extract_reference_grid(
    entry: _ManifestFileEntry,
    manifest: _ValidatedManifest,
    *,
    strict_order: bool = True,
    batch_size: int,
) -> tuple[np.ndarray, list[str], list[str], np.ndarray]:
    """从首个因子文件读取并校验完整 (dates, stocks) 基准轴。

    返回:
        ``ref_dates_int``: 升序 int64 YYYYMMDD 日期数组，长度 ``T``；
        ``ref_stocks``: 原始公共股票轴顺序（与数据行顺序一致），长度 ``N``；
        ``canonical_stocks``: 升序规范股票代码列表，长度 ``N``；
        ``ref_to_canonical``: int32 数组，将 ``ref_stocks[j]`` 映射到 ``canonical_stocks`` 下标。
    """
    pf = _open_and_check_schema(entry)
    dates_set: set[int] = set()
    stocks_seen: set[str] = set()
    first_date_stocks: list[str] = []
    first_date_val: int | None = None
    collecting_first_block = True

    try:
        batches = pf.iter_batches(batch_size=batch_size, columns=["date", "stock"])
        for batch in batches:
            d_arr = batch.column(0)
            s_arr = batch.column(1)
            d_vals = _validate_date_array_strict(d_arr, ctx=entry.rel_path)
            s_uniques = _validate_stock_array_strict(s_arr, ctx=entry.rel_path)

            for d in np.unique(d_vals):
                dates_set.add(int(d))
            stocks_seen.update(s_uniques)

            if collecting_first_block:
                s_py = s_arr.to_pylist()
                if first_date_val is None and len(d_vals) > 0:
                    first_date_val = int(d_vals[0])
                for d_i, s_i in zip(d_vals.tolist(), s_py, strict=True):
                    if d_i == first_date_val:
                        first_date_stocks.append(s_i)
                    else:
                        collecting_first_block = False
                        break
    except pa.ArrowException as exc:
        raise DataAlignmentError(f"读取基准轴文件 {entry.rel_path} 失败: {exc}") from exc

    ref_dates = np.array(sorted(dates_set), dtype=np.int64)
    if len(ref_dates) != manifest.trading_days:
        raise DataAlignmentError(
            f"{entry.rel_path} 交易日数量 ({len(ref_dates)}) != manifest.trading_days ({manifest.trading_days})"
        )
    if int(ref_dates[0]) != manifest.start_date or int(ref_dates[-1]) != manifest.end_date:
        raise DataAlignmentError(
            f"{entry.rel_path} 日期范围 [{ref_dates[0]}, {ref_dates[-1]}] "
            f"!= manifest [{manifest.start_date}, {manifest.end_date}]"
        )

    if len(stocks_seen) != manifest.stocks:
        raise DataAlignmentError(
            f"{entry.rel_path} 股票数量 ({len(stocks_seen)}) != manifest.stocks ({manifest.stocks})"
        )
    if strict_order:
        if (
            len(first_date_stocks) != manifest.stocks
            or len(set(first_date_stocks)) != manifest.stocks
        ):
            raise DataAlignmentError(
                f"{entry.rel_path} 首日 ({first_date_val}) 股票轴存在缺失或重复 "
                f"(行={len(first_date_stocks)}, 去重={len(set(first_date_stocks))}, 期望={manifest.stocks})"
            )
        ref_stocks = first_date_stocks
    else:
        ref_stocks = sorted(stocks_seen)

    canonical_stocks = sorted(ref_stocks)
    canon_idx = {sym: i for i, sym in enumerate(canonical_stocks)}
    ref_to_canonical = np.array([canon_idx[s] for s in ref_stocks], dtype=np.int32)
    return ref_dates, ref_stocks, canonical_stocks, ref_to_canonical


def _diagnose_order_mismatch(
    entry: _ManifestFileEntry,
    batch_dates: np.ndarray,
    batch_stocks: pa.Array,
    row_offset: int,
    expected_date: int,
    expected_stock: str,
) -> DataAlignmentError:
    actual_dates = batch_dates.tolist()
    actual_stocks = batch_stocks.to_pylist()
    for local_i, (d_i, s_i) in enumerate(zip(actual_dates, actual_stocks, strict=True)):
        if d_i != expected_date or s_i != expected_stock:
            return DataAlignmentError(
                f"{entry.rel_path} 在第 {row_offset + local_i} 行发生轴错位或键不匹配: "
                f"实际 (date={d_i}, stock={s_i!r}) != 期望 (date={expected_date}, stock={expected_stock!r})"
            )
    return DataAlignmentError(
        f"{entry.rel_path} 在第 {row_offset} 行发生轴错位: 期望 (date={expected_date}, stock={expected_stock!r})"
    )


def _check_and_convert_values(
    val_arr: pa.Array,
    *,
    ctx: str,
) -> tuple[np.ndarray, int, int]:
    """检查非有限值与 float32 溢出，返回 ``(vals_f32, finite_count, nan_count)``。"""
    vals64 = np.asarray(val_arr.to_numpy(zero_copy_only=False), dtype=np.float64)
    if val_arr.null_count > 0:
        # Arrow null 在 to_numpy 时可能转为 NaN，但整数/非浮点已在上游拦截
        vals64 = np.where(
            np.asarray(val_arr.is_null().to_numpy(zero_copy_only=False)), np.nan, vals64
        )
    pos_inf = int(np.count_nonzero(np.isposinf(vals64)))
    neg_inf = int(np.count_nonzero(np.isneginf(vals64)))
    if pos_inf > 0 or neg_inf > 0:
        raise DataAlignmentError(f"{ctx} 检测到无穷值: +inf={pos_inf}, -inf={neg_inf}")

    fin64 = np.isfinite(vals64)
    with np.errstate(over="ignore"):
        vals32 = vals64.astype(np.float32)
    overflow = int(np.count_nonzero(fin64 & ~np.isfinite(vals32)))
    if overflow > 0:
        raise DataAlignmentError(
            f"{ctx} 检测到 {overflow} 个有限 float64 数值在转换为 float32 时溢出为 Inf"
        )
    finite_count = int(np.count_nonzero(fin64))
    nan_count = len(vals64) - finite_count
    return vals32, finite_count, nan_count


def _stream_aligned_file(
    entry: _ManifestFileEntry,
    *,
    ref_dates: np.ndarray,
    ref_stocks_pa: pa.Array,
    date_to_idx: dict[int, int],
    stock_to_idx: dict[str, int],
    ref_to_canonical: np.ndarray,
    strict_order: bool,
    batch_size: int,
    write_values: bool,
) -> tuple[np.ndarray | None, int, int]:
    """流式校验单列 Parquet 并按键写入 (T, N) float32 矩阵。"""
    T = len(ref_dates)
    N = len(ref_to_canonical)
    total_expected = T * N
    pf = _open_and_check_schema(entry)

    out_mat = np.full((T, N), np.nan, dtype=np.float32, order="C") if write_values else None
    seen = np.zeros(total_expected, dtype=bool) if not strict_order else None

    row_cursor = 0
    total_finite = 0
    total_nan = 0

    try:
        batches = pf.iter_batches(batch_size=batch_size, columns=["date", "stock", entry.column])
        for batch in batches:
            m = batch.num_rows
            if m == 0:
                continue
            if row_cursor + m > total_expected:
                raise DataAlignmentError(f"{entry.rel_path} 行数超出期望网格 {total_expected}")

            d_arr = batch.column(0)
            s_arr = batch.column(1)
            v_arr = batch.column(2)

            if d_arr.null_count > 0:
                raise DataAlignmentError(f"{entry.rel_path} date 列存在空值")
            if s_arr.null_count > 0:
                raise DataAlignmentError(f"{entry.rel_path} stock 列存在空值")
            if pa.types.is_large_string(s_arr.type):
                s_arr = s_arr.cast(pa.string())

            d_np = np.asarray(d_arr.to_numpy(zero_copy_only=False), dtype=np.int64)
            vals32, fin_cnt, nan_cnt = _check_and_convert_values(
                v_arr, ctx=f"{entry.rel_path}[row {row_cursor}:{row_cursor + m}]"
            )
            total_finite += fin_cnt
            total_nan += nan_cnt

            if strict_order:
                pos = 0
                while pos < m:
                    global_row = row_cursor + pos
                    t_idx = global_row // N
                    c0 = global_row % N
                    seg = min(m - pos, N - c0)
                    expected_d = int(ref_dates[t_idx])

                    d_seg = d_np[pos : pos + seg]
                    if not bool(np.all(d_seg == expected_d)):
                        first_bad = int(np.flatnonzero(d_seg != expected_d)[0])
                        _validate_date_array_strict(d_arr.slice(pos, seg), ctx=entry.rel_path)
                        _validate_stock_array_strict(s_arr.slice(pos, seg), ctx=entry.rel_path)
                        raise _diagnose_order_mismatch(
                            entry,
                            d_seg[first_bad : first_bad + 1],
                            s_arr.slice(pos + first_bad, 1),
                            global_row + first_bad,
                            expected_d,
                            str(ref_stocks_pa[c0 + first_bad].as_py()),
                        )

                    s_seg = s_arr.slice(pos, seg)
                    exp_s_seg = ref_stocks_pa.slice(c0, seg)
                    if not s_seg.equals(exp_s_seg):
                        _validate_stock_array_strict(s_seg, ctx=entry.rel_path)
                        actual_list = s_seg.to_pylist()
                        expected_list = exp_s_seg.to_pylist()
                        first_bad = next(
                            (
                                i
                                for i, (a, e) in enumerate(
                                    zip(actual_list, expected_list, strict=True)
                                )
                                if a != e
                            ),
                            None,
                        )
                        if first_bad is None:
                            raise DataAlignmentError(
                                f"{entry.rel_path} 在第 {global_row} 行 (date={expected_d}) "
                                f"股票列 Arrow 类型不一致: 实际 {s_seg.type} != 期望 {exp_s_seg.type}"
                            )
                        raise DataAlignmentError(
                            f"{entry.rel_path} 在第 {global_row + first_bad} 行 (date={expected_d}) "
                            f"发生股票轴错位: 实际 {actual_list[first_bad]!r} != 期望 {expected_list[first_bad]!r}"
                        )

                    if out_mat is not None:
                        c_idx = ref_to_canonical[c0 : c0 + seg]
                        out_mat[t_idx, c_idx] = vals32[pos : pos + seg]
                    pos += seg
            else:
                _validate_date_array_strict(d_arr, ctx=entry.rel_path)
                _validate_stock_array_strict(s_arr, ctx=entry.rel_path)
                s_py = s_arr.to_pylist()
                t_indices = np.empty(m, dtype=np.int64)
                n_indices = np.empty(m, dtype=np.int64)
                for i, (d_i, s_i) in enumerate(zip(d_np.tolist(), s_py, strict=True)):
                    ti = date_to_idx.get(d_i)
                    if ti is None:
                        raise DataAlignmentError(
                            f"{entry.rel_path} 存在未知日期键 {d_i} (row {row_cursor + i})"
                        )
                    ni = stock_to_idx.get(s_i)
                    if ni is None:
                        raise DataAlignmentError(
                            f"{entry.rel_path} 存在未知股票键 {s_i!r} (row {row_cursor + i})"
                        )
                    t_indices[i] = ti
                    n_indices[i] = ni

                linear = t_indices * N + n_indices
                assert seen is not None
                if np.unique(linear).size != m:
                    raise DataAlignmentError(
                        f"{entry.rel_path} 在批次 [{row_cursor}:{row_cursor + m}] 内存在重复 (date, stock) 键"
                    )
                if np.any(seen[linear]):
                    dup_pos = int(np.flatnonzero(seen[linear])[0])
                    raise DataAlignmentError(
                        f"{entry.rel_path} 存在跨批次重复键: "
                        f"(date={d_np[dup_pos]}, stock={s_py[dup_pos]!r})"
                    )
                seen[linear] = True
                if out_mat is not None:
                    out_mat[t_indices, n_indices] = vals32

            row_cursor += m
    except pa.ArrowException as exc:
        raise DataAlignmentError(f"流式读取 {entry.rel_path} 失败: {exc}") from exc

    if row_cursor != total_expected:
        raise DataAlignmentError(
            f"{entry.rel_path} 实际读取行数 ({row_cursor}) != 期望网格 ({total_expected})"
        )
    if seen is not None and not bool(np.all(seen)):
        missing_count = int(np.count_nonzero(~seen))
        raise DataAlignmentError(f"{entry.rel_path} 缺少 {missing_count} 个 (date, stock) 网格行")
    if total_finite != entry.finite_values or total_nan != entry.nan_values:
        raise DataAlignmentError(
            f"{entry.rel_path} 数值统计与清单不一致: "
            f"实际 finite={total_finite}, nan={total_nan}; "
            f"清单 finite={entry.finite_values}, nan={entry.nan_values}"
        )

    return out_mat, total_finite, total_nan


def _classify_unmatched_stock(code: str) -> str:
    if not _SYM6_RE.match(code):
        return "invalid_format"
    if code.startswith(("4", "8", "92")):
        return "bjse_code"
    if not code.startswith(("0", "3", "6")):
        return "non_a_share_prefix"
    return "not_in_reference_universe"


def _bucket_unmatched_stocks(codes: Sequence[str]) -> dict[str, int]:
    buckets: dict[str, int] = {}
    for code in codes:
        reason = _classify_unmatched_stock(code)
        buckets[reason] = buckets.get(reason, 0) + 1
    return buckets


def _summarize_counts(vec: np.ndarray) -> dict[str, float]:
    if vec.size == 0:
        return {"min": 0.0, "median": 0.0, "max": 0.0, "mean": 0.0}
    return {
        "min": float(np.min(vec)),
        "median": float(np.median(vec)),
        "max": float(np.max(vec)),
        "mean": float(np.mean(vec)),
    }


def _extract_reference_axis(ref: Any, *, name: str) -> _ReferenceAxis:
    if isinstance(ref, (str, Path)):
        panel_dir = Path(ref)
        panel_pq = panel_dir / "panel_daily.parquet"
        if not panel_pq.is_file():
            raise DataAlignmentError(f"参考面板 {name} 缺少 panel_daily.parquet: {panel_pq}")
        try:
            lf = pl.scan_parquet(panel_pq)
            cols = set(lf.collect_schema().names())
            needed = ["trading_date", "symbol"]
            has_univ = "in_universe" in cols
            if has_univ:
                needed.append("in_universe")
            if not {"trading_date", "symbol"} <= cols:
                raise DataAlignmentError(f"参考面板 {name} 缺少 trading_date 或 symbol 列")
            df = lf.select(needed).collect()
        except (OSError, pl.exceptions.PolarsError) as exc:
            raise DataAlignmentError(f"读取参考面板 {name} ({panel_pq}) 失败: {exc}") from exc

        raw_dates = sorted(df["trading_date"].unique().to_list())
        dates_iso = tuple(_normalize_ref_date_to_iso(d) for d in raw_dates)
        raw_syms = sorted(df["symbol"].unique().to_list())
        invalid_syms = 0
        sym_pairs: list[tuple[Any, str]] = []
        for s in raw_syms:
            norm = _normalize_ref_sym6(s)
            if norm is None:
                invalid_syms += 1
            else:
                sym_pairs.append((s, norm))
        dedup_syms = sorted({norm for _, norm in sym_pairs})
        dedup_idx = {norm: i for i, norm in enumerate(dedup_syms)}
        mask: np.ndarray | None = None
        if has_univ:
            d_map = {d: i for i, d in enumerate(raw_dates)}
            s_map = {raw: dedup_idx[norm] for raw, norm in sym_pairs}
            mask = np.zeros((len(dates_iso), len(dedup_syms)), dtype=bool)
            sub = (
                df.filter(pl.col("in_universe").fill_null(False))
                .with_columns(
                    [
                        pl.col("trading_date").replace_strict(d_map, default=None).alias("_ti"),
                        pl.col("symbol").replace_strict(s_map, default=None).alias("_si"),
                    ]
                )
                .drop_nulls(["_ti", "_si"])
            )
            if sub.height > 0:
                ti = sub["_ti"].cast(pl.Int64).to_numpy()
                si = sub["_si"].cast(pl.Int64).to_numpy()
                mask[ti, si] = True
        return _ReferenceAxis(
            name=name,
            dates_iso=dates_iso,
            stocks_sym6=tuple(dedup_syms),
            mask=mask,
            invalid_stock_codes=invalid_syms,
        )

    raw_dates_attr = getattr(ref, "dates", None)
    raw_symbols_attr = getattr(ref, "symbols", None)
    if raw_dates_attr is None or raw_symbols_attr is None:
        raise DataAlignmentError(f"参考面板 {name} 缺少 dates/symbols 属性")

    dates_list = [_normalize_ref_date_to_iso(d) for d in list(raw_dates_attr)]
    raw_symbols_list = list(raw_symbols_attr)
    invalid_syms = 0
    valid_col_indices: list[int] = []
    valid_syms6: list[str] = []
    for idx, s in enumerate(raw_symbols_list):
        norm = _normalize_ref_sym6(s)
        if norm is None:
            invalid_syms += 1
        else:
            valid_col_indices.append(idx)
            valid_syms6.append(norm)

    mask_attr = getattr(ref, "mask", None)
    if mask_attr is None:
        mask_attr = getattr(ref, "base_univ_mask", None)

    mask_arr: np.ndarray | None = None
    if mask_attr is not None:
        raw_mask = np.asarray(mask_attr, dtype=bool)
        if raw_mask.shape != (len(dates_list), len(raw_symbols_list)):
            raise DataAlignmentError(
                f"参考面板 {name} 掩码形状 {raw_mask.shape} 与 ({len(dates_list)}, {len(raw_symbols_list)}) 不匹配"
            )
        mask_arr = raw_mask[:, valid_col_indices]

    return _ReferenceAxis(
        name=name,
        dates_iso=tuple(dates_list),
        stocks_sym6=tuple(valid_syms6),
        mask=mask_arr,
        invalid_stock_codes=invalid_syms,
    )


def _compute_alignment_vs_reference(
    cube_dates: Sequence[str],
    cube_stocks: Sequence[str],
    valid_counts: np.ndarray,
    n_factors: int,
    min_feature_coverage: float,
    ref: _ReferenceAxis,
) -> dict[str, Any]:
    cube_date_map = {d: i for i, d in enumerate(cube_dates)}
    cube_stock_map = {s: j for j, s in enumerate(cube_stocks)}
    ref_date_map = {d: i for i, d in enumerate(ref.dates_iso)}
    ref_stock_map = {s: j for j, s in enumerate(ref.stocks_sym6)}

    common_dates = sorted(set(cube_date_map) & set(ref_date_map))
    common_stocks = sorted(set(cube_stock_map) & set(ref_stock_map))
    unmatched_cube_dates = sorted(set(cube_date_map) - set(ref_date_map))
    unmatched_ref_dates = sorted(set(ref_date_map) - set(cube_date_map))
    unmatched_cube_stocks = sorted(set(cube_stock_map) - set(ref_stock_map))
    unmatched_ref_stocks = sorted(set(ref_stock_map) - set(cube_stock_map))

    cube_t, cube_n = valid_counts.shape
    cube_any = valid_counts > 0
    cube_sig = cube_any & (valid_counts / n_factors >= min_feature_coverage)

    common_t_cube = np.array([cube_date_map[d] for d in common_dates], dtype=np.int64)
    common_n_cube = np.array([cube_stock_map[s] for s in common_stocks], dtype=np.int64)
    common_cells = len(common_dates) * len(common_stocks)

    common_stats: dict[str, Any] = {
        "common_dates": len(common_dates),
        "common_stocks": len(common_stocks),
        "common_grid_cells": common_cells,
    }
    if common_cells > 0:
        sub_any = cube_any[np.ix_(common_t_cube, common_n_cube)]
        sub_sig = cube_sig[np.ix_(common_t_cube, common_n_cube)]
        common_stats["cube_any_valid_rate"] = float(np.mean(sub_any))
        common_stats["cube_signal_valid_rate"] = float(np.mean(sub_sig))
        if ref.mask is not None:
            common_t_ref = np.array([ref_date_map[d] for d in common_dates], dtype=np.int64)
            common_n_ref = np.array([ref_stock_map[s] for s in common_stocks], dtype=np.int64)
            sub_ref = ref.mask[np.ix_(common_t_ref, common_n_ref)]
            both_valid = sub_ref & sub_sig
            ref_in_cnt = int(np.count_nonzero(sub_ref))
            both_cnt = int(np.count_nonzero(both_valid))
            missing_cnt = int(np.count_nonzero(sub_ref & ~sub_any))
            below_cnt = int(np.count_nonzero(sub_ref & sub_any & ~sub_sig))
            cube_only_cnt = int(np.count_nonzero(~sub_ref & sub_sig))
            neither_cnt = int(np.count_nonzero(~sub_ref & ~sub_sig))
            common_stats["ref_in_universe_rate"] = float(ref_in_cnt / common_cells)
            common_stats["both_valid_rate"] = float(both_cnt / common_cells)
            common_stats["common_universe_cell_match_rate"] = (
                float(both_cnt / ref_in_cnt) if ref_in_cnt > 0 else None
            )
            common_stats["unmatched_cell_reasons"] = {
                "ref_in_univ_but_cube_missing": missing_cnt,
                "ref_in_univ_but_cube_below_threshold": below_cnt,
                "cube_signal_valid_but_ref_out_of_univ": cube_only_cnt,
                "neither_valid": neither_cnt,
            }
    else:
        common_stats["cube_any_valid_rate"] = 0.0
        common_stats["cube_signal_valid_rate"] = 0.0

    return {
        "reference_name": ref.name,
        "cube_dates": cube_t,
        "reference_dates": len(ref.dates_iso),
        "matched_dates": len(common_dates),
        "date_match_rate_vs_cube": float(len(common_dates) / cube_t) if cube_t else 0.0,
        "date_match_rate_vs_ref": float(len(common_dates) / len(ref.dates_iso))
        if ref.dates_iso
        else 0.0,
        "unmatched_cube_dates": {
            "count": len(unmatched_cube_dates),
            "sample": unmatched_cube_dates[:_SAMPLE_LIMIT],
        },
        "unmatched_ref_dates": {
            "count": len(unmatched_ref_dates),
            "sample": unmatched_ref_dates[:_SAMPLE_LIMIT],
        },
        "cube_stocks": cube_n,
        "reference_stocks": len(ref.stocks_sym6),
        "reference_invalid_stock_codes": ref.invalid_stock_codes,
        "matched_stocks": len(common_stocks),
        "stock_match_rate_vs_cube": float(len(common_stocks) / cube_n) if cube_n else 0.0,
        "stock_match_rate_vs_ref": (
            float(len(common_stocks) / len(ref.stocks_sym6)) if ref.stocks_sym6 else 0.0
        ),
        "unmatched_cube_stocks": {
            "count": len(unmatched_cube_stocks),
            "sample": unmatched_cube_stocks[:_SAMPLE_LIMIT],
            "reasons": _bucket_unmatched_stocks(unmatched_cube_stocks),
        },
        "unmatched_ref_stocks": {
            "count": len(unmatched_ref_stocks),
            "sample": unmatched_ref_stocks[:_SAMPLE_LIMIT],
            "reasons": _bucket_unmatched_stocks(unmatched_ref_stocks),
        },
        "cube_natural_coverage": {
            "any_valid_rate": float(np.mean(cube_any)),
            "signal_valid_rate": float(np.mean(cube_sig)),
        },
        "reference_natural_coverage": (
            float(np.mean(ref.mask)) if ref.mask is not None and ref.mask.size > 0 else None
        ),
        "common_universe": common_stats,
    }


def _compute_alignment_summary(
    cube_dates: Sequence[str],
    cube_stocks: Sequence[str],
    valid_counts: np.ndarray,
    n_factors: int,
    min_feature_coverage: float,
    *,
    rq_panel: Any | None = None,
    barra_panel: Any | None = None,
) -> dict[str, Any]:
    cube_any = valid_counts > 0
    cube_sig = cube_any & (valid_counts / n_factors >= min_feature_coverage)
    daily_any_stocks = np.count_nonzero(cube_any, axis=1)
    daily_sig_stocks = np.count_nonzero(cube_sig, axis=1)
    stock_any_days = np.count_nonzero(cube_any, axis=0)
    stock_sig_days = np.count_nonzero(cube_sig, axis=0)

    references: dict[str, Any] = {}
    for ref_name, ref_obj in (("rq", rq_panel), ("barra", barra_panel)):
        if ref_obj is None:
            continue
        axis = _extract_reference_axis(ref_obj, name=ref_name)
        references[ref_name] = _compute_alignment_vs_reference(
            cube_dates, cube_stocks, valid_counts, n_factors, min_feature_coverage, axis
        )

    return {
        "natural_coverage": {
            "total_cells": int(valid_counts.size),
            "cells_with_any_valid_feature": int(np.count_nonzero(cube_any)),
            "cells_meeting_signal_threshold": int(np.count_nonzero(cube_sig)),
            "any_valid_rate": float(np.mean(cube_any)),
            "signal_valid_rate": float(np.mean(cube_sig)),
            "mean_valid_feature_fraction": float(np.mean(valid_counts / n_factors)),
            "daily_any_valid_stocks": _summarize_counts(daily_any_stocks),
            "daily_signal_valid_stocks": _summarize_counts(daily_sig_stocks),
            "stock_any_valid_days": _summarize_counts(stock_any_days),
            "stock_signal_valid_days": _summarize_counts(stock_sig_days),
        },
        "references": references,
    }


def _can_discard_version(meta_path: Path, version: str) -> bool:
    try:
        current = json.loads(meta_path.read_bytes())
    except FileNotFoundError:
        return True
    except ValueError:
        _logger.warning("清单 %s 无效，安全清理未发布版本 %s", meta_path, version, exc_info=True)
        return True
    except OSError:
        _logger.warning("无法读取清单 %s，保留版本 %s", meta_path, version, exc_info=True)
        return False
    return not isinstance(current, dict) or current.get("version") != version


def _safe_extract_existing_version(meta_path: Path) -> str | None:
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_bytes())
    except (OSError, ValueError):
        return None
    ver = data.get("version") if isinstance(data, dict) else None
    if isinstance(ver, str) and _SAFE_SEGMENT_RE.match(ver):
        return ver
    return None


def _validate_coverage(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"min_feature_coverage 必须是 [0, 1] 浮点数，实际为 {value!r}")
    out = float(value)
    if not np.isfinite(out) or not (0.0 <= out <= 1.0):
        raise ValueError(f"min_feature_coverage 必须在 [0, 1] 内，实际为 {value!r}")
    return out


class Anon400Cube:
    """anon400 独立派生立方体的只读分块读取器。

    底层为磁盘上的 float32 memmap（布局 ``(F, T, N)``）与预累计的 ``(T, N)`` int32
    有效特征计数矩阵。所有对外暴露的数组视图均强制只读（``flags.writeable == False``）。
    """

    def __init__(
        self,
        root_dir: Path,
        meta: dict[str, Any],
        values: np.memmap,
        valid_counts: np.ndarray,
    ) -> None:
        self._root_dir = root_dir
        self._meta = meta
        self._dates: tuple[str, ...] = tuple(meta["dates"])
        self._stocks: tuple[str, ...] = tuple(meta["stocks"])
        self._factor_names: tuple[str, ...] = tuple(meta["factor_names"])
        self._date_to_idx = {d: i for i, d in enumerate(self._dates)}
        self._factor_to_idx = {name: i for i, name in enumerate(self._factor_names)}
        self._values: np.memmap | None = values
        self._valid_counts: np.ndarray | None = valid_counts
        self._daily_valid_counts = np.sum(valid_counts, axis=1, dtype=np.int64)
        self._daily_valid_counts.setflags(write=False)
        self._stock_valid_counts = np.sum(valid_counts, axis=0, dtype=np.int64)
        self._stock_valid_counts.setflags(write=False)

    def __enter__(self) -> Anon400Cube:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """释放只读 memmap 引用。"""
        self._values = None
        self._valid_counts = None

    def _require_open(self) -> tuple[np.memmap, np.ndarray]:
        if self._values is None or self._valid_counts is None:
            raise ValueError("Anon400Cube 已关闭，无法读取")
        return self._values, self._valid_counts

    @property
    def root_dir(self) -> Path:
        return self._root_dir

    @property
    def meta(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._meta))

    @property
    def dates(self) -> tuple[str, ...]:
        return self._dates

    @property
    def stocks(self) -> tuple[str, ...]:
        return self._stocks

    @property
    def factor_names(self) -> tuple[str, ...]:
        return self._factor_names

    @property
    def shape(self) -> tuple[int, int, int]:
        return (len(self._factor_names), len(self._dates), len(self._stocks))

    @property
    def n_factors(self) -> int:
        return len(self._factor_names)

    @property
    def n_dates(self) -> int:
        return len(self._dates)

    @property
    def n_stocks(self) -> int:
        return len(self._stocks)

    @property
    def dtype(self) -> np.dtype[np.float32]:
        return np.dtype(np.float32)

    @property
    def layout(self) -> str:
        return CUBE_LAYOUT

    @property
    def manifest_fingerprint(self) -> str:
        return str(self._meta["manifest_fingerprint"])

    @property
    def version(self) -> str:
        return str(self._meta["version"])

    @property
    def mask_rules(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._meta["mask_rules"]))

    @property
    def min_feature_coverage(self) -> float:
        return float(self._meta["mask_rules"]["min_feature_coverage"])

    @property
    def alignment_summary(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._meta["alignment_summary"]))

    @property
    def valid_counts(self) -> np.ndarray:
        """只读 ``(T, N)`` int32 有效特征计数矩阵。"""
        _, counts = self._require_open()
        return counts

    @property
    def daily_valid_counts(self) -> np.ndarray:
        """只读 ``(T,)`` int64，每日跨股票有效 ``(factor, stock)`` 计数合计。"""
        return self._daily_valid_counts

    @property
    def stock_valid_counts(self) -> np.ndarray:
        """只读 ``(N,)`` int64，每只股票跨交易日有效 ``(factor, date)`` 计数合计。"""
        return self._stock_valid_counts

    def read_factor(self, factor: str | int) -> np.ndarray:
        """返回单个因子的只读 ``(T, N)`` float32 视图。"""
        values, _ = self._require_open()
        if isinstance(factor, str):
            idx = self._factor_to_idx.get(factor)
            if idx is None:
                raise KeyError(f"未找到因子 {factor!r}")
        else:
            if isinstance(factor, bool) or not (0 <= factor < self.n_factors):
                raise IndexError(f"因子下标越界: {factor!r}")
            idx = factor
        view = values[idx, :, :]
        view.setflags(write=False)
        return view

    def read_date(self, date_key: str | int) -> np.ndarray:
        """返回单个交易日的只读 ``(F, N)`` float32 视图。"""
        values, _ = self._require_open()
        if isinstance(date_key, str):
            iso = _normalize_ref_date_to_iso(date_key)
            idx = self._date_to_idx.get(iso)
            if idx is None:
                raise KeyError(f"未找到交易日 {date_key!r}")
        else:
            if isinstance(date_key, bool) or not (0 <= date_key < self.n_dates):
                raise IndexError(f"交易日下标越界: {date_key!r}")
            idx = date_key
        view = values[:, idx, :]
        view.setflags(write=False)
        return view

    def read_date_slice(self, start: int, stop: int) -> np.ndarray:
        """返回 ``[start, stop)`` 日期区间的只读 ``(F, stop - start, N)`` float32 视图。"""
        values, _ = self._require_open()
        s, e = self._validate_slice(start, stop, self.n_dates, axis="date")
        view = values[:, s:e, :]
        view.setflags(write=False)
        return view

    def read_factor_slice(self, start: int, stop: int) -> np.ndarray:
        """返回 ``[start, stop)`` 因子区间的只读 ``(stop - start, T, N)`` float32 视图。"""
        values, _ = self._require_open()
        s, e = self._validate_slice(start, stop, self.n_factors, axis="factor")
        view = values[s:e, :, :]
        view.setflags(write=False)
        return view

    def iter_date_chunks(
        self,
        chunk_size: int | None = None,
        *,
        start: int = 0,
        stop: int | None = None,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    ) -> Iterator[Anon400CubeChunk]:
        """按日期轴分块迭代，每块返回只读 ``(F, chunk_t, N)`` float32 视图。"""
        values, _ = self._require_open()
        end = self.n_dates if stop is None else stop
        s, e = self._validate_slice(start, end, self.n_dates, axis="date")
        slice_bytes = self.n_factors * self.n_stocks * 4
        step = self._resolve_chunk_size(
            chunk_size, slice_bytes=slice_bytes, max_chunk_bytes=max_chunk_bytes, axis="date"
        )
        for cur in range(s, e, step):
            nxt = min(cur + step, e)
            view = values[:, cur:nxt, :]
            view.setflags(write=False)
            yield Anon400CubeChunk(
                axis="date",
                start=cur,
                stop=nxt,
                labels=self._dates[cur:nxt],
                values=view,
            )

    def iter_factor_chunks(
        self,
        chunk_size: int | None = None,
        *,
        start: int = 0,
        stop: int | None = None,
        max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
    ) -> Iterator[Anon400CubeChunk]:
        """按因子轴分块迭代，每块返回只读 ``(chunk_f, T, N)`` float32 视图。"""
        values, _ = self._require_open()
        end = self.n_factors if stop is None else stop
        s, e = self._validate_slice(start, end, self.n_factors, axis="factor")
        slice_bytes = self.n_dates * self.n_stocks * 4
        step = self._resolve_chunk_size(
            chunk_size, slice_bytes=slice_bytes, max_chunk_bytes=max_chunk_bytes, axis="factor"
        )
        for cur in range(s, e, step):
            nxt = min(cur + step, e)
            view = values[cur:nxt, :, :]
            view.setflags(write=False)
            yield Anon400CubeChunk(
                axis="factor",
                start=cur,
                stop=nxt,
                labels=self._factor_names[cur:nxt],
                values=view,
            )

    def build_signal_mask(
        self,
        base_universe: np.ndarray | None = None,
        *,
        trading_mask: np.ndarray | None = None,
        listed_mask: np.ndarray | None = None,
        min_feature_coverage: float | None = None,
    ) -> np.ndarray:
        """构造严格因果的 ``signal_mask`` 布尔矩阵 ``(T, N)``。

        仅依赖预累计的 T 日有效特征计数 ``valid_counts`` 以及调用方传入的 T 日已知掩码，
        绝不访问未来标签或未来交易日状态。
        """
        _, counts = self._require_open()
        threshold = (
            self.min_feature_coverage
            if min_feature_coverage is None
            else _validate_coverage(min_feature_coverage)
        )
        tn_shape = (self.n_dates, self.n_stocks)
        base = np.ones(tn_shape, dtype=bool) if base_universe is None else np.asarray(base_universe)
        if base.shape != tn_shape:
            raise ValueError(
                f"base_universe 形状 {base.shape} 与 ({tn_shape[0]}, {tn_shape[1]}) 不匹配"
            )
        pool = combine_universe_mask(base, trading_mask=trading_mask, listed_mask=listed_mask)
        return pool & (counts > 0) & (counts / self.n_factors >= threshold)

    @staticmethod
    def _validate_slice(start: int, stop: int, limit: int, *, axis: str) -> tuple[int, int]:
        if isinstance(start, bool) or isinstance(stop, bool):
            raise ValueError(f"{axis} 切片边界必须是整数")
        if start < 0 or stop > limit or start > stop:
            raise ValueError(f"{axis} 切片 [{start}, {stop}) 超出有效范围 [0, {limit})")
        return int(start), int(stop)

    @staticmethod
    def _resolve_chunk_size(
        chunk_size: int | None,
        *,
        slice_bytes: int,
        max_chunk_bytes: int,
        axis: str,
    ) -> int:
        if isinstance(max_chunk_bytes, bool) or max_chunk_bytes <= 0:
            raise ValueError("max_chunk_bytes 必须是正整数")
        budget = min(int(max_chunk_bytes), HARD_MAX_CHUNK_BYTES)
        if slice_bytes > budget:
            raise ValueError(
                f"单个 {axis} 切片体积 {slice_bytes} 字节已超过工作集上限 {budget} 字节"
            )
        if chunk_size is None:
            return max(1, budget // max(1, slice_bytes))
        if isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError(f"{axis} chunk_size 必须是正整数")
        if chunk_size * slice_bytes > budget:
            raise ValueError(
                f"{axis} chunk_size={chunk_size} 需要 {chunk_size * slice_bytes} 字节，"
                f"超过工作集上限 {budget} 字节"
            )
        return int(chunk_size)


def open_anon400_cube(cube_dir: str | Path) -> Anon400Cube:
    """打开并严格校验已发布的 anon400 派生立方体目录。"""
    root = Path(cube_dir)
    if not root.is_dir():
        raise DataAlignmentError(f"anon400 立方体目录不存在: {root}")

    meta = _load_json_dict(root / _META_FILENAME, label="cube meta.json")
    if meta.get("schema_version") != CUBE_SCHEMA_VERSION:
        raise DataAlignmentError(
            f"不支持的 cube schema_version: {meta.get('schema_version')!r} "
            f"(期望 {CUBE_SCHEMA_VERSION!r})"
        )
    version = _require_str(meta, "version", ctx="cube meta.json")
    if not _SAFE_SEGMENT_RE.match(version):
        raise DataAlignmentError(f"cube meta.json version 非法: {version!r}")
    if meta.get("dtype") != CUBE_DTYPE:
        raise DataAlignmentError(f"cube dtype 必须为 {CUBE_DTYPE!r}，实际 {meta.get('dtype')!r}")
    if meta.get("layout") != CUBE_LAYOUT:
        raise DataAlignmentError(f"cube layout 必须为 {CUBE_LAYOUT!r}，实际 {meta.get('layout')!r}")
    fingerprint = _require_str(meta, "manifest_fingerprint", ctx="cube meta.json")
    if not _HEX64_RE.match(fingerprint):
        raise DataAlignmentError(f"cube manifest_fingerprint 非法: {fingerprint!r}")

    dates_raw = meta.get("dates")
    stocks_raw = meta.get("stocks")
    factors_raw = meta.get("factor_names")
    if not isinstance(dates_raw, list) or not dates_raw:
        raise DataAlignmentError("cube meta.json dates 必须是非空列表")
    if not isinstance(stocks_raw, list) or not stocks_raw:
        raise DataAlignmentError("cube meta.json stocks 必须是非空列表")
    if not isinstance(factors_raw, list) or not factors_raw:
        raise DataAlignmentError("cube meta.json factor_names 必须是非空列表")

    dates = [_validate_iso_date(d, ctx="cube meta.json dates") for d in dates_raw]
    if any(dates[i] >= dates[i + 1] for i in range(len(dates) - 1)):
        raise DataAlignmentError("cube meta.json dates 必须严格升序且无重复")
    stocks = [_validate_sym6(s, ctx="cube meta.json stocks") for s in stocks_raw]
    if len(set(stocks)) != len(stocks):
        raise DataAlignmentError("cube meta.json stocks 存在重复代码")
    if not all(isinstance(f, str) and f for f in factors_raw) or len(set(factors_raw)) != len(
        factors_raw
    ):
        raise DataAlignmentError("cube meta.json factor_names 存在空值或重复")

    F, T, N = len(factors_raw), len(dates), len(stocks)
    shape = meta.get("shape")
    if shape != [F, T, N]:
        raise DataAlignmentError(f"cube meta.json shape {shape!r} 与 [{F}, {T}, {N}] 不一致")

    mask_rules = meta.get("mask_rules")
    if not isinstance(mask_rules, dict) or "min_feature_coverage" not in mask_rules:
        raise DataAlignmentError("cube meta.json 缺少有效 mask_rules")
    try:
        _validate_coverage(mask_rules["min_feature_coverage"])
    except ValueError as exc:
        raise DataAlignmentError(f"cube meta.json mask_rules 非法: {exc}") from exc

    if not isinstance(meta.get("alignment_summary"), dict):
        raise DataAlignmentError("cube meta.json 缺少 alignment_summary")

    cube_rel = _require_str(meta, "cube_file", ctx="cube meta.json")
    counts_rel = _require_str(meta, "valid_counts_file", ctx="cube meta.json")
    cube_path = _resolve_safe_relative(root, cube_rel, ctx="cube meta.json cube_file")
    counts_path = _resolve_safe_relative(root, counts_rel, ctx="cube meta.json valid_counts_file")

    expected_bytes = F * T * N * 4
    if not cube_path.is_file():
        raise DataAlignmentError(f"cube 数据文件不存在: {cube_path}")
    actual_bytes = cube_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise DataAlignmentError(
            f"cube 数据文件字节数损坏: 实际 {actual_bytes} != 期望 {expected_bytes}"
        )

    if not counts_path.is_file():
        raise DataAlignmentError(f"cube 有效计数文件不存在: {counts_path}")
    try:
        valid_counts = np.load(counts_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise DataAlignmentError(f"无法读取 valid_counts 文件 {counts_path}: {exc}") from exc
    if valid_counts.shape != (T, N) or valid_counts.dtype != np.dtype(np.int32):
        raise DataAlignmentError(
            f"valid_counts 维度/类型异常: 实际 shape={valid_counts.shape}, dtype={valid_counts.dtype}; "
            f"期望 ({T}, {N}), int32"
        )
    if valid_counts.size > 0 and (int(np.min(valid_counts)) < 0 or int(np.max(valid_counts)) > F):
        raise DataAlignmentError("valid_counts 数值超出 [0, F] 合法范围")

    try:
        values = np.memmap(cube_path, dtype=np.float32, mode="r", shape=(F, T, N), order="C")
    except (OSError, ValueError) as exc:
        raise DataAlignmentError(f"无法以只读模式打开 memmap {cube_path}: {exc}") from exc
    values.setflags(write=False)
    valid_counts.setflags(write=False)

    return Anon400Cube(root, meta, values, valid_counts)


def _write_memmap_and_counts(
    staging_dir: Path,
    manifest: _ValidatedManifest,
    *,
    ref_dates: np.ndarray,
    ref_stocks: list[str],
    canonical_stocks: list[str],
    ref_to_canonical: np.ndarray,
    strict_order: bool,
    batch_size: int,
) -> tuple[np.ndarray, list[str]]:
    F = manifest.factors
    T = len(ref_dates)
    N = len(canonical_stocks)

    date_to_idx = {int(d): i for i, d in enumerate(ref_dates.tolist())}
    stock_to_idx = {s: i for i, s in enumerate(canonical_stocks)}
    ref_stocks_pa = pa.array(ref_stocks, type=pa.string())

    cube_path = staging_dir / _VALUES_FILENAME
    counts_path = staging_dir / _VALID_COUNTS_FILENAME
    valid_counts = np.zeros((T, N), dtype=np.int32, order="C")
    factor_names: list[str] = []

    mm: np.memmap | None = np.memmap(
        cube_path, dtype=np.float32, mode="w+", shape=(F, T, N), order="C"
    )
    try:
        for f_idx, entry in enumerate(manifest.factor_entries):
            mat, _, _ = _stream_aligned_file(
                entry,
                ref_dates=ref_dates,
                ref_stocks_pa=ref_stocks_pa,
                date_to_idx=date_to_idx,
                stock_to_idx=stock_to_idx,
                ref_to_canonical=ref_to_canonical,
                strict_order=strict_order,
                batch_size=batch_size,
                write_values=True,
            )
            assert mat is not None
            mm[f_idx, :, :] = mat
            valid_counts += np.isfinite(mat).astype(np.int32)
            factor_names.append(entry.column)

        # 同时校验 manifest 登记的 label 文件键顺序与非有限值，但不写入特征立方体
        for label_entry in manifest.label_entries:
            _stream_aligned_file(
                label_entry,
                ref_dates=ref_dates,
                ref_stocks_pa=ref_stocks_pa,
                date_to_idx=date_to_idx,
                stock_to_idx=stock_to_idx,
                ref_to_canonical=ref_to_canonical,
                strict_order=strict_order,
                batch_size=batch_size,
                write_values=False,
            )

        mm.flush()
    finally:
        mm = None

    _fsync_file(cube_path)

    with counts_path.open("wb") as stream:
        np.save(stream, valid_counts, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())

    return valid_counts, factor_names


def _verify_staged_artifacts(staging_dir: Path, *, F: int, T: int, N: int) -> None:
    cube_path = staging_dir / _VALUES_FILENAME
    counts_path = staging_dir / _VALID_COUNTS_FILENAME
    expected_bytes = F * T * N * 4
    if not cube_path.is_file() or cube_path.stat().st_size != expected_bytes:
        raise DataAlignmentError(
            f"暂存 memmap 字节数校验失败: {cube_path} 期望 {expected_bytes} 字节"
        )
    mm_check: np.memmap | None = np.memmap(
        cube_path, dtype=np.float32, mode="r", shape=(F, T, N), order="C"
    )
    try:
        # 首尾及中间采样核验无无穷值写入（全量已在流式阶段逐批检查）
        if F > 0 and T > 0 and N > 0:
            for fi in (0, F // 2, F - 1):
                if np.any(np.isinf(mm_check[fi, 0, :])) or np.any(np.isinf(mm_check[fi, -1, :])):
                    raise DataAlignmentError(f"暂存 memmap 在因子 {fi} 检测到无穷值")
    finally:
        mm_check = None

    counts_check = np.load(counts_path, mmap_mode="r", allow_pickle=False)
    if counts_check.shape != (T, N) or counts_check.dtype != np.dtype(np.int32):
        raise DataAlignmentError("暂存 valid_counts 形状或 dtype 校验失败")
    if counts_check.size > 0 and (int(np.min(counts_check)) < 0 or int(np.max(counts_check)) > F):
        raise DataAlignmentError("暂存 valid_counts 值超出 [0, F]")


def build_anon400_cube(
    raw_dir: str | Path,
    output_dir: str | Path,
    *,
    rq_panel: Any | None = None,
    barra_panel: Any | None = None,
    min_feature_coverage: float = DEFAULT_MIN_FEATURE_COVERAGE,
    verify_sha256: bool = True,
    strict_order: bool = True,
    batch_size: int = DEFAULT_BATCH_SIZE,
    force: bool = False,
    keep_previous: bool = False,
) -> Anon400Cube:
    """将 anon400 分列 Parquet 流式构建为独立的 ``(F, T, N)`` float32 memmap 立方体。

    原子发布协议：
    1. 校验 ``manifest.json`` 及全部文件元数据/SHA256；
    2. 在 ``output_dir`` 同级临时目录流式写入 ``values.mmap`` 与 ``valid_counts.npy``；
    3. 刷新、fsync 并校验暂存产物后，将其移入 ``output_dir/version-<id>``；
    4. 最后以 ``write_json_atomic`` 发布 ``output_dir/meta.json``；
    5. 任意步骤失败均清理未发布暂存目录，绝不覆盖既有有效立方体。
    """
    src_dir = Path(raw_dir)
    out_dir = Path(output_dir)
    threshold = _validate_coverage(min_feature_coverage)
    if isinstance(batch_size, bool) or batch_size <= 0:
        raise ValueError(f"batch_size 必须是正整数，实际为 {batch_size!r}")
    if not src_dir.is_dir():
        raise DataAlignmentError(f"anon400 原始目录不存在: {src_dir}")

    manifest = _validate_manifest(src_dir, verify_sha256=verify_sha256)
    meta_path = out_dir / _META_FILENAME

    # 若目标已发布，优先校验既有版本（损坏时拒绝静默覆盖）
    previous_version: str | None = None
    if meta_path.exists() and not force:
        existing = open_anon400_cube(out_dir)
        requested_refs = [
            name for name, obj in (("rq", rq_panel), ("barra", barra_panel)) if obj is not None
        ]
        existing_refs = existing.alignment_summary.get("references", {})
        if (
            existing.manifest_fingerprint == manifest.fingerprint
            and existing.min_feature_coverage == threshold
            and all(name in existing_refs for name in requested_refs)
        ):
            return existing
        existing.close()
        raise DataAlignmentError(
            f"目标目录 {out_dir} 已存在不同指纹或诊断的立方体；如需重建请显式传入 force=True"
        )
    if meta_path.exists() and force:
        previous_version = _safe_extract_existing_version(meta_path)

    # 先校验首个因子文件的 (date, stock) 基准轴，再创建输出与暂存目录
    ref_dates, ref_stocks, canonical_stocks, ref_to_canonical = _extract_reference_grid(
        manifest.factor_entries[0],
        manifest,
        strict_order=strict_order,
        batch_size=batch_size,
    )
    dates_iso = [_yyyymmdd_to_iso(int(d), ctx="cube.dates") for d in ref_dates.tolist()]
    F, T, N = manifest.factors, len(dates_iso), len(canonical_stocks)

    out_dir_existed = out_dir.exists()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(dir=out_dir.parent, prefix=f".{out_dir.name}.staging-"))
    version_id = f"v-{manifest.fingerprint[:12]}-{uuid4().hex[:8]}"
    version_dir = out_dir / version_id
    moved_into_output = False
    publishing = False

    try:
        valid_counts, factor_names = _write_memmap_and_counts(
            staging_dir,
            manifest,
            ref_dates=ref_dates,
            ref_stocks=ref_stocks,
            canonical_stocks=canonical_stocks,
            ref_to_canonical=ref_to_canonical,
            strict_order=strict_order,
            batch_size=batch_size,
        )
        _verify_staged_artifacts(staging_dir, F=F, T=T, N=N)

        alignment_summary = _compute_alignment_summary(
            dates_iso,
            canonical_stocks,
            valid_counts,
            F,
            threshold,
            rq_panel=rq_panel,
            barra_panel=barra_panel,
        )
        del valid_counts

        _sync_directory(staging_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        os.replace(staging_dir, version_dir)
        moved_into_output = True
        _sync_directory(out_dir)

        meta_doc: dict[str, Any] = {
            "schema_version": CUBE_SCHEMA_VERSION,
            "version": version_id,
            "dataset": manifest.dataset,
            "dtype": CUBE_DTYPE,
            "layout": CUBE_LAYOUT,
            "shape": [F, T, N],
            "dates": dates_iso,
            "stocks": canonical_stocks,
            "factor_names": factor_names,
            "start_date": dates_iso[0],
            "end_date": dates_iso[-1],
            "raw_date_format": "int32 YYYYMMDD",
            "manifest_fingerprint": manifest.fingerprint,
            "verify_sha256": verify_sha256,
            "strict_order": strict_order,
            "label_files_verified": [e.rel_path for e in manifest.label_entries],
            "mask_rules": {
                "min_feature_coverage": threshold,
                "rule": "universe_mask & (valid_counts > 0) & (valid_counts / n_factors >= min_feature_coverage)",
                "causal": True,
                "valid_counts_file": f"{version_id}/{_VALID_COUNTS_FILENAME}",
            },
            "cube_file": f"{version_id}/{_VALUES_FILENAME}",
            "valid_counts_file": f"{version_id}/{_VALID_COUNTS_FILENAME}",
            "alignment_summary": alignment_summary,
        }

        publishing = True
        write_json_atomic(meta_path, meta_doc, indent=2)
    except BaseException:
        if not moved_into_output and staging_dir.exists():
            try:
                shutil.rmtree(staging_dir)
            except OSError:
                _logger.warning("无法清理暂存目录 %s", staging_dir, exc_info=True)
        elif moved_into_output and (not publishing or _can_discard_version(meta_path, version_id)):
            try:
                shutil.rmtree(version_dir)
            except OSError:
                _logger.warning("无法清理未发布版本目录 %s", version_dir, exc_info=True)
        if not out_dir_existed and out_dir.exists() and not any(out_dir.iterdir()):
            try:
                out_dir.rmdir()
            except OSError:
                _logger.warning("无法清理空输出目录 %s", out_dir, exc_info=True)
        raise

    if not keep_previous and previous_version and previous_version != version_id:
        old_dir = out_dir / previous_version
        if old_dir.is_dir():
            try:
                shutil.rmtree(old_dir)
            except OSError:
                _logger.warning("无法清理旧版本目录 %s", old_dir, exc_info=True)

    return open_anon400_cube(out_dir)
