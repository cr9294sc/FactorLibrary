"""匿名因子库 (anon400) Barra CNE5 XRay 诊断与剖析模块 (markets/stocks/anon400/xray.py)。

严格遵循 QuantENV × FactorLibrary v3.1 计划 §2, §9, §10.2, §11：
1. **绝不注册匿名因子**：仅生成独立 `anon400_xray.parquet` 诊断报告，严禁写入 `FactorRegistry`；
2. **可识别 Constrained WLS 设计**：国家截距与完整行业虚拟变量共线，本模块施加显式
   行业权重零和约束 (``sum_k omega_k * beta_ind_k = 0``)，并支持空行业剔除、重复/共线
   行业列去重与秩不足 SVD 降级处理，逐日记录并校验残差加权正交性；
3. **分块低内存运算**：按 ``(factor_chunk, date_chunk, valid_sample_mask)`` 分块回归，
   复用 `BARRA_STYLE_FACTORS`、Rust `calc_ic` / `calc_spanning_test` 及 `compute_dsr`；
4. **严格隔离描述性剖析与方向冻结**：`frozen_sign` 仅基于 `dev_end_date` 之前且已成熟的标签计算，
   全历史描述性指标单独命名并显式标注；
5. **持有期谱与单日滞后衰减谱分离**：衰减半衰期仅在单日滞后谱 (`f[T]` vs `y_1[T+k]`,
   `y_idio_1[T+k]`, `k=0..max_lag`) 上估计，近零信号、变号或不稳定时显式标记为不可估计。
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import factorlib_core
import numpy as np
import polars as pl
from scipy import stats

try:
    from threadpoolctl import threadpool_limits as _threadpool_limits
except ImportError:  # pragma: no cover - optional runtime guard
    _threadpool_limits = None

from factorlib.core.errors import ConfigError, DataAlignmentError
from factorlib.core.io import write_parquet_atomic
from factorlib.core.labels import parse_label_horizon, validate_trading_dates
from factorlib.core.overfitting_audit import compute_dsr
from factorlib.markets.stocks.anon400.cube import (
    DEFAULT_MAX_CHUNK_BYTES,
    HARD_MAX_CHUNK_BYTES,
)
from factorlib.markets.stocks.ares_bridge import BARRA_STYLE_FACTORS

WeightScheme = Literal["sqrt_mkt_cap", "equal"]
DEFAULT_HOLDING_HORIZONS: tuple[int, ...] = (1, 2, 5, 10, 20)
_EPS = 1e-12


def _limit_blas_threads(limit: int = 1) -> contextlib.AbstractContextManager[Any]:
    """在 Python 多线程池内限制底层 OpenBLAS/MKL 线程数，避免线程过订阅争用。"""
    if _threadpool_limits is None:
        return contextlib.nullcontext()
    return _threadpool_limits(limits=limit)


class Anon400CubeLike(Protocol):
    """兼容 `Anon400Cube` 与内存测试适配器的最小只读接口。"""

    @property
    def dates(self) -> Sequence[str]: ...

    @property
    def stocks(self) -> Sequence[str]: ...

    @property
    def factor_names(self) -> Sequence[str]: ...

    @property
    def shape(self) -> tuple[int, int, int]: ...  # (F, T, N)

    def iter_factor_chunks(self, chunk_size: int | None = None) -> Iterator[Any]: ...


def _get_cube_stocks(cube: Anon400CubeLike) -> Sequence[str]:
    stocks = getattr(cube, "stocks", None)
    if stocks is not None:
        return stocks
    symbols = getattr(cube, "symbols", None)
    if symbols is not None:
        return symbols
    raise DataAlignmentError("cube 缺少 stocks / symbols 证券代码轴属性")


def _unpack_factor_chunk(chunk: Any) -> tuple[int, int, np.ndarray]:
    """兼容 `Anon400CubeChunk` (`.start/.stop/.values`) 与 `(start, end, values)` 三元组。"""
    if hasattr(chunk, "values") and hasattr(chunk, "start") and hasattr(chunk, "stop"):
        return int(chunk.start), int(chunk.stop), np.asarray(chunk.values)
    start, stop, values = chunk
    return int(start), int(stop), np.asarray(values)


def _clamp_chunk_size(
    requested: int | None,
    *,
    slice_bytes: int,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
) -> int:
    """将请求的分块大小夹紧至 ``max_chunk_bytes``（且不超过 ``HARD_MAX_CHUNK_BYTES``）安全预算内。"""
    budget = min(int(max_chunk_bytes), HARD_MAX_CHUNK_BYTES)
    if isinstance(max_chunk_bytes, bool) or budget <= 0:
        raise ConfigError(f"max_chunk_bytes 必须为正整数，实际 {max_chunk_bytes}")
    safe_slice = max(1, int(slice_bytes))
    cap = max(1, budget // safe_slice)
    if requested is None:
        return cap
    return min(max(1, int(requested)), cap)


class _ArrayCubeAdapter:
    """将内存 `(F, T, N)` ndarray 包装为 `Anon400CubeLike` 适配器。"""

    def __init__(
        self,
        data: np.ndarray,
        dates: Sequence[str],
        symbols: Sequence[str],
        factor_names: Sequence[str] | None = None,
    ) -> None:
        arr = np.asarray(data)
        if arr.ndim != 3:
            raise DataAlignmentError(f"因子数组必须为三维 (F, T, N)，实际 shape={arr.shape}")
        n_f, n_t, n_n = arr.shape
        if len(dates) != n_t or len(symbols) != n_n:
            raise DataAlignmentError(
                f"数组轴 ({n_t}, {n_n}) 与 dates/symbols 长度 ({len(dates)}, {len(symbols)}) 不匹配"
            )
        if factor_names is None:
            names = tuple(f"anon_{i:03d}" for i in range(n_f))
        else:
            if len(factor_names) != n_f:
                raise DataAlignmentError(
                    f"factor_names 长度 {len(factor_names)} 与因子维度 F={n_f} 不匹配"
                )
            names = tuple(str(x) for x in factor_names)
        self._data = arr
        self._dates = tuple(str(d)[:10] for d in dates)
        self._stocks = tuple(str(s) for s in symbols)
        self._factor_names = names

    @property
    def dates(self) -> tuple[str, ...]:
        return self._dates

    @property
    def stocks(self) -> tuple[str, ...]:
        return self._stocks

    @property
    def symbols(self) -> tuple[str, ...]:
        return self._stocks

    @property
    def factor_names(self) -> tuple[str, ...]:
        return self._factor_names

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self._data.shape[0]), int(self._data.shape[1]), int(self._data.shape[2]))

    def read_date_slice(self, start: int, stop: int) -> np.ndarray:
        """返回 ``[start, stop)`` 日期区间的 ``(F, stop - start, N)`` 切片视图。"""
        return self._data[:, start:stop, :]

    def iter_factor_chunks(
        self, chunk_size: int | None = 16
    ) -> Iterator[tuple[int, int, np.ndarray]]:
        step = max(1, int(chunk_size or 16))
        n_f = int(self._data.shape[0])
        for start in range(0, n_f, step):
            end = min(start + step, n_f)
            view = self._data[start:end]
            yield start, end, view


def _ensure_cube_interface(
    cube: Anon400CubeLike | np.ndarray,
    *,
    dates: Sequence[str] | None = None,
    symbols: Sequence[str] | None = None,
    factor_names: Sequence[str] | None = None,
) -> Anon400CubeLike:
    if isinstance(cube, np.ndarray):
        if dates is None or symbols is None:
            raise ConfigError("直接传入 ndarray 时必须同时提供 dates 与 symbols")
        return _ArrayCubeAdapter(cube, dates=dates, symbols=symbols, factor_names=factor_names)
    return cube


@dataclass(frozen=True)
class BarraXRayConfig:
    """Barra XRay 回归、频谱与方向冻结配置。

    权重与可识别性约定：
    - ``weight_scheme="sqrt_mkt_cap"``（默认）：与 ``barra.py`` 一致，回归权重
      ``w_i = sqrt(mkt_cap_i)``，并按均值归一；行业零和约束权重 ``omega_k = sum_{i in k} mkt_cap_i``。
    - ``weight_scheme="equal"``：等权回归 ``w_i = 1``，行业零和约束权重 ``omega_k = count_k``。
    - 最小样本量 ``min_obs``：默认 ``max(40, n_styles + 2)``（可通过构造参数按合成网格调小）。
    - 空行业与重复行业列：逐日基于有效样本剔除全零空行业，3D 哑变量输入另做列签名去重与
      数值秩校验，确保唯一可识别设计矩阵。
    - 秩不足处理：若消元后加权设计矩阵条件数超过 ``cond_threshold`` 或秩小于列数，
      显式切换 SVD 最小二乘 (`np.linalg.lstsq`) 并累加 ``rank_deficient_days``。
    """

    weight_scheme: WeightScheme = "sqrt_mkt_cap"
    min_obs: int = 40
    min_ic_names: int = 5
    min_valid_days: int = 5
    ridge_eps: float = 0.0
    cond_threshold: float = 1e10
    standardize_factor_cs: bool = False
    factor_chunk_size: int = 16
    date_chunk_size: int = 128
    horizons: tuple[int, ...] = DEFAULT_HOLDING_HORIZONS
    max_lag: int = 20
    dev_end_date: str | None = None
    primary_horizon: int = 5
    spanning_label: str | None = None
    half_life_min_initial_ic: float = 1e-3
    half_life_min_points: int = 3
    half_life_min_r2: float = 0.50
    half_life_max_ratio: float = 10.0
    newey_west_max_lags: int | None = None

    def __post_init__(self) -> None:
        if self.weight_scheme not in ("sqrt_mkt_cap", "equal"):
            raise ConfigError(
                f"weight_scheme 必须为 'sqrt_mkt_cap' 或 'equal'，实际 {self.weight_scheme!r}"
            )
        if self.min_obs < 2:
            raise ConfigError(f"min_obs 必须 >= 2，实际 {self.min_obs}")
        if self.min_ic_names < 2:
            raise ConfigError(f"min_ic_names 必须 >= 2，实际 {self.min_ic_names}")
        if self.min_valid_days < 1:
            raise ConfigError(f"min_valid_days 必须 >= 1，实际 {self.min_valid_days}")
        if self.factor_chunk_size < 1 or self.date_chunk_size < 1:
            raise ConfigError("factor_chunk_size 与 date_chunk_size 必须 >= 1")
        if self.max_lag < 0:
            raise ConfigError(f"max_lag 必须 >= 0，实际 {self.max_lag}")
        if self.ridge_eps < 0.0:
            raise ConfigError(f"ridge_eps 必须 >= 0，实际 {self.ridge_eps}")
        if self.cond_threshold <= 1.0:
            raise ConfigError(f"cond_threshold 必须 > 1，实际 {self.cond_threshold}")
        if self.primary_horizon < 1:
            raise ConfigError(f"primary_horizon 必须 >= 1，实际 {self.primary_horizon}")
        if any(h < 1 for h in self.horizons):
            raise ConfigError(f"horizons 必须全为正整数，实际 {self.horizons}")
        if self.dev_end_date is not None:
            s = str(self.dev_end_date).strip()[:10]
            if len(s) != 10:
                raise ConfigError(f"dev_end_date 必须为 ISO 日期 YYYY-MM-DD，实际 {s!r}")


@dataclass(frozen=True)
class BarraCrossSectionResult:
    """单日单因子可识别 Barra Constrained WLS 回归结果。"""

    ok: bool
    beta_styles: np.ndarray  # (K_s,)
    beta_country: float
    beta_industries: np.ndarray  # (K_ind_orig,)
    residuals: np.ndarray  # (m,) corresponding to valid_idx
    valid_idx: np.ndarray  # (m,) indices into N
    r2_style: float
    r2_full: float
    ortho_country: float
    ortho_style_max: float
    ortho_industry_max: float
    ortho_max: float
    n_obs: int
    n_active_industries: int
    n_dropped_empty_industries: int
    n_dropped_dup_industries: int
    matrix_rank: int
    n_free_params: int
    rank_deficient: bool
    used_svd_fallback: bool
    failure_reason: str | None = None


@dataclass(frozen=True)
class LagHalfLifeEstimate:
    """单日滞后衰减谱上的半衰期估计结果。"""

    half_life: float
    decay_lambda: float
    fit_r2: float
    n_points_used: int
    sign_used: int
    sign_source: str
    status: str  # ok / near_zero_signal / sign_flip / insufficient_positive_lags / non_decaying / unstable_fit / insufficient_obs


@dataclass(frozen=True)
class FactorXRayRecord:
    """单个匿名因子的 Barra XRay 完整剖析记录。"""

    factor_index: int
    factor_name: str
    status: str  # ok / partial / failed
    failure_reasons: tuple[str, ...]
    weight_scheme: str
    n_total_days: int
    n_valid_reg_days: int
    n_all_nan_days: int
    n_zero_var_days: int
    n_insufficient_obs_days: int
    n_rank_deficient_days: int
    n_valid_samples_total: int
    n_valid_samples_mean: float
    coverage_ratio: float
    r2_style_mean: float
    r2_style_median: float
    r2_full_mean: float
    r2_full_median: float
    r2_industry_inc_mean: float
    style_exposures: dict[str, float]
    max_abs_style_exposure: float
    max_abs_style_name: str
    resid_ortho_country_max: float
    resid_ortho_style_max: float
    resid_ortho_industry_max: float
    resid_ortho_max: float
    dev_end_date: str | None
    dev_matured_days: int
    frozen_sign: int
    frozen_sign_status: str
    dev_raw_ic_mean: float
    dev_resid_ic_mean: float
    full_raw_ic_mean: float
    full_raw_ic_ir: float
    full_resid_ic_mean: float
    full_resid_ic_ir: float
    full_resid_ic_dsr: float
    full_resid_idio_ic_mean: float
    full_resid_idio_ic_ir: float
    holding_total_ic: dict[int, float]
    holding_total_icir: dict[int, float]
    holding_total_nw_t: dict[int, float]
    holding_idio_ic: dict[int, float]
    holding_idio_icir: dict[int, float]
    holding_idio_nw_t: dict[int, float]
    lag_total_ic: dict[int, float]
    lag_idio_ic: dict[int, float]
    lag_total_half_life: float
    lag_total_half_life_status: str
    lag_total_half_life_r2: float
    lag_idio_half_life: float
    lag_idio_half_life_status: str
    lag_idio_half_life_r2: float
    spanning_label: str | None
    spanning_n_benchmarks: int
    spanning_valid_days: int
    spanning_mean_ic: float
    spanning_icir: float
    spanning_t_stat: float
    spanning_t_stat_adj: float
    descriptive_only_full_history: bool = True
    extra_meta: dict[str, Any] = field(default_factory=dict)

    def to_flat_dict(self) -> dict[str, Any]:
        """转换为适合落盘 Parquet 的扁平字典。"""
        row: dict[str, Any] = {
            "factor_index": int(self.factor_index),
            "factor_name": self.factor_name,
            "status": self.status,
            "failure_reasons": ";".join(self.failure_reasons),
            "weight_scheme": self.weight_scheme,
            "n_total_days": int(self.n_total_days),
            "n_valid_reg_days": int(self.n_valid_reg_days),
            "n_all_nan_days": int(self.n_all_nan_days),
            "n_zero_var_days": int(self.n_zero_var_days),
            "n_insufficient_obs_days": int(self.n_insufficient_obs_days),
            "n_rank_deficient_days": int(self.n_rank_deficient_days),
            "n_valid_samples_total": int(self.n_valid_samples_total),
            "n_valid_samples_mean": float(self.n_valid_samples_mean),
            "coverage_ratio": float(self.coverage_ratio),
            "r2_style_mean": float(self.r2_style_mean),
            "r2_style_median": float(self.r2_style_median),
            "r2_full_mean": float(self.r2_full_mean),
            "r2_full_median": float(self.r2_full_median),
            "r2_industry_inc_mean": float(self.r2_industry_inc_mean),
            "max_abs_style_exposure": float(self.max_abs_style_exposure),
            "max_abs_style_name": self.max_abs_style_name,
            "resid_ortho_country_max": float(self.resid_ortho_country_max),
            "resid_ortho_style_max": float(self.resid_ortho_style_max),
            "resid_ortho_industry_max": float(self.resid_ortho_industry_max),
            "resid_ortho_max": float(self.resid_ortho_max),
            "dev_end_date": self.dev_end_date,
            "dev_matured_days": int(self.dev_matured_days),
            "frozen_sign": int(self.frozen_sign),
            "frozen_sign_status": self.frozen_sign_status,
            "dev_raw_ic_mean": float(self.dev_raw_ic_mean),
            "dev_resid_ic_mean": float(self.dev_resid_ic_mean),
            "full_raw_ic_mean": float(self.full_raw_ic_mean),
            "full_raw_ic_ir": float(self.full_raw_ic_ir),
            "full_resid_ic_mean": float(self.full_resid_ic_mean),
            "full_resid_ic_ir": float(self.full_resid_ic_ir),
            "full_resid_ic_dsr": float(self.full_resid_ic_dsr),
            "full_resid_idio_ic_mean": float(self.full_resid_idio_ic_mean),
            "full_resid_idio_ic_ir": float(self.full_resid_idio_ic_ir),
            "lag_total_half_life": float(self.lag_total_half_life),
            "lag_total_half_life_status": self.lag_total_half_life_status,
            "lag_total_half_life_r2": float(self.lag_total_half_life_r2),
            "lag_idio_half_life": float(self.lag_idio_half_life),
            "lag_idio_half_life_status": self.lag_idio_half_life_status,
            "lag_idio_half_life_r2": float(self.lag_idio_half_life_r2),
            "spanning_label": self.spanning_label,
            "spanning_n_benchmarks": int(self.spanning_n_benchmarks),
            "spanning_valid_days": int(self.spanning_valid_days),
            "spanning_mean_ic": float(self.spanning_mean_ic),
            "spanning_icir": float(self.spanning_icir),
            "spanning_t_stat": float(self.spanning_t_stat),
            "spanning_t_stat_adj": float(self.spanning_t_stat_adj),
            "descriptive_only_full_history": bool(self.descriptive_only_full_history),
        }
        for s_name, val in self.style_exposures.items():
            row[f"exp_{s_name}"] = float(val)
        for h, val in sorted(self.holding_total_ic.items()):
            row[f"hp_total_ic_h{h}"] = float(val)
            row[f"hp_total_icir_h{h}"] = float(self.holding_total_icir.get(h, float("nan")))
            row[f"hp_total_nwt_h{h}"] = float(self.holding_total_nw_t.get(h, float("nan")))
        for h, val in sorted(self.holding_idio_ic.items()):
            row[f"hp_idio_ic_h{h}"] = float(val)
            row[f"hp_idio_icir_h{h}"] = float(self.holding_idio_icir.get(h, float("nan")))
            row[f"hp_idio_nwt_h{h}"] = float(self.holding_idio_nw_t.get(h, float("nan")))
        row["lag_total_ic_json"] = json.dumps(
            {
                str(k): (None if not math.isfinite(v) else float(v))
                for k, v in sorted(self.lag_total_ic.items())
            },
            allow_nan=False,
        )
        row["lag_idio_ic_json"] = json.dumps(
            {
                str(k): (None if not math.isfinite(v) else float(v))
                for k, v in sorted(self.lag_idio_ic.items())
            },
            allow_nan=False,
        )
        return row


@dataclass(frozen=True)
class BarraXRayReport:
    """完整的 anon400 Barra XRay 报告容器。"""

    records: tuple[FactorXRayRecord, ...]
    style_names: tuple[str, ...]
    dates: tuple[str, ...]
    config: BarraXRayConfig
    summary: dict[str, Any]

    def to_dataframe(self) -> pl.DataFrame:
        if not self.records:
            return pl.DataFrame()
        return pl.DataFrame([rec.to_flat_dict() for rec in self.records])

    def write_parquet(self, path: str | Path) -> Path:
        """以原子替换方式写出独立 `anon400_xray.parquet`（绝不写入注册库）。"""
        target = Path(path)
        write_parquet_atomic(target, self.to_dataframe())
        return target


def _normalize_style_exposures(
    style_exposures: Mapping[str, np.ndarray] | np.ndarray,
    T: int,
    N: int,
    style_names: Sequence[str] | None = None,
) -> tuple[tuple[str, ...], np.ndarray]:
    if isinstance(style_exposures, Mapping):
        if style_names is not None:
            names = tuple(str(k) for k in style_names)
        else:
            preferred = [k for k in BARRA_STYLE_FACTORS if k in style_exposures]
            extra = [k for k in style_exposures if k not in preferred]
            names = tuple(preferred + extra)
        if not names:
            raise ConfigError("style_exposures 不能为空")
        mats: list[np.ndarray] = []
        for name in names:
            mat = np.asarray(style_exposures[name], dtype=np.float64)
            if mat.shape != (T, N):
                raise DataAlignmentError(
                    f"风格暴露 {name!r} 形状 {mat.shape} 与 (T={T}, N={N}) 不匹配"
                )
            mats.append(mat)
        return names, np.stack(mats, axis=-1)

    cube = np.asarray(style_exposures, dtype=np.float64)
    if cube.ndim != 3 or cube.shape[:2] != (T, N) or cube.shape[2] == 0:
        raise DataAlignmentError(f"style_exposures 形状 {cube.shape} 必须为 (T={T}, N={N}, K_s>0)")
    if style_names is not None:
        names = tuple(str(k) for k in style_names)
        if len(names) != cube.shape[2]:
            raise ConfigError(
                f"style_names 长度 {len(names)} 与 style_exposures 通道数 {cube.shape[2]} 不匹配"
            )
    elif cube.shape[2] == len(BARRA_STYLE_FACTORS):
        names = BARRA_STYLE_FACTORS
    else:
        names = tuple(f"STYLE_{i}" for i in range(cube.shape[2]))
    return names, cube


def _extract_industry_dummies_for_day(
    industry_row: np.ndarray,
    *,
    is_dummies: bool,
) -> tuple[np.ndarray, int, int, np.ndarray]:
    """构建单日有效行业哑变量并剔除空行业与重复列。

    Returns:
        ``(D_active, n_dropped_empty, n_dropped_dup, orig_col_map)``
        其中 ``orig_col_map`` 为每个保留列对应的原始行业列索引（2D 编码模式为唯一行业值）。
    """
    m = industry_row.shape[0]
    if not is_dummies:
        codes = np.rint(industry_row).astype(np.int64)
        uniq = np.unique(codes)
        d_mat = np.zeros((m, len(uniq)), dtype=np.float64)
        for j, code in enumerate(uniq):
            d_mat[codes == code, j] = 1.0
        return d_mat, 0, 0, uniq

    k_orig = industry_row.shape[1]
    keep_cols: list[np.ndarray] = []
    keep_orig_idx: list[int] = []
    seen_sigs: set[bytes] = set()
    n_empty = 0
    n_dup = 0
    for j in range(k_orig):
        col = np.asarray(industry_row[:, j], dtype=np.float64)
        if not np.any(np.isfinite(col) & (np.abs(col) > _EPS)):
            n_empty += 1
            continue
        sig = np.ascontiguousarray(np.round(col, 12)).tobytes()
        if sig in seen_sigs:
            n_dup += 1
            continue
        seen_sigs.add(sig)
        keep_cols.append(col)
        keep_orig_idx.append(j)
    if not keep_cols:
        return np.zeros((m, 0), dtype=np.float64), n_empty, n_dup, np.empty(0, dtype=np.int64)
    return (
        np.column_stack(keep_cols),
        n_empty,
        n_dup,
        np.asarray(keep_orig_idx, dtype=np.int64),
    )


def _weighted_r2(y: np.ndarray, resid: np.ndarray, w: np.ndarray) -> float:
    w_sum = float(np.sum(w))
    if w_sum <= _EPS:
        return float("nan")
    y_bar = float(np.sum(w * y) / w_sum)
    tss = float(np.sum(w * (y - y_bar) ** 2))
    if tss <= _EPS:
        return float("nan")
    rss = float(np.sum(w * (resid**2)))
    val = 1.0 - rss / tss
    if -1e-9 <= val < 0.0:
        return 0.0
    if 1.0 < val <= 1.0 + 1e-9:
        return 1.0
    return val


def _max_weighted_ortho(X: np.ndarray, resid: np.ndarray, w: np.ndarray) -> float:
    if X.shape[1] == 0:
        return 0.0
    sqrt_w = np.sqrt(w)
    r_w = resid * sqrt_w
    r_norm = float(np.linalg.norm(r_w))
    if r_norm <= _EPS:
        return 0.0
    X_w = X * sqrt_w[:, None]
    col_norms = np.linalg.norm(X_w, axis=0)
    valid = col_norms > _EPS
    if not np.any(valid):
        return 0.0
    dots = np.abs(X_w[:, valid].T @ r_w)
    return float(np.max(dots / (col_norms[valid] * r_norm)))


def _solve_weighted_design(
    X_w: np.ndarray,
    y_w: np.ndarray,
    *,
    ridge_eps: float,
    cond_threshold: float,
) -> tuple[np.ndarray, int, bool, bool]:
    """求解加权最小二乘，显式检测秩不足并在病态/奇异时回退 SVD。"""
    n_free = X_w.shape[1]
    if n_free == 0:
        return np.empty(0, dtype=np.float64), 0, False, False

    s_vals = np.linalg.svd(X_w, compute_uv=False)
    s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    tol = max(X_w.shape) * np.finfo(np.float64).eps * s_max
    eff_rank = int(np.sum(s_vals > tol))
    rank_def = eff_rank < n_free
    if s_max <= _EPS:
        return np.zeros(n_free, dtype=np.float64), 0, True, True

    s_min = float(s_vals[-1]) if s_vals.size > 0 else 0.0
    cond = (s_max / s_min) if s_min > _EPS else math.inf
    ill_cond = rank_def or (not math.isfinite(cond)) or (cond > cond_threshold)

    if ill_cond and ridge_eps <= 0.0:
        theta, *_ = np.linalg.lstsq(X_w, y_w, rcond=1e-10)
        return np.asarray(theta, dtype=np.float64), eff_rank, rank_def, True

    gram = X_w.T @ X_w
    if ridge_eps > 0.0:
        gram = gram + np.eye(n_free, dtype=np.float64) * float(ridge_eps)
    rhs = X_w.T @ y_w
    try:
        theta = np.linalg.solve(gram, rhs)
        return np.asarray(theta, dtype=np.float64), eff_rank, rank_def, False
    except np.linalg.LinAlgError:
        theta, *_ = np.linalg.lstsq(X_w, y_w, rcond=1e-10)
        return np.asarray(theta, dtype=np.float64), eff_rank, True, True


def solve_barra_cross_section(
    factor_row: np.ndarray,
    style_row: np.ndarray,
    industry_row: np.ndarray,
    *,
    mkt_cap_row: np.ndarray | None = None,
    base_mask_row: np.ndarray | None = None,
    weight_scheme: WeightScheme = "sqrt_mkt_cap",
    min_obs: int = 40,
    ridge_eps: float = 0.0,
    cond_threshold: float = 1e10,
    standardize_factor_cs: bool = False,
) -> BarraCrossSectionResult:
    """对单日单因子执行可识别 Barra Constrained WLS 回归（含行业零和约束）。

    设计矩阵: ``X = [styles, country=1, active_ind_dummies]``。
    由于 ``sum_k D_k = country``，施加 ``sum_k omega_k * beta_ind_k = 0`` 消除规范自由度，
    并在最小二乘空间上严格保持残差对国家、全部风格与全部活跃行业的加权正交性。
    """
    n = int(factor_row.shape[0])
    k_styles = int(style_row.shape[1])
    is_dummies = industry_row.ndim == 2
    k_ind_orig = int(industry_row.shape[1]) if is_dummies else 0

    def _fail(reason: str, n_obs: int = 0) -> BarraCrossSectionResult:
        return BarraCrossSectionResult(
            ok=False,
            beta_styles=np.full(k_styles, np.nan, dtype=np.float64),
            beta_country=float("nan"),
            beta_industries=np.full(k_ind_orig, np.nan, dtype=np.float64),
            residuals=np.empty(0, dtype=np.float64),
            valid_idx=np.empty(0, dtype=np.int64),
            r2_style=float("nan"),
            r2_full=float("nan"),
            ortho_country=float("nan"),
            ortho_style_max=float("nan"),
            ortho_industry_max=float("nan"),
            ortho_max=float("nan"),
            n_obs=n_obs,
            n_active_industries=0,
            n_dropped_empty_industries=0,
            n_dropped_dup_industries=0,
            matrix_rank=0,
            n_free_params=0,
            rank_deficient=reason == "rank_deficient",
            used_svd_fallback=False,
            failure_reason=reason,
        )

    f_arr = np.asarray(factor_row, dtype=np.float64)
    f_fin = np.isfinite(f_arr)
    if not np.any(f_fin):
        return _fail("all_nan_factor")

    ok = f_fin & np.all(np.isfinite(style_row), axis=1)
    if is_dummies:
        ok &= np.all(np.isfinite(industry_row), axis=1)
    else:
        ok &= np.isfinite(industry_row)

    if base_mask_row is not None:
        ok &= np.asarray(base_mask_row, dtype=bool)

    if weight_scheme == "sqrt_mkt_cap":
        if mkt_cap_row is None:
            return _fail("no_valid_weights")
        cap_arr = np.asarray(mkt_cap_row, dtype=np.float64)
        ok &= np.isfinite(cap_arr) & (cap_arr > 0.0)
    else:
        cap_arr = np.ones(n, dtype=np.float64)

    valid_idx = np.flatnonzero(ok)
    m = int(valid_idx.size)
    if m == 0:
        return _fail("no_valid_styles")
    if m < min_obs:
        return _fail("insufficient_obs", n_obs=m)

    y_raw = f_arr[valid_idx]
    if float(np.std(y_raw)) <= _EPS:
        return _fail("zero_variance_factor", n_obs=m)

    caps = cap_arr[valid_idx]
    w = np.sqrt(caps) if weight_scheme == "sqrt_mkt_cap" else np.ones(m, dtype=np.float64)
    w_mean = float(np.mean(w))
    if w_mean <= _EPS:
        return _fail("no_valid_weights", n_obs=m)
    w = w / w_mean
    sqrt_w = np.sqrt(w)

    if standardize_factor_cs:
        w_sum = float(np.sum(w))
        y_mean = float(np.sum(w * y_raw) / w_sum)
        y_var = float(np.sum(w * (y_raw - y_mean) ** 2) / w_sum)
        if y_var <= _EPS:
            return _fail("zero_variance_factor", n_obs=m)
        y = (y_raw - y_mean) / math.sqrt(y_var)
    else:
        y = y_raw

    S = np.asarray(style_row[valid_idx, :], dtype=np.float64)
    ind_sub = industry_row[valid_idx, :] if is_dummies else industry_row[valid_idx]
    D_raw, n_empty, n_dup, ind_map = _extract_industry_dummies_for_day(
        ind_sub, is_dummies=is_dummies
    )

    # Style-only 模型: y ~ country + styles
    ones = np.ones((m, 1), dtype=np.float64)
    X_style = np.hstack([S, ones])
    theta_s, _rank_s, _rdef_s, _svd_s = _solve_weighted_design(
        X_style * sqrt_w[:, None],
        y * sqrt_w,
        ridge_eps=ridge_eps,
        cond_threshold=cond_threshold,
    )
    resid_style = y - X_style @ theta_s
    r2_style = _weighted_r2(y, resid_style, w)

    # 进一步消除行业哑变量内部的额外共线（如重复/组合列）
    n_active_raw = D_raw.shape[1]
    if n_active_raw > 0:
        # 保留与 country 及已有保留行业线性独立的列仅用于判断满秩；
        # 主设计矩阵通过行业零和约束消除与 country 的单重共线。
        ind_weights = (
            np.maximum(np.sum(np.abs(D_raw) * caps[:, None], axis=0), 0.0)
            if weight_scheme == "sqrt_mkt_cap"
            else np.maximum(np.sum(np.abs(D_raw), axis=0), 0.0)
        )
        # 检查是否满足精确分区 sum_k D_k == 1（若是，仅有一重共线，精确零和消元）
        row_sum_err = float(np.max(np.abs(np.sum(D_raw, axis=1) - 1.0)))
        if n_active_raw >= 2 and row_sum_err < 1e-9:
            ref_pos = int(np.argmax(ind_weights))
            other_idx = [j for j in range(n_active_raw) if j != ref_pos]
            n_free = k_styles + 1 + len(other_idx)
            R = np.zeros((k_styles + 1 + n_active_raw, n_free), dtype=np.float64)
            R[: k_styles + 1, : k_styles + 1] = np.eye(k_styles + 1, dtype=np.float64)
            ref_w = float(ind_weights[ref_pos])
            for j_col, ind_j in enumerate(other_idx):
                col = k_styles + 1 + j_col
                R[k_styles + 1 + ind_j, col] = 1.0
                R[k_styles + 1 + ref_pos, col] = -float(ind_weights[ind_j]) / max(ref_w, _EPS)
        elif n_active_raw == 1 and row_sum_err < 1e-9:
            n_free = k_styles + 1
            R = np.zeros((k_styles + 1 + 1, n_free), dtype=np.float64)
            R[: k_styles + 1, : k_styles + 1] = np.eye(k_styles + 1, dtype=np.float64)
        else:
            # 非精确分区（row_sum_err >= 1e-9）时 D_raw 与 country 不构成必然单重共线；
            # 直接在完整设计 [S, ones, D_raw] 上求解（如存在额外共线由 SVD 自动降级并保持加权正交）。
            n_free = k_styles + 1 + n_active_raw
            R = np.eye(n_free, dtype=np.float64)

        X_full = np.hstack([S, ones, D_raw])
        XR = X_full @ R
        theta_f, eff_rank, rank_def, used_svd = _solve_weighted_design(
            XR * sqrt_w[:, None],
            y * sqrt_w,
            ridge_eps=ridge_eps,
            cond_threshold=cond_threshold,
        )
        beta_all = R @ theta_f
        beta_styles = beta_all[:k_styles]
        beta_country = float(beta_all[k_styles])
        beta_ind_active = beta_all[k_styles + 1 :]
        resid_full = y - X_full @ beta_all
        ortho_ind = _max_weighted_ortho(D_raw, resid_full, w)
        if is_dummies:
            beta_industries = np.zeros(k_ind_orig, dtype=np.float64)
            beta_industries[ind_map] = beta_ind_active
        else:
            beta_industries = beta_ind_active
    else:
        beta_styles = theta_s[:k_styles]
        beta_country = float(theta_s[k_styles])
        beta_industries = np.zeros(k_ind_orig, dtype=np.float64)
        resid_full = resid_style
        ortho_ind = 0.0
        n_free = k_styles + 1
        eff_rank = _rank_s
        rank_def = _rdef_s
        used_svd = _svd_s

    r2_full = _weighted_r2(y, resid_full, w)
    ortho_country = _max_weighted_ortho(ones, resid_full, w)
    ortho_style = _max_weighted_ortho(S, resid_full, w)
    ortho_max = max(ortho_country, ortho_style, ortho_ind)

    return BarraCrossSectionResult(
        ok=True,
        beta_styles=np.asarray(beta_styles, dtype=np.float64),
        beta_country=beta_country,
        beta_industries=np.asarray(beta_industries, dtype=np.float64),
        residuals=np.asarray(resid_full, dtype=np.float64),
        valid_idx=valid_idx,
        r2_style=r2_style,
        r2_full=r2_full,
        ortho_country=ortho_country,
        ortho_style_max=ortho_style,
        ortho_industry_max=ortho_ind,
        ortho_max=ortho_max,
        n_obs=m,
        n_active_industries=n_active_raw,
        n_dropped_empty_industries=n_empty,
        n_dropped_dup_industries=n_dup,
        matrix_rank=eff_rank,
        n_free_params=n_free,
        rank_deficient=rank_def,
        used_svd_fallback=used_svd,
        failure_reason="rank_deficient" if rank_def else None,
    )


# ==============================================================================
# 向量化精确平均秩 Spearman 与掩码分组批处理核心 (供 XRay 与 Decoder 复用)
# ==============================================================================


def _average_rank_1d_zscore(values: np.ndarray) -> np.ndarray | None:
    """精确平均秩（与 `scipy.stats.rankdata(method='average')` 一致）并单位化。"""
    n = int(values.size)
    if n < 2:
        return None
    order = np.argsort(values, kind="quicksort")
    sorted_vals = values[order]
    same = sorted_vals[1:] == sorted_vals[:-1]
    ranks = np.empty(n, dtype=np.float64)
    if not np.any(same):
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    else:
        idx = np.arange(n, dtype=np.int64)
        is_start = np.ones(n, dtype=bool)
        is_start[1:] = ~same
        is_end = np.ones(n, dtype=bool)
        is_end[:-1] = ~same
        starts = np.maximum.accumulate(np.where(is_start, idx, 0))
        ends = np.minimum.accumulate(np.where(is_end, idx, n - 1)[::-1])[::-1]
        ranks[order] = 0.5 * (starts + ends) + 1.0

    centered = ranks - 0.5 * (float(n) + 1.0)
    norm = float(np.linalg.norm(centered))
    if norm <= _EPS:
        return None
    return centered / norm


def _average_rank_2d_zscore(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """对二维有限浮点矩阵 `(R, M)` 逐行计算精确平均秩并单位化。

    Returns:
        ``(z_mat, valid_rows)``，其中 ``z_mat`` 形状 ``(R, M)`` (float64)，
        常量/零方差行在 ``valid_rows`` 中为 ``False`` 且对应行置零。
    """
    n_rows, n_cols = arr.shape
    if n_rows == 0 or n_cols < 2:
        return np.zeros((n_rows, n_cols), dtype=np.float64), np.zeros(n_rows, dtype=bool)

    idx_dtype = np.int32 if n_cols < 2_147_483_647 else np.int64
    order = np.argsort(arr, axis=1, kind="quicksort").astype(idx_dtype, copy=False)
    sorted_vals = np.take_along_axis(arr, order, axis=1)
    same = sorted_vals[:, 1:] == sorted_vals[:, :-1]

    ranks = np.empty((n_rows, n_cols), dtype=np.float64)
    if not np.any(same):
        base = np.broadcast_to(np.arange(1, n_cols + 1, dtype=np.float64), (n_rows, n_cols))
        np.put_along_axis(ranks, order, base, axis=1)
        centered = ranks - 0.5 * (float(n_cols) + 1.0)
        norm = math.sqrt(float(n_cols) * (float(n_cols) * float(n_cols) - 1.0) / 12.0)
        if norm <= _EPS:
            return np.zeros((n_rows, n_cols), dtype=np.float64), np.zeros(n_rows, dtype=bool)
        return centered / norm, np.ones(n_rows, dtype=bool)

    idx_grid = np.broadcast_to(np.arange(n_cols, dtype=idx_dtype), (n_rows, n_cols))
    is_start = np.ones((n_rows, n_cols), dtype=bool)
    is_start[:, 1:] = ~same
    is_end = np.ones((n_rows, n_cols), dtype=bool)
    is_end[:, :-1] = ~same
    starts = np.maximum.accumulate(np.where(is_start, idx_grid, 0), axis=1)
    ends = np.minimum.accumulate(np.where(is_end, idx_grid, n_cols - 1)[:, ::-1], axis=1)[:, ::-1]
    avg_sorted = 0.5 * (starts + ends) + 1.0
    np.put_along_axis(ranks, order, avg_sorted, axis=1)

    centered = ranks - 0.5 * (float(n_cols) + 1.0)
    norms = np.linalg.norm(centered, axis=1)
    valid = norms > _EPS
    z_mat = np.zeros_like(centered)
    if np.any(valid):
        z_mat[valid] = centered[valid] / norms[valid, None]
    return z_mat, valid


@dataclass(slots=True)
class _DayAnonRankIndex:
    """同掩码匿名因子组的单日预排序索引，支持 O(F*M) 单次 gather + 稀疏并列修正精确更新。"""

    n_rows: int
    n_cols: int
    val_dtype: Any  # np.int16 (M <= 10900) or np.int32
    order: np.ndarray  # (F_g, M) int32/int64
    inv_order: np.ndarray  # (F_g, M) int32/int64
    flat_starts: np.ndarray  # (F_g, M) into flattened (F_g, M+1)
    flat_ends: np.ndarray  # (F_g, M) into flattened (F_g, M+1)
    tie_r: np.ndarray  # (T_ties,) int32/int64
    tie_c: np.ndarray  # (T_ties,) int32/int64
    tie_flat_starts: np.ndarray  # (T_ties,)
    tie_flat_ends: np.ndarray  # (T_ties,)
    c_base_int: np.ndarray  # (F_g, M) exact 2*(r_base - mean_base) in val_dtype
    z_base: np.ndarray  # (F_g, M) float64
    valid_base: np.ndarray  # (F_g,) bool
    rows_col: np.ndarray  # (F_g, 1) int32/int64
    work_sorted: np.ndarray  # reusable (F_g, M) val_dtype
    work_pad: np.ndarray  # reusable (F_g, M+1) val_dtype
    work_g_s: np.ndarray  # reusable (F_g, M) val_dtype
    work_c_int: np.ndarray  # reusable (F_g, M) val_dtype
    work_c_f64: np.ndarray  # reusable (F_g, M) float64


def _build_day_anon_rank_index(arr: np.ndarray) -> _DayAnonRankIndex:
    """对同有效掩码的 `(F_g, M)` 矩阵构建一次排序索引与满集合标准化秩。"""
    n_rows, n_cols = arr.shape
    use_i32 = (n_rows * (n_cols + 1)) < 2_147_483_647
    idx_dtype = np.int32 if use_i32 else np.int64
    # 3*M < 32767 时所有中间整数精确落入 int16，内存带宽减半
    val_dtype = np.int16 if n_cols <= 10_900 else np.int32

    order = np.argsort(arr, axis=1, kind="quicksort").astype(idx_dtype, copy=False)
    sv = np.take_along_axis(arr, order, axis=1)
    same = sv[:, 1:] == sv[:, :-1]

    idx_grid = np.broadcast_to(np.arange(n_cols, dtype=idx_dtype), (n_rows, n_cols))
    inv_order = np.empty((n_rows, n_cols), dtype=idx_dtype)
    np.put_along_axis(inv_order, order, idx_grid, axis=1)

    has_any_tie = bool(np.any(same))
    if not has_any_tie:
        orig_starts = inv_order
        orig_ends = inv_order
    else:
        is_start = np.ones((n_rows, n_cols), dtype=bool)
        is_start[:, 1:] = ~same
        is_end = np.ones((n_rows, n_cols), dtype=bool)
        is_end[:, :-1] = ~same
        starts = np.maximum.accumulate(np.where(is_start, idx_grid, 0), axis=1)
        ends = np.minimum.accumulate(np.where(is_end, idx_grid, n_cols - 1)[:, ::-1], axis=1)[
            :, ::-1
        ]
        orig_starts = np.empty((n_rows, n_cols), dtype=idx_dtype)
        orig_ends = np.empty((n_rows, n_cols), dtype=idx_dtype)
        np.put_along_axis(orig_starts, order, starts, axis=1)
        np.put_along_axis(orig_ends, order, ends, axis=1)

    c_base_int = (orig_starts + orig_ends + (1 - n_cols)).astype(val_dtype, copy=False)
    c_base_f = c_base_int.astype(np.float64)
    norms = np.sqrt(np.einsum("ij,ij->i", c_base_f, c_base_f))
    valid_base = norms > (2.0 * _EPS)
    z_base = np.zeros_like(c_base_f)
    if np.any(valid_base):
        z_base[valid_base] = c_base_f[valid_base] / norms[valid_base, None]

    row_off = (np.arange(n_rows, dtype=idx_dtype) * (n_cols + 1))[:, None]
    flat_starts = orig_starts + row_off
    flat_ends = (orig_ends + 1) + row_off
    rows_col = np.arange(n_rows, dtype=idx_dtype)[:, None]

    if has_any_tie:
        tie_r_raw, tie_c_raw = np.nonzero(orig_starts != orig_ends)
        tie_r = tie_r_raw.astype(idx_dtype, copy=False)
        tie_c = tie_c_raw.astype(idx_dtype, copy=False)
        tie_flat_starts = flat_starts[tie_r, tie_c]
        tie_flat_ends = flat_ends[tie_r, tie_c]
    else:
        empty_i = np.empty(0, dtype=idx_dtype)
        tie_r = empty_i
        tie_c = empty_i
        tie_flat_starts = empty_i
        tie_flat_ends = empty_i

    return _DayAnonRankIndex(
        n_rows=n_rows,
        n_cols=n_cols,
        val_dtype=val_dtype,
        order=order,
        inv_order=inv_order,
        flat_starts=flat_starts,
        flat_ends=flat_ends,
        tie_r=tie_r,
        tie_c=tie_c,
        tie_flat_starts=tie_flat_starts,
        tie_flat_ends=tie_flat_ends,
        c_base_int=c_base_int,
        z_base=z_base,
        valid_base=valid_base,
        rows_col=rows_col,
        work_sorted=np.zeros((n_rows, n_cols), dtype=val_dtype),
        work_pad=np.zeros((n_rows, n_cols + 1), dtype=val_dtype),
        work_g_s=np.empty((n_rows, n_cols), dtype=val_dtype),
        work_c_int=np.empty((n_rows, n_cols), dtype=val_dtype),
        work_c_f64=np.empty((n_rows, n_cols), dtype=np.float64),
    )


def _subset_spearman_from_index(
    idx: _DayAnonRankIndex,
    keep_local: np.ndarray,
    z_c_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """利用预排序索引在子集 `keep_local` 上计算精确 Spearman 相关矩阵 `(n_valid_f, n_valid_c)`。

    利用非并列保留元素满足 ``D_pad[e+1] == D_pad[s]``（或 ``P_pad[e+1] == P_pad[s] + 1``）
    的性质，将全表随机 gather 由两次减半为一次，仅对稀疏并列单元做精确修正，并复用日内工作缓冲。
    结果与重排 `scipy.stats.rankdata(method='average')` 保持机器精度一致 (`< 1e-12`)。
    """
    n_cols = idx.n_cols
    k_kept = int(np.count_nonzero(keep_local))
    n_drop = n_cols - k_kept
    if n_drop == 0:
        prod = np.clip(idx.z_base[idx.valid_base] @ z_c_valid.T, -1.0, 1.0)
        return idx.valid_base, prod

    val_dtype = idx.val_dtype
    drop_idx = np.flatnonzero(~keep_local)
    has_ties = idx.tie_r.size > 0

    if n_drop * 8 < n_cols:
        # 稀疏缺失路径：仅对 d 个缺失列落点求前缀和，并就地还原 work_sorted 为全零
        drop_pos = idx.inv_order[:, drop_idx]
        idx.work_sorted[idx.rows_col, drop_pos] = 1
        np.cumsum(idx.work_sorted, axis=1, dtype=val_dtype, out=idx.work_pad[:, 1:])
        idx.work_sorted[idx.rows_col, drop_pos] = 0

        d_flat = idx.work_pad.ravel()
        g_s = idx.work_g_s
        np.take(d_flat, idx.flat_starts, out=g_s)
        c_int = idx.work_c_int
        np.subtract(idx.c_base_int, g_s, out=c_int)
        c_int -= g_s
        c_int += val_dtype(n_drop)
        if has_ties:
            c_int[idx.tie_r, idx.tie_c] -= d_flat[idx.tie_flat_ends] - d_flat[idx.tie_flat_starts]
        c_int[:, drop_idx] = 0
        np.copyto(idx.work_c_f64, c_int)
        c_mat = idx.work_c_f64
        z_c_use = np.zeros((z_c_valid.shape[0], n_cols), dtype=np.float64)
        z_c_use[:, keep_local] = z_c_valid
    else:
        keep_sorted = keep_local[idx.order]
        np.cumsum(keep_sorted, axis=1, dtype=val_dtype, out=idx.work_pad[:, 1:])
        p_flat = idx.work_pad.ravel()
        if k_kept * 4 >= n_cols:
            g_s = idx.work_g_s
            np.take(p_flat, idx.flat_starts, out=g_s)
            c_int = idx.work_c_int
            np.add(g_s, g_s, out=c_int)
            c_int += val_dtype(1 - k_kept)
            if has_ties:
                c_int[idx.tie_r, idx.tie_c] += (
                    p_flat[idx.tie_flat_ends] - p_flat[idx.tie_flat_starts] - val_dtype(1)
                )
            c_int[:, drop_idx] = 0
            np.copyto(idx.work_c_f64, c_int)
            c_mat = idx.work_c_f64
            z_c_use = np.zeros((z_c_valid.shape[0], n_cols), dtype=np.float64)
            z_c_use[:, keep_local] = z_c_valid
        else:
            c_sub = p_flat[idx.flat_starts[:, keep_local]]
            c_sub += p_flat[idx.flat_ends[:, keep_local]]
            c_sub -= val_dtype(k_kept)
            c_mat = c_sub.astype(np.float64)
            z_c_use = z_c_valid

    norms = np.sqrt(np.einsum("ij,ij->i", c_mat, c_mat))
    valid_f = norms > (2.0 * _EPS)
    if not np.any(valid_f):
        return valid_f, np.empty((0, z_c_valid.shape[0]), dtype=np.float64)
    if bool(np.all(valid_f)):
        prod = (c_mat @ z_c_use.T) / norms[:, None]
    else:
        prod = (c_mat[valid_f] @ z_c_use.T) / norms[valid_f, None]
    return valid_f, np.clip(prod, -1.0, 1.0)


def _cross_sectional_spearman_batch_day(
    anon_day: np.ndarray,
    cand_day: np.ndarray,
    mask_day: np.ndarray,
    *,
    min_names: int = 5,
) -> np.ndarray:
    """单日批量计算 `(F, N)` 与 `(C, N)` 之间的精确共同有效样本 Spearman 矩阵 `(F, C)`。

    1. 按精确有效掩码签名对 `anon_day` 分组（生产 anon400 同日通常仅 1 组）；
    2. 在每个 `anon` 组有效集合 `a_ok` 上，按交集掩码 ``inter = a_ok & c_ok`` 聚合候选；
    3. 当同组 `anon` 行数 > 4 且存在多组交集掩码时，仅对 `anon` 组排序一次构建
       `_DayAnonRankIndex`，其余交集组通过 O(F*M) 前缀和精确更新平均秩并以 BLAS 矩阵乘求解；
    4. 与 `scipy.stats.rankdata(method='average')` 逐对计算保持 `< 1e-12` 精确一致。
    """
    n_f = int(anon_day.shape[0])
    n_c = int(cand_day.shape[0])
    out = np.full((n_f, n_c), np.nan, dtype=np.float64)
    if n_f == 0 or n_c == 0:
        return out

    m_day = np.asarray(mask_day, dtype=bool)
    anon_fin = np.isfinite(anon_day) & m_day[None, :]
    cand_fin = np.isfinite(cand_day) & m_day[None, :]

    anon_counts = np.count_nonzero(anon_fin, axis=1)
    cand_counts = np.count_nonzero(cand_fin, axis=1)
    valid_c_global = np.flatnonzero(cand_counts >= min_names)
    if valid_c_global.size == 0:
        return out

    anon_groups: dict[bytes, tuple[np.ndarray, list[int]]] = {}
    for fi in np.flatnonzero(anon_counts >= min_names).tolist():
        ok = anon_fin[fi]
        sig = np.packbits(ok).tobytes()
        entry = anon_groups.get(sig)
        if entry is None:
            anon_groups[sig] = (ok, [fi])
        else:
            entry[1].append(fi)

    if not anon_groups:
        return out

    cand_fin_valid = cand_fin[valid_c_global]

    for a_ok, f_indices in anon_groups.values():
        a_idx = np.flatnonzero(a_ok)
        m_a = int(a_idx.size)
        if m_a < min_names:
            continue

        # 按与当前 a_ok 的精确交集掩码对候选分组，合并仅在 a_ok 外部差异的候选
        inter_local_mat = cand_fin_valid[:, a_idx]  # (n_vc_global, m_a)
        inter_counts = np.count_nonzero(inter_local_mat, axis=1)
        inter_groups: dict[bytes, tuple[np.ndarray, list[int]]] = {}
        full_sig = np.packbits(np.ones(m_a, dtype=bool)).tobytes()

        for pos in np.flatnonzero(inter_counts >= min_names).tolist():
            ci = int(valid_c_global[pos])
            keep_loc = inter_local_mat[pos]
            sig = full_sig if int(inter_counts[pos]) == m_a else np.packbits(keep_loc).tobytes()
            entry = inter_groups.get(sig)
            if entry is None:
                inter_groups[sig] = (keep_loc, [ci])
            else:
                entry[1].append(ci)

        if not inter_groups:
            continue

        f_arr_idx = np.asarray(f_indices, dtype=np.intp)
        use_rank_index = len(f_indices) > 4 and (
            len(inter_groups) > 1 or full_sig not in inter_groups
        )
        rank_index = (
            _build_day_anon_rank_index(np.asarray(anon_day[f_arr_idx][:, a_idx], dtype=np.float64))
            if use_rank_index
            else None
        )

        for sig, (keep_loc, c_indices) in inter_groups.items():
            c_arr_idx = np.asarray(c_indices, dtype=np.intp)
            sub_cols = a_idx if sig == full_sig else a_idx[keep_loc]
            z_c, valid_c = _average_rank_2d_zscore(
                np.asarray(cand_day[c_arr_idx][:, sub_cols], dtype=np.float64)
            )
            if not np.any(valid_c):
                continue
            v_c_idx = c_arr_idx[valid_c]
            z_c_v = z_c[valid_c]

            if rank_index is not None:
                valid_f, prod = _subset_spearman_from_index(rank_index, keep_loc, z_c_v)
                if np.any(valid_f):
                    out[np.ix_(f_arr_idx[valid_f], v_c_idx)] = prod
            else:
                z_a, valid_a = _average_rank_2d_zscore(
                    np.asarray(anon_day[f_arr_idx][:, sub_cols], dtype=np.float64)
                )
                if np.any(valid_a):
                    prod = np.clip(z_a[valid_a] @ z_c_v.T, -1.0, 1.0)
                    out[np.ix_(f_arr_idx[valid_a], v_c_idx)] = prod

    return out


# ==============================================================================
# 批量单日 Barra Constrained WLS 与 Spanning 求解器
# ==============================================================================


def _weighted_r2_batch(Y: np.ndarray, resid: np.ndarray, w: np.ndarray) -> np.ndarray:
    """对 `(m, B)` 矩阵向量化计算加权 R²。"""
    n_b = int(Y.shape[1])
    w_sum = float(np.sum(w))
    if w_sum <= _EPS:
        return np.full(n_b, np.nan, dtype=np.float64)
    y_bar = (w @ Y) / w_sum  # (B,)
    tss = w @ ((Y - y_bar[None, :]) ** 2)
    rss = w @ (resid**2)
    safe_tss = np.where(tss > _EPS, tss, 1.0)
    val = np.where(tss > _EPS, 1.0 - rss / safe_tss, np.nan)
    val = np.where((val >= -1e-9) & (val < 0.0), 0.0, val)
    return np.where((val > 1.0) & (val <= 1.0 + 1e-9), 1.0, val)


def _max_weighted_ortho_batch(X: np.ndarray, resid: np.ndarray, w: np.ndarray) -> np.ndarray:
    """对 `(m, B)` 残差矩阵向量化计算对设计矩阵 `X` 的最大加权正交误差。"""
    n_b = int(resid.shape[1])
    if X.shape[1] == 0:
        return np.zeros(n_b, dtype=np.float64)
    sqrt_w = np.sqrt(w)
    r_w = resid * sqrt_w[:, None]
    r_norms = np.linalg.norm(r_w, axis=0)
    x_w = X * sqrt_w[:, None]
    col_norms = np.linalg.norm(x_w, axis=0)
    valid = col_norms > _EPS
    if not np.any(valid):
        return np.zeros(n_b, dtype=np.float64)
    dots = np.abs(x_w[:, valid].T @ r_w)  # (p_valid, B)
    safe_r = np.where(r_norms > _EPS, r_norms, 1.0)
    ratios = dots / (col_norms[valid, None] * safe_r[None, :])
    return np.where(r_norms > _EPS, np.max(ratios, axis=0), 0.0)


def _solve_weighted_design_batch(
    X_w: np.ndarray,
    Y_w: np.ndarray,
    *,
    ridge_eps: float,
    cond_threshold: float,
) -> tuple[np.ndarray, int, bool, bool]:
    """对共享设计矩阵 `X_w (m, p)` 与多因子右端项 `Y_w (m, B)` 执行单次分解批量求解。"""
    n_free = int(X_w.shape[1])
    n_b = int(Y_w.shape[1])
    if n_free == 0:
        return np.empty((0, n_b), dtype=np.float64), 0, False, False

    s_vals = np.linalg.svd(X_w, compute_uv=False)
    s_max = float(s_vals[0]) if s_vals.size > 0 else 0.0
    tol = max(X_w.shape) * np.finfo(np.float64).eps * s_max
    eff_rank = int(np.sum(s_vals > tol))
    rank_def = eff_rank < n_free
    if s_max <= _EPS:
        return np.zeros((n_free, n_b), dtype=np.float64), 0, True, True

    s_min = float(s_vals[-1]) if s_vals.size > 0 else 0.0
    cond = (s_max / s_min) if s_min > _EPS else math.inf
    ill_cond = rank_def or (not math.isfinite(cond)) or (cond > cond_threshold)

    if ill_cond and ridge_eps <= 0.0:
        theta, *_ = np.linalg.lstsq(X_w, Y_w, rcond=1e-10)
        return np.asarray(theta, dtype=np.float64), eff_rank, rank_def, True

    gram = X_w.T @ X_w
    if ridge_eps > 0.0:
        gram = gram + np.eye(n_free, dtype=np.float64) * float(ridge_eps)
    rhs = X_w.T @ Y_w
    try:
        theta = np.linalg.solve(gram, rhs)
        return np.asarray(theta, dtype=np.float64), eff_rank, rank_def, False
    except np.linalg.LinAlgError:
        theta, *_ = np.linalg.lstsq(X_w, Y_w, rcond=1e-10)
        return np.asarray(theta, dtype=np.float64), eff_rank, True, True


@dataclass(slots=True)
class _BarraBatchDayResult:
    """单日多因子批量 Barra Constrained WLS 回归结果。"""

    ok: np.ndarray  # (F_b,) bool
    rank_deficient: np.ndarray  # (F_b,) bool
    n_obs: np.ndarray  # (F_b,) int64
    beta_styles: np.ndarray  # (F_b, K_s) float64
    r2_style: np.ndarray  # (F_b,) float64
    r2_full: np.ndarray  # (F_b,) float64
    ortho_country: np.ndarray  # (F_b,) float64
    ortho_style: np.ndarray  # (F_b,) float64
    ortho_industry: np.ndarray  # (F_b,) float64
    ortho_max: np.ndarray  # (F_b,) float64
    residuals: np.ndarray  # (F_b, N) float64, invalid positions NaN
    failure_reasons: list[str | None]


def _solve_barra_cross_section_batch_day(
    factor_day: np.ndarray,
    style_row: np.ndarray,
    industry_row: np.ndarray,
    *,
    mkt_cap_row: np.ndarray | None,
    base_mask_row: np.ndarray,
    weight_scheme: WeightScheme,
    min_obs: int,
    ridge_eps: float,
    cond_threshold: float,
    standardize_factor_cs: bool,
) -> _BarraBatchDayResult:
    """单日对 `(F_b, N)` 因子矩阵按精确有效掩码分组执行批量 Barra Constrained WLS。"""
    n_f, n_n = factor_day.shape
    k_styles = int(style_row.shape[1])
    is_dummies = industry_row.ndim == 2

    ok_out = np.zeros(n_f, dtype=bool)
    rdef_out = np.zeros(n_f, dtype=bool)
    n_obs_out = np.zeros(n_f, dtype=np.int64)
    beta_out = np.full((n_f, k_styles), np.nan, dtype=np.float64)
    r2_s_out = np.full(n_f, np.nan, dtype=np.float64)
    r2_f_out = np.full(n_f, np.nan, dtype=np.float64)
    oc_out = np.full(n_f, np.nan, dtype=np.float64)
    os_out = np.full(n_f, np.nan, dtype=np.float64)
    oi_out = np.full(n_f, np.nan, dtype=np.float64)
    om_out = np.full(n_f, np.nan, dtype=np.float64)
    resid_out = np.full((n_f, n_n), np.nan, dtype=np.float64)
    reasons: list[str | None] = [None] * n_f

    f_fin = np.isfinite(factor_day)
    has_any_fin = np.any(f_fin, axis=1)
    for fi in np.flatnonzero(~has_any_fin).tolist():
        reasons[fi] = "all_nan_factor"

    if not np.any(has_any_fin):
        return _BarraBatchDayResult(
            ok=ok_out,
            rank_deficient=rdef_out,
            n_obs=n_obs_out,
            beta_styles=beta_out,
            r2_style=r2_s_out,
            r2_full=r2_f_out,
            ortho_country=oc_out,
            ortho_style=os_out,
            ortho_industry=oi_out,
            ortho_max=om_out,
            residuals=resid_out,
            failure_reasons=reasons,
        )

    if weight_scheme == "sqrt_mkt_cap":
        if mkt_cap_row is None:
            for fi in np.flatnonzero(has_any_fin).tolist():
                reasons[fi] = "no_valid_weights"
            return _BarraBatchDayResult(
                ok=ok_out,
                rank_deficient=rdef_out,
                n_obs=n_obs_out,
                beta_styles=beta_out,
                r2_style=r2_s_out,
                r2_full=r2_f_out,
                ortho_country=oc_out,
                ortho_style=os_out,
                ortho_industry=oi_out,
                ortho_max=om_out,
                residuals=resid_out,
                failure_reasons=reasons,
            )
        cap_arr = np.asarray(mkt_cap_row, dtype=np.float64)
        cap_ok = np.isfinite(cap_arr) & (cap_arr > 0.0)
    else:
        cap_arr = np.ones(n_n, dtype=np.float64)
        cap_ok = np.ones(n_n, dtype=bool)

    base_ok = np.all(np.isfinite(style_row), axis=1) & np.asarray(base_mask_row, dtype=bool)
    if is_dummies:
        base_ok &= np.all(np.isfinite(industry_row), axis=1)
    else:
        base_ok &= np.isfinite(industry_row)
    base_ok &= cap_ok

    # 按有效样本掩码签名对所有有值因子分组
    mask_groups: dict[bytes, tuple[np.ndarray, list[int]]] = {}
    for fi in np.flatnonzero(has_any_fin).tolist():
        ok_f = f_fin[fi] & base_ok
        sig = np.packbits(ok_f).tobytes()
        entry = mask_groups.get(sig)
        if entry is None:
            mask_groups[sig] = (ok_f, [fi])
        else:
            entry[1].append(fi)

    for ok_mask, f_indices in mask_groups.values():
        valid_idx = np.flatnonzero(ok_mask)
        m = int(valid_idx.size)
        if m == 0:
            for fi in f_indices:
                reasons[fi] = "no_valid_styles"
            continue
        if m < min_obs:
            for fi in f_indices:
                n_obs_out[fi] = m
                reasons[fi] = "insufficient_obs"
            continue

        caps = cap_arr[valid_idx]
        w = np.sqrt(caps) if weight_scheme == "sqrt_mkt_cap" else np.ones(m, dtype=np.float64)
        w_mean = float(np.mean(w))
        if w_mean <= _EPS:
            for fi in f_indices:
                n_obs_out[fi] = m
                reasons[fi] = "no_valid_weights"
            continue
        w = w / w_mean
        sqrt_w = np.sqrt(w)

        f_idx_arr = np.asarray(f_indices, dtype=np.intp)
        y_raw = np.asarray(factor_day[f_idx_arr][:, valid_idx].T, dtype=np.float64)  # (m, B)
        stds = np.std(y_raw, axis=0)
        non_const = stds > _EPS
        for pos in np.flatnonzero(~non_const).tolist():
            fi = f_indices[pos]
            n_obs_out[fi] = m
            reasons[fi] = "zero_variance_factor"
        if not np.any(non_const):
            continue

        active_f = f_idx_arr[non_const]
        y_mat = y_raw[:, non_const]

        if standardize_factor_cs:
            w_sum = float(np.sum(w))
            y_mean = (w @ y_mat) / w_sum
            y_cent = y_mat - y_mean[None, :]
            y_var = (w @ (y_cent**2)) / w_sum
            var_ok = y_var > _EPS
            for pos in np.flatnonzero(~var_ok).tolist():
                fi = int(active_f[pos])
                n_obs_out[fi] = m
                reasons[fi] = "zero_variance_factor"
            if not np.any(var_ok):
                continue
            active_f = active_f[var_ok]
            y_mat = y_cent[:, var_ok] / np.sqrt(y_var[var_ok])[None, :]

        S = np.asarray(style_row[valid_idx, :], dtype=np.float64)
        ind_sub = industry_row[valid_idx, :] if is_dummies else industry_row[valid_idx]
        D_raw, _n_empty, _n_dup, _ind_map = _extract_industry_dummies_for_day(
            ind_sub, is_dummies=is_dummies
        )

        ones = np.ones((m, 1), dtype=np.float64)
        X_style = np.hstack([S, ones])
        y_w = y_mat * sqrt_w[:, None]

        theta_s, _rank_s, rdef_s, _svd_s = _solve_weighted_design_batch(
            X_style * sqrt_w[:, None],
            y_w,
            ridge_eps=ridge_eps,
            cond_threshold=cond_threshold,
        )
        resid_style = y_mat - X_style @ theta_s
        r2_style_vec = _weighted_r2_batch(y_mat, resid_style, w)

        n_active_raw = int(D_raw.shape[1])
        if n_active_raw > 0:
            ind_weights = (
                np.maximum(np.sum(np.abs(D_raw) * caps[:, None], axis=0), 0.0)
                if weight_scheme == "sqrt_mkt_cap"
                else np.maximum(np.sum(np.abs(D_raw), axis=0), 0.0)
            )
            row_sum_err = float(np.max(np.abs(np.sum(D_raw, axis=1) - 1.0)))
            if n_active_raw >= 2 and row_sum_err < 1e-9:
                ref_pos = int(np.argmax(ind_weights))
                other_idx = [j for j in range(n_active_raw) if j != ref_pos]
                n_free = k_styles + 1 + len(other_idx)
                R = np.zeros((k_styles + 1 + n_active_raw, n_free), dtype=np.float64)
                R[: k_styles + 1, : k_styles + 1] = np.eye(k_styles + 1, dtype=np.float64)
                ref_w = float(ind_weights[ref_pos])
                for j_col, ind_j in enumerate(other_idx):
                    col = k_styles + 1 + j_col
                    R[k_styles + 1 + ind_j, col] = 1.0
                    R[k_styles + 1 + ref_pos, col] = -float(ind_weights[ind_j]) / max(ref_w, _EPS)
            elif n_active_raw == 1 and row_sum_err < 1e-9:
                n_free = k_styles + 1
                R = np.zeros((k_styles + 1 + 1, n_free), dtype=np.float64)
                R[: k_styles + 1, : k_styles + 1] = np.eye(k_styles + 1, dtype=np.float64)
            else:
                n_free = k_styles + 1 + n_active_raw
                R = np.eye(n_free, dtype=np.float64)

            X_full = np.hstack([S, ones, D_raw])
            XR = X_full @ R
            theta_f, _eff_rank, rank_def, _used_svd = _solve_weighted_design_batch(
                XR * sqrt_w[:, None],
                y_w,
                ridge_eps=ridge_eps,
                cond_threshold=cond_threshold,
            )
            beta_all = R @ theta_f  # (p_full, B_act)
            beta_styles_mat = beta_all[:k_styles, :].T  # (B_act, K_s)
            resid_full = y_mat - X_full @ beta_all  # (m, B_act)
            ortho_ind_vec = _max_weighted_ortho_batch(D_raw, resid_full, w)
        else:
            beta_styles_mat = theta_s[:k_styles, :].T
            resid_full = resid_style
            ortho_ind_vec = np.zeros(active_f.size, dtype=np.float64)
            rank_def = rdef_s

        r2_full_vec = _weighted_r2_batch(y_mat, resid_full, w)
        ortho_c_vec = _max_weighted_ortho_batch(ones, resid_full, w)
        ortho_s_vec = _max_weighted_ortho_batch(S, resid_full, w)
        ortho_m_vec = np.maximum(np.maximum(ortho_c_vec, ortho_s_vec), ortho_ind_vec)

        ok_out[active_f] = True
        rdef_out[active_f] = rank_def
        n_obs_out[active_f] = m
        beta_out[active_f, :] = beta_styles_mat
        r2_s_out[active_f] = r2_style_vec
        r2_f_out[active_f] = r2_full_vec
        oc_out[active_f] = ortho_c_vec
        os_out[active_f] = ortho_s_vec
        oi_out[active_f] = ortho_ind_vec
        om_out[active_f] = ortho_m_vec
        resid_out[np.ix_(active_f, valid_idx)] = resid_full.T
        if rank_def:
            for fi in active_f.tolist():
                reasons[fi] = "rank_deficient"

    return _BarraBatchDayResult(
        ok=ok_out,
        rank_deficient=rdef_out,
        n_obs=n_obs_out,
        beta_styles=beta_out,
        r2_style=r2_s_out,
        r2_full=r2_f_out,
        ortho_country=oc_out,
        ortho_style=os_out,
        ortho_industry=oi_out,
        ortho_max=om_out,
        residuals=resid_out,
        failure_reasons=reasons,
    )


def _build_mgs2_orthonormal_basis(bench_sub: np.ndarray) -> np.ndarray:
    """与 Rust `calc_daily_spanning_ic` 严格等价的二次修正 Gram-Schmidt (MGS2) 标准正交基。

    Args:
        bench_sub: 形状 ``(m, K_b)`` 的有限基准因子切片。

    Returns:
        形状 ``(m, r)`` 的标准正交基矩阵 ``Q``，首列为截距 ``1 / sqrt(m)``。
    """
    m, k_b = bench_sub.shape
    mf = float(m)
    inv_sqrt_m = 1.0 / math.sqrt(mf)
    basis: list[np.ndarray] = [np.full(m, inv_sqrt_m, dtype=np.float64)]
    col_tol = 1e-10 * math.sqrt(mf)

    for j in range(k_b):
        col = bench_sub[:, j].astype(np.float64, copy=True)
        mean_c = float(np.mean(col))
        col -= mean_c
        std_c = float(math.sqrt(float(np.dot(col, col)) / mf))
        if not math.isfinite(std_c) or std_c <= 1e-12:
            continue
        col /= std_c

        for _ in range(2):
            for q in basis:
                col -= float(np.dot(col, q)) * q

        norm = float(np.linalg.norm(col))
        if not math.isfinite(norm) or norm <= col_tol:
            continue
        col /= norm
        basis.append(col)

    return np.column_stack(basis)


def _calc_spanning_batch_day(
    target_day: np.ndarray,
    bench_day: np.ndarray,
    label_row: np.ndarray,
    mask_row: np.ndarray,
    *,
    min_names: int,
) -> np.ndarray:
    """单日批量计算 `(F_b, N)` 对 `bench_day (K_b, N)` 的 MGS2 Spanning 残差 RankIC。"""
    n_f = int(target_day.shape[0])
    n_b = int(bench_day.shape[0])
    out = np.full(n_f, np.nan, dtype=np.float64)
    if n_f == 0:
        return out

    req_min = max(int(min_names), 2, n_b + 2)
    base_ok = np.asarray(mask_row, dtype=bool) & np.isfinite(label_row)
    if n_b > 0:
        base_ok &= np.all(np.isfinite(bench_day), axis=0)
    if int(np.count_nonzero(base_ok)) < req_min:
        return out

    t_fin = np.isfinite(target_day)
    groups: dict[bytes, tuple[np.ndarray, list[int]]] = {}
    for fi in range(n_f):
        ok_f = t_fin[fi] & base_ok
        if int(np.count_nonzero(ok_f)) < req_min:
            continue
        sig = np.packbits(ok_f).tobytes()
        entry = groups.get(sig)
        if entry is None:
            groups[sig] = (ok_f, [fi])
        else:
            entry[1].append(fi)

    for ok_mask, f_indices in groups.values():
        valid_idx = np.flatnonzero(ok_mask)
        m = int(valid_idx.size)
        if m < req_min:
            continue

        f_arr_idx = np.asarray(f_indices, dtype=np.intp)
        y_mat = np.asarray(target_day[f_arr_idx][:, valid_idx].T, dtype=np.float64)  # (m, B)
        orig_var = np.var(y_mat, axis=0)
        v0 = np.isfinite(orig_var) & (orig_var > 1e-24)
        if not np.any(v0):
            continue

        active_f = f_arr_idx[v0]
        y_act = y_mat[:, v0]
        orig_var_act = orig_var[v0]

        if n_b > 0:
            q_mat = _build_mgs2_orthonormal_basis(bench_day[:, valid_idx].T)
            resid = y_act - q_mat @ (q_mat.T @ y_act)
        else:
            resid = y_act

        r_var = np.var(resid, axis=0)
        v1 = np.isfinite(r_var) & (r_var > 1e-24) & (r_var > 1e-18 * orig_var_act)
        if not np.any(v1):
            continue

        z_l, valid_l = _average_rank_2d_zscore(
            np.asarray(label_row[valid_idx], dtype=np.float64)[None, :]
        )
        if not bool(valid_l[0]):
            continue

        final_f = active_f[v1]
        z_r, valid_r = _average_rank_2d_zscore(resid[:, v1].T)
        if np.any(valid_r):
            corr = np.clip(z_r[valid_r] @ z_l[0], -1.0, 1.0)
            out[final_f[valid_r]] = corr

    return out


def _summarize_spanning_series(
    daily_ic: np.ndarray, *, horizon: int
) -> tuple[int, float, float, float, float]:
    """与 Rust `calc_spanning_metrics` 严格一致的汇总统计。"""
    valid = daily_ic[np.isfinite(daily_ic)]
    valid_days = int(valid.size)
    if valid_days == 0:
        return 0, 0.0, 0.0, 0.0, 0.0
    mean_ic = float(np.mean(valid))
    std_ic = float(np.std(valid, ddof=1)) if valid_days > 1 else 0.0
    icir = (mean_ic / std_ic) if std_ic > 1e-12 else 0.0
    h = float(max(1, int(horizon)))
    eff_n = float(valid_days) / h
    t_stat = (icir * math.sqrt(float(valid_days))) if (std_ic > 1e-12 and valid_days > 1) else 0.0
    t_stat_adj = (icir * math.sqrt(eff_n)) if (std_ic > 1e-12 and valid_days > 1) else 0.0
    return valid_days, mean_ic, icir, t_stat, t_stat_adj


def _newey_west_t_stat(series: np.ndarray, *, max_lags: int | None = None) -> float:
    """计算时间序列均值的 Newey-West 自相关稳健 t 统计量。"""
    clean = np.asarray(series, dtype=np.float64)
    clean = clean[np.isfinite(clean)]
    n = int(clean.size)
    if n < 3:
        return float("nan")
    mean = float(np.mean(clean))
    centered = clean - mean
    gamma0 = float(np.dot(centered, centered)) / float(n)
    if gamma0 <= _EPS:
        return float("nan")
    if max_lags is None:
        # Newey-West (1994) plug-in rule
        lags = max(1, min(math.floor(4.0 * ((n / 100.0) ** (2.0 / 9.0))), n - 1))
    else:
        lags = max(0, min(int(max_lags), n - 1))
    lrv = gamma0
    for lag in range(1, lags + 1):
        weight = 1.0 - float(lag) / float(lags + 1)
        cov = float(np.dot(centered[lag:], centered[:-lag])) / float(n)
        lrv += 2.0 * weight * cov
    lrv = max(lrv, 0.25 * gamma0)
    se = math.sqrt(lrv / float(n))
    return mean / se if se > _EPS else float("nan")


def _summarize_ic_array(
    daily_ic: np.ndarray, *, nw_max_lags: int | None = None
) -> tuple[float, float, float]:
    clean = daily_ic[np.isfinite(daily_ic)]
    n = int(clean.size)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(clean))
    if n < 2:
        return mean, float("nan"), float("nan")
    std = float(np.std(clean, ddof=1))
    icir = mean / std if std > _EPS else float("nan")
    nw_t = _newey_west_t_stat(clean, max_lags=nw_max_lags)
    return mean, icir, nw_t


def estimate_lag_decay_half_life(
    lag_ics: Mapping[int, float],
    *,
    sign: int = 0,
    sign_source: str = "unspecified",
    min_initial_ic: float = 1e-3,
    min_points: int = 3,
    min_r2: float = 0.50,
    max_half_life_ratio: float = 10.0,
) -> LagHalfLifeEstimate:
    """仅在单日滞后衰减谱 ``(k=0..max_lag)`` 上估计指数衰减半衰期。

    拟合模型: ``log(signed_ic[k]) = a - lambda * k``，``half_life = ln(2) / lambda``。
    当初始信号近零、提前变号、有效正滞后点不足、不衰减或拟合不稳定时，
    显式返回 ``half_life=nan`` 与具体不可估计原因。
    """
    if not lag_ics:
        return LagHalfLifeEstimate(
            half_life=float("nan"),
            decay_lambda=float("nan"),
            fit_r2=float("nan"),
            n_points_used=0,
            sign_used=0,
            sign_source=sign_source,
            status="insufficient_obs",
        )

    lags = sorted(int(k) for k in lag_ics)
    max_lag = max(lags)
    if 0 not in lag_ics or not math.isfinite(float(lag_ics[0])):
        return LagHalfLifeEstimate(
            half_life=float("nan"),
            decay_lambda=float("nan"),
            fit_r2=float("nan"),
            n_points_used=0,
            sign_used=0,
            sign_source=sign_source,
            status="insufficient_obs",
        )

    ic0_raw = float(lag_ics[0])
    if sign in (1, -1):
        eff_sign = int(sign)
        eff_source = sign_source
    elif abs(ic0_raw) < min_initial_ic:
        return LagHalfLifeEstimate(
            half_life=float("nan"),
            decay_lambda=float("nan"),
            fit_r2=float("nan"),
            n_points_used=0,
            sign_used=0,
            sign_source="lag0_near_zero",
            status="near_zero_signal",
        )
    else:
        eff_sign = 1 if ic0_raw > 0.0 else -1
        eff_source = "descriptive_lag0"

    ic0 = ic0_raw * float(eff_sign)
    if abs(ic0) < min_initial_ic:
        return LagHalfLifeEstimate(
            half_life=float("nan"),
            decay_lambda=float("nan"),
            fit_r2=float("nan"),
            n_points_used=0,
            sign_used=eff_sign,
            sign_source=eff_source,
            status="near_zero_signal",
        )
    if ic0 <= 0.0:
        return LagHalfLifeEstimate(
            half_life=float("nan"),
            decay_lambda=float("nan"),
            fit_r2=float("nan"),
            n_points_used=0,
            sign_used=eff_sign,
            sign_source=eff_source,
            status="sign_flip",
        )

    # 收集从 k=0 起连续为正的滞后前缀，首次遇到变号或非正即截止
    xs: list[float] = []
    ys: list[float] = []
    saw_sign_flip = False
    for k in lags:
        val_raw = float(lag_ics[k])
        if not math.isfinite(val_raw):
            break
        val = val_raw * float(eff_sign)
        if val <= 0.0:
            saw_sign_flip = True
            break
        xs.append(float(k))
        ys.append(math.log(val))

    if len(xs) < min_points:
        status = "sign_flip" if saw_sign_flip else "insufficient_positive_lags"
        return LagHalfLifeEstimate(
            half_life=float("nan"),
            decay_lambda=float("nan"),
            fit_r2=float("nan"),
            n_points_used=len(xs),
            sign_used=eff_sign,
            sign_source=eff_source,
            status=status,
        )

    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    reg: Any = stats.linregress(x_arr, y_arr)
    slope = float(reg.slope)
    r_val = float(reg.rvalue)
    fit_r2 = r_val * r_val if math.isfinite(r_val) else float("nan")
    lam = -slope

    if not math.isfinite(lam) or lam <= _EPS:
        return LagHalfLifeEstimate(
            half_life=float("nan"),
            decay_lambda=lam,
            fit_r2=fit_r2,
            n_points_used=len(xs),
            sign_used=eff_sign,
            sign_source=eff_source,
            status="non_decaying",
        )

    if not math.isfinite(fit_r2) or fit_r2 < min_r2:
        return LagHalfLifeEstimate(
            half_life=float("nan"),
            decay_lambda=lam,
            fit_r2=fit_r2,
            n_points_used=len(xs),
            sign_used=eff_sign,
            sign_source=eff_source,
            status="unstable_fit",
        )

    hl = math.log(2.0) / lam
    max_hl = max(float(max_lag), 1.0) * float(max_half_life_ratio)
    if not math.isfinite(hl) or hl <= 0.0 or hl > max_hl:
        return LagHalfLifeEstimate(
            half_life=float("nan"),
            decay_lambda=lam,
            fit_r2=fit_r2,
            n_points_used=len(xs),
            sign_used=eff_sign,
            sign_source=eff_source,
            status="unstable_fit",
        )

    return LagHalfLifeEstimate(
        half_life=hl,
        decay_lambda=lam,
        fit_r2=fit_r2,
        n_points_used=len(xs),
        sign_used=eff_sign,
        sign_source=eff_source,
        status="ok",
    )


def _calc_rust_daily_ic(
    factor_mat: np.ndarray,
    label_mat: np.ndarray,
    mask_mat: np.ndarray,
    *,
    min_names: int,
    horizon: int,
) -> np.ndarray:
    f_arr = np.asfortranarray(factor_mat, dtype=np.float64)
    l_arr = np.asfortranarray(label_mat, dtype=np.float64)
    m_arr = np.asfortranarray(mask_mat, dtype=bool)
    res = factorlib_core.calc_ic(
        f_arr, l_arr, m_arr, min_names=min_names, rank=True, horizon=max(1, int(horizon))
    )
    return np.asarray(res["daily_ic"], dtype=np.float64)


def _resolve_dev_matured_rows(
    dates: Sequence[str],
    dev_end_date: str | None,
    horizon: int,
) -> tuple[int, str]:
    """返回 ``dev_end_date`` 内严格已成熟的行数上限（``[0, end_idx)``）及状态。

    T 日入场在 T+1，标签在 T+1+h 成熟；要求 ``maturity_idx < freeze_idx``。
    """
    if dev_end_date is None:
        return 0, "dev_window_unspecified"
    target = str(dev_end_date).strip()[:10]
    d_list = [str(d)[:10] for d in dates]
    freeze_idx = 0
    for d in d_list:
        if d <= target:
            freeze_idx += 1
        else:
            break
    if freeze_idx == 0:
        return 0, "dev_window_empty"
    matured_end = freeze_idx - (int(horizon) + 1)
    if matured_end <= 0:
        return 0, "dev_window_no_matured_labels"
    return matured_end, "frozen"


def run_barra_xray(
    cube: Anon400CubeLike | np.ndarray,
    style_exposures: Mapping[str, np.ndarray] | np.ndarray,
    industry: np.ndarray,
    *,
    mkt_cap: np.ndarray | None = None,
    base_mask: np.ndarray | None = None,
    labels: Mapping[str, np.ndarray] | None = None,
    benchmark_factors: Sequence[np.ndarray] | None = None,
    dates: Sequence[str] | None = None,
    symbols: Sequence[str] | None = None,
    factor_names: Sequence[str] | None = None,
    style_names: Sequence[str] | None = None,
    config: BarraXRayConfig | None = None,
    output_path: str | Path | None = None,
    max_chunk_bytes: int = DEFAULT_MAX_CHUNK_BYTES,
) -> BarraXRayReport:
    """对匿名因子立方体运行分块 Barra CNE5 XRay 诊断剖析。

    若传入 ``output_path``，以原子方式写出独立 ``anon400_xray.parquet``，
    绝不向 `FactorRegistry` 写入任何匿名因子记录。
    """
    cfg = config or BarraXRayConfig()
    cube_if = _ensure_cube_interface(cube, dates=dates, symbols=symbols, factor_names=factor_names)
    n_f, n_t, n_n = cube_if.shape
    date_strs = tuple(str(d)[:10] for d in cube_if.dates)
    validate_trading_dates(date_strs)

    s_names, style_cube = _normalize_style_exposures(
        style_exposures, n_t, n_n, style_names=style_names
    )
    ind_arr = np.asarray(industry, dtype=np.float64)
    if ind_arr.ndim == 2:
        if ind_arr.shape != (n_t, n_n):
            raise DataAlignmentError(f"industry 形状 {ind_arr.shape} 与 (T={n_t}, N={n_n}) 不匹配")
    elif ind_arr.ndim == 3:
        if ind_arr.shape[:2] != (n_t, n_n):
            raise DataAlignmentError(
                f"industry dummies 形状 {ind_arr.shape} 与 (T={n_t}, N={n_n}, K) 不匹配"
            )
    else:
        raise DataAlignmentError(f"industry 必须为 2D 编码或 3D 哑变量矩阵，实际 {ind_arr.ndim}D")

    if mkt_cap is not None:
        cap_arr = np.asarray(mkt_cap, dtype=np.float64)
        if cap_arr.shape != (n_t, n_n):
            raise DataAlignmentError(f"mkt_cap 形状 {cap_arr.shape} 与 (T={n_t}, N={n_n}) 不匹配")
    else:
        cap_arr = None
        if cfg.weight_scheme == "sqrt_mkt_cap":
            raise ConfigError("weight_scheme='sqrt_mkt_cap' 时必须提供 mkt_cap，或改用 'equal'")

    if base_mask is not None:
        mask_arr = np.asarray(base_mask, dtype=bool)
        if mask_arr.shape != (n_t, n_n):
            raise DataAlignmentError(
                f"base_mask 形状 {mask_arr.shape} 与 (T={n_t}, N={n_n}) 不匹配"
            )
    else:
        mask_arr = np.ones((n_t, n_n), dtype=bool)

    label_map: dict[str, np.ndarray] = {}
    if labels is not None:
        for lbl_name, lbl_mat in labels.items():
            mat = np.asarray(lbl_mat, dtype=np.float64)
            if mat.shape != (n_t, n_n):
                raise DataAlignmentError(
                    f"标签 {lbl_name!r} 形状 {mat.shape} 与 (T={n_t}, N={n_n}) 不匹配"
                )
            label_map[str(lbl_name)] = mat

    bench_list: list[np.ndarray] = []
    if benchmark_factors:
        for b_idx, b_mat in enumerate(benchmark_factors):
            arr = np.asfortranarray(b_mat, dtype=np.float64)
            if arr.shape != (n_t, n_n):
                raise DataAlignmentError(
                    f"白盒基准因子 #{b_idx} 形状 {arr.shape} 与 (T={n_t}, N={n_n}) 不匹配"
                )
            bench_list.append(arr)

    primary_total_lbl = (
        f"y_{cfg.primary_horizon}"
        if f"y_{cfg.primary_horizon}" in label_map
        else next((f"y_{h}" for h in cfg.horizons if f"y_{h}" in label_map), None)
    )
    primary_idio_lbl = (
        f"y_idio_{cfg.primary_horizon}"
        if f"y_idio_{cfg.primary_horizon}" in label_map
        else next((f"y_idio_{h}" for h in cfg.horizons if f"y_idio_{h}" in label_map), None)
    )
    sign_lbl = primary_idio_lbl or primary_total_lbl
    if cfg.spanning_label is not None:
        if cfg.spanning_label not in label_map:
            raise KeyError(f"缺少请求的 spanning_label={cfg.spanning_label!r}")
        span_lbl = cfg.spanning_label
    else:
        span_lbl = primary_idio_lbl or primary_total_lbl

    dev_end_idx, dev_status_base = _resolve_dev_matured_rows(
        date_strs,
        cfg.dev_end_date,
        parse_label_horizon(sign_lbl) if sign_lbl else cfg.primary_horizon,
    )

    all_names = list(cube_if.factor_names)
    k_styles = len(s_names)
    pool_total = int(np.sum(mask_arr))

    # 规划单日原始因子与残差因子的去重标签集合，避免对同一标签重复计算 Spearman RankIC
    raw_lbl_names: list[str] = []
    for h in cfg.horizons:
        for key in (f"y_{h}", f"y_idio_{h}"):
            if key in label_map and key not in raw_lbl_names:
                raw_lbl_names.append(key)
    for key in (primary_total_lbl, sign_lbl, "y_1", "y_idio_1"):
        if key is not None and key in label_map and key not in raw_lbl_names:
            raw_lbl_names.append(key)
    raw_lbl_to_pos = {name: i for i, name in enumerate(raw_lbl_names)}

    res_lbl_names: list[str] = []
    for key in (primary_total_lbl, primary_idio_lbl, sign_lbl):
        if key is not None and key in label_map and key not in res_lbl_names:
            res_lbl_names.append(key)
    res_lbl_to_pos = {name: i for i, name in enumerate(res_lbl_names)}

    has_y1 = "y_1" in label_map
    has_y1_idio = "y_idio_1" in label_map
    y1_mat = label_map.get("y_1")
    y1_idio_mat = label_map.get("y_idio_1")
    do_spanning = span_lbl is not None and bool(bench_list)
    span_lbl_mat = label_map[span_lbl] if (do_spanning and span_lbl is not None) else None

    # 为每个因子块创建流式累加器（总内存 ~110 MB @ 400f x 1943d，永不缓存全历史残差立方体）
    def _process_factor_slice(
        f_start: int,
        f_end: int,
        read_chunk_fn: Any,
        date_step: int,
    ) -> list[FactorXRayRecord]:
        c_count = int(f_end - f_start)
        n_raw_lbls = len(raw_lbl_names)
        n_res_lbls = len(res_lbl_names)
        n_lags = cfg.max_lag + 1

        beta_sum = np.zeros((c_count, k_styles), dtype=np.float64)
        beta_cnt = np.zeros((c_count, k_styles), dtype=np.int64)
        r2_styles_all = np.full((c_count, n_t), np.nan, dtype=np.float64)
        r2_fulls_all = np.full((c_count, n_t), np.nan, dtype=np.float64)
        ortho_c_max = np.full(c_count, -math.inf, dtype=np.float64)
        ortho_s_max = np.full(c_count, -math.inf, dtype=np.float64)
        ortho_i_max = np.full(c_count, -math.inf, dtype=np.float64)
        ortho_m_max = np.full(c_count, -math.inf, dtype=np.float64)

        valid_samples_total = np.zeros(c_count, dtype=np.int64)
        n_valid_reg_arr = np.zeros(c_count, dtype=np.int64)
        n_all_nan_arr = np.zeros(c_count, dtype=np.int64)
        n_zero_var_arr = np.zeros(c_count, dtype=np.int64)
        n_insuff_arr = np.zeros(c_count, dtype=np.int64)
        n_rank_def_arr = np.zeros(c_count, dtype=np.int64)
        reason_sets: list[set[str]] = [set() for _ in range(c_count)]

        raw_ic_all = (
            np.full((c_count, n_raw_lbls, n_t), np.nan, dtype=np.float64)
            if n_raw_lbls > 0
            else None
        )
        res_ic_all = (
            np.full((c_count, n_res_lbls, n_t), np.nan, dtype=np.float64)
            if n_res_lbls > 0
            else None
        )
        lag_tot_sum = np.zeros((c_count, n_lags), dtype=np.float64)
        lag_tot_cnt = np.zeros((c_count, n_lags), dtype=np.int64)
        lag_idio_sum = np.zeros((c_count, n_lags), dtype=np.float64)
        lag_idio_cnt = np.zeros((c_count, n_lags), dtype=np.int64)
        span_daily_all = np.full((c_count, n_t), np.nan, dtype=np.float64) if do_spanning else None

        max_workers = max(1, min(16, os.cpu_count() or 1))

        def _compute_single_day(
            t: int, f_day_raw: np.ndarray
        ) -> tuple[
            int,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            list[str | None],
            np.ndarray | None,
            list[int],
            list[int],
            np.ndarray | None,
            np.ndarray | None,
        ]:
            f_day = np.asarray(f_day_raw, dtype=np.float64)
            cap_row = cap_arr[t] if cap_arr is not None else None
            wls = _solve_barra_cross_section_batch_day(
                f_day,
                style_cube[t],
                ind_arr[t],
                mkt_cap_row=cap_row,
                base_mask_row=mask_arr[t],
                weight_scheme=cfg.weight_scheme,
                min_obs=cfg.min_obs,
                ridge_eps=cfg.ridge_eps,
                cond_threshold=cfg.cond_threshold,
                standardize_factor_cs=cfg.standardize_factor_cs,
            )

            # 1) 原始因子单日全量目标 Spearman（持有期标签 + 滞后谱 k>=1）
            raw_target_rows: list[np.ndarray] = [label_map[name][t] for name in raw_lbl_names]
            lag_tot_ks: list[int] = []
            lag_idio_ks: list[int] = []
            if y1_mat is not None:
                for k in range(1, cfg.max_lag + 1):
                    if t + k < n_t:
                        raw_target_rows.append(y1_mat[t + k])
                        lag_tot_ks.append(k)
            if y1_idio_mat is not None:
                for k in range(1, cfg.max_lag + 1):
                    if t + k < n_t:
                        raw_target_rows.append(y1_idio_mat[t + k])
                        lag_idio_ks.append(k)

            raw_ic_day: np.ndarray | None = None
            if raw_target_rows:
                raw_ic_day = _cross_sectional_spearman_batch_day(
                    f_day,
                    np.vstack(raw_target_rows),
                    mask_arr[t],
                    min_names=cfg.min_ic_names,
                )

            # 2) 残差因子单日 Spearman（主总收益 / 主特质收益 / 方向冻结标签）
            res_ic_day: np.ndarray | None = None
            if n_res_lbls > 0:
                res_target_mat = np.vstack([label_map[name][t] for name in res_lbl_names])
                res_ic_day = _cross_sectional_spearman_batch_day(
                    wls.residuals,
                    res_target_mat,
                    mask_arr[t],
                    min_names=cfg.min_ic_names,
                )

            # 3) Spanning 增量检验（批量 MGS2 正交基复用）
            span_day: np.ndarray | None = None
            if do_spanning and span_lbl_mat is not None:
                bench_day = np.vstack([b[t] for b in bench_list])
                span_day = _calc_spanning_batch_day(
                    wls.residuals,
                    bench_day,
                    span_lbl_mat[t],
                    mask_arr[t],
                    min_names=cfg.min_ic_names,
                )

            # 立即释放 wls.residuals（仅返回紧凑标量/向量统计）
            return (
                t,
                wls.ok,
                wls.rank_deficient,
                wls.n_obs,
                wls.beta_styles,
                wls.r2_style,
                wls.r2_full,
                wls.ortho_country,
                wls.ortho_style,
                wls.ortho_industry,
                wls.ortho_max,
                wls.failure_reasons,
                raw_ic_day,
                lag_tot_ks,
                lag_idio_ks,
                res_ic_day,
                span_day,
            )

        use_pool = c_count >= 16 and n_t >= 2 and max_workers > 1
        with (
            _limit_blas_threads(1) if use_pool else contextlib.nullcontext(),
            ThreadPoolExecutor(max_workers=min(max_workers, n_t))
            if use_pool
            else contextlib.nullcontext() as pool,
        ):
            for t_start in range(0, n_t, date_step):
                t_end = min(t_start + date_step, n_t)
                blk_t = t_end - t_start
                f_blk = read_chunk_fn(t_start, t_end)  # (c_count, blk_t, N)

                if pool is not None and blk_t >= 2:
                    day_results = list(
                        pool.map(
                            lambda lt, ts=t_start, fb=f_blk: _compute_single_day(
                                ts + lt, fb[:, lt, :]
                            ),
                            range(blk_t),
                        )
                    )
                else:
                    day_results = [
                        _compute_single_day(t_start + lt, f_blk[:, lt, :]) for lt in range(blk_t)
                    ]

                for (
                    t,
                    ok_d,
                    rdef_d,
                    n_obs_d,
                    beta_d,
                    r2_s_d,
                    r2_f_d,
                    oc_d,
                    os_d,
                    oi_d,
                    om_d,
                    reasons_d,
                    raw_ic_day,
                    lag_tot_ks,
                    lag_idio_ks,
                    res_ic_day,
                    span_day,
                ) in day_results:
                    n_valid_reg_arr += ok_d.astype(np.int64)
                    valid_samples_total += np.where(ok_d, n_obs_d, 0)
                    if np.any(ok_d):
                        ok_idx = np.flatnonzero(ok_d)
                        r2_styles_all[ok_idx, t] = r2_s_d[ok_idx]
                        r2_fulls_all[ok_idx, t] = r2_f_d[ok_idx]
                        b_sub = beta_d[ok_idx]
                        b_fin = np.isfinite(b_sub)
                        beta_sum[ok_idx] += np.where(b_fin, b_sub, 0.0)
                        beta_cnt[ok_idx] += b_fin.astype(np.int64)
                        oc_v = oc_d[ok_idx]
                        os_v = os_d[ok_idx]
                        oi_v = oi_d[ok_idx]
                        om_v = om_d[ok_idx]
                        ortho_c_max[ok_idx] = np.where(
                            np.isfinite(oc_v),
                            np.maximum(ortho_c_max[ok_idx], oc_v),
                            ortho_c_max[ok_idx],
                        )
                        ortho_s_max[ok_idx] = np.where(
                            np.isfinite(os_v),
                            np.maximum(ortho_s_max[ok_idx], os_v),
                            ortho_s_max[ok_idx],
                        )
                        ortho_i_max[ok_idx] = np.where(
                            np.isfinite(oi_v),
                            np.maximum(ortho_i_max[ok_idx], oi_v),
                            ortho_i_max[ok_idx],
                        )
                        ortho_m_max[ok_idx] = np.where(
                            np.isfinite(om_v),
                            np.maximum(ortho_m_max[ok_idx], om_v),
                            ortho_m_max[ok_idx],
                        )
                        if np.any(rdef_d[ok_idx]):
                            for fi in ok_idx[rdef_d[ok_idx]].tolist():
                                n_rank_def_arr[fi] += 1
                                reason_sets[fi].add("rank_deficient")

                    if not np.all(ok_d):
                        for fi in np.flatnonzero(~ok_d).tolist():
                            reason = reasons_d[fi]
                            if reason == "all_nan_factor":
                                n_all_nan_arr[fi] += 1
                            elif reason == "zero_variance_factor":
                                n_zero_var_arr[fi] += 1
                            elif reason == "insufficient_obs":
                                n_insuff_arr[fi] += 1
                            elif reason == "rank_deficient":
                                n_rank_def_arr[fi] += 1
                            if reason:
                                reason_sets[fi].add(reason)

                    if raw_ic_day is not None and raw_ic_all is not None:
                        if n_raw_lbls > 0:
                            raw_ic_all[:, :, t] = raw_ic_day[:, :n_raw_lbls]
                        col_cursor = n_raw_lbls
                        if has_y1:
                            y1_col = raw_ic_day[:, raw_lbl_to_pos["y_1"]]
                            fin0 = np.isfinite(y1_col)
                            lag_tot_sum[:, 0] += np.where(fin0, y1_col, 0.0)
                            lag_tot_cnt[:, 0] += fin0.astype(np.int64)
                            if lag_tot_ks:
                                sub_mat = raw_ic_day[:, col_cursor : col_cursor + len(lag_tot_ks)]
                                fin_sub = np.isfinite(sub_mat)
                                k_idx = np.asarray(lag_tot_ks, dtype=np.intp)
                                lag_tot_sum[:, k_idx] += np.where(fin_sub, sub_mat, 0.0)
                                lag_tot_cnt[:, k_idx] += fin_sub.astype(np.int64)
                                col_cursor += len(lag_tot_ks)
                        if has_y1_idio:
                            y1i_col = raw_ic_day[:, raw_lbl_to_pos["y_idio_1"]]
                            fin0_i = np.isfinite(y1i_col)
                            lag_idio_sum[:, 0] += np.where(fin0_i, y1i_col, 0.0)
                            lag_idio_cnt[:, 0] += fin0_i.astype(np.int64)
                            if lag_idio_ks:
                                sub_mat_i = raw_ic_day[
                                    :, col_cursor : col_cursor + len(lag_idio_ks)
                                ]
                                fin_sub_i = np.isfinite(sub_mat_i)
                                k_idx_i = np.asarray(lag_idio_ks, dtype=np.intp)
                                lag_idio_sum[:, k_idx_i] += np.where(fin_sub_i, sub_mat_i, 0.0)
                                lag_idio_cnt[:, k_idx_i] += fin_sub_i.astype(np.int64)

                    if res_ic_day is not None and res_ic_all is not None:
                        res_ic_all[:, :, t] = res_ic_day

                    if span_day is not None and span_daily_all is not None:
                        span_daily_all[:, t] = span_day

        # 罕见边界兼容：若某因子全部日期 Barra 回归均失败 (n_valid_reg == 0) 且启用 Spanning，
        # 按原契约退化到原始因子矩阵计算 Spanning Test
        zero_reg_spanning_fallback: dict[int, tuple[int, float, float, float, float]] = {}
        if do_spanning and span_lbl is not None and np.any(n_valid_reg_arr == 0):
            sp_h = parse_label_horizon(span_lbl)
            mask_f = np.asfortranarray(mask_arr, dtype=bool)
            lbl_f = np.asfortranarray(label_map[span_lbl], dtype=np.float64)
            zero_indices = np.flatnonzero(n_valid_reg_arr == 0).tolist()
            # 仅在极少数因子失败时按块拼出该因子的 (T, N) 原始矩阵
            raw_fallback = np.empty((len(zero_indices), n_t, n_n), dtype=np.float64)
            for t_s in range(0, n_t, date_step):
                t_e = min(t_s + date_step, n_t)
                blk = read_chunk_fn(t_s, t_e)
                for pos, local_fi in enumerate(zero_indices):
                    raw_fallback[pos, t_s:t_e, :] = blk[local_fi]
            for pos, local_fi in enumerate(zero_indices):
                sp_res = factorlib_core.calc_spanning_test(
                    np.asfortranarray(raw_fallback[pos], dtype=np.float64),
                    bench_list,
                    lbl_f,
                    mask_f,
                    min_names=cfg.min_ic_names,
                    horizon=sp_h,
                )
                zero_reg_spanning_fallback[local_fi] = (
                    int(sp_res["valid_days"]),
                    float(sp_res["mean_ic"]),
                    float(sp_res["icir"]),
                    float(sp_res["t_stat"]),
                    float(sp_res["t_stat_adj"]),
                )

        def _nanstat(arr: np.ndarray, mode: str) -> float:
            fin = arr[np.isfinite(arr)]
            if fin.size == 0:
                return float("nan")
            if mode == "mean":
                return float(np.mean(fin))
            if mode == "median":
                return float(np.median(fin))
            return float(np.max(fin))

        slice_records: list[FactorXRayRecord] = []
        span_h = parse_label_horizon(span_lbl) if (do_spanning and span_lbl is not None) else 1

        for local_i in range(c_count):
            f_idx = f_start + local_i
            f_name = all_names[f_idx]
            n_valid_reg = int(n_valid_reg_arr[local_i])
            n_all_nan = int(n_all_nan_arr[local_i])
            n_zero_var = int(n_zero_var_arr[local_i])
            n_insuff = int(n_insuff_arr[local_i])
            n_rank_def = int(n_rank_def_arr[local_i])
            reason_set = reason_sets[local_i]

            total_samples = int(valid_samples_total[local_i])
            mean_samples = float(total_samples / n_valid_reg) if n_valid_reg > 0 else 0.0
            cov_ratio = float(total_samples / pool_total) if pool_total > 0 else 0.0

            r2_style_mean = _nanstat(r2_styles_all[local_i], "mean")
            r2_style_med = _nanstat(r2_styles_all[local_i], "median")
            r2_full_mean = _nanstat(r2_fulls_all[local_i], "mean")
            r2_full_med = _nanstat(r2_fulls_all[local_i], "median")
            r2_ind_inc = (
                r2_full_mean - r2_style_mean
                if math.isfinite(r2_full_mean) and math.isfinite(r2_style_mean)
                else float("nan")
            )

            style_exp_map: dict[str, float] = {}
            max_abs_exp = float("nan")
            max_abs_name = ""
            for s_i, s_name in enumerate(s_names):
                cnt = int(beta_cnt[local_i, s_i])
                val = float(beta_sum[local_i, s_i] / cnt) if cnt > 0 else float("nan")
                style_exp_map[s_name] = val
                if math.isfinite(val) and (
                    not math.isfinite(max_abs_exp) or abs(val) > max_abs_exp
                ):
                    max_abs_exp = abs(val)
                    max_abs_name = s_name

            # 1) Dev-period 方向冻结（仅取 [:dev_end_idx] 已成熟前缀）
            frozen_sign = 0
            frozen_sign_status = dev_status_base
            dev_raw_ic_mean = float("nan")
            dev_resid_ic_mean = float("nan")
            if sign_lbl is not None and dev_end_idx > 0:
                if raw_ic_all is not None and sign_lbl in raw_lbl_to_pos:
                    dev_raw_ic_mean, _, _ = _summarize_ic_array(
                        raw_ic_all[local_i, raw_lbl_to_pos[sign_lbl], :dev_end_idx]
                    )
                if res_ic_all is not None and sign_lbl in res_lbl_to_pos:
                    dev_resid_ic_mean, _, _ = _summarize_ic_array(
                        res_ic_all[local_i, res_lbl_to_pos[sign_lbl], :dev_end_idx]
                    )
                if math.isfinite(dev_resid_ic_mean) and abs(dev_resid_ic_mean) > _EPS:
                    frozen_sign = 1 if dev_resid_ic_mean > 0.0 else -1
                    frozen_sign_status = "frozen"
                elif math.isfinite(dev_raw_ic_mean) and abs(dev_raw_ic_mean) > _EPS:
                    frozen_sign = 1 if dev_raw_ic_mean > 0.0 else -1
                    frozen_sign_status = "frozen_from_raw"
                else:
                    frozen_sign = 0
                    frozen_sign_status = "unestimable_near_zero"
            elif sign_lbl is None:
                frozen_sign_status = "no_label"

            # 2) 全历史描述性 IC（明确标记 descriptive_only）
            full_raw_ic_mean = float("nan")
            full_raw_ic_ir = float("nan")
            full_resid_ic_mean = float("nan")
            full_resid_ic_ir = float("nan")
            full_resid_ic_dsr = float("nan")
            full_resid_idio_ic_mean = float("nan")
            full_resid_idio_ic_ir = float("nan")

            if primary_total_lbl is not None and raw_ic_all is not None and res_ic_all is not None:
                raw_ic_arr = raw_ic_all[local_i, raw_lbl_to_pos[primary_total_lbl]]
                res_ic_arr = res_ic_all[local_i, res_lbl_to_pos[primary_total_lbl]]
                full_raw_ic_mean, full_raw_ic_ir, _ = _summarize_ic_array(
                    raw_ic_arr, nw_max_lags=cfg.newey_west_max_lags
                )
                full_resid_ic_mean, full_resid_ic_ir, _ = _summarize_ic_array(
                    res_ic_arr, nw_max_lags=cfg.newey_west_max_lags
                )
                dsr_res = compute_dsr(res_ic_arr, n_trials=max(n_f, 1), annualization_factor=252.0)
                full_resid_ic_dsr = float(dsr_res.dsr)

            if primary_idio_lbl is not None and res_ic_all is not None:
                res_idio_arr = res_ic_all[local_i, res_lbl_to_pos[primary_idio_lbl]]
                full_resid_idio_ic_mean, full_resid_idio_ic_ir, _ = _summarize_ic_array(
                    res_idio_arr, nw_max_lags=cfg.newey_west_max_lags
                )

            # 3) 持有期谱 (h=1,2,5,10,20)
            hp_tot_ic: dict[int, float] = {}
            hp_tot_ir: dict[int, float] = {}
            hp_tot_nwt: dict[int, float] = {}
            hp_idio_ic: dict[int, float] = {}
            hp_idio_ir: dict[int, float] = {}
            hp_idio_nwt: dict[int, float] = {}

            for h in cfg.horizons:
                t_key = f"y_{h}"
                if raw_ic_all is not None and t_key in raw_lbl_to_pos:
                    m_ic, m_ir, m_nwt = _summarize_ic_array(
                        raw_ic_all[local_i, raw_lbl_to_pos[t_key]],
                        nw_max_lags=cfg.newey_west_max_lags,
                    )
                    hp_tot_ic[h] = m_ic
                    hp_tot_ir[h] = m_ir
                    hp_tot_nwt[h] = m_nwt
                else:
                    hp_tot_ic[h] = float("nan")
                    hp_tot_ir[h] = float("nan")
                    hp_tot_nwt[h] = float("nan")

                i_key = f"y_idio_{h}"
                if raw_ic_all is not None and i_key in raw_lbl_to_pos:
                    m_ic_i, m_ir_i, m_nwt_i = _summarize_ic_array(
                        raw_ic_all[local_i, raw_lbl_to_pos[i_key]],
                        nw_max_lags=cfg.newey_west_max_lags,
                    )
                    hp_idio_ic[h] = m_ic_i
                    hp_idio_ir[h] = m_ir_i
                    hp_idio_nwt[h] = m_nwt_i
                else:
                    hp_idio_ic[h] = float("nan")
                    hp_idio_ir[h] = float("nan")
                    hp_idio_nwt[h] = float("nan")

            # 4) 单日滞后衰减谱 (k=0..max_lag)
            lag_tot_ic: dict[int, float] = {}
            lag_idio_ic: dict[int, float] = {}
            for k in range(cfg.max_lag + 1):
                ct = int(lag_tot_cnt[local_i, k])
                lag_tot_ic[k] = float(lag_tot_sum[local_i, k] / ct) if ct > 0 else float("nan")
                ci_cnt = int(lag_idio_cnt[local_i, k])
                lag_idio_ic[k] = (
                    float(lag_idio_sum[local_i, k] / ci_cnt) if ci_cnt > 0 else float("nan")
                )

            hl_tot = estimate_lag_decay_half_life(
                lag_tot_ic,
                sign=frozen_sign,
                sign_source=frozen_sign_status,
                min_initial_ic=cfg.half_life_min_initial_ic,
                min_points=cfg.half_life_min_points,
                min_r2=cfg.half_life_min_r2,
                max_half_life_ratio=cfg.half_life_max_ratio,
            )
            hl_idio = estimate_lag_decay_half_life(
                lag_idio_ic,
                sign=frozen_sign,
                sign_source=frozen_sign_status,
                min_initial_ic=cfg.half_life_min_initial_ic,
                min_points=cfg.half_life_min_points,
                min_r2=cfg.half_life_min_r2,
                max_half_life_ratio=cfg.half_life_max_ratio,
            )

            # 5) 相对白盒池的 Spanning 增量检验汇总
            sp_valid = 0
            sp_mean = float("nan")
            sp_icir = float("nan")
            sp_t = float("nan")
            sp_t_adj = float("nan")
            if do_spanning and span_daily_all is not None:
                if local_i in zero_reg_spanning_fallback:
                    sp_valid, sp_mean, sp_icir, sp_t, sp_t_adj = zero_reg_spanning_fallback[local_i]
                else:
                    sp_valid, sp_mean, sp_icir, sp_t, sp_t_adj = _summarize_spanning_series(
                        span_daily_all[local_i], horizon=span_h
                    )
            elif bench_list and span_lbl is None:
                reason_set.add("missing_spanning_label")

            if n_valid_reg == 0:
                status = "failed"
                if not reason_set:
                    reason_set.add("no_valid_regression_days")
            elif n_valid_reg < cfg.min_valid_days or n_rank_def > 0:
                status = "partial"
                if n_valid_reg < cfg.min_valid_days:
                    reason_set.add("below_min_valid_days")
            else:
                status = "ok"

            oc_final = (
                float(ortho_c_max[local_i]) if math.isfinite(ortho_c_max[local_i]) else float("nan")
            )
            os_final = (
                float(ortho_s_max[local_i]) if math.isfinite(ortho_s_max[local_i]) else float("nan")
            )
            oi_final = (
                float(ortho_i_max[local_i]) if math.isfinite(ortho_i_max[local_i]) else float("nan")
            )
            om_final = (
                float(ortho_m_max[local_i]) if math.isfinite(ortho_m_max[local_i]) else float("nan")
            )

            slice_records.append(
                FactorXRayRecord(
                    factor_index=f_idx,
                    factor_name=f_name,
                    status=status,
                    failure_reasons=tuple(sorted(reason_set)),
                    weight_scheme=cfg.weight_scheme,
                    n_total_days=n_t,
                    n_valid_reg_days=n_valid_reg,
                    n_all_nan_days=n_all_nan,
                    n_zero_var_days=n_zero_var,
                    n_insufficient_obs_days=n_insuff,
                    n_rank_deficient_days=n_rank_def,
                    n_valid_samples_total=total_samples,
                    n_valid_samples_mean=mean_samples,
                    coverage_ratio=cov_ratio,
                    r2_style_mean=r2_style_mean,
                    r2_style_median=r2_style_med,
                    r2_full_mean=r2_full_mean,
                    r2_full_median=r2_full_med,
                    r2_industry_inc_mean=r2_ind_inc,
                    style_exposures=style_exp_map,
                    max_abs_style_exposure=max_abs_exp,
                    max_abs_style_name=max_abs_name,
                    resid_ortho_country_max=oc_final,
                    resid_ortho_style_max=os_final,
                    resid_ortho_industry_max=oi_final,
                    resid_ortho_max=om_final,
                    dev_end_date=cfg.dev_end_date,
                    dev_matured_days=dev_end_idx,
                    frozen_sign=frozen_sign,
                    frozen_sign_status=frozen_sign_status,
                    dev_raw_ic_mean=dev_raw_ic_mean,
                    dev_resid_ic_mean=dev_resid_ic_mean,
                    full_raw_ic_mean=full_raw_ic_mean,
                    full_raw_ic_ir=full_raw_ic_ir,
                    full_resid_ic_mean=full_resid_ic_mean,
                    full_resid_ic_ir=full_resid_ic_ir,
                    full_resid_ic_dsr=full_resid_ic_dsr,
                    full_resid_idio_ic_mean=full_resid_idio_ic_mean,
                    full_resid_idio_ic_ir=full_resid_idio_ic_ir,
                    holding_total_ic=hp_tot_ic,
                    holding_total_icir=hp_tot_ir,
                    holding_total_nw_t=hp_tot_nwt,
                    holding_idio_ic=hp_idio_ic,
                    holding_idio_icir=hp_idio_ir,
                    holding_idio_nw_t=hp_idio_nwt,
                    lag_total_ic=lag_tot_ic,
                    lag_idio_ic=lag_idio_ic,
                    lag_total_half_life=hl_tot.half_life,
                    lag_total_half_life_status=hl_tot.status,
                    lag_total_half_life_r2=hl_tot.fit_r2,
                    lag_idio_half_life=hl_idio.half_life,
                    lag_idio_half_life_status=hl_idio.status,
                    lag_idio_half_life_r2=hl_idio.fit_r2,
                    spanning_label=span_lbl if bench_list else None,
                    spanning_n_benchmarks=len(bench_list),
                    spanning_valid_days=sp_valid,
                    spanning_mean_ic=sp_mean,
                    spanning_icir=sp_icir,
                    spanning_t_stat=sp_t,
                    spanning_t_stat_adj=sp_t_adj,
                    descriptive_only_full_history=True,
                )
            )
        return slice_records

    records: list[FactorXRayRecord] = []
    date_budget = min(320_000_000, int(max_chunk_bytes), HARD_MAX_CHUNK_BYTES)
    read_date_slice = getattr(cube_if, "read_date_slice", None)
    if callable(read_date_slice):
        # 优先按日期分块一次处理全部因子，使同日 Barra 设计矩阵分解与排序跨全部 400 因子共享
        day_bytes = max(1, n_f * n_n * 4)
        eff_date_step = _clamp_chunk_size(
            cfg.date_chunk_size,
            slice_bytes=day_bytes,
            max_chunk_bytes=date_budget,
        )
        records = _process_factor_slice(
            0,
            n_f,
            lambda ts, te: np.asarray(read_date_slice(ts, te)),
            eff_date_step,
        )
    else:
        factor_slice_bytes = max(1, n_t * n_n * 4)
        eff_factor_step = _clamp_chunk_size(
            cfg.factor_chunk_size,
            slice_bytes=factor_slice_bytes,
            max_chunk_bytes=max_chunk_bytes,
        )
        for raw_chunk in cube_if.iter_factor_chunks(eff_factor_step):
            f_start, f_end, f_chunk = _unpack_factor_chunk(raw_chunk)
            chunk_view = np.asarray(f_chunk)
            chunk_day_bytes = max(1, (f_end - f_start) * n_n * 4)
            eff_date_step = _clamp_chunk_size(
                cfg.date_chunk_size,
                slice_bytes=chunk_day_bytes,
                max_chunk_bytes=date_budget,
            )
            records.extend(
                _process_factor_slice(
                    f_start,
                    f_end,
                    lambda ts, te, cv=chunk_view: cv[:, ts:te, :],
                    eff_date_step,
                )
            )

    summary = {
        "n_factors": n_f,
        "n_dates": n_t,
        "n_symbols": n_n,
        "n_ok": sum(1 for r in records if r.status == "ok"),
        "n_partial": sum(1 for r in records if r.status == "partial"),
        "n_failed": sum(1 for r in records if r.status == "failed"),
        "weight_scheme": cfg.weight_scheme,
        "dev_end_date": cfg.dev_end_date,
        "dev_matured_days": dev_end_idx,
        "max_resid_ortho": max(
            (r.resid_ortho_max for r in records if math.isfinite(r.resid_ortho_max)),
            default=float("nan"),
        ),
    }
    report = BarraXRayReport(
        records=tuple(records),
        style_names=s_names,
        dates=date_strs,
        config=cfg,
        summary=summary,
    )
    if output_path is not None:
        report.write_parquet(output_path)
    return report


__all__ = [
    "DEFAULT_HOLDING_HORIZONS",
    "Anon400CubeLike",
    "BarraCrossSectionResult",
    "BarraXRayConfig",
    "BarraXRayReport",
    "FactorXRayRecord",
    "LagHalfLifeEstimate",
    "estimate_lag_decay_half_life",
    "run_barra_xray",
    "solve_barra_cross_section",
]
