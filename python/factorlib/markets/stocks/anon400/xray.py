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

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import factorlib_core
import numpy as np
import polars as pl
from scipy import stats

from factorlib.core.errors import ConfigError, DataAlignmentError
from factorlib.core.io import write_parquet_atomic
from factorlib.core.labels import parse_label_horizon, validate_trading_dates
from factorlib.core.overfitting_audit import compute_dsr
from factorlib.markets.stocks.ares_bridge import BARRA_STYLE_FACTORS

WeightScheme = Literal["sqrt_mkt_cap", "equal"]
DEFAULT_HOLDING_HORIZONS: tuple[int, ...] = (1, 2, 5, 10, 20)
_EPS = 1e-12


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
    records: list[FactorXRayRecord] = []

    for raw_chunk in cube_if.iter_factor_chunks(cfg.factor_chunk_size):
        f_start, f_end, f_chunk = _unpack_factor_chunk(raw_chunk)
        chunk_arr = np.asarray(f_chunk, dtype=np.float64)
        c_count = int(f_end - f_start)

        for local_i in range(c_count):
            f_idx = f_start + local_i
            f_name = all_names[f_idx]
            f_mat = chunk_arr[local_i]  # (T, N)

            # 逐日期块执行 Barra Constrained WLS 回归并构造残差矩阵
            resid_mat = np.full((n_t, n_n), np.nan, dtype=np.float64, order="F")
            betas = np.full((n_t, k_styles), np.nan, dtype=np.float64)
            r2_styles = np.full(n_t, np.nan, dtype=np.float64)
            r2_fulls = np.full(n_t, np.nan, dtype=np.float64)
            ortho_c = np.full(n_t, np.nan, dtype=np.float64)
            ortho_s = np.full(n_t, np.nan, dtype=np.float64)
            ortho_i = np.full(n_t, np.nan, dtype=np.float64)
            ortho_m = np.full(n_t, np.nan, dtype=np.float64)
            valid_counts = np.zeros(n_t, dtype=np.int64)

            n_valid_reg = 0
            n_all_nan = 0
            n_zero_var = 0
            n_insuff = 0
            n_rank_def = 0
            reason_set: set[str] = set()

            for t_start in range(0, n_t, cfg.date_chunk_size):
                t_end = min(t_start + cfg.date_chunk_size, n_t)
                for t in range(t_start, t_end):
                    cap_row = cap_arr[t] if cap_arr is not None else None
                    ind_row = ind_arr[t]
                    res = solve_barra_cross_section(
                        f_mat[t],
                        style_cube[t],
                        ind_row,
                        mkt_cap_row=cap_row,
                        base_mask_row=mask_arr[t],
                        weight_scheme=cfg.weight_scheme,
                        min_obs=cfg.min_obs,
                        ridge_eps=cfg.ridge_eps,
                        cond_threshold=cfg.cond_threshold,
                        standardize_factor_cs=cfg.standardize_factor_cs,
                    )
                    if not res.ok:
                        if res.failure_reason == "all_nan_factor":
                            n_all_nan += 1
                        elif res.failure_reason == "zero_variance_factor":
                            n_zero_var += 1
                        elif res.failure_reason == "insufficient_obs":
                            n_insuff += 1
                        elif res.failure_reason == "rank_deficient":
                            n_rank_def += 1
                        if res.failure_reason:
                            reason_set.add(res.failure_reason)
                        continue

                    n_valid_reg += 1
                    if res.rank_deficient:
                        n_rank_def += 1
                        reason_set.add("rank_deficient")
                    valid_counts[t] = res.n_obs
                    betas[t] = res.beta_styles
                    r2_styles[t] = res.r2_style
                    r2_fulls[t] = res.r2_full
                    ortho_c[t] = res.ortho_country
                    ortho_s[t] = res.ortho_style_max
                    ortho_i[t] = res.ortho_industry_max
                    ortho_m[t] = res.ortho_max
                    resid_mat[t, res.valid_idx] = res.residuals

            total_samples = int(np.sum(valid_counts))
            mean_samples = float(total_samples / n_valid_reg) if n_valid_reg > 0 else 0.0
            pool_total = int(np.sum(mask_arr))
            cov_ratio = float(total_samples / pool_total) if pool_total > 0 else 0.0

            def _nanstat(arr: np.ndarray, mode: str) -> float:
                fin = arr[np.isfinite(arr)]
                if fin.size == 0:
                    return float("nan")
                if mode == "mean":
                    return float(np.mean(fin))
                if mode == "median":
                    return float(np.median(fin))
                return float(np.max(fin))

            r2_style_mean = _nanstat(r2_styles, "mean")
            r2_style_med = _nanstat(r2_styles, "median")
            r2_full_mean = _nanstat(r2_fulls, "mean")
            r2_full_med = _nanstat(r2_fulls, "median")
            r2_ind_inc = (
                r2_full_mean - r2_style_mean
                if math.isfinite(r2_full_mean) and math.isfinite(r2_style_mean)
                else float("nan")
            )

            style_exp_map: dict[str, float] = {}
            max_abs_exp = float("nan")
            max_abs_name = ""
            for s_i, s_name in enumerate(s_names):
                val = _nanstat(betas[:, s_i], "mean")
                style_exp_map[s_name] = val
                if math.isfinite(val) and (
                    not math.isfinite(max_abs_exp) or abs(val) > max_abs_exp
                ):
                    max_abs_exp = abs(val)
                    max_abs_name = s_name

            # 1) Dev-period 方向冻结（严禁触碰 dev_end_date 之后或未成熟标签）
            frozen_sign = 0
            frozen_sign_status = dev_status_base
            dev_raw_ic_mean = float("nan")
            dev_resid_ic_mean = float("nan")
            if sign_lbl is not None and dev_end_idx > 0:
                sign_h = parse_label_horizon(sign_lbl)
                dev_raw_daily = _calc_rust_daily_ic(
                    f_mat[:dev_end_idx],
                    label_map[sign_lbl][:dev_end_idx],
                    mask_arr[:dev_end_idx],
                    min_names=cfg.min_ic_names,
                    horizon=sign_h,
                )
                dev_res_daily = _calc_rust_daily_ic(
                    resid_mat[:dev_end_idx],
                    label_map[sign_lbl][:dev_end_idx],
                    mask_arr[:dev_end_idx],
                    min_names=cfg.min_ic_names,
                    horizon=sign_h,
                )
                dev_raw_ic_mean, _, _ = _summarize_ic_array(dev_raw_daily)
                dev_resid_ic_mean, _, _ = _summarize_ic_array(dev_res_daily)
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

            if primary_total_lbl is not None:
                p_h = parse_label_horizon(primary_total_lbl)
                raw_ic_arr = _calc_rust_daily_ic(
                    f_mat,
                    label_map[primary_total_lbl],
                    mask_arr,
                    min_names=cfg.min_ic_names,
                    horizon=p_h,
                )
                res_ic_arr = _calc_rust_daily_ic(
                    resid_mat,
                    label_map[primary_total_lbl],
                    mask_arr,
                    min_names=cfg.min_ic_names,
                    horizon=p_h,
                )
                full_raw_ic_mean, full_raw_ic_ir, _ = _summarize_ic_array(
                    raw_ic_arr, nw_max_lags=cfg.newey_west_max_lags
                )
                full_resid_ic_mean, full_resid_ic_ir, _ = _summarize_ic_array(
                    res_ic_arr, nw_max_lags=cfg.newey_west_max_lags
                )
                dsr_res = compute_dsr(res_ic_arr, n_trials=max(n_f, 1), annualization_factor=252.0)
                full_resid_ic_dsr = float(dsr_res.dsr)

            if primary_idio_lbl is not None:
                pi_h = parse_label_horizon(primary_idio_lbl)
                res_idio_arr = _calc_rust_daily_ic(
                    resid_mat,
                    label_map[primary_idio_lbl],
                    mask_arr,
                    min_names=cfg.min_ic_names,
                    horizon=pi_h,
                )
                full_resid_idio_ic_mean, full_resid_idio_ic_ir, _ = _summarize_ic_array(
                    res_idio_arr, nw_max_lags=cfg.newey_west_max_lags
                )

            # 3) 持有期谱 (h=1,2,5,10,20) — 总收益与特质收益，含自相关稳健 NW t 值
            hp_tot_ic: dict[int, float] = {}
            hp_tot_ir: dict[int, float] = {}
            hp_tot_nwt: dict[int, float] = {}
            hp_idio_ic: dict[int, float] = {}
            hp_idio_ir: dict[int, float] = {}
            hp_idio_nwt: dict[int, float] = {}

            for h in cfg.horizons:
                t_key = f"y_{h}"
                if t_key in label_map:
                    d_ic = _calc_rust_daily_ic(
                        f_mat,
                        label_map[t_key],
                        mask_arr,
                        min_names=cfg.min_ic_names,
                        horizon=h,
                    )
                    m_ic, m_ir, m_nwt = _summarize_ic_array(
                        d_ic, nw_max_lags=cfg.newey_west_max_lags
                    )
                    hp_tot_ic[h] = m_ic
                    hp_tot_ir[h] = m_ir
                    hp_tot_nwt[h] = m_nwt
                else:
                    hp_tot_ic[h] = float("nan")
                    hp_tot_ir[h] = float("nan")
                    hp_tot_nwt[h] = float("nan")

                i_key = f"y_idio_{h}"
                if i_key in label_map:
                    d_ic_i = _calc_rust_daily_ic(
                        f_mat,
                        label_map[i_key],
                        mask_arr,
                        min_names=cfg.min_ic_names,
                        horizon=h,
                    )
                    m_ic_i, m_ir_i, m_nwt_i = _summarize_ic_array(
                        d_ic_i, nw_max_lags=cfg.newey_west_max_lags
                    )
                    hp_idio_ic[h] = m_ic_i
                    hp_idio_ir[h] = m_ir_i
                    hp_idio_nwt[h] = m_nwt_i
                else:
                    hp_idio_ic[h] = float("nan")
                    hp_idio_ir[h] = float("nan")
                    hp_idio_nwt[h] = float("nan")

            # 4) 单日滞后衰减谱 (k=0..max_lag): f[T] vs y_1[T+k] / y_idio_1[T+k]
            lag_tot_ic: dict[int, float] = {}
            lag_idio_ic: dict[int, float] = {}
            y1_mat = label_map.get("y_1")
            y1_idio_mat = label_map.get("y_idio_1")
            for k in range(cfg.max_lag + 1):
                if k >= n_t:
                    lag_tot_ic[k] = float("nan")
                    lag_idio_ic[k] = float("nan")
                    continue
                f_slice = f_mat[: n_t - k]
                m_slice = mask_arr[: n_t - k]
                if y1_mat is not None:
                    d_lag = _calc_rust_daily_ic(
                        f_slice,
                        y1_mat[k:],
                        m_slice,
                        min_names=cfg.min_ic_names,
                        horizon=1,
                    )
                    lag_tot_ic[k], _, _ = _summarize_ic_array(d_lag)
                else:
                    lag_tot_ic[k] = float("nan")
                if y1_idio_mat is not None:
                    d_lag_i = _calc_rust_daily_ic(
                        f_slice,
                        y1_idio_mat[k:],
                        m_slice,
                        min_names=cfg.min_ic_names,
                        horizon=1,
                    )
                    lag_idio_ic[k], _, _ = _summarize_ic_array(d_lag_i)
                else:
                    lag_idio_ic[k] = float("nan")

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

            # 5) 相对白盒池的 Spanning 增量检验（复用 Rust calc_spanning_test）
            sp_valid = 0
            sp_mean = float("nan")
            sp_icir = float("nan")
            sp_t = float("nan")
            sp_t_adj = float("nan")
            if span_lbl is not None and bench_list:
                sp_h = parse_label_horizon(span_lbl)
                sp_res = factorlib_core.calc_spanning_test(
                    np.asfortranarray(resid_mat if n_valid_reg > 0 else f_mat, dtype=np.float64),
                    bench_list,
                    np.asfortranarray(label_map[span_lbl], dtype=np.float64),
                    np.asfortranarray(mask_arr, dtype=bool),
                    min_names=cfg.min_ic_names,
                    horizon=sp_h,
                )
                sp_valid = int(sp_res["valid_days"])
                sp_mean = float(sp_res["mean_ic"])
                sp_icir = float(sp_res["icir"])
                sp_t = float(sp_res["t_stat"])
                sp_t_adj = float(sp_res["t_stat_adj"])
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

            records.append(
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
                    resid_ortho_country_max=_nanstat(ortho_c, "max"),
                    resid_ortho_style_max=_nanstat(ortho_s, "max"),
                    resid_ortho_industry_max=_nanstat(ortho_i, "max"),
                    resid_ortho_max=_nanstat(ortho_m, "max"),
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
