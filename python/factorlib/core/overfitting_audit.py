"""多重检验与回测过拟合统计审计模块 (core/overfitting_audit.py)。

严格遵循市场无关核心层边界（禁止导入 ``factorlib.markets``），提供：
1. **Probabilistic Sharpe Ratio (PSR) & Deflated Sharpe Ratio (DSR)**：
   基于 Bailey & López de Prado (2014)，引入偏度与 Pearson 总峰度修正 Sharpe 标准误，
   并基于试验次数（及收益相关矩阵特征值估计的有效独立试验数 $N_{\\text{eff}}$）
   计算多重检验零假设期望最大 Sharpe 基准 $E[\\max SR]$；
2. **CSCV / PBO（Combinatorially Symmetric Cross-Validation）**：
   将连续时间样本切分为偶数 $S$ 块并枚举 $\\binom{S}{S/2}$ 组合，统计样本内最优策略
   在样本外落入中位数以下的过拟合概率 $\\text{PBO}$、样本外亏损概率、Logit 分布与性能退化回归；
3. **参数高原敏感性（Parameter Sensitivity）**：
   评估 1D/2D 参数网格的峰值、半径 1 Moore 邻域均值与高原稳健比；
4. **自包含 Markdown 与 SVG-HTML 审计报告生成**。
"""

from __future__ import annotations

import html
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

import numpy as np
from scipy import stats


class _RegressionResult(Protocol):
    @property
    def slope(self) -> float: ...

    @property
    def rvalue(self) -> float: ...


_EPS = 1e-12
_EULER_GAMMA = float(np.euler_gamma)


@dataclass(frozen=True)
class DSRResult:
    """Deflated Sharpe Ratio (DSR) 与 Probabilistic Sharpe Ratio (PSR) 审计结果。"""

    dsr: float
    psr_zero: float
    sr_observed: float
    sr_annualized: float
    sr_benchmark: float
    sr_benchmark_annualized: float
    n_obs: int
    n_trials: int
    effective_trials: float
    skewness: float
    kurtosis_pearson: float
    sr_variance: float
    sr_std_error: float
    annualization_factor: float
    passed_95: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "dsr": _safe_json_float(self.dsr),
            "psr_zero": _safe_json_float(self.psr_zero),
            "sr_observed": _safe_json_float(self.sr_observed),
            "sr_annualized": _safe_json_float(self.sr_annualized),
            "sr_benchmark": _safe_json_float(self.sr_benchmark),
            "sr_benchmark_annualized": _safe_json_float(self.sr_benchmark_annualized),
            "n_obs": int(self.n_obs),
            "n_trials": int(self.n_trials),
            "effective_trials": _safe_json_float(self.effective_trials),
            "skewness": _safe_json_float(self.skewness),
            "kurtosis_pearson": _safe_json_float(self.kurtosis_pearson),
            "sr_variance": _safe_json_float(self.sr_variance),
            "sr_std_error": _safe_json_float(self.sr_std_error),
            "annualization_factor": _safe_json_float(self.annualization_factor),
            "passed_95": bool(self.passed_95),
        }


@dataclass(frozen=True)
class CSCVResult:
    """组合对称交叉验证 (CSCV) 与回测过拟合概率 (PBO) 结果。"""

    pbo: float
    prob_loss_oos: float
    logit_mean: float
    logit_median: float
    logit_std: float
    logit_quantiles: dict[str, float]
    mean_oos_rank: float
    is_oos_slope: float
    is_oos_r2: float
    n_splits: int
    n_combinations: int
    n_trials: int
    n_obs: int
    metric: str
    logits: tuple[float, ...]

    def to_dict(self, include_series: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "pbo": _safe_json_float(self.pbo),
            "prob_loss_oos": _safe_json_float(self.prob_loss_oos),
            "logit_mean": _safe_json_float(self.logit_mean),
            "logit_median": _safe_json_float(self.logit_median),
            "logit_std": _safe_json_float(self.logit_std),
            "logit_quantiles": {k: _safe_json_float(v) for k, v in self.logit_quantiles.items()},
            "mean_oos_rank": _safe_json_float(self.mean_oos_rank),
            "is_oos_slope": _safe_json_float(self.is_oos_slope),
            "is_oos_r2": _safe_json_float(self.is_oos_r2),
            "n_splits": int(self.n_splits),
            "n_combinations": int(self.n_combinations),
            "n_trials": int(self.n_trials),
            "n_obs": int(self.n_obs),
            "metric": self.metric,
        }
        if include_series:
            out["logits"] = [_safe_json_float(x) for x in self.logits]
        return out


@dataclass(frozen=True)
class ParameterSensitivityResult:
    """1D/2D 参数高原与敏感性审计结果。"""

    shape: tuple[int, ...]
    axis_names: tuple[str, ...]
    axis_values: tuple[tuple[Any, ...], ...]
    metric_name: str
    peak_value: float
    peak_index: tuple[int, ...]
    peak_params: dict[str, Any]
    neighbor_mean: float
    plateau_ratio: float
    positive_ratio: float
    above_half_peak_ratio: float
    grid_mean: float
    grid_median: float
    grid_std: float
    valid_count: int
    total_count: int
    values_matrix: tuple[tuple[float | None, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape": list(self.shape),
            "axis_names": list(self.axis_names),
            "axis_values": [list(ax) for ax in self.axis_values],
            "metric_name": self.metric_name,
            "peak_value": _safe_json_float(self.peak_value),
            "peak_index": list(self.peak_index),
            "peak_params": dict(self.peak_params),
            "neighbor_mean": _safe_json_float(self.neighbor_mean),
            "plateau_ratio": _safe_json_float(self.plateau_ratio),
            "positive_ratio": _safe_json_float(self.positive_ratio),
            "above_half_peak_ratio": _safe_json_float(self.above_half_peak_ratio),
            "grid_mean": _safe_json_float(self.grid_mean),
            "grid_median": _safe_json_float(self.grid_median),
            "grid_std": _safe_json_float(self.grid_std),
            "valid_count": int(self.valid_count),
            "total_count": int(self.total_count),
            "values_matrix": [list(row) for row in self.values_matrix],
        }


@dataclass(frozen=True)
class OverfittingAuditReport:
    """完整多重检验与回测过拟合统计审计报告。"""

    title: str
    selected_trial: str
    dsr: DSRResult
    dsr_effective: DSRResult | None
    cscv: CSCVResult | None
    sensitivity: ParameterSensitivityResult | None
    trial_summary: tuple[dict[str, Any], ...]

    def to_dict(self, include_series: bool = False) -> dict[str, Any]:
        return {
            "title": self.title,
            "selected_trial": self.selected_trial,
            "dsr": self.dsr.to_dict(),
            "dsr_effective": self.dsr_effective.to_dict()
            if self.dsr_effective is not None
            else None,
            "cscv": self.cscv.to_dict(include_series=include_series)
            if self.cscv is not None
            else None,
            "sensitivity": self.sensitivity.to_dict() if self.sensitivity is not None else None,
            "trial_summary": [dict(item) for item in self.trial_summary],
        }

    def to_markdown(self) -> str:
        return render_overfitting_audit_markdown(self)

    def to_html(self) -> str:
        return render_overfitting_audit_html(self)


def _safe_json_float(value: float) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


def _fmt_num(value: float | None, digits: int = 4, pct: bool = False) -> str:
    if value is None or not math.isfinite(float(value)):
        return "N/A"
    if pct:
        return f"{float(value) * 100:.{digits}f}%"
    return f"{float(value):.{digits}f}"


def compute_psr(
    sr_observed: float,
    sr_benchmark: float,
    n_obs: int,
    skewness: float = 0.0,
    kurtosis_pearson: float = 3.0,
) -> tuple[float, float]:
    """计算 Probabilistic Sharpe Ratio (PSR) 及非正态修正标准误。

    注意 ``kurtosis_pearson`` 为 Pearson 总峰度（正态分布为 ``3.0``），
    而非 Fisher 超额峰度（正态分布为 ``0.0``）。
    """
    if n_obs < 3 or not math.isfinite(sr_observed) or not math.isfinite(sr_benchmark):
        return 0.5, float("nan")

    skew_val = float(skewness) if math.isfinite(skewness) else 0.0
    kurt_val = float(kurtosis_pearson) if math.isfinite(kurtosis_pearson) else 3.0

    numerator = (
        1.0 - skew_val * float(sr_observed) + ((kurt_val - 1.0) / 4.0) * (float(sr_observed) ** 2)
    )
    numerator = max(numerator, _EPS)
    std_err = math.sqrt(numerator / float(n_obs - 1))
    if not math.isfinite(std_err) or std_err <= _EPS:
        return (1.0 if sr_observed > sr_benchmark else 0.0), std_err

    z_score = (float(sr_observed) - float(sr_benchmark)) / std_err
    psr = float(stats.norm.cdf(z_score))
    return psr, std_err


def expected_max_sharpe(n_trials: float, sr_variance: float) -> float:
    """估计在零假设 $H_0$ 下进行 $N$ 次独立试验后的期望最大单期 Sharpe $E[\\max SR]$。"""
    if (
        not math.isfinite(n_trials)
        or not math.isfinite(sr_variance)
        or n_trials <= 1.0
        or sr_variance <= 0.0
    ):
        return 0.0

    n_eff = float(n_trials)
    p1 = min(max(1.0 - 1.0 / n_eff, _EPS), 1.0 - _EPS)
    p2 = min(max(1.0 - 1.0 / (n_eff * math.e), _EPS), 1.0 - _EPS)
    z1 = float(stats.norm.ppf(p1))
    z2 = float(stats.norm.ppf(p2))
    return math.sqrt(float(sr_variance)) * ((1.0 - _EULER_GAMMA) * z1 + _EULER_GAMMA * z2)


def estimate_effective_trials(returns_matrix: np.ndarray) -> float:
    """基于策略收益相关矩阵特征值的 Participation Ratio 估计有效独立试验数 $N_{\\text{eff}}$。

    $$N_{\\text{eff}} = \\frac{(\\sum_i \\lambda_i)^2}{\\sum_i \\lambda_i^2} \\in [1, M_{\\text{valid}}]$$
    """
    arr = np.asarray(returns_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] <= 1 or arr.shape[0] < 3:
        return float(max(arr.shape[1], 1)) if arr.ndim == 2 else 1.0

    # 筛选具有有效方差的列，并尽量使用公共有效行求精确相关矩阵
    stds = np.nanstd(arr, axis=0)
    valid_cols = np.isfinite(stds) & (stds > _EPS)
    n_valid_cols = int(np.sum(valid_cols))
    if n_valid_cols <= 1:
        return 1.0

    sub = arr[:, valid_cols]
    row_ok = np.all(np.isfinite(sub), axis=1)
    if int(np.sum(row_ok)) >= 3:
        sub_clean = sub[row_ok, :]
        # 若子集上某列变成常数，剔除常数列
        sub_stds = np.std(sub_clean, axis=0)
        keep = sub_stds > _EPS
        if int(np.sum(keep)) <= 1:
            return 1.0
        corr = np.asarray(np.corrcoef(sub_clean[:, keep], rowvar=False))
    else:
        # 成对可用数据退化相关矩阵
        m_sub = sub.shape[1]
        corr = np.eye(m_sub, dtype=np.float64)
        for i in range(m_sub):
            for j in range(i + 1, m_sub):
                ok = np.isfinite(sub[:, i]) & np.isfinite(sub[:, j])
                if int(np.sum(ok)) >= 3:
                    xi = sub[ok, i]
                    xj = sub[ok, j]
                    si = float(np.std(xi))
                    sj = float(np.std(xj))
                    if si > _EPS and sj > _EPS:
                        c = float(np.corrcoef(xi, xj)[0, 1])
                        corr[i, j] = c
                        corr[j, i] = c

    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)

    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    sum_l = float(np.sum(eigvals))
    sum_l2 = float(np.sum(eigvals * eigvals))
    if sum_l2 <= _EPS:
        return 1.0
    n_eff = (sum_l * sum_l) / sum_l2
    m_eff_cap = float(corr.shape[0])
    return float(min(max(n_eff, 1.0), m_eff_cap))


def _single_series_sharpe(series: np.ndarray) -> float:
    clean = series[np.isfinite(series)]
    if clean.size < 2:
        return float("nan")
    std = float(np.std(clean, ddof=1))
    if not math.isfinite(std) or std <= _EPS:
        return 0.0
    return float(np.mean(clean)) / std


def compute_dsr(
    returns: np.ndarray | Sequence[float],
    *,
    n_trials: int = 1,
    sr_variance: float | None = None,
    trial_sharpes: Sequence[float] | np.ndarray | None = None,
    annualization_factor: float = 252.0,
    effective_trials: float | None = None,
) -> DSRResult:
    """对单条策略收益序列执行 Deflated Sharpe Ratio (DSR) 检验。"""
    arr = np.asarray(returns, dtype=np.float64).ravel()
    clean = arr[np.isfinite(arr)]
    n_obs = int(clean.size)
    ann_scale = math.sqrt(max(float(annualization_factor), 1.0))
    trials_int = max(int(n_trials), 1)
    eff_trials = float(effective_trials) if effective_trials is not None else float(trials_int)
    eff_trials = max(eff_trials, 1.0)

    if n_obs < 3:
        return DSRResult(
            dsr=0.5,
            psr_zero=0.5,
            sr_observed=0.0,
            sr_annualized=0.0,
            sr_benchmark=0.0,
            sr_benchmark_annualized=0.0,
            n_obs=n_obs,
            n_trials=trials_int,
            effective_trials=eff_trials,
            skewness=0.0,
            kurtosis_pearson=3.0,
            sr_variance=0.0,
            sr_std_error=float("nan"),
            annualization_factor=float(annualization_factor),
            passed_95=False,
        )

    std = float(np.std(clean, ddof=1))
    mean = float(np.mean(clean))
    if std <= _EPS:
        sr_obs = 0.0
        skew_val = 0.0
        kurt_val = 3.0
    else:
        sr_obs = mean / std
        skew_raw = float(stats.skew(clean, bias=False))
        kurt_raw = float(stats.kurtosis(clean, fisher=False, bias=False))
        skew_val = skew_raw if math.isfinite(skew_raw) else 0.0
        kurt_val = kurt_raw if math.isfinite(kurt_raw) else 3.0

    # 确定多重试验 Sharpe 方差 V[{SR_k}]
    resolved_var = 0.0
    if sr_variance is not None and math.isfinite(float(sr_variance)) and float(sr_variance) >= 0.0:
        resolved_var = float(sr_variance)
    elif trial_sharpes is not None:
        ts_arr = np.asarray(trial_sharpes, dtype=np.float64).ravel()
        ts_clean = ts_arr[np.isfinite(ts_arr)]
        if ts_clean.size >= 2:
            resolved_var = float(np.var(ts_clean, ddof=1))
        elif trials_int > 1:
            resolved_var = 1.0 / float(max(n_obs - 1, 1))
    elif trials_int > 1:
        resolved_var = 1.0 / float(max(n_obs - 1, 1))

    sr_bench = expected_max_sharpe(float(trials_int), resolved_var) if trials_int > 1 else 0.0
    psr_zero, std_err = compute_psr(
        sr_obs,
        0.0,
        n_obs,
        skewness=skew_val,
        kurtosis_pearson=kurt_val,
    )
    dsr_val, _ = compute_psr(
        sr_obs,
        sr_bench,
        n_obs,
        skewness=skew_val,
        kurtosis_pearson=kurt_val,
    )

    return DSRResult(
        dsr=dsr_val,
        psr_zero=psr_zero,
        sr_observed=sr_obs,
        sr_annualized=sr_obs * ann_scale,
        sr_benchmark=sr_bench,
        sr_benchmark_annualized=sr_bench * ann_scale,
        n_obs=n_obs,
        n_trials=trials_int,
        effective_trials=eff_trials,
        skewness=skew_val,
        kurtosis_pearson=kurt_val,
        sr_variance=resolved_var,
        sr_std_error=std_err,
        annualization_factor=float(annualization_factor),
        passed_95=bool(dsr_val >= 0.95),
    )


def compute_dsr_from_matrix(
    returns_matrix: np.ndarray,
    *,
    selected_index: int | None = None,
    annualization_factor: float = 252.0,
    use_effective_trials: bool = False,
) -> DSRResult:
    """对多策略/多参数试验收益矩阵 ``(T, M)`` 直接执行 DSR 审计。"""
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] < 1:
        raise ValueError("returns_matrix must be a 2D array with at least 1 column.")

    _, n_cols = mat.shape
    sharpes = np.array([_single_series_sharpe(mat[:, j]) for j in range(n_cols)], dtype=np.float64)
    if selected_index is None:
        valid_idx = np.where(np.isfinite(sharpes))[0]
        idx = int(valid_idx[np.argmax(sharpes[valid_idx])]) if valid_idx.size > 0 else 0
    else:
        idx = int(selected_index)
        if idx < 0 or idx >= n_cols:
            raise IndexError(f"selected_index={idx} out of range [0, {n_cols - 1}].")

    eff_trials = estimate_effective_trials(mat)
    finite_sharpes = sharpes[np.isfinite(sharpes)]
    sr_var = float(np.var(finite_sharpes, ddof=1)) if finite_sharpes.size >= 2 else 0.0

    # 若使用有效独立试验数，按连续值估算基准；否则按原始试验数 n_cols
    res = compute_dsr(
        mat[:, idx],
        n_trials=n_cols,
        sr_variance=sr_var,
        trial_sharpes=finite_sharpes,
        annualization_factor=annualization_factor,
        effective_trials=eff_trials,
    )
    if not use_effective_trials or n_cols <= 1:
        return res

    sr_bench_eff = expected_max_sharpe(eff_trials, sr_var)
    dsr_eff, _ = compute_psr(
        res.sr_observed,
        sr_bench_eff,
        res.n_obs,
        skewness=res.skewness,
        kurtosis_pearson=res.kurtosis_pearson,
    )
    ann_scale = math.sqrt(max(float(annualization_factor), 1.0))
    return DSRResult(
        dsr=dsr_eff,
        psr_zero=res.psr_zero,
        sr_observed=res.sr_observed,
        sr_annualized=res.sr_annualized,
        sr_benchmark=sr_bench_eff,
        sr_benchmark_annualized=sr_bench_eff * ann_scale,
        n_obs=res.n_obs,
        n_trials=n_cols,
        effective_trials=eff_trials,
        skewness=res.skewness,
        kurtosis_pearson=res.kurtosis_pearson,
        sr_variance=res.sr_variance,
        sr_std_error=res.sr_std_error,
        annualization_factor=res.annualization_factor,
        passed_95=bool(dsr_eff >= 0.95),
    )


def _metric_from_stats(
    n: np.ndarray,
    s: np.ndarray,
    ssq: np.ndarray,
    neg_sq: np.ndarray,
    metric: str,
) -> np.ndarray:
    out = np.full(n.shape, np.nan, dtype=np.float64)
    if metric == "mean":
        ok = n >= 1.0
        out[ok] = s[ok] / n[ok]
        return out

    ok_n = n >= 2.0
    mean = np.zeros_like(s)
    mean[ok_n] = s[ok_n] / n[ok_n]

    if metric == "sharpe":
        var = np.zeros_like(s)
        var[ok_n] = (ssq[ok_n] - (s[ok_n] * s[ok_n]) / n[ok_n]) / (n[ok_n] - 1.0)
        std = np.sqrt(np.maximum(var, 0.0))
        valid = ok_n & (std > _EPS)
        out[valid] = mean[valid] / std[valid]
        return out

    if metric == "sortino":
        dd = np.sqrt(np.maximum(neg_sq / np.maximum(n, 1.0), 0.0))
        valid = ok_n & (dd > _EPS)
        out[valid] = mean[valid] / dd[valid]
        return out

    raise ValueError(
        f"Unsupported CSCV metric {metric!r}; expected 'sharpe', 'sortino', or 'mean'."
    )


def _sample_combinations(n_splits: int, max_combinations: int, seed: int) -> list[tuple[int, ...]]:
    half = n_splits // 2
    total = math.comb(n_splits, half)
    if total <= max_combinations:
        return list(itertools.combinations(range(n_splits), half))

    rng = np.random.default_rng(seed)
    chosen: set[tuple[int, ...]] = set()
    while len(chosen) < max_combinations:
        comb = tuple(sorted(int(x) for x in rng.choice(n_splits, size=half, replace=False)))
        chosen.add(comb)
    return sorted(chosen)


def compute_cscv_pbo(
    returns_matrix: np.ndarray,
    *,
    n_splits: int = 16,
    metric: str = "sharpe",
    max_combinations: int = 12870,
    seed: int = 42,
) -> CSCVResult:
    """使用组合对称交叉验证 (CSCV) 计算回测过拟合概率 (PBO)。

    通过连续时间分块与块级充分统计量向量化求值，避免打散日频收益率自相关结构。
    """
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim != 2:
        raise ValueError("returns_matrix must be 2-dimensional (T, M).")
    n_obs_total, n_trials = mat.shape
    if n_trials < 2:
        raise ValueError("CSCV requires at least 2 trials (columns).")
    if n_splits < 4 or n_splits % 2 != 0:
        raise ValueError("n_splits must be an even integer >= 4.")
    if n_obs_total < n_splits * 2:
        raise ValueError(
            f"returns_matrix length ({n_obs_total}) must be >= 2 * n_splits ({2 * n_splits})."
        )
    metric_norm = str(metric).strip().lower()
    if metric_norm not in ("sharpe", "sortino", "mean"):
        raise ValueError(
            f"Unsupported CSCV metric {metric!r}; expected 'sharpe', 'sortino', or 'mean'."
        )

    block_len = n_obs_total // n_splits
    used_obs = block_len * n_splits
    trimmed = mat[n_obs_total - used_obs :, :]
    blocks = trimmed.reshape(n_splits, block_len, n_trials)

    valid = np.isfinite(blocks)
    clean = np.where(valid, blocks, 0.0)
    neg = np.where(valid & (blocks < 0.0), blocks, 0.0)

    n_b = np.sum(valid, axis=1, dtype=np.float64)  # (S, M)
    sum_b = np.sum(clean, axis=1, dtype=np.float64)
    sum_sq_b = np.sum(clean * clean, axis=1, dtype=np.float64)
    neg_sq_b = np.sum(neg * neg, axis=1, dtype=np.float64)

    total_n = np.sum(n_b, axis=0)
    total_sum = np.sum(sum_b, axis=0)
    total_ssq = np.sum(sum_sq_b, axis=0)
    total_neg_sq = np.sum(neg_sq_b, axis=0)

    combs = _sample_combinations(n_splits, max_combinations=max_combinations, seed=seed)
    n_comb = len(combs)
    comb_arr = np.asarray(combs, dtype=np.int64)  # (C, S/2)

    logits_list: list[float] = []
    oos_ranks_list: list[float] = []
    is_best_scores: list[float] = []
    oos_sel_scores: list[float] = []

    chunk_size = 512
    for start in range(0, n_comb, chunk_size):
        idx_chunk = comb_arr[start : start + chunk_size]  # (B, S/2)
        is_n = np.sum(n_b[idx_chunk, :], axis=1)
        is_s = np.sum(sum_b[idx_chunk, :], axis=1)
        is_ssq = np.sum(sum_sq_b[idx_chunk, :], axis=1)
        is_nsq = np.sum(neg_sq_b[idx_chunk, :], axis=1)

        oos_n = total_n[None, :] - is_n
        oos_s = total_sum[None, :] - is_s
        oos_ssq = total_ssq[None, :] - is_ssq
        oos_nsq = total_neg_sq[None, :] - is_nsq

        is_scores = _metric_from_stats(is_n, is_s, is_ssq, is_nsq, metric_norm)
        oos_scores = _metric_from_stats(oos_n, oos_s, oos_ssq, oos_nsq, metric_norm)

        for r_idx in range(idx_chunk.shape[0]):
            is_row = is_scores[r_idx]
            oos_row = oos_scores[r_idx]
            both_ok = np.isfinite(is_row) & np.isfinite(oos_row)
            ok_cols = np.where(both_ok)[0]
            if ok_cols.size < 2:
                continue

            is_valid = is_row[ok_cols]
            oos_valid = oos_row[ok_cols]
            best_pos = int(np.argmax(is_valid))

            ranks = stats.rankdata(oos_valid, method="average")
            m_valid = float(ok_cols.size)
            rel_rank = float(ranks[best_pos]) / (m_valid + 1.0)
            rel_rank = min(max(rel_rank, 1e-6), 1.0 - 1e-6)
            logit_val = math.log(rel_rank / (1.0 - rel_rank))

            logits_list.append(logit_val)
            oos_ranks_list.append(rel_rank)
            is_best_scores.append(float(is_valid[best_pos]))
            oos_sel_scores.append(float(oos_valid[best_pos]))

    if not logits_list:
        raise ValueError("No valid CSCV combinations had >= 2 finite trials in both IS and OOS.")

    logits_arr = np.asarray(logits_list, dtype=np.float64)
    ranks_arr = np.asarray(oos_ranks_list, dtype=np.float64)
    is_arr = np.asarray(is_best_scores, dtype=np.float64)
    oos_arr = np.asarray(oos_sel_scores, dtype=np.float64)

    pbo = float(np.mean(logits_arr <= 0.0))
    prob_loss_oos = float(np.mean(oos_arr <= 0.0))

    # OLS 性能退化回归: OOS = alpha + beta * IS
    is_var = float(np.var(is_arr))
    if is_arr.size >= 3 and is_var > _EPS and float(np.var(oos_arr)) > _EPS:
        lin = cast(_RegressionResult, stats.linregress(is_arr, oos_arr))
        slope = float(lin.slope)
        r2 = float(lin.rvalue**2)
    else:
        slope = float("nan")
        r2 = float("nan")

    q_vals = np.quantile(logits_arr, [0.10, 0.25, 0.50, 0.75, 0.90])
    quantiles = {
        "q10": float(q_vals[0]),
        "q25": float(q_vals[1]),
        "q50": float(q_vals[2]),
        "q75": float(q_vals[3]),
        "q90": float(q_vals[4]),
    }

    return CSCVResult(
        pbo=pbo,
        prob_loss_oos=prob_loss_oos,
        logit_mean=float(np.mean(logits_arr)),
        logit_median=float(np.median(logits_arr)),
        logit_std=float(np.std(logits_arr, ddof=1)) if logits_arr.size > 1 else 0.0,
        logit_quantiles=quantiles,
        mean_oos_rank=float(np.mean(ranks_arr)),
        is_oos_slope=slope,
        is_oos_r2=r2,
        n_splits=n_splits,
        n_combinations=int(logits_arr.size),
        n_trials=n_trials,
        n_obs=used_obs,
        metric=metric_norm,
        logits=tuple(float(x) for x in logits_arr),
    )


def analyze_parameter_sensitivity(
    values: np.ndarray | Sequence[float] | Sequence[Sequence[float]],
    *,
    axis_names: Sequence[str] | None = None,
    axis_values: Sequence[Sequence[Any]] | None = None,
    metric_name: str = "sharpe",
) -> ParameterSensitivityResult:
    """评估 1D 或 2D 参数网格的高原稳健性（Moore 邻域均值、高原比与正向占比）。"""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim not in (1, 2) or arr.size == 0:
        raise ValueError("values must be a non-empty 1D or 2D array.")

    shape = tuple(int(s) for s in arr.shape)
    if axis_names is None:
        resolved_names = tuple(f"param_{i}" for i in range(arr.ndim))
    else:
        if len(axis_names) != arr.ndim:
            raise ValueError("axis_names length must match values.ndim.")
        resolved_names = tuple(str(x) for x in axis_names)

    if axis_values is None:
        resolved_ax_vals = tuple(tuple(range(dim)) for dim in shape)
    else:
        if len(axis_values) != arr.ndim:
            raise ValueError("axis_values length must match values.ndim.")
        for d, ax in enumerate(axis_values):
            if len(ax) != shape[d]:
                raise ValueError(f"axis_values[{d}] length ({len(ax)}) != shape[{d}] ({shape[d]}).")
        resolved_ax_vals = tuple(tuple(ax) for ax in axis_values)

    finite_mask = np.isfinite(arr)
    valid_count = int(np.sum(finite_mask))
    total_count = int(arr.size)
    if valid_count == 0:
        raise ValueError("Parameter sensitivity grid contains no finite values.")

    masked_for_argmax = np.where(finite_mask, arr, -np.inf)
    flat_peak = int(np.argmax(masked_for_argmax))
    peak_idx = tuple(int(x) for x in np.unravel_index(flat_peak, shape))
    peak_val = float(arr[peak_idx])
    peak_params = {resolved_names[d]: resolved_ax_vals[d][peak_idx[d]] for d in range(arr.ndim)}

    # 提取 radius=1 Moore 邻域（不含峰值自身）
    neighbor_vals: list[float] = []
    if arr.ndim == 1:
        p0 = peak_idx[0]
        for d0 in (-1, 1):
            j0 = p0 + d0
            if 0 <= j0 < shape[0] and math.isfinite(float(arr[j0])):
                neighbor_vals.append(float(arr[j0]))
    else:
        p0, p1 = peak_idx
        for d0 in (-1, 0, 1):
            for d1 in (-1, 0, 1):
                if d0 == 0 and d1 == 0:
                    continue
                j0, j1 = p0 + d0, p1 + d1
                if 0 <= j0 < shape[0] and 0 <= j1 < shape[1]:
                    v = float(arr[j0, j1])
                    if math.isfinite(v):
                        neighbor_vals.append(v)

    neighbor_mean = float(np.mean(neighbor_vals)) if neighbor_vals else peak_val
    plateau_ratio = neighbor_mean / peak_val if peak_val > _EPS else float("nan")

    valid_vals = arr[finite_mask]
    positive_ratio = float(np.mean(valid_vals > 0.0))
    above_half_peak_ratio = (
        float(np.mean(valid_vals >= 0.5 * peak_val)) if peak_val > 0.0 else float("nan")
    )

    arr_2d = arr.reshape(1, -1) if arr.ndim == 1 else arr
    mat_rows = tuple(tuple(_safe_json_float(float(v)) for v in row) for row in arr_2d)

    return ParameterSensitivityResult(
        shape=shape,
        axis_names=resolved_names,
        axis_values=resolved_ax_vals,
        metric_name=str(metric_name),
        peak_value=peak_val,
        peak_index=peak_idx,
        peak_params=peak_params,
        neighbor_mean=neighbor_mean,
        plateau_ratio=plateau_ratio,
        positive_ratio=positive_ratio,
        above_half_peak_ratio=above_half_peak_ratio,
        grid_mean=float(np.mean(valid_vals)),
        grid_median=float(np.median(valid_vals)),
        grid_std=float(np.std(valid_vals, ddof=1)) if valid_vals.size > 1 else 0.0,
        valid_count=valid_count,
        total_count=total_count,
        values_matrix=mat_rows,
    )


def run_overfitting_audit(
    returns_matrix: np.ndarray,
    *,
    trial_names: Sequence[str] | None = None,
    selected: int | str | None = None,
    n_splits: int = 16,
    metric: str = "sharpe",
    max_combinations: int = 12870,
    seed: int = 42,
    annualization_factor: float = 252.0,
    sensitivity_values: np.ndarray | Sequence[float] | Sequence[Sequence[float]] | None = None,
    sensitivity_axis_names: Sequence[str] | None = None,
    sensitivity_axis_values: Sequence[Sequence[Any]] | None = None,
    sensitivity_metric_name: str = "sharpe",
    title: str = "FactorLibrary 多重检验与回测过拟合审计报告",
) -> OverfittingAuditReport:
    """执行全套过拟合统计审计并构建统一报告对象。"""
    mat = np.asarray(returns_matrix, dtype=np.float64)
    if mat.ndim == 1:
        mat = mat[:, None]
    if mat.ndim != 2 or mat.shape[1] < 1:
        raise ValueError("returns_matrix must be 2D (T, M) with M >= 1.")

    _, n_cols = mat.shape
    if trial_names is None:
        names = [f"trial_{i}" for i in range(n_cols)]
    else:
        if len(trial_names) != n_cols:
            raise ValueError("trial_names length must match number of columns in returns_matrix.")
        names = [str(x) for x in trial_names]

    sharpes = np.array([_single_series_sharpe(mat[:, j]) for j in range(n_cols)], dtype=np.float64)
    if selected is None:
        valid_idx = np.where(np.isfinite(sharpes))[0]
        sel_idx = int(valid_idx[np.argmax(sharpes[valid_idx])]) if valid_idx.size > 0 else 0
    elif isinstance(selected, int):
        sel_idx = selected
    else:
        if selected in names:
            sel_idx = names.index(selected)
        else:
            raise ValueError(f"selected trial {selected!r} not found in trial_names.")

    dsr_raw = compute_dsr_from_matrix(
        mat,
        selected_index=sel_idx,
        annualization_factor=annualization_factor,
        use_effective_trials=False,
    )
    dsr_eff = (
        compute_dsr_from_matrix(
            mat,
            selected_index=sel_idx,
            annualization_factor=annualization_factor,
            use_effective_trials=True,
        )
        if n_cols >= 2
        else None
    )

    cscv_res: CSCVResult | None = None
    if n_cols >= 2 and mat.shape[0] >= n_splits * 2:
        cscv_res = compute_cscv_pbo(
            mat,
            n_splits=n_splits,
            metric=metric,
            max_combinations=max_combinations,
            seed=seed,
        )

    sens_res: ParameterSensitivityResult | None = None
    if sensitivity_values is not None:
        sens_res = analyze_parameter_sensitivity(
            sensitivity_values,
            axis_names=sensitivity_axis_names,
            axis_values=sensitivity_axis_values,
            metric_name=sensitivity_metric_name,
        )

    ann_scale = math.sqrt(max(float(annualization_factor), 1.0))
    summaries: list[dict[str, Any]] = []
    for j in range(n_cols):
        col = mat[:, j]
        clean = col[np.isfinite(col)]
        sr = float(sharpes[j]) if math.isfinite(sharpes[j]) else float("nan")
        ann_sr = sr * ann_scale if math.isfinite(sr) else float("nan")
        ann_ret = (
            float(np.mean(clean)) * float(annualization_factor) if clean.size > 0 else float("nan")
        )
        ann_vol = float(np.std(clean, ddof=1)) * ann_scale if clean.size > 1 else float("nan")
        summaries.append(
            {
                "name": names[j],
                "is_selected": j == sel_idx,
                "n_obs": int(clean.size),
                "sr_annualized": _safe_json_float(ann_sr),
                "annual_return": _safe_json_float(ann_ret),
                "annual_vol": _safe_json_float(ann_vol),
            }
        )
    summaries.sort(
        key=lambda r: float("-inf") if r["sr_annualized"] is None else -float(r["sr_annualized"])
    )

    return OverfittingAuditReport(
        title=title,
        selected_trial=names[sel_idx],
        dsr=dsr_raw,
        dsr_effective=dsr_eff,
        cscv=cscv_res,
        sensitivity=sens_res,
        trial_summary=tuple(summaries),
    )


def render_overfitting_audit_markdown(report: OverfittingAuditReport) -> str:
    """将过拟合审计报告渲染为 Markdown 文档。"""
    d = report.dsr
    lines = [
        f"# {report.title}",
        "",
        f"- **入选试验**：`{report.selected_trial}`",
        f"- **样本观测数**：`{d.n_obs}` | **总试验数**：`{d.n_trials}` | **有效独立试验数 ($N_{{\\text{{eff}}}}$)**：`{d.effective_trials:.2f}`",
        "",
        "## 1. Deflated Sharpe Ratio (DSR) 多重检验校正",
        "",
        "| 指标 | 原始试验数口径 | 有效独立试验数口径 ($N_{\\text{eff}}$) |",
        "| :--- | :---: | :---: |",
    ]
    de = report.dsr_effective or d
    lines.extend(
        [
            f"| 观测年化 Sharpe | `{_fmt_num(d.sr_annualized, 3)}` | `{_fmt_num(de.sr_annualized, 3)}` |",
            f"| 零假设期望最大年化 Sharpe $E[\\max SR]$ | `{_fmt_num(d.sr_benchmark_annualized, 3)}` | `{_fmt_num(de.sr_benchmark_annualized, 3)}` |",
            f"| PSR ($SR^*=0$) | `{_fmt_num(d.psr_zero, 2, pct=True)}` | `{_fmt_num(de.psr_zero, 2, pct=True)}` |",
            f"| **DSR ($p$-value)** | **`{_fmt_num(d.dsr, 2, pct=True)}`** | **`{_fmt_num(de.dsr, 2, pct=True)}`** |",
            f"| 收益偏度 / Pearson 总峰度 | `{d.skewness:.3f} / {d.kurtosis_pearson:.3f}` | `{de.skewness:.3f} / {de.kurtosis_pearson:.3f}` |",
            f"| 通过 95% 显著门槛 | `{'PASS' if d.passed_95 else 'FAIL'}` | `{'PASS' if de.passed_95 else 'FAIL'}` |",
        ]
    )

    if report.cscv is not None:
        c = report.cscv
        lines.extend(
            [
                "",
                "## 2. CSCV / PBO 组合对称交叉验证",
                "",
                "| 指标 | 数值 | 说明 |",
                "| :--- | :---: | :--- |",
                f"| **回测过拟合概率 (PBO)** | **`{_fmt_num(c.pbo, 2, pct=True)}`** | $\\text{{logit}}(\\bar{{\\omega}}_c) \\le 0$ 组合占比 |",
                f"| 样本外亏损概率 $P(\\text{{OOS}} \\le 0)$ | `{_fmt_num(c.prob_loss_oos, 2, pct=True)}` | IS 冠军在 OOS 表现非正的概率 |",
                f"| OOS 平均相对分位 $\\bar{{\\omega}}$ | `{_fmt_num(c.mean_oos_rank, 3)}` | $>0.5$ 表示样本外排位占优 |",
                f"| Logit 均值 / 中位数 / 标准差 | `{c.logit_mean:.3f} / {c.logit_median:.3f} / {c.logit_std:.3f}` | 切分 $S={c.n_splits}$，组合数 `{c.n_combinations}` |",
                f"| IS→OOS 性能退化斜率 / $R^2$ | `{_fmt_num(c.is_oos_slope, 3)} / {_fmt_num(c.is_oos_r2, 3)}` | 评估样本内优势向样本外传导程度 |",
            ]
        )

    if report.sensitivity is not None:
        s = report.sensitivity
        lines.extend(
            [
                "",
                "## 3. 参数高原稳健性检验",
                "",
                f"- **网格维度**：`{s.shape}`（有效点 `{s.valid_count}/{s.total_count}`），指标：`{s.metric_name}`",
                f"- **峰值**：`{_fmt_num(s.peak_value, 4)}` @ `{s.peak_params}`",
                f"- **Moore 邻域均值**：`{_fmt_num(s.neighbor_mean, 4)}` | **高原稳健比 (`plateau_ratio`)**：`{_fmt_num(s.plateau_ratio, 3)}`",
                f"- **正收益网格占比**：`{_fmt_num(s.positive_ratio, 1, pct=True)}` | **半峰以上网格占比**：`{_fmt_num(s.above_half_peak_ratio, 1, pct=True)}`",
            ]
        )

    lines.extend(
        [
            "",
            "## 4. 试验表现排序摘要（Top 15）",
            "",
            "| 排名 | 试验名称 | 年化 Sharpe | 年化收益 | 年化波动 | 有效样本 |",
            "| :---: | :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for rank_i, row in enumerate(report.trial_summary[:15], start=1):
        mark = " ★" if row["is_selected"] else ""
        lines.append(
            f"| {rank_i} | `{row['name']}`{mark} | `{_fmt_num(row['sr_annualized'], 3)}` | "
            f"`{_fmt_num(row['annual_return'], 2, pct=True)}` | `{_fmt_num(row['annual_vol'], 2, pct=True)}` | `{row['n_obs']}` |"
        )
    return "\n".join(lines) + "\n"


def _build_logit_histogram_svg(cscv: CSCVResult) -> str:
    logits = np.asarray(cscv.logits, dtype=np.float64)
    if logits.size == 0:
        return ""
    width, height = 640, 260
    pad_l, pad_r, pad_t, pad_b = 52, 24, 24, 42
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    lo = min(float(np.min(logits)), -0.5)
    hi = max(float(np.max(logits)), 0.5)
    if hi - lo < 1e-6:
        lo, hi = -1.0, 1.0
    n_bins = min(24, max(10, int(math.sqrt(logits.size))))
    counts, edges = np.histogram(logits, bins=n_bins, range=(lo, hi))
    max_cnt = max(int(np.max(counts)), 1)

    def x_pos(val: float) -> float:
        return pad_l + (val - lo) / (hi - lo) * plot_w

    bars: list[str] = []
    for i, cnt in enumerate(counts):
        x0 = x_pos(float(edges[i]))
        x1 = x_pos(float(edges[i + 1]))
        mid = 0.5 * (edges[i] + edges[i + 1])
        bar_h = (float(cnt) / float(max_cnt)) * plot_h
        y0 = pad_t + plot_h - bar_h
        fill = "#ef4444" if mid <= 0.0 else "#22c55e"
        bars.append(
            f'<rect x="{x0 + 1:.1f}" y="{y0:.1f}" width="{max(x1 - x0 - 2, 1.0):.1f}" '
            f'height="{bar_h:.1f}" fill="{fill}" fill-opacity="0.78" rx="2"/>'
        )

    zero_x = x_pos(0.0)
    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;background:#0f172a;border-radius:8px;">'
        f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}" stroke="#475569" stroke-width="1"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#475569" stroke-width="1"/>'
        + "".join(bars)
        + f'<line x1="{zero_x:.1f}" y1="{pad_t}" x2="{zero_x:.1f}" y2="{pad_t + plot_h}" stroke="#f8fafc" stroke-width="1.5" stroke-dasharray="4 3"/>'
        + f'<text x="{zero_x + 5:.1f}" y="{pad_t + 14}" fill="#f8fafc" font-size="11">logit=0 (PBO={cscv.pbo * 100:.1f}%)</text>'
        + f'<text x="{pad_l}" y="{height - 12}" fill="#94a3b8" font-size="11">{lo:.2f}</text>'
        + f'<text x="{pad_l + plot_w - 28}" y="{height - 12}" fill="#94a3b8" font-size="11">{hi:.2f}</text>'
        + f'<text x="{pad_l + plot_w / 2 - 48:.1f}" y="{height - 12}" fill="#cbd5e1" font-size="11">OOS Rank Logit</text>'
        + "</svg>"
    )


def _build_sensitivity_heatmap_svg(sens: ParameterSensitivityResult) -> str:
    rows = len(sens.values_matrix)
    cols = len(sens.values_matrix[0]) if rows > 0 else 0
    if rows == 0 or cols == 0:
        return ""
    cell_w = max(36, min(64, 480 // cols))
    cell_h = max(32, min(52, 260 // rows))
    pad_l, pad_t, pad_r, pad_b = 70, 28, 20, 42
    width = pad_l + cols * cell_w + pad_r
    height = pad_t + rows * cell_h + pad_b

    flat_valid = [v for row in sens.values_matrix for v in row if v is not None]
    vmin = min(flat_valid) if flat_valid else 0.0
    vmax = max(flat_valid) if flat_valid else 1.0
    span = max(vmax - vmin, _EPS)

    cells: list[str] = []
    for r in range(rows):
        for c in range(cols):
            val = sens.values_matrix[r][c]
            x = pad_l + c * cell_w
            y = pad_t + r * cell_h
            if val is None:
                color = "#1e293b"
                txt = "NaN"
            else:
                norm = (val - vmin) / span
                red = int(220 * (1.0 - norm) + 34 * norm)
                green = int(68 * (1.0 - norm) + 197 * norm)
                blue = int(68 * (1.0 - norm) + 94 * norm)
                color = f"rgb({red},{green},{blue})"
                txt = f"{val:.2f}"
            is_peak = (len(sens.shape) == 1 and c == sens.peak_index[0]) or (
                len(sens.shape) == 2 and (r, c) == sens.peak_index
            )
            stroke = "#f8fafc" if is_peak else "#0f172a"
            sw = 2.5 if is_peak else 1
            cells.append(
                f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{color}" stroke="{stroke}" stroke-width="{sw}"/>'
                f'<text x="{x + cell_w / 2:.1f}" y="{y + cell_h / 2 + 4:.1f}" text-anchor="middle" fill="#f8fafc" font-size="11">{txt}</text>'
            )

    return (
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;background:#0f172a;border-radius:8px;">'
        + "".join(cells)
        + f'<text x="{pad_l}" y="18" fill="#cbd5e1" font-size="12">Parameter Sensitivity ({html.escape(sens.metric_name)}) — plateau_ratio={_fmt_num(sens.plateau_ratio, 3)}</text>'
        + "</svg>"
    )


def render_overfitting_audit_html(report: OverfittingAuditReport) -> str:
    """将过拟合审计报告渲染为带内嵌 SVG 图表的独立 HTML 页面。"""
    d = report.dsr
    de = report.dsr_effective or d
    status_color = "#22c55e" if d.passed_95 else "#f59e0b"
    status_label = "PASS (DSR ≥ 95%)" if d.passed_95 else "CAUTION (DSR < 95%)"

    cscv_html = ""
    if report.cscv is not None:
        c = report.cscv
        pbo_color = "#22c55e" if c.pbo < 0.25 else ("#f59e0b" if c.pbo < 0.5 else "#ef4444")
        cscv_html = f"""
        <section class="card">
          <h2>2. CSCV / PBO 组合对称交叉验证</h2>
          <div class="kpi-grid">
            <div class="kpi"><div class="label">PBO 过拟合概率</div><div class="val" style="color:{pbo_color}">{_fmt_num(c.pbo, 2, pct=True)}</div></div>
            <div class="kpi"><div class="label">OOS 亏损概率</div><div class="val">{_fmt_num(c.prob_loss_oos, 2, pct=True)}</div></div>
            <div class="kpi"><div class="label">OOS 平均相对分位</div><div class="val">{_fmt_num(c.mean_oos_rank, 3)}</div></div>
            <div class="kpi"><div class="label">IS→OOS 退化斜率 / R²</div><div class="val">{_fmt_num(c.is_oos_slope, 3)} / {_fmt_num(c.is_oos_r2, 3)}</div></div>
          </div>
          <div class="chart">{_build_logit_histogram_svg(c)}</div>
        </section>
        """

    sens_html = ""
    if report.sensitivity is not None:
        s = report.sensitivity
        sens_html = f"""
        <section class="card">
          <h2>3. 参数高原敏感性检验</h2>
          <p>峰值 <b>{_fmt_num(s.peak_value, 4)}</b> @ <code>{html.escape(str(s.peak_params))}</code> |
             邻域均值 <b>{_fmt_num(s.neighbor_mean, 4)}</b> |
             高原稳健比 <b>{_fmt_num(s.plateau_ratio, 3)}</b> |
             正收益占比 <b>{_fmt_num(s.positive_ratio, 1, pct=True)}</b></p>
          <div class="chart">{_build_sensitivity_heatmap_svg(s)}</div>
        </section>
        """

    rows_html = "".join(
        f"<tr><td>{i}</td><td><code>{html.escape(str(r['name']))}</code>{' ★' if r['is_selected'] else ''}</td>"
        f"<td>{_fmt_num(r['sr_annualized'], 3)}</td><td>{_fmt_num(r['annual_return'], 2, pct=True)}</td>"
        f"<td>{_fmt_num(r['annual_vol'], 2, pct=True)}</td><td>{r['n_obs']}</td></tr>"
        for i, r in enumerate(report.trial_summary[:20], start=1)
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>{html.escape(report.title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0b1120; color:#e2e8f0; margin:0; padding:24px; }}
  .container {{ max-width:980px; margin:0 auto; }}
  .card {{ background:#111827; border:1px solid #1e293b; border-radius:10px; padding:20px; margin-bottom:18px; }}
  h1 {{ margin:0 0 8px 0; font-size:22px; }}
  h2 {{ margin:0 0 12px 0; font-size:16px; color:#93c5fd; }}
  .badge {{ display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; background:{status_color}22; color:{status_color}; border:1px solid {status_color}; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(180px, 1fr)); gap:12px; margin-bottom:14px; }}
  .kpi {{ background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:12px; }}
  .kpi .label {{ font-size:12px; color:#94a3b8; margin-bottom:4px; }}
  .kpi .val {{ font-size:18px; font-weight:700; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid #1e293b; text-align:left; }}
  th {{ color:#94a3b8; }}
  .chart {{ margin-top:10px; }}
</style>
</head>
<body>
<div class="container">
  <div class="card">
    <h1>{html.escape(report.title)}</h1>
    <p>入选试验: <code>{html.escape(report.selected_trial)}</code> · 样本数: <b>{d.n_obs}</b> · 总试验数: <b>{d.n_trials}</b> · 有效独立试验数 N_eff: <b>{d.effective_trials:.2f}</b> · <span class="badge">{status_label}</span></p>
  </div>
  <section class="card">
    <h2>1. Deflated Sharpe Ratio (DSR) 多重检验校正</h2>
    <div class="kpi-grid">
      <div class="kpi"><div class="label">观测年化 Sharpe</div><div class="val">{_fmt_num(d.sr_annualized, 3)}</div></div>
      <div class="kpi"><div class="label">基准 E[max SR] (原始/N_eff)</div><div class="val">{_fmt_num(d.sr_benchmark_annualized, 3)} / {_fmt_num(de.sr_benchmark_annualized, 3)}</div></div>
      <div class="kpi"><div class="label">DSR (原始试验数)</div><div class="val" style="color:{status_color}">{_fmt_num(d.dsr, 2, pct=True)}</div></div>
      <div class="kpi"><div class="label">DSR (有效独立数 N_eff)</div><div class="val">{_fmt_num(de.dsr, 2, pct=True)}</div></div>
    </div>
    <p>PSR(SR*=0): <b>{_fmt_num(d.psr_zero, 2, pct=True)}</b> · 偏度: <b>{d.skewness:.3f}</b> · Pearson 总峰度: <b>{d.kurtosis_pearson:.3f}</b></p>
  </section>
  {cscv_html}
  {sens_html}
  <section class="card">
    <h2>4. 试验表现排序摘要</h2>
    <table>
      <thead><tr><th>#</th><th>试验名称</th><th>年化 Sharpe</th><th>年化收益</th><th>年化波动</th><th>样本数</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
  </section>
</div>
</body>
</html>
"""
