"""多重检验与回测过拟合统计审计单元测试 (tests/python/test_overfitting_audit.py)。"""

from __future__ import annotations

import itertools
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from factorlib.core.overfitting_audit import (
    analyze_parameter_sensitivity,
    compute_cscv_pbo,
    compute_dsr,
    compute_dsr_from_matrix,
    compute_psr,
    estimate_effective_trials,
    run_overfitting_audit,
)
from scipy import stats


def _naive_cscv_reference(
    returns_matrix: np.ndarray,
    *,
    n_splits: int,
    metric: str,
) -> tuple[float, list[float], list[float]]:
    """逐组合显式拼接数组的朴素 CSCV 参照实现，用于严格对账。"""
    t_len, m_cols = returns_matrix.shape
    block_len = t_len // n_splits
    trimmed = returns_matrix[t_len - block_len * n_splits :, :]
    blocks = [trimmed[i * block_len : (i + 1) * block_len, :] for i in range(n_splits)]

    def eval_col(arr: np.ndarray) -> float:
        clean = arr[np.isfinite(arr)]
        if metric == "mean":
            return float(np.mean(clean)) if clean.size >= 1 else float("nan")
        if clean.size < 2:
            return float("nan")
        mean = float(np.mean(clean))
        if metric == "sharpe":
            std = float(np.std(clean, ddof=1))
            return mean / std if std > 1e-12 else float("nan")
        neg = np.where(clean < 0.0, clean, 0.0)
        dd = math.sqrt(float(np.mean(neg * neg)))
        return mean / dd if dd > 1e-12 else float("nan")

    logits: list[float] = []
    oos_selected: list[float] = []
    all_idx = set(range(n_splits))
    for is_idx in itertools.combinations(range(n_splits), n_splits // 2):
        oos_idx = sorted(all_idx - set(is_idx))
        is_arr = np.vstack([blocks[i] for i in is_idx])
        oos_arr = np.vstack([blocks[i] for i in oos_idx])

        is_scores = np.array([eval_col(is_arr[:, j]) for j in range(m_cols)], dtype=np.float64)
        oos_scores = np.array([eval_col(oos_arr[:, j]) for j in range(m_cols)], dtype=np.float64)
        ok = np.where(np.isfinite(is_scores) & np.isfinite(oos_scores))[0]
        if ok.size < 2:
            continue
        is_v = is_scores[ok]
        oos_v = oos_scores[ok]
        best_pos = int(np.argmax(is_v))
        ranks = stats.rankdata(oos_v, method="average")
        rel_rank = float(ranks[best_pos]) / float(ok.size + 1)
        rel_rank = min(max(rel_rank, 1e-6), 1.0 - 1e-6)
        logits.append(math.log(rel_rank / (1.0 - rel_rank)))
        oos_selected.append(float(oos_v[best_pos]))

    pbo = float(np.mean(np.asarray(logits) <= 0.0))
    return pbo, logits, oos_selected


def test_psr_exact_normal_formula_and_kurtosis_convention() -> None:
    """校验正态下标准误精确等于 sqrt((1 + 0.5*SR^2)/(T-1))，并验证未使用超额峰度。"""
    sr = 0.12
    n_obs = 252
    psr, se = compute_psr(sr, 0.0, n_obs, skewness=0.0, kurtosis_pearson=3.0)
    expected_se = math.sqrt((1.0 + 0.5 * sr * sr) / (n_obs - 1))
    assert abs(se - expected_se) < 1e-12
    assert abs(psr - float(stats.norm.cdf(sr / expected_se))) < 1e-12

    # 高 Pearson 峰度 (肥尾) 应增大标准误并降低显著性
    psr_fat, se_fat = compute_psr(sr, 0.0, n_obs, skewness=0.0, kurtosis_pearson=8.0)
    assert se_fat > se
    assert psr_fat < psr

    # 正偏度在 SR > 0 时应减小标准误并提高显著性
    psr_pos_skew, se_pos_skew = compute_psr(sr, 0.0, n_obs, skewness=0.8, kurtosis_pearson=3.0)
    assert se_pos_skew < se
    assert psr_pos_skew > psr


def test_dsr_monotonic_in_trials_and_edge_cases() -> None:
    """校验 n_trials=1 退化为 PSR(0)、试验越多 DSR 越低，以及 NaN/常量/短序列防护。"""
    rng = np.random.default_rng(7)
    ret = rng.normal(loc=0.0008, scale=0.01, size=500)

    r1 = compute_dsr(ret, n_trials=1)
    assert r1.sr_benchmark == 0.0
    assert abs(r1.dsr - r1.psr_zero) < 1e-12

    dsrs = [compute_dsr(ret, n_trials=k, sr_variance=0.004).dsr for k in (1, 10, 100, 1000)]
    benches = [
        compute_dsr(ret, n_trials=k, sr_variance=0.004).sr_benchmark for k in (1, 10, 100, 1000)
    ]
    assert all(benches[i] < benches[i + 1] for i in range(len(benches) - 1))
    assert all(dsrs[i] > dsrs[i + 1] for i in range(len(dsrs) - 1))

    # 极端边界: NaN、全零常量、极短样本
    nan_ret = ret.copy()
    nan_ret[:20] = np.nan
    r_nan = compute_dsr(nan_ret, n_trials=5)
    assert r_nan.n_obs == 480
    assert math.isfinite(r_nan.dsr)

    r_zero = compute_dsr(np.zeros(50), n_trials=10)
    assert r_zero.sr_observed == 0.0
    assert math.isfinite(r_zero.dsr)

    r_short = compute_dsr(np.array([0.01, -0.005]), n_trials=10)
    assert r_short.n_obs == 2
    assert r_short.dsr == 0.5


def test_effective_trials_participation_ratio() -> None:
    """校验相关矩阵特征值 Participation Ratio 在全复制列与独立列上的理论值。"""
    rng = np.random.default_rng(123)
    base = rng.normal(0.0, 0.01, size=(600, 1))
    dup_mat = np.repeat(base, 8, axis=1)
    assert abs(estimate_effective_trials(dup_mat) - 1.0) < 1e-9

    indep_mat = rng.normal(0.0, 0.01, size=(1200, 8))
    n_eff_indep = estimate_effective_trials(indep_mat)
    assert 6.5 <= n_eff_indep <= 8.0


@pytest.mark.parametrize("metric", ["sharpe", "sortino", "mean"])
def test_cscv_matches_naive_reference_exactly(metric: str) -> None:
    """在含 NaN 的小矩阵上验证块统计量向量化 CSCV 与暴力参照实现绝对一致。"""
    rng = np.random.default_rng(99)
    mat = rng.normal(0.0002, 0.012, size=(64, 6))
    mat[3, 1] = np.nan
    mat[25, 4] = np.nan

    res = compute_cscv_pbo(mat, n_splits=6, metric=metric, max_combinations=100, seed=42)
    ref_pbo, ref_logits, _ = _naive_cscv_reference(mat, n_splits=6, metric=metric)

    assert abs(res.pbo - ref_pbo) < 1e-12
    assert len(res.logits) == len(ref_logits)
    assert np.max(np.abs(np.asarray(res.logits) - np.asarray(ref_logits))) < 1e-12


def test_cscv_and_dsr_distinguish_noise_from_true_alpha() -> None:
    """验证纯随机白噪声呈高 PBO / 低 DSR，注入真实强 Alpha 后呈低 PBO / 高 DSR。"""
    rng = np.random.default_rng(2026)
    noise = rng.normal(loc=0.0, scale=0.01, size=(512, 40))

    cscv_noise = compute_cscv_pbo(noise, n_splits=8, metric="sharpe")
    dsr_noise = compute_dsr_from_matrix(noise)
    assert cscv_noise.pbo >= 0.35
    assert dsr_noise.dsr < 0.90

    with_alpha = noise.copy()
    with_alpha[:, 0] = rng.normal(loc=0.0020, scale=0.01, size=512)  # 年化 Sharpe ~3.17
    cscv_alpha = compute_cscv_pbo(with_alpha, n_splits=8, metric="sharpe")
    dsr_alpha = compute_dsr_from_matrix(with_alpha)
    assert cscv_alpha.pbo <= 0.10
    assert dsr_alpha.dsr >= 0.95
    assert dsr_alpha.passed_95 is True

    # 超上限采样确定性校验
    c1 = compute_cscv_pbo(with_alpha, n_splits=8, max_combinations=20, seed=11)
    c2 = compute_cscv_pbo(with_alpha, n_splits=8, max_combinations=20, seed=11)
    assert c1.n_combinations == 20
    assert c1.logits == c2.logits


def test_parameter_sensitivity_plateau_and_spike() -> None:
    """校验平滑参数高原与孤立过拟合尖峰的 plateau_ratio 区分度。"""
    x = np.linspace(-1.0, 1.0, 5)
    y = np.linspace(-1.0, 1.0, 5)
    xx, yy = np.meshgrid(x, y)
    plateau_grid = 2.0 * np.exp(-0.25 * (xx**2 + yy**2))

    res_plateau = analyze_parameter_sensitivity(
        plateau_grid,
        axis_names=["win", "penalty"],
        axis_values=[[10, 20, 30, 40, 50], [0.1, 0.2, 0.3, 0.4, 0.5]],
    )
    assert res_plateau.plateau_ratio > 0.70
    assert res_plateau.positive_ratio == 1.0
    assert res_plateau.peak_params == {"win": 30, "penalty": 0.3}

    spike_grid = np.zeros((5, 5), dtype=np.float64)
    spike_grid[2, 2] = 2.5
    res_spike = analyze_parameter_sensitivity(spike_grid)
    assert res_spike.plateau_ratio == 0.0

    # 1D 含 NaN 网格可安全序列化为 JSON (无 NaN token)
    res_1d = analyze_parameter_sensitivity([0.5, float("nan"), 1.5, 1.2])
    payload = json.dumps(res_1d.to_dict(), allow_nan=False)
    assert "values_matrix" in payload


def test_audit_report_and_cli_execution(tmp_path: Path) -> None:
    """校验完整审计报告渲染（含内嵌 SVG）以及 CLI 脚本 `--help` 与 CSV 端到端运行。"""
    rng = np.random.default_rng(314)
    mat = rng.normal(0.0, 0.01, size=(128, 5))
    mat[:, 2] = rng.normal(0.0022, 0.01, size=128)
    grid = np.array([[1.1, 1.4, 1.3], [1.5, 1.9, 1.6], [1.2, 1.5, 1.3]])

    report = run_overfitting_audit(
        mat,
        trial_names=["a", "b", "alpha_core", "d", "e"],
        n_splits=8,
        sensitivity_values=grid,
        sensitivity_axis_names=["lookback", "decay"],
        sensitivity_axis_values=[[20, 40, 60], [3, 5, 10]],
    )
    md = report.to_markdown()
    html_out = report.to_html()
    assert "alpha_core" in md
    assert "<svg" in html_out
    json.dumps(report.to_dict(include_series=True), allow_nan=False)

    csv_path = tmp_path / "trials.csv"
    header = "trading_date,a,b,alpha_core,d,e\n"
    rows = [
        f"2024-01-{i + 1:02d}," + ",".join(f"{mat[i, j]:.8f}" for j in range(5))
        for i in range(mat.shape[0])
    ]
    csv_path.write_text(header + "\n".join(rows), encoding="utf-8")

    out_json = tmp_path / "audit.json"
    out_md = tmp_path / "audit.md"
    out_html = tmp_path / "audit.html"

    cmd = [Path(sys.executable).with_name("factorlib"), "audit", "overfitting"]
    help_proc = subprocess.run(
        [*cmd, "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--returns-csv" in help_proc.stdout

    cli_proc = subprocess.run(
        [
            *cmd,
            "--returns-csv",
            str(csv_path),
            "--n-splits",
            "8",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--out-html",
            str(out_html),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert cli_proc.returncode == 0, cli_proc.stderr
    assert out_json.exists()
    assert out_md.exists()
    assert out_html.exists()
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["selected_trial"] == "alpha_core"
