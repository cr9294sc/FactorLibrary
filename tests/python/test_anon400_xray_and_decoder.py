"""WO-5A.2 单元测试: Barra XRay 与一级纯 rq 白盒字典解码器 (test_anon400_xray_and_decoder.py)。"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from factorlib.core.errors import ConfigError, DataAlignmentError, LookaheadViolationError
from factorlib.core.panel import Panel
from factorlib.markets.stocks.anon400.decoder import (
    PURE_RQ_CAUSAL_FIELDS,
    DecoderConfig,
    assert_pure_rq_fields,
    bh_fdr_adjust,
    build_whitebox_dictionary,
    cross_sectional_spearman_batch_day,
    daily_spearman_accelerated,
    daily_spearman_exact,
    deduplicate_numerical_near_duplicates,
    load_pure_rq_panel,
    run_whitebox_decoder,
)
from factorlib.markets.stocks.anon400.xray import (
    BarraXRayConfig,
    estimate_lag_decay_half_life,
    run_barra_xray,
    solve_barra_cross_section,
)


def _make_dates(n_days: int, start_year: int = 2022) -> list[str]:
    from datetime import date, timedelta

    cur = date(start_year, 1, 3)
    out: list[str] = []
    while len(out) < n_days:
        if cur.weekday() < 5:
            out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def _make_symbols(n_syms: int) -> list[str]:
    return [f"{i + 1:06d}" for i in range(n_syms)]


def _make_synthetic_pure_rq_panel(
    n_days: int = 50,
    n_syms: int = 40,
    seed: int = 42,
) -> Panel:
    rng = np.random.default_rng(seed)
    dates = np.array(_make_dates(n_days))
    symbols = _make_symbols(n_syms)

    # 生成正值且平稳随机游走价格序列
    log_rets = rng.normal(0.0002, 0.02, size=(n_days, n_syms))
    close_hfq = np.exp(np.cumsum(log_rets, axis=0)) * 10.0
    open_adj = close_hfq * np.exp(rng.normal(0.0, 0.005, size=(n_days, n_syms)))
    vwap_adj = 0.5 * (open_adj + close_hfq) * np.exp(rng.normal(0.0, 0.003, size=(n_days, n_syms)))
    spread = np.abs(rng.normal(0.015, 0.008, size=(n_days, n_syms)))
    high_adj = np.maximum(open_adj, close_hfq) * (1.0 + spread)
    low_adj = np.minimum(open_adj, close_hfq) * np.maximum(0.5, 1.0 - spread)
    volume = np.exp(rng.normal(14.0, 0.8, size=(n_days, n_syms)))
    amount = volume * vwap_adj
    mkt_cap = np.exp(rng.normal(22.0, 1.2, size=(n_days, n_syms)))
    circ_mv = mkt_cap * rng.uniform(0.4, 0.95, size=(n_days, n_syms))
    turnover_rate = np.clip(amount / circ_mv, 1e-4, 0.5)
    num_trades = np.maximum(
        10.0, np.round(volume / rng.uniform(100.0, 800.0, size=(n_days, n_syms)))
    )
    avg_trade_size = amount / num_trades
    pre_close = np.roll(close_hfq, 1, axis=0)
    pre_close[0, :] = close_hfq[0, :]
    close_change = close_hfq - pre_close
    c2c_ret = close_change / pre_close
    daily_intra = close_hfq / open_adj - 1.0
    pe = rng.uniform(5.0, 80.0, size=(n_days, n_syms))
    pb = rng.uniform(0.5, 10.0, size=(n_days, n_syms))
    ps = rng.uniform(0.4, 15.0, size=(n_days, n_syms))
    industry_code = np.tile((np.arange(n_syms) % 5 + 1).astype(np.float64), (n_days, 1))
    listed_days = np.tile(np.linspace(120.0, 2000.0, n_syms), (n_days, 1))

    fields = {
        "close_hfq": close_hfq,
        "open_adj": open_adj,
        "high_adj": high_adj,
        "low_adj": low_adj,
        "vwap_adj": vwap_adj,
        "amount": amount,
        "volume": volume,
        "log_amount": np.log(amount),
        "c2c_ret": c2c_ret,
        "mkt_cap": mkt_cap,
        "circ_mv": circ_mv,
        "pe_ratio_ttm": pe,
        "pb_ratio_lf": pb,
        "ps_ratio_ttm": ps,
        "turnover_rate": turnover_rate,
        "log_mkt_cap": np.log(mkt_cap),
        "log_circ_mv": np.log(circ_mv),
        "num_trades": num_trades,
        "avg_trade_size": avg_trade_size,
        "log_num_trades": np.log(num_trades),
        "pre_close": pre_close,
        "close_change": close_change,
        "daily_derived_returns_intra": daily_intra,
        "industry_code": industry_code,
        "stock_listed_days": listed_days,
    }
    return Panel(
        dates=dates,
        symbols=symbols,
        fields={k: np.asfortranarray(v, dtype=np.float64) for k, v in fields.items()},
        mask=np.ones((n_days, n_syms), dtype=bool, order="F"),
        labels={},
        aux_fields={},
        meta={"market": "stocks", "dataset_id": "rq", "source": "ricequant"},
    )


# ==============================================================================
# XRay 单元测试
# ==============================================================================


@pytest.mark.parametrize("weight_scheme", ["sqrt_mkt_cap", "equal"])
def test_xray_known_linear_exposure_recovery_and_orthogonality(weight_scheme: str) -> None:
    """精确恢复已知线性 Barra 风格/国家/行业暴露，并验证加权残差正交性。"""
    rng = np.random.default_rng(101)
    n_syms = 120
    style_names = ("BETA", "SIZE", "RESVOL")
    styles = rng.normal(0.0, 1.0, size=(n_syms, 3))
    ind_codes = (np.arange(n_syms) % 4 + 1).astype(np.float64)
    caps = np.exp(rng.normal(20.0, 1.0, size=n_syms))

    true_beta = np.array([1.75, -0.80, 0.45], dtype=np.float64)
    true_country = 0.30
    raw_ind_eff = np.array([0.4, -0.2, 0.1, -0.3], dtype=np.float64)
    # 转换为严格满足行业权重零和约束的等价暴露
    ind_w = np.array(
        [
            float(np.sum(caps[ind_codes == k]))
            if weight_scheme == "sqrt_mkt_cap"
            else float(np.sum(ind_codes == k))
            for k in range(1, 5)
        ]
    )
    ind_shift = float(np.sum(ind_w * raw_ind_eff) / np.sum(ind_w))
    true_ind_zero_sum = raw_ind_eff - ind_shift
    true_country_adj = true_country + ind_shift

    pure_alpha = rng.normal(0.0, 0.25, size=n_syms)
    f_row = styles @ true_beta + true_country + raw_ind_eff[ind_codes.astype(int) - 1] + pure_alpha
    # 1) 无噪声精确恢复检验
    f_exact = styles @ true_beta + true_country + raw_ind_eff[ind_codes.astype(int) - 1]
    res_exact = solve_barra_cross_section(
        f_exact,
        styles,
        ind_codes,
        mkt_cap_row=caps,
        weight_scheme=weight_scheme,  # type: ignore[arg-type]
        min_obs=20,
    )
    assert res_exact.ok is True
    assert res_exact.rank_deficient is False
    assert np.max(np.abs(res_exact.beta_styles - true_beta)) < 1e-10
    assert abs(res_exact.beta_country - true_country_adj) < 1e-10
    assert np.max(np.abs(res_exact.beta_industries - true_ind_zero_sum)) < 1e-10
    assert abs(float(np.sum(ind_w * res_exact.beta_industries))) / float(np.sum(ind_w)) < 1e-12
    assert abs(res_exact.r2_full - 1.0) < 1e-10
    assert res_exact.r2_full >= res_exact.r2_style

    # 2) 含正交噪声时残差对国家/风格/行业均严格加权正交
    res_noisy = solve_barra_cross_section(
        f_row,
        styles,
        ind_codes,
        mkt_cap_row=caps,
        weight_scheme=weight_scheme,  # type: ignore[arg-type]
        min_obs=20,
    )
    assert res_noisy.ok is True
    assert res_noisy.ortho_country < 1e-11
    assert res_noisy.ortho_style_max < 1e-11
    assert res_noisy.ortho_industry_max < 1e-11
    assert res_noisy.ortho_max < 1e-11
    assert 0.85 < res_noisy.r2_full < 1.0
    assert len(style_names) == 3


def test_xray_duplicate_and_empty_industry_dummies() -> None:
    """验证 3D 行业哑变量中的空行业列与重复列被剔除且保持加权正交。"""
    rng = np.random.default_rng(77)
    n_syms = 80
    styles = rng.normal(0.0, 1.0, size=(n_syms, 2))
    caps = np.exp(rng.normal(20.0, 0.5, size=n_syms))
    codes = np.arange(n_syms) % 3

    d0 = (codes == 0).astype(np.float64)
    d1 = (codes == 1).astype(np.float64)
    d2 = (codes == 2).astype(np.float64)
    d_empty = np.zeros(n_syms, dtype=np.float64)
    d_dup = d1.copy()
    # 列布局: [d0, d_empty, d1, d_dup, d2]
    dummies = np.column_stack([d0, d_empty, d1, d_dup, d2])

    f_row = (
        styles @ np.array([1.2, -0.5])
        + 0.3 * d0
        - 0.1 * d1
        - 0.2 * d2
        + rng.normal(0.0, 0.3, n_syms)
    )
    res = solve_barra_cross_section(
        f_row, styles, dummies, mkt_cap_row=caps, weight_scheme="sqrt_mkt_cap", min_obs=20
    )
    assert res.ok is True
    assert res.n_active_industries == 3
    assert res.n_dropped_empty_industries == 1
    assert res.n_dropped_dup_industries == 1
    assert res.rank_deficient is False
    assert res.ortho_max < 1e-11
    # 空列与重复列对应系数应置零
    assert res.beta_industries[1] == 0.0
    assert res.beta_industries[3] == 0.0


def test_xray_all_nan_zero_var_insufficient_and_rank_deficient() -> None:
    """验证全空、零方差、样本不足与共线秩不足截面的显式失败原因与 SVD 降级。"""
    rng = np.random.default_rng(13)
    n_syms = 30
    styles = rng.normal(0.0, 1.0, size=(n_syms, 2))
    ind = (np.arange(n_syms) % 3 + 1).astype(np.float64)
    caps = np.ones(n_syms, dtype=np.float64)

    r_nan = solve_barra_cross_section(
        np.full(n_syms, np.nan), styles, ind, mkt_cap_row=caps, weight_scheme="equal", min_obs=10
    )
    assert not r_nan.ok
    assert r_nan.failure_reason == "all_nan_factor"

    r_zero = solve_barra_cross_section(
        np.full(n_syms, 3.14), styles, ind, mkt_cap_row=caps, weight_scheme="equal", min_obs=10
    )
    assert not r_zero.ok
    assert r_zero.failure_reason == "zero_variance_factor"

    r_small = solve_barra_cross_section(
        rng.normal(size=n_syms), styles, ind, mkt_cap_row=caps, weight_scheme="equal", min_obs=50
    )
    assert not r_small.ok
    assert r_small.failure_reason == "insufficient_obs"

    # 人工注入共线风格列: style_2 = 2 * style_0
    styles_collinear = np.column_stack([styles, 2.0 * styles[:, 0]])
    r_rdef = solve_barra_cross_section(
        rng.normal(size=n_syms),
        styles_collinear,
        ind,
        mkt_cap_row=caps,
        weight_scheme="equal",
        min_obs=10,
    )
    assert r_rdef.ok is True
    assert r_rdef.rank_deficient is True
    assert r_rdef.used_svd_fallback is True
    assert r_rdef.failure_reason == "rank_deficient"
    assert r_rdef.ortho_max < 1e-10


def test_xray_lag_half_life_estimation_and_unestimable_cases() -> None:
    """验证单日滞后半衰期精确恢复及各类不可估计边界状态。"""
    true_hl = 4.0
    lam = math.log(2.0) / true_hl
    exact_curve = {k: 0.08 * math.exp(-lam * k) for k in range(15)}
    est = estimate_lag_decay_half_life(exact_curve, sign=1, sign_source="frozen")
    assert est.status == "ok"
    assert abs(est.half_life - true_hl) < 1e-9
    assert est.fit_r2 > 0.999999

    # 负方向精确恢复
    neg_curve = {k: -0.06 * math.exp(-lam * k) for k in range(12)}
    est_neg = estimate_lag_decay_half_life(neg_curve, sign=-1, sign_source="frozen")
    assert est_neg.status == "ok"
    assert abs(est_neg.half_life - true_hl) < 1e-9

    # 近零信号 -> 不可估计
    est_zero = estimate_lag_decay_half_life(dict.fromkeys(range(10), 1e-5))
    assert not math.isfinite(est_zero.half_life)
    assert est_zero.status == "near_zero_signal"

    # 变号 -> 不可估计
    est_flip = estimate_lag_decay_half_life(
        {0: 0.05, 1: -0.02, 2: 0.01, 3: -0.01}, sign=1, sign_source="frozen"
    )
    assert not math.isfinite(est_flip.half_life)
    assert est_flip.status == "sign_flip"

    # 不衰减 (单调上升) -> 不可估计
    est_rise = estimate_lag_decay_half_life(
        {k: 0.02 + 0.01 * k for k in range(8)}, sign=1, sign_source="frozen"
    )
    assert not math.isfinite(est_rise.half_life)
    assert est_rise.status == "non_decaying"

    # 滞后点不足 -> 不可估计
    est_short = estimate_lag_decay_half_life({0: 0.05, 1: 0.03}, sign=1, sign_source="frozen")
    assert not math.isfinite(est_short.half_life)
    assert est_short.status == "insufficient_positive_lags"


def test_xray_end_to_end_parquet_dev_sign_isolation_and_spanning(tmp_path: Path) -> None:
    """端到端验证分块 XRay、持有期/滞后谱、Spanning、dev 方向冻结隔离与原子 Parquet 落盘。"""
    rng = np.random.default_rng(2026)
    n_t, n_n = 40, 50
    dates = _make_dates(n_t, start_year=2023)
    symbols = _make_symbols(n_n)
    dev_end = dates[24]

    beta_mat = rng.normal(0.0, 1.0, size=(n_t, n_n))
    size_mat = rng.normal(0.0, 1.0, size=(n_t, n_n))
    ind_mat = np.tile((np.arange(n_n) % 4 + 1).astype(np.float64), (n_t, 1))
    caps_mat = np.exp(rng.normal(21.0, 0.5, size=(n_t, n_n)))

    # 因子 0: 强 BETA 暴露 + 纯 alpha；因子 1: 全 NaN
    alpha = rng.normal(0.0, 1.0, size=(n_t, n_n))
    f0 = 2.0 * beta_mat - 0.3 * size_mat + alpha
    f1 = np.full((n_t, n_n), np.nan, dtype=np.float64)
    cube = np.stack([f0, f1], axis=0).astype(np.float32)

    # 构造标签: dev 期温和正相关，holdout 期强烈反向，验证 frozen_sign 不受 holdout 污染
    labels: dict[str, np.ndarray] = {}
    for h in (1, 2, 5, 10, 20):
        lbl = np.zeros((n_t, n_n), dtype=np.float64)
        lbl[:25] = 0.006 * alpha[:25] + rng.normal(0.0, 0.02, size=(25, n_n))
        lbl[25:] = -0.50 * alpha[25:] + rng.normal(0.0, 0.005, size=(n_t - 25, n_n))
        labels[f"y_{h}"] = lbl
        labels[f"y_idio_{h}"] = 0.8 * lbl

    bench = rng.normal(0.0, 1.0, size=(n_t, n_n))
    out_pq = tmp_path / "anon400_xray.parquet"
    cfg = BarraXRayConfig(
        weight_scheme="sqrt_mkt_cap",
        min_obs=20,
        min_ic_names=5,
        min_valid_days=5,
        factor_chunk_size=1,
        date_chunk_size=15,
        max_lag=6,
        dev_end_date=dev_end,
        primary_horizon=5,
    )
    report = run_barra_xray(
        cube,
        style_exposures={"BETA": beta_mat, "SIZE": size_mat},
        industry=ind_mat,
        mkt_cap=caps_mat,
        labels=labels,
        benchmark_factors=[bench],
        dates=dates,
        symbols=symbols,
        factor_names=["anon_000", "anon_001"],
        config=cfg,
        output_path=out_pq,
    )
    assert out_pq.is_file()
    df = pl.read_parquet(out_pq)
    assert df.height == 2

    rec0, rec1 = report.records
    assert rec0.status == "ok"
    assert rec0.max_abs_style_name == "BETA"
    assert abs(rec0.style_exposures["BETA"] - 2.0) < 0.15
    assert rec0.resid_ortho_max < 1e-11
    assert rec0.frozen_sign == 1
    assert rec0.frozen_sign_status == "frozen"
    assert rec0.full_resid_ic_mean < 0.0  # 全历史描述性被 holdout 强负拉低，与 frozen_sign 严格分离
    assert set(rec0.holding_total_ic.keys()) == {1, 2, 5, 10, 20}
    assert set(rec0.lag_total_ic.keys()) == set(range(7))
    assert rec0.spanning_n_benchmarks == 1
    assert rec0.spanning_valid_days > 0

    assert rec1.status == "failed"
    assert "all_nan_factor" in rec1.failure_reasons

    # 极端扰动 holdout 期标签后，frozen_sign 与 dev_resid_ic_mean 严格不变
    labels_pert = {k: v.copy() for k, v in labels.items()}
    for k in labels_pert:
        labels_pert[k][25:] *= -100.0
    report_pert = run_barra_xray(
        cube,
        style_exposures={"BETA": beta_mat, "SIZE": size_mat},
        industry=ind_mat,
        mkt_cap=caps_mat,
        labels=labels_pert,
        dates=dates,
        symbols=symbols,
        factor_names=["anon_000", "anon_001"],
        config=cfg,
    )
    assert report_pert.records[0].frozen_sign == rec0.frozen_sign
    assert abs(report_pert.records[0].dev_resid_ic_mean - rec0.dev_resid_ic_mean) < 1e-12


# ==============================================================================
# Decoder 单元测试
# ==============================================================================


def test_decoder_default_dictionary_count_and_pure_rq_isolation() -> None:
    """验证默认白盒字典 >= 250 个规范化去重纯 rq 候选且零无效/退化项。"""
    d1 = build_whitebox_dictionary()
    d2 = build_whitebox_dictionary()
    assert d1.stats.effective_count >= 250
    assert d1.stats.invalid_count == 0
    assert d1.stats.degenerate_count == 0
    assert d1.stats.exact_duplicate_count == 0
    assert d1.stats.dictionary_hash == d2.stats.dictionary_hash
    for c in d1.candidates:
        assert set(c.field_windows.keys()).issubset(set(PURE_RQ_CAUSAL_FIELDS))

    # 严禁 Barra / 标签 / 辅助未来字段泄漏
    with pytest.raises(LookaheadViolationError):
        assert_pure_rq_fields(["close_hfq", "barra_size"])
    with pytest.raises(LookaheadViolationError):
        assert_pure_rq_fields(["y_idio_5"])
    with pytest.raises(LookaheadViolationError):
        assert_pure_rq_fields(["vwap_open_30m_adj"])

    d_mixed = build_whitebox_dictionary(
        candidates=["close_hfq", "barra_beta"],
        min_candidates=1,
    )
    assert d_mixed.stats.effective_count == 1
    assert d_mixed.stats.invalid_count == 1
    assert "forbidden_fields:barra_beta" in d_mixed.stats.rejected_reasons["barra_beta"]

    with pytest.raises(ConfigError):
        build_whitebox_dictionary(candidates=["barra_beta"], min_candidates=1)

    bad_panel = _make_synthetic_pure_rq_panel(n_days=20, n_syms=15)
    bad_panel.fields["barra_size"] = np.ones_like(bad_panel.fields["close_hfq"])
    cube = np.zeros((1, 20, 15), dtype=np.float32)
    with pytest.raises(LookaheadViolationError):
        run_whitebox_decoder(
            cube,
            bad_panel,
            dates=[str(d) for d in bad_panel.dates],
            symbols=bad_panel.symbols,
        )


def test_decoder_synonym_alias_and_numerical_near_duplicate_dedup() -> None:
    """验证变量别名归一、代数交换律去重及数值近似重复去重统计。"""
    d = build_whitebox_dictionary(
        candidates=[
            "daily_derived_returns_c2c_1d",  # 别名 -> c2c_ret
            "c2c_ret",  # 精确重复
            "add(close_hfq, open_adj)",
            "add(open_adj, close_hfq)",  # 交换律等价重复
            "ts_std(c2c_ret, 10)",
            "ts_std(c2c_ret, 10)",  # 字面重复
        ],
        min_candidates=1,
    )
    assert d.stats.raw_count == 6
    assert d.stats.alias_count == 1
    assert d.stats.exact_duplicate_count == 3
    assert d.stats.effective_count == 3

    # 数值近似重复: close_hfq 与 mulc(close_hfq, 2.0) 在秩相关上恒等于 1.0
    panel = _make_synthetic_pure_rq_panel(n_days=40, n_syms=25)
    d_num = build_whitebox_dictionary(
        candidates=["close_hfq", "mulc(close_hfq, 2.0)", "turnover_rate"],
        min_candidates=1,
    )
    assert d_num.stats.effective_count == 3
    d_dedup = deduplicate_numerical_near_duplicates(
        d_num, panel, threshold=0.999, sample_dates=30, min_names=10
    )
    assert d_dedup.stats.near_duplicate_count == 1
    assert d_dedup.stats.effective_count == 2


def test_decoder_spearman_exact_vs_accelerated_tie_parity() -> None:
    """在高密度并列秩、NaN 与错位掩码下验证精确与加速 Spearman 绝对一致。"""
    rng = np.random.default_rng(55)
    n_t, n_n = 20, 35
    a = np.round(rng.uniform(-2.0, 2.0, size=(n_t, n_n)), 0)  # 强离散并列秩
    b = np.round(rng.uniform(-2.0, 2.0, size=(n_t, n_n)), 0)
    mask = np.ones((n_t, n_n), dtype=bool)
    a[rng.random(a.shape) < 0.2] = np.nan
    b[rng.random(b.shape) < 0.25] = np.nan
    a[5, :] = 1.0  # 常量行
    b[6, :] = np.nan  # 全空行

    r_exact = daily_spearman_exact(a, b, mask, min_names=5)
    r_accel = daily_spearman_accelerated(a, b, mask, min_names=5)
    ok = np.isfinite(r_exact) | np.isfinite(r_accel)
    assert np.all(np.isfinite(r_exact[ok]) & np.isfinite(r_accel[ok]))
    assert np.max(np.abs(r_exact[ok] - r_accel[ok])) < 1e-12

    # 批量矩阵接口: 含多种不同掩码签名
    anon_day = np.vstack([a[0], a[1], a[2], np.full(n_n, 2.0)])
    cand_day = np.vstack([b[0], b[1], a[0]])
    mat = cross_sectional_spearman_batch_day(anon_day, cand_day, mask[0], min_names=5)
    for fi in range(anon_day.shape[0]):
        for ci in range(cand_day.shape[0]):
            ref = daily_spearman_exact(
                anon_day[fi : fi + 1], cand_day[ci : ci + 1], mask[0:1], min_names=5
            )[0]
            if math.isfinite(ref):
                assert abs(mat[fi, ci] - ref) < 1e-12
            else:
                assert not math.isfinite(mat[fi, ci])


def test_decoder_sign_match_no_match_single_cand_and_warmup_parity(tmp_path: Path) -> None:
    """验证正负号匹配、无匹配、单候选字典、BH-FDR 及日期分块预热一致性。"""
    panel = _make_synthetic_pure_rq_panel(n_days=60, n_syms=35, seed=123)
    dates = [str(d) for d in panel.dates]
    symbols = list(panel.symbols)

    # 使用 Rust Engine 计算真实目标公式 ts_mean(c2c_ret, 10)（含 10 日回看依赖）
    eng = panel.to_rust_engine(cache_mb=64)
    true_pos = np.asarray(eng.eval("ts_mean(c2c_ret, 10)"), dtype=np.float32)
    true_neg = (-true_pos).astype(np.float32)
    rng = np.random.default_rng(999)
    pure_noise = rng.normal(0.0, 1.0, size=true_pos.shape).astype(np.float32)
    cube = np.stack([true_pos, true_neg, pure_noise], axis=0)

    cand_dict = build_whitebox_dictionary(
        candidates=[
            "ts_mean(c2c_ret, 10)",
            "ts_std(c2c_ret, 20)",
            "turnover_rate",
            "log_mkt_cap",
        ],
        min_candidates=1,
    )

    # 单块全历史 vs 小日期分块 (必须严格一致，证明预热有效)
    rep_full = run_whitebox_decoder(
        cube,
        panel,
        dictionary=cand_dict,
        dates=dates,
        symbols=symbols,
        factor_names=["pos_sig", "neg_sig", "noise"],
        config=DecoderConfig(
            min_names=10,
            min_valid_days=10,
            date_chunk_size=100,
            candidate_batch_size=4,
            dev_end_date=dates[-1],
        ),
    )
    rep_chunked = run_whitebox_decoder(
        cube,
        panel,
        dictionary=cand_dict,
        dates=dates,
        symbols=symbols,
        factor_names=["pos_sig", "neg_sig", "noise"],
        config=DecoderConfig(
            min_names=10,
            min_valid_days=10,
            date_chunk_size=12,
            candidate_batch_size=2,
            dev_end_date=dates[-1],
        ),
        output_dir=tmp_path,
    )

    assert (tmp_path / "anon400_decode.parquet").is_file()
    assert (tmp_path / "anon400_decode_summary.json").is_file()
    assert rep_full.family_size == 3 * 4
    assert rep_chunked.family_size == 3 * 4

    for m_full, m_chk in zip(rep_full.matches, rep_chunked.matches, strict=True):
        assert m_full.tier == m_chk.tier
        assert m_full.best_canon_expr == m_chk.best_canon_expr
        assert m_full.match_sign == m_chk.match_sign
        assert abs(m_full.raw_mean_corr - m_chk.raw_mean_corr) < 1e-6

    m_pos, m_neg, m_noise = rep_chunked.matches
    assert m_pos.tier == "high_fidelity"
    assert m_pos.match_sign == 1
    assert m_pos.best_canon_expr == "ts_mean(c2c_ret, 10)"
    assert m_pos.signed_mean_corr > 0.999
    assert m_pos.fdr_significant is True

    assert m_neg.tier == "high_fidelity"
    assert m_neg.match_sign == -1
    assert m_neg.best_canon_expr == "ts_mean(c2c_ret, 10)"
    assert m_neg.raw_mean_corr < -0.999
    assert m_neg.fdr_significant is True

    assert m_noise.tier == "unmatched"

    # 单候选字典边界
    single_dict = build_whitebox_dictionary(candidates=["turnover_rate"], min_candidates=1)
    rep_single = run_whitebox_decoder(
        cube[:1],
        panel,
        dictionary=single_dict,
        dates=dates,
        symbols=symbols,
        config=DecoderConfig(min_names=10, min_valid_days=10),
    )
    assert rep_single.family_size == 1
    assert len(rep_single.matches) == 1

    # BH-FDR 显式检验族大小单调性
    q_small = bh_fdr_adjust(np.array([0.001, 0.02, 0.5]), family_size=3)
    q_large = bh_fdr_adjust(np.array([0.001, 0.02, 0.5]), family_size=300)
    assert np.all(q_large >= q_small)
    assert np.all((q_large >= 0.0) & (q_large <= 1.0))

    # 错位日期/股票无交集必须抛出领域异常
    with pytest.raises(DataAlignmentError):
        run_whitebox_decoder(
            cube[:1],
            panel,
            dictionary=single_dict,
            dates=_make_dates(60, start_year=2000),
            symbols=symbols,
        )


def test_real_anon400_cube_integration(tmp_path: Path) -> None:
    """验证真实 `Anon400Cube` (`.stocks` + `Anon400CubeChunk`) 直接接入 XRay 与 Decoder。"""
    import hashlib
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq
    from factorlib.markets.stocks.anon400.cube import build_anon400_cube

    n_days, n_syms = 30, 24
    panel = _make_synthetic_pure_rq_panel(n_days=n_days, n_syms=n_syms, seed=314)
    dates_iso = [str(d)[:10] for d in panel.dates]
    dates_int = [int(d.replace("-", "")) for d in dates_iso]
    stocks = list(panel.symbols)

    eng = panel.to_rust_engine(cache_mb=64)
    f0 = np.asarray(eng.eval("ts_mean(c2c_ret, 5)"), dtype=np.float64)
    f1 = np.asarray(eng.eval("turnover_rate"), dtype=np.float64)

    raw_dir = tmp_path / "raw_anon400"
    cube_dir = tmp_path / "derived_anon400"
    files_meta: list[dict[str, object]] = []

    def _write(rel: str, col: str, mat: np.ndarray) -> None:
        out = raw_dir / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        d_col = np.repeat(np.asarray(dates_int, dtype=np.int32), n_syms)
        s_col = np.tile(np.asarray(stocks, dtype=object), n_days)
        v_col = mat.reshape(-1, order="C").astype(np.float64)
        tbl = pa.table(
            {
                "date": pa.array(d_col, type=pa.int32()),
                "stock": pa.array(s_col, type=pa.string()),
                col: pa.array(v_col, type=pa.float64()),
            }
        )
        pq.write_table(tbl, out)
        files_meta.append(
            {
                "file": rel,
                "column": col,
                "rows": len(d_col),
                "bytes": out.stat().st_size,
                "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
                "finite_values": int(np.count_nonzero(np.isfinite(v_col))),
                "nan_values": int(np.count_nonzero(np.isnan(v_col))),
                "positive_infinity": 0,
                "negative_infinity": 0,
            }
        )

    _write("train/factor001.parquet", "factor001", f0)
    _write("train/factor002.parquet", "factor002", f1)
    _write("label/label.parquet", "label", np.zeros((n_days, n_syms), dtype=np.float64))
    manifest = {
        "dataset": "synthetic_anon400",
        "start_date": dates_int[0],
        "end_date": dates_int[-1],
        "trading_days": n_days,
        "stocks": n_syms,
        "factors": 2,
        "rows_per_file": n_days * n_syms,
        "date_type": "int32 YYYYMMDD",
        "stock_type": "string, six-digit stock code",
        "value_type": "float64",
        "missing_values": "IEEE NaN retained",
        "row_order": ["date ascending", "common stock axis"],
        "files": files_meta,
    }
    (raw_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    with build_anon400_cube(raw_dir, cube_dir) as cube:
        # 1) XRay 直接消费 Anon400Cube
        x_rep = run_barra_xray(
            cube,
            style_exposures={"BETA": panel.fields["log_mkt_cap"]},
            industry=panel.fields["industry_code"],
            mkt_cap=panel.fields["mkt_cap"],
            config=BarraXRayConfig(
                weight_scheme="sqrt_mkt_cap",
                min_obs=10,
                min_valid_days=5,
                factor_chunk_size=1,
                date_chunk_size=10,
            ),
            output_path=tmp_path / "anon400_xray.parquet",
        )
        assert len(x_rep.records) == 2
        assert all(r.status == "ok" for r in x_rep.records)
        assert all(r.resid_ortho_max < 1e-11 for r in x_rep.records)
        assert (tmp_path / "anon400_xray.parquet").is_file()

        # 2) Decoder 直接消费 Anon400Cube
        cand_dict = build_whitebox_dictionary(
            candidates=["ts_mean(c2c_ret, 5)", "turnover_rate", "log_mkt_cap"],
            min_candidates=1,
        )
        d_rep = run_whitebox_decoder(
            cube,
            panel,
            dictionary=cand_dict,
            config=DecoderConfig(
                min_names=8,
                min_valid_days=10,
                date_chunk_size=10,
                candidate_batch_size=2,
                factor_chunk_size=1,
                dev_end_date=dates_iso[-1],
            ),
        )
        assert len(d_rep.matches) == 2
        assert d_rep.matches[0].tier == "high_fidelity"
        assert d_rep.matches[0].best_canon_expr == "ts_mean(c2c_ret, 5)"
        assert d_rep.matches[1].tier == "high_fidelity"
        assert d_rep.matches[1].best_canon_expr == "turnover_rate"


def test_xray_non_partition_3d_industry_dummies_orthogonality() -> None:
    """非精确分区 3D 哑变量 (sum_k D_k != 1) 不施加零和过度约束，残差保持严格加权正交。"""
    rng = np.random.default_rng(404)
    n_syms = 90
    styles = rng.normal(0.0, 1.0, size=(n_syms, 2))
    caps = np.exp(rng.normal(20.0, 0.6, size=n_syms))
    # 故意仅覆盖部分样本（约 2/3 股票），使 sum_k D_k in {0, 1} != 1
    codes = np.arange(n_syms) % 3
    d0 = (codes == 0).astype(np.float64)
    d1 = (codes == 1).astype(np.float64)
    dummies = np.column_stack([d0, d1])
    f_row = (
        styles @ np.array([1.1, -0.7])
        + 0.25
        + 0.8 * d0
        - 0.6 * d1
        + rng.normal(0.0, 0.2, size=n_syms)
    )
    res = solve_barra_cross_section(
        f_row, styles, dummies, mkt_cap_row=caps, weight_scheme="sqrt_mkt_cap", min_obs=20
    )
    assert res.ok is True
    assert res.rank_deficient is False
    assert res.ortho_country < 1e-11
    assert res.ortho_style_max < 1e-11
    assert res.ortho_industry_max < 1e-11
    assert res.ortho_max < 1e-11


def test_decoder_late_start_stock_subset_and_ts_ema_warmup_parity() -> None:
    """回归: (1) 晚起点+股票子集面板保留前置历史预热; (2) ts_ema(60) 分块与全历史精确一致。"""
    n_days, n_syms = 120, 35
    panel = _make_synthetic_pure_rq_panel(n_days=n_days, n_syms=n_syms, seed=2025)
    dates_all = [str(d)[:10] for d in panel.dates]
    eng_full = panel.to_rust_engine(cache_mb=128)
    ts_mean_20 = np.asarray(eng_full.eval("ts_mean(c2c_ret, 20)"), dtype=np.float32)
    ts_ema_60 = np.asarray(eng_full.eval("ts_ema(c2c_ret, 60)"), dtype=np.float32)

    # 模拟真实 rq (35 股、自第 0 日起) vs anon400 (30 股子集、自第 60 日起)
    cube = np.stack([ts_mean_20[60:, :30], ts_ema_60[60:, :30]], axis=0)
    cand_dict = build_whitebox_dictionary(
        candidates=["ts_mean(c2c_ret, 20)", "ts_ema(c2c_ret, 60)"],
        min_candidates=1,
    )
    rep_full = run_whitebox_decoder(
        cube,
        panel,
        dictionary=cand_dict,
        dates=dates_all[60:],
        symbols=panel.symbols[:30],
        factor_names=["ma20", "ema60"],
        config=DecoderConfig(
            min_names=10,
            min_valid_days=10,
            date_chunk_size=120,
            candidate_batch_size=2,
            dev_end_date=dates_all[-1],
        ),
    )
    rep_chunked = run_whitebox_decoder(
        cube,
        panel,
        dictionary=cand_dict,
        dates=dates_all[60:],
        symbols=panel.symbols[:30],
        factor_names=["ma20", "ema60"],
        config=DecoderConfig(
            min_names=10,
            min_valid_days=10,
            date_chunk_size=15,
            candidate_batch_size=1,
            dev_end_date=dates_all[-1],
        ),
    )
    for m_f, m_c in zip(rep_full.matches, rep_chunked.matches, strict=True):
        assert m_f.valid_days == 60
        assert m_c.valid_days == 60
        assert m_f.tier == "high_fidelity"
        assert m_c.tier == "high_fidelity"
        assert m_f.raw_mean_corr > 0.999999
        assert m_c.raw_mean_corr > 0.999999
        assert abs(m_f.raw_mean_corr - m_c.raw_mean_corr) < 1e-6

    # 非连续日期对齐同样保留前置预热
    non_contig_rows = [60, 61, 63, 65, 70, 72, 75, 80, 85, 90, 95, 100]
    cube_nc = ts_mean_20[non_contig_rows, :30][None, :, :]
    rep_nc = run_whitebox_decoder(
        cube_nc,
        panel,
        dictionary=cand_dict,
        dates=[dates_all[i] for i in non_contig_rows],
        symbols=panel.symbols[:30],
        factor_names=["ma20_nc"],
        config=DecoderConfig(
            min_names=10,
            min_valid_days=5,
            date_chunk_size=4,
            candidate_batch_size=2,
            dev_end_date=dates_all[-1],
        ),
    )
    assert rep_nc.matches[0].valid_days == len(non_contig_rows)
    assert rep_nc.matches[0].best_canon_expr == "ts_mean(c2c_ret, 20)"
    assert rep_nc.matches[0].raw_mean_corr > 0.999999


def test_decoder_batched_spearman_parity_mixed_masks_ties_and_sparse_dense_drops() -> None:
    """回归: 验证预排序索引批 Spearman 在多掩码、重度并列、稀疏/稠密缺失与常量行下 < 1e-12 一致。"""
    rng = np.random.default_rng(202605)
    n_syms = 160
    mask_day = np.ones(n_syms, dtype=bool)
    mask_day[:8] = False

    # 16 个匿名因子: 10 个同掩码 (触发 _DayAnonRankIndex), 4 个另一掩码, 1 个常量, 1 个全 NaN
    anon_day = np.round(rng.uniform(-3.0, 3.0, size=(16, n_syms)), 0)  # 高密度并列
    anon_day[0, :30] = -0.0
    anon_day[0, 30:60] = 0.0
    anon_day[1] = rng.normal(size=n_syms)  # 无并列连续行
    anon_day[:10, 150:] = np.nan  # 组 A: 10 因子共享相同掩码 (m=142)
    anon_day[10:14, 8:25] = np.nan  # 组 B: 4 因子共享另一掩码
    anon_day[14, :] = 7.0  # 常量行
    anon_day[15, :] = np.nan  # 全空行

    # 14 个候选覆盖全路径: 满匹配、稀疏缺失(d=3,7)、中稠密(d=40,70)、极稠密(k<M/4)、不足 min_names、常量、全空
    cand_day = np.round(rng.uniform(-2.0, 2.0, size=(14, n_syms)), 0)
    cand_day[0, 150:] = np.nan  # 与组 A 满匹配 (n_drop=0)
    cand_day[1, 150:] = np.nan  # 同满匹配
    cand_day[2, [10, 20, 30]] = np.nan  # 稀疏缺失 d=3
    cand_day[3, [10, 20, 30]] = np.nan  # 同稀疏缺失组
    cand_day[4, 15:22] = np.nan  # 稀疏缺失 d=7
    cand_day[5, 20:60] = np.nan  # 中稠密缺失 d=40 (n_drop*8 >= M, k*4 >= M)
    cand_day[6, 30:100] = np.nan  # 中稠密缺失 d=70
    cand_day[7, 25:145] = np.nan  # 极稠密缺失 (k=22 < M/4, >= min_names=5)
    cand_day[8, 12:] = np.nan  # 有效交集 < min_names
    cand_day[9, :] = 5.0  # 常量候选
    cand_day[10, :] = np.nan  # 全空候选
    cand_day[11] = rng.normal(size=n_syms)  # 连续无并列
    cand_day[12] = anon_day[0].copy()  # 完全正相关 (+1.0)
    cand_day[13] = -anon_day[1].copy()  # 完全负相关 (-1.0)

    got = cross_sectional_spearman_batch_day(anon_day, cand_day, mask_day, min_names=5)
    assert got.shape == (16, 14)

    max_err = 0.0
    checked = 0
    for fi in range(anon_day.shape[0]):
        for ci in range(cand_day.shape[0]):
            ref = daily_spearman_exact(
                anon_day[fi : fi + 1], cand_day[ci : ci + 1], mask_day[None, :], min_names=5
            )[0]
            val = got[fi, ci]
            assert math.isfinite(ref) == math.isfinite(val), (
                f"finite mismatch at ({fi},{ci}): ref={ref}, got={val}"
            )
            if math.isfinite(ref):
                max_err = max(max_err, abs(ref - val))
                checked += 1
    assert checked > 100
    assert max_err < 1e-12


def test_decoder_corr_series_stats_batch_parity() -> None:
    """回归: 验证批量相关序列统计 `_corr_series_stats_batch` 与标量参考 < 1e-12 一致。"""
    from factorlib.markets.stocks.anon400.decoder import (
        _corr_series_stats,
        _corr_series_stats_batch,
    )

    rng = np.random.default_rng(777)
    n_t = 48
    rho = rng.normal(0.15, 0.25, size=(12, n_t))
    rho = np.clip(rho, -1.0, 1.0)
    rho[0, :] = np.nan  # n=0
    rho[1, :] = np.nan
    rho[1, 10] = 0.42  # n=1
    rho[2, :] = 1.0  # 常量 +1
    rho[3, :] = -1.0  # 常量 -1
    rho[4, :] = 0.0  # 常量 0
    rho[5, :10] = np.nan  # 部分缺失
    rho[6, :10] = np.nan  # 与 row 5 共享缺失掩码
    rho[7, 5::7] = np.nan  # 离散缺失

    for nw_lags in (None, 3):
        batch = _corr_series_stats_batch(rho, n_time_blocks=4, nw_max_lags=nw_lags)
        for pi in range(rho.shape[0]):
            ref = _corr_series_stats(rho[pi], n_time_blocks=4, nw_max_lags=nw_lags)
            for k in range(len(ref)):
                r_val = float(ref[k])
                b_val = float(batch[k][pi])
                assert math.isfinite(r_val) == math.isfinite(b_val), (
                    f"stat[{k}] row={pi}: ref={r_val}, batch={b_val}"
                )
                if math.isfinite(r_val):
                    assert abs(r_val - b_val) < 1e-12, (
                        f"stat[{k}] row={pi}: ref={r_val}, batch={b_val}"
                    )


@pytest.mark.parametrize(
    ("weight_scheme", "standardize_cs"),
    [("sqrt_mkt_cap", False), ("equal", True)],
)
def test_xray_batched_vs_single_factor_reference_mixed_masks_and_rank_deficiency(
    weight_scheme: str,
    standardize_cs: bool,
) -> None:
    """回归: 验证批量分组 XRay 与单因子参考 + Rust calc_ic/calc_spanning_test < 1e-10 一致。"""
    import factorlib_core

    rng = np.random.default_rng(202606)
    n_f, n_t, n_n = 18, 28, 70
    dates = _make_dates(n_t, start_year=2023)
    symbols = _make_symbols(n_n)

    s0 = rng.normal(0.0, 1.0, size=(n_t, n_n))
    s1 = rng.normal(0.0, 1.0, size=(n_t, n_n))
    s2 = rng.normal(0.0, 1.0, size=(n_t, n_n))
    # 在最后 4 日注入严格共线风格列，验证批量 SVD 降级与单因子一致
    s2[-4:, :] = 2.5 * s0[-4:, :]
    styles = {"BETA": s0, "SIZE": s1, "MOM": s2}
    ind_mat = np.tile((np.arange(n_n) % 4 + 1).astype(np.float64), (n_t, 1))
    caps_mat = np.exp(rng.normal(20.0, 0.8, size=(n_t, n_n)))
    base_mask = np.ones((n_t, n_n), dtype=bool)
    base_mask[:, :3] = False

    # 构造 18 个因子: 12 个共享同掩码, 3 个不同掩码+重度并列, 1 个常量, 1 个全 NaN, 1 个样本不足
    cube = np.empty((n_f, n_t, n_n), dtype=np.float64)
    for fi in range(12):
        cube[fi] = (
            (0.4 * (fi - 5)) * s0 - 0.3 * s1 + 0.2 * s2 + rng.normal(0.0, 0.6, size=(n_t, n_n))
        )
        cube[fi, :, 65:] = np.nan  # 12 因子共享同一掩码组
    for fi in range(12, 15):
        cube[fi] = np.round(rng.uniform(-2.0, 2.0, size=(n_t, n_n)), 0)  # 高并列
        cube[fi, :, 3 : 3 + (fi - 10) * 4] = np.nan  # 各自不同掩码
    cube[15, :, :] = 4.2  # 零方差常量因子
    cube[16, :, :] = np.nan  # 全 NaN 因子
    cube[17, :, :] = np.nan
    cube[17, :, 5:15] = rng.normal(size=(n_t, 10))  # 有效样本 10 < min_obs=20 但 >= min_ic_names=5

    labels = {
        "y_1": rng.normal(0.0, 0.02, size=(n_t, n_n)),
        "y_5": rng.normal(0.0, 0.04, size=(n_t, n_n)),
        "y_idio_1": rng.normal(0.0, 0.015, size=(n_t, n_n)),
        "y_idio_5": rng.normal(0.0, 0.03, size=(n_t, n_n)),
    }
    labels["y_5"][rng.random((n_t, n_n)) < 0.08] = np.nan
    labels["y_idio_5"][rng.random((n_t, n_n)) < 0.10] = np.nan
    benches = [rng.normal(0.0, 1.0, size=(n_t, n_n)) for _ in range(3)]

    cfg = BarraXRayConfig(
        weight_scheme=weight_scheme,  # type: ignore[arg-type]
        min_obs=20,
        min_ic_names=5,
        min_valid_days=5,
        standardize_factor_cs=standardize_cs,
        date_chunk_size=10,
        horizons=(1, 5),
        max_lag=5,
        dev_end_date=dates[18],
        primary_horizon=5,
    )
    rep = run_barra_xray(
        cube,
        style_exposures=styles,
        industry=ind_mat,
        mkt_cap=caps_mat,
        base_mask=base_mask,
        labels=labels,
        benchmark_factors=benches,
        dates=dates,
        symbols=symbols,
        config=cfg,
    )

    # 同时验证仅实现 iter_factor_chunks（无 read_date_slice）的自定义 Anon400CubeLike 适配器一致性
    iter_dates = tuple(dates)
    iter_stocks = tuple(symbols)

    class _IterOnlyCube:
        @property
        def dates(self) -> tuple[str, ...]:
            return iter_dates

        @property
        def stocks(self) -> tuple[str, ...]:
            return iter_stocks

        @property
        def factor_names(self) -> tuple[str, ...]:
            return tuple(f"anon_{i:03d}" for i in range(n_f))

        @property
        def shape(self) -> tuple[int, int, int]:
            return (n_f, n_t, n_n)

        def iter_factor_chunks(self, chunk_size: int | None = None):
            step = max(1, int(chunk_size or 6))
            for s in range(0, n_f, step):
                yield s, min(s + step, n_f), cube[s : min(s + step, n_f)]

    rep_iter = run_barra_xray(
        _IterOnlyCube(),
        style_exposures=styles,
        industry=ind_mat,
        mkt_cap=caps_mat,
        base_mask=base_mask,
        labels=labels,
        benchmark_factors=benches,
        config=cfg,
    )

    style_cube = np.stack([s0, s1, s2], axis=-1)
    benches_f = [np.asfortranarray(b, dtype=np.float64) for b in benches]
    mask_f = np.asfortranarray(base_mask, dtype=bool)

    for fi in range(n_f):
        rec = rep.records[fi]
        rec_it = rep_iter.records[fi]
        assert rec.status == rec_it.status
        assert rec.failure_reasons == rec_it.failure_reasons
        assert rec.n_valid_reg_days == rec_it.n_valid_reg_days
        assert rec.n_rank_deficient_days == rec_it.n_rank_deficient_days
        if math.isfinite(rec.r2_full_mean):
            assert abs(rec.r2_full_mean - rec_it.r2_full_mean) < 1e-12

        # 逐日单因子参考对账
        f_mat = cube[fi]
        resid_mat = np.full((n_t, n_n), np.nan, dtype=np.float64)
        betas_ref: list[np.ndarray] = []
        r2s_ref: list[float] = []
        r2f_ref: list[float] = []
        n_valid_ref = 0
        n_rdef_ref = 0
        for t in range(n_t):
            r = solve_barra_cross_section(
                f_mat[t],
                style_cube[t],
                ind_mat[t],
                mkt_cap_row=caps_mat[t],
                base_mask_row=base_mask[t],
                weight_scheme=weight_scheme,  # type: ignore[arg-type]
                min_obs=20,
                standardize_factor_cs=standardize_cs,
            )
            if r.ok:
                n_valid_ref += 1
                if r.rank_deficient:
                    n_rdef_ref += 1
                betas_ref.append(r.beta_styles)
                r2s_ref.append(r.r2_style)
                r2f_ref.append(r.r2_full)
                resid_mat[t, r.valid_idx] = r.residuals

        assert rec.n_valid_reg_days == n_valid_ref
        assert rec.n_rank_deficient_days == n_rdef_ref
        if n_valid_ref > 0:
            beta_mean_ref = np.mean(betas_ref, axis=0)
            for si, sn in enumerate(("BETA", "SIZE", "MOM")):
                assert abs(rec.style_exposures[sn] - float(beta_mean_ref[si])) < 1e-10
            assert abs(rec.r2_style_mean - float(np.mean(r2s_ref))) < 1e-10
            assert abs(rec.r2_full_mean - float(np.mean(r2f_ref))) < 1e-10
            assert abs(rec.r2_full_median - float(np.median(r2f_ref))) < 1e-10
            assert rec.resid_ortho_max < 1e-10

        # 对账 Rust calc_ic (主残差 IC + 滞后 k=3 IC) 与 Rust calc_spanning_test (含 n_valid_reg==0 回退)
        ic_res_ref = np.asarray(
            factorlib_core.calc_ic(
                np.asfortranarray(resid_mat),
                np.asfortranarray(labels["y_5"]),
                mask_f,
                min_names=5,
                rank=True,
                horizon=5,
            )["daily_ic"],
            dtype=np.float64,
        )
        fin_ic = ic_res_ref[np.isfinite(ic_res_ref)]
        if fin_ic.size > 0:
            assert abs(rec.full_resid_ic_mean - float(np.mean(fin_ic))) < 1e-10
        else:
            assert not math.isfinite(rec.full_resid_ic_mean)

        lag3_ref = np.asarray(
            factorlib_core.calc_ic(
                np.asfortranarray(f_mat[: n_t - 3]),
                np.asfortranarray(labels["y_1"][3:]),
                np.asfortranarray(base_mask[: n_t - 3]),
                min_names=5,
                rank=True,
                horizon=1,
            )["daily_ic"],
            dtype=np.float64,
        )
        fin_l3 = lag3_ref[np.isfinite(lag3_ref)]
        if fin_l3.size > 0:
            assert abs(rec.lag_total_ic[3] - float(np.mean(fin_l3))) < 1e-10
        else:
            assert not math.isfinite(rec.lag_total_ic[3])

        sp_target = resid_mat if n_valid_ref > 0 else f_mat
        sp_ref = factorlib_core.calc_spanning_test(
            np.asfortranarray(sp_target),
            benches_f,
            np.asfortranarray(labels["y_idio_5"]),
            mask_f,
            min_names=5,
            horizon=5,
        )
        assert rec.spanning_valid_days == int(sp_ref["valid_days"])
        assert abs(rec.spanning_mean_ic - float(sp_ref["mean_ic"])) < 1e-10
        assert abs(rec.spanning_t_stat_adj - float(sp_ref["t_stat_adj"])) < 1e-10


def test_chunk_size_auto_clamp_real_dimensions_and_xray_decoder() -> None:
    """回归测试: 真实 (400, 1943, 5642) float32 维度及紧凑预算下 XRay/Decoder 自动夹紧分块上限。"""
    from factorlib.markets.stocks.anon400.cube import DEFAULT_MAX_CHUNK_BYTES
    from factorlib.markets.stocks.anon400.xray import _clamp_chunk_size

    # 1) 真实 anon400 立方体维度数值校验 (400, 1943, 5642) float32
    real_f, real_t, real_n = 400, 1943, 5642
    factor_slice_bytes = real_t * real_n * 4
    date_slice_bytes = real_f * real_n * 4
    assert factor_slice_bytes == 43_849_624
    assert _clamp_chunk_size(16, slice_bytes=factor_slice_bytes) == 12
    assert _clamp_chunk_size(32, slice_bytes=factor_slice_bytes) == 12
    assert _clamp_chunk_size(None, slice_bytes=factor_slice_bytes) == 12
    assert _clamp_chunk_size(8, slice_bytes=factor_slice_bytes) == 8
    assert _clamp_chunk_size(12, slice_bytes=factor_slice_bytes) * factor_slice_bytes <= (
        DEFAULT_MAX_CHUNK_BYTES
    )
    assert _clamp_chunk_size(128, slice_bytes=date_slice_bytes) == 59
    assert _clamp_chunk_size(None, slice_bytes=date_slice_bytes) == 59
    assert _clamp_chunk_size(32, slice_bytes=date_slice_bytes) == 32

    # 2) run_barra_xray: iter_factor_chunks 回退路径 & read_date_slice 快路径均严格遵守 max_chunk_bytes
    rng = np.random.default_rng(77)
    n_f, n_t, n_n = 10, 18, 24
    dates = _make_dates(n_t)
    symbols = [f"{i + 1:06d}" for i in range(n_n)]
    arr = rng.normal(size=(n_f, n_t, n_n)).astype(np.float32)
    styles = {"BETA": rng.normal(size=(n_t, n_n)), "SIZE": rng.normal(size=(n_t, n_n))}
    ind_mat = np.tile((np.arange(n_n) % 3 + 1).astype(np.float64), (n_t, 1))
    labels = {"y_1": rng.normal(0.0, 0.02, size=(n_t, n_n))}

    # 紧凑预算: 仅允许 <= 2 个 factor 切片或 <= 3 个 date 切片
    tight_factor_budget = 2 * n_t * n_n * 4
    tight_date_budget = 3 * n_f * n_n * 4
    seen_factor_chunks: list[int] = []
    seen_date_spans: list[int] = []

    class _StrictIterCube:
        @property
        def dates(self) -> tuple[str, ...]:
            return tuple(dates)

        @property
        def stocks(self) -> tuple[str, ...]:
            return tuple(symbols)

        @property
        def factor_names(self) -> tuple[str, ...]:
            return tuple(f"anon_{i:03d}" for i in range(n_f))

        @property
        def shape(self) -> tuple[int, int, int]:
            return (n_f, n_t, n_n)

        def iter_factor_chunks(self, chunk_size: int | None = None):
            assert chunk_size is not None
            if chunk_size * n_t * n_n * 4 > tight_factor_budget:
                raise ValueError(f"factor chunk_size={chunk_size} exceeded budget")
            seen_factor_chunks.append(chunk_size)
            for s in range(0, n_f, chunk_size):
                yield s, min(s + chunk_size, n_f), arr[s : min(s + chunk_size, n_f)]

    class _StrictDateCube(_StrictIterCube):
        def read_date_slice(self, start: int, stop: int) -> np.ndarray:
            seen_date_spans.append(stop - start)
            if (stop - start) * n_f * n_n * 4 > tight_date_budget:
                raise ValueError(f"date slice span={stop - start} exceeded budget")
            return arr[:, start:stop, :]

    cfg_x = BarraXRayConfig(
        weight_scheme="equal",
        min_obs=8,
        min_ic_names=5,
        min_valid_days=5,
        factor_chunk_size=16,
        date_chunk_size=128,
        horizons=(1,),
        max_lag=2,
        primary_horizon=1,
    )
    run_barra_xray(
        _StrictIterCube(),
        style_exposures=styles,
        industry=ind_mat,
        labels=labels,
        config=cfg_x,
        max_chunk_bytes=tight_factor_budget,
    )
    assert seen_factor_chunks
    assert all(c <= 2 for c in seen_factor_chunks)

    seen_factor_chunks.clear()
    run_barra_xray(
        _StrictDateCube(),
        style_exposures=styles,
        industry=ind_mat,
        labels=labels,
        config=cfg_x,
        max_chunk_bytes=tight_date_budget,
    )
    assert seen_factor_chunks == []  # 优先走 read_date_slice 快路径
    assert seen_date_spans
    assert all(span <= 3 for span in seen_date_spans)

    # 3) run_whitebox_decoder: iter_factor_chunks 回退路径 & read_date_slice 快路径均严格遵守 max_chunk_bytes
    panel = _make_synthetic_pure_rq_panel(n_days=n_t, n_syms=n_n, seed=19)
    panel_dates = tuple(str(d)[:10] for d in panel.dates)
    panel_syms = tuple(panel.symbols)

    class _StrictDecodeIterCube:
        @property
        def dates(self) -> tuple[str, ...]:
            return panel_dates

        @property
        def stocks(self) -> tuple[str, ...]:
            return panel_syms

        @property
        def factor_names(self) -> tuple[str, ...]:
            return tuple(f"anon_{i:03d}" for i in range(n_f))

        @property
        def shape(self) -> tuple[int, int, int]:
            return (n_f, n_t, n_n)

        def iter_factor_chunks(self, chunk_size: int | None = None):
            assert chunk_size is not None
            if chunk_size * n_t * n_n * 4 > tight_factor_budget:
                raise ValueError(f"decoder factor chunk_size={chunk_size} exceeded budget")
            seen_factor_chunks.append(chunk_size)
            for s in range(0, n_f, chunk_size):
                yield s, min(s + chunk_size, n_f), arr[s : min(s + chunk_size, n_f)]

    class _StrictDecodeDateCube(_StrictDecodeIterCube):
        def read_date_slice(self, start: int, stop: int) -> np.ndarray:
            seen_date_spans.append(stop - start)
            if (stop - start) * n_f * n_n * 4 > tight_date_budget:
                raise ValueError(f"decoder date slice span={stop - start} exceeded budget")
            return arr[:, start:stop, :]

    mini_dict = build_whitebox_dictionary(allowed_fields=["close_hfq", "volume"], min_candidates=4)
    dec_cfg = DecoderConfig(
        min_names=5,
        min_valid_days=5,
        date_chunk_size=128,
        candidate_batch_size=8,
        factor_chunk_size=32,
    )
    seen_factor_chunks.clear()
    run_whitebox_decoder(
        _StrictDecodeIterCube(),
        panel,
        dictionary=mini_dict,
        config=dec_cfg,
        max_chunk_bytes=tight_factor_budget,
    )
    assert seen_factor_chunks
    assert all(c <= 2 for c in seen_factor_chunks)

    seen_factor_chunks.clear()
    seen_date_spans.clear()
    run_whitebox_decoder(
        _StrictDecodeDateCube(),
        panel,
        dictionary=mini_dict,
        config=dec_cfg,
        max_chunk_bytes=tight_date_budget,
    )
    assert seen_factor_chunks == []
    assert seen_date_spans
    assert all(span <= 3 for span in seen_date_spans)


def test_load_pure_rq_panel_load_labels_and_blocks_barra_risk_view(tmp_path: Path) -> None:
    """回归: load_pure_rq_panel 支持 load_labels=True 且严格保持 attach_risk_view=False。"""
    from datetime import date

    from factorlib.markets.stocks.config import StockDataConfig
    from factorlib.markets.stocks.panel_loader import benchmark_metadata, write_stock_panel

    n_days, n_syms = 12, 8
    panel = _make_synthetic_pure_rq_panel(n_days=n_days, n_syms=n_syms, seed=707)
    dates_list = [str(d)[:10] for d in panel.dates]
    t_dates = np.repeat(np.array(dates_list, dtype=object), n_syms)
    syms = np.tile(np.array(panel.symbols, dtype=object), n_days)

    rq_dir = tmp_path / "data" / "derived" / "stocks" / "rq"
    barra_dir = tmp_path / "data" / "derived" / "stocks" / "barra"
    rq_dir.mkdir(parents=True)
    barra_dir.mkdir(parents=True)

    # 写入纯 rq 面板 (含 y_1, y_2, y_5, y_10, y_20, r_exec_next)
    rq_cols: dict[str, object] = {
        "trading_date": t_dates,
        "symbol": syms,
        "in_universe": panel.mask.reshape(-1, order="C"),
    }
    for fname, mat in panel.fields.items():
        rq_cols[fname] = mat.reshape(-1, order="C")
    rng = np.random.default_rng(708)
    rq_y1 = rng.normal(0.0, 0.01, size=(n_days, n_syms))
    rq_y5 = rng.normal(0.0, 0.02, size=(n_days, n_syms))
    rq_lbl_cols: dict[str, object] = {
        "trading_date": t_dates,
        "symbol": syms,
        "y_1": rq_y1.reshape(-1, order="C"),
        "y_2": rng.normal(0.0, 0.015, size=n_days * n_syms),
        "y_5": rq_y5.reshape(-1, order="C"),
        "y_10": rng.normal(0.0, 0.03, size=n_days * n_syms),
        "y_20": rng.normal(0.0, 0.04, size=n_days * n_syms),
        "r_exec_next": rq_y1.reshape(-1, order="C"),
    }
    rq_cfg = StockDataConfig(
        raw_dir=tmp_path / "raw_rq",
        derived_dir=rq_dir.parent,
        panel_version="rq",
        start_date=date.fromisoformat(dates_list[0]),
        end_date=date.fromisoformat(dates_list[-1]),
    )
    rq_fields_doc = {
        "market": "stocks",
        "panel_version": "rq",
        "fields": [{"name": k, "role": "dsl"} for k in panel.fields],
    }
    rq_meta = {
        **benchmark_metadata(rq_cfg.benchmark_id, rq_cfg.exec_price_mode),
        "market": "stocks",
        "dataset_id": "rq",
        "source": "ricequant",
        "panel_version": "rq",
        "capabilities": {"has_barra_exposures": False},
    }
    write_stock_panel(
        rq_dir, rq_cfg, pl.DataFrame(rq_cols), pl.DataFrame(rq_lbl_cols), rq_fields_doc, rq_meta
    )

    # 写入同级 barra 面板（用于验证 attach_risk_view=False 绝不挂载 barra 字段或 y_idio_*）
    barra_cols: dict[str, object] = {
        "trading_date": t_dates,
        "symbol": syms,
        "in_universe": panel.mask.reshape(-1, order="C"),
        "vwap_open_30m_adj": panel.fields["open_adj"].reshape(-1, order="C"),
        "barra_beta": rng.normal(0.0, 1.0, size=n_days * n_syms),
        "mkt_cap": panel.fields["mkt_cap"].reshape(-1, order="C"),
    }
    barra_lbl_cols: dict[str, object] = {
        "trading_date": t_dates,
        "symbol": syms,
        "y_1": np.full(n_days * n_syms, 99.0),
        "y_2": np.full(n_days * n_syms, 99.0),
        "y_5": np.full(n_days * n_syms, 99.0),
        "y_10": np.full(n_days * n_syms, 99.0),
        "y_20": np.full(n_days * n_syms, 99.0),
        "r_exec_next": np.full(n_days * n_syms, 99.0),
        "y_idio_1": np.full(n_days * n_syms, -99.0),
        "y_idio_2": np.full(n_days * n_syms, -99.0),
        "y_idio_5": np.full(n_days * n_syms, -99.0),
        "y_idio_10": np.full(n_days * n_syms, -99.0),
        "y_idio_20": np.full(n_days * n_syms, -99.0),
    }
    barra_cfg = StockDataConfig(
        raw_dir=tmp_path / "raw_barra",
        derived_dir=barra_dir.parent,
        panel_version="barra",
        source="barra",
        exec_price_mode="vwap_open_30m_adj",
        include_idiosyncratic_labels=True,
        start_date=date.fromisoformat(dates_list[0]),
        end_date=date.fromisoformat(dates_list[-1]),
    )
    barra_fields_doc = {
        "market": "stocks",
        "panel_version": "barra",
        "fields": [
            {"name": k, "role": "dsl"} for k in ("vwap_open_30m_adj", "barra_beta", "mkt_cap")
        ],
    }
    barra_meta = {
        **benchmark_metadata(barra_cfg.benchmark_id, "vwap_open_30m"),
        "market": "stocks",
        "dataset_id": "barra",
        "source": "barra",
        "panel_version": "barra",
    }
    write_stock_panel(
        barra_dir,
        barra_cfg,
        pl.DataFrame(barra_cols),
        pl.DataFrame(barra_lbl_cols),
        barra_fields_doc,
        barra_meta,
    )

    # 1) 默认 load_labels=False：不加载标签且不挂载 Barra 字段
    p_no_lbl = load_pure_rq_panel(root=tmp_path, panel_dir=rq_dir)
    assert p_no_lbl.labels == {}
    assert_pure_rq_fields(list(p_no_lbl.fields.keys()))
    assert "barra_beta" not in p_no_lbl.fields
    assert p_no_lbl.meta.get("capabilities", {}).get("has_barra_exposures") is False

    # 2) load_labels=True：仅加载纯 rq 标签，严禁同级 barra 的字段或 y_idio_* 污染
    p_with_lbl = load_pure_rq_panel(root=tmp_path, panel_dir=rq_dir, load_labels=True)
    assert_pure_rq_fields(list(p_with_lbl.fields.keys()))
    assert "barra_beta" not in p_with_lbl.fields
    assert p_with_lbl.meta.get("capabilities", {}).get("has_barra_exposures") is False
    assert {"y_1", "y_5", "r_exec_next"}.issubset(p_with_lbl.labels.keys())
    assert not any(k.startswith("y_idio_") for k in p_with_lbl.labels)
    assert np.allclose(p_with_lbl.labels["y_1"], rq_y1, equal_nan=True)
    assert np.allclose(p_with_lbl.labels["y_5"], rq_y5, equal_nan=True)
    assert p_with_lbl.meta.get("labels_clock") == "open_adj"
