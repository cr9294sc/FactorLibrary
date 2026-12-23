//! 基于 `proptest` 的 68 算子数值对账、DSL 类型安全与代数规范化性质测试。
//!
//! 严格对应白皮书 P2 验收标准与 16.2 节要求：
//! - 随机生成包含正负无穷、大数、并列值、高密度 `NaN` 的 $T \times N$ 矩阵；
//! - 对全部时序滚动增量算法（双栈 Welford、双端单调队列、二分有序窗）与朴素窗口切片重算逐元素比对，
//!   断言误差 $< 10^{-9}$；
//! - 校验 7.2 节表格中全部 10 项非法签名阻断示例与 `y_*` 未来函数标签阻断；
//! - 校验 7.3 节交换律、幂等性、单调不变性与退化树阻断。

use factorlib_core::expr::cache::SubExprCache;
use factorlib_core::expr::canon::canonicalize;
use factorlib_core::expr::eval::{eval_batch_str, eval_expr_str};
use factorlib_core::expr::parser::parse_expr;
use factorlib_core::expr::typecheck::typecheck_factor_expr;
use factorlib_core::metrics::quantile::{
    calc_daily_quantile_returns, calc_quantile_metrics, calc_top_quantile_turnover,
    extract_daily_top_indices,
};
use factorlib_core::nan::{clean_f64, STD_EPS, VAR_EPS};
use factorlib_core::ops::{cs, elem, list_all_operators, postprocess, ts, REGISTERED_OP_COUNT};
use factorlib_core::panel::{alloc_nan_matrix, into_fortran_f64, Panel};
use ndarray::{Array2, ShapeBuilder};
use proptest::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

fn assert_matrices_close(actual: &Array2<f64>, expected: &Array2<f64>, tol: f64, ctx: &str) {
    assert_eq!(actual.dim(), expected.dim(), "{ctx}: 矩阵维度不一致");
    let (t, n) = actual.dim();
    for r in 0..t {
        for c in 0..n {
            let a = actual[[r, c]];
            let e = expected[[r, c]];
            if a.is_nan() && e.is_nan() {
                continue;
            }
            assert!(
                a.is_finite() && e.is_finite(),
                "{ctx} at ({r}, {c}): NaN 不一致 actual={a}, expected={e}"
            );
            let diff = (a - e).abs();
            let scale = 1.0_f64.max(a.abs()).max(e.abs());
            assert!(
                diff <= tol * scale,
                "{ctx} at ({r}, {c}): 误差超标 actual={a}, expected={e}, diff={diff}, scale={scale}"
            );
        }
    }
}

/// 生成包含有限值、并列值、高密度 NaN 及 ±Inf 的随机测试元素策略。
fn noisy_f64_strategy() -> impl Strategy<Value = f64> {
    prop_oneof![
        6 => -1e5_f64..1e5_f64,
        2 => prop::sample::select(vec![-10.0, -1.0, 0.0, 0.5, 1.0, 1.0, 2.0, 10.0]),
        2 => Just(f64::NAN),
        1 => prop::sample::select(vec![f64::INFINITY, f64::NEG_INFINITY]),
    ]
}

proptest! {
    #[test]
    fn quantile_members_ignore_missing_returns(
        data in prop::collection::vec((noisy_f64_strategy(), noisy_f64_strategy(), any::<bool>()), 1..80),
        groups in 2usize..9,
        min_names in 1usize..12,
        sign in prop::sample::select(vec![-1, 1]),
    ) {
        let factor: Vec<_> = data.iter().map(|d| d.0).collect();
        let returns: Vec<_> = data.iter().map(|d| d.1).collect();
        let mask: Vec<_> = data.iter().map(|d| d.2).collect();
        let daily = |r: &[f64]| calc_daily_quantile_returns(&factor, r, &mask, groups, min_names, sign);
        let (means, ls, top) = daily(&returns);
        let (empty, empty_ls, empty_top) = daily(&vec![f64::NAN; data.len()]);
        prop_assert_eq!(&top, &empty_top);
        prop_assert_eq!(&top, &extract_daily_top_indices(&factor, &mask, groups, min_names, sign));
        prop_assert!(empty_ls.is_nan() && empty.iter().all(|v| v.is_nan()));

        let mut members: Vec<_> = (0..data.len()).filter(|&i| mask[i] && factor[i].is_finite()).collect();
        members.sort_by(|&a, &b| factor[a].partial_cmp(&factor[b]).unwrap().then(a.cmp(&b)));
        if members.len() < min_names.max(groups) {
            prop_assert!(top.is_empty() && ls.is_nan() && means.iter().all(|v| v.is_nan()));
            return Ok(());
        }

        // 非负分位边界以整数运算实现四舍五入，独立核对浮点 round。
        let split = |q: usize| (2 * q * members.len() + groups) / (2 * groups);
        let mut expected = vec![f64::NAN; groups];
        let long = if sign > 0 { groups - 1 } else { 0 };
        for q in 0..groups {
            let group = &members[split(q)..split(q + 1)];
            if q == long {
                let mut ordered = group.to_vec();
                ordered.sort_unstable();
                prop_assert_eq!(&top, &ordered);
            }
            let observed: Vec<_> = group.iter().map(|&i| returns[i]).filter(|x| x.is_finite()).collect();
            if observed.is_empty() {
                prop_assert!(means[q].is_nan());
            } else {
                expected[q] = observed.iter().sum::<f64>() / observed.len() as f64;
                prop_assert!((means[q] - expected[q]).abs() < 1e-9);
            }
        }
        let spread = expected[long] - expected[groups - 1 - long];
        prop_assert!((ls.is_nan() && spread.is_nan()) || (ls - spread).abs() < 1e-9);
    }
}

#[test]
fn quantile_turnover_uses_signal_dates_even_without_observed_spreads() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    let factor = ndarray::array![[0., -0., 0., -0., inf, -inf], [3., 2., 1., 0., inf, -inf]];
    let mask = Array2::from_elem(factor.dim(), true);
    let returns = ndarray::array![[1., nan, nan, inf, 8., 8.], [nan, -inf, 3., 5., 8., 8.]];
    let metrics = calc_quantile_metrics(&factor, &returns, &mask, 2, 4, 1);
    assert_eq!(metrics.group_returns[0], 2.5);
    assert!(metrics.group_returns[1].is_nan());
    assert!(metrics.group_annual_returns[1].is_nan() && metrics.monotonicity.is_nan());
    assert_eq!(metrics.valid_days, 0);
    assert!(metrics.ls_daily_returns.iter().all(|v| v.is_nan()));
    let turnover = calc_top_quantile_turnover(&factor, &mask, 2, 4, 1);
    assert_eq!(metrics.top_turnover_valid_days, 1);
    assert_eq!(metrics.mean_top_turnover, 1.0);
    assert_eq!(metrics.top_turnover_series[1], turnover.daily_turnover[1]);
}

fn matrix_strategy(t: usize, n: usize) -> impl Strategy<Value = Array2<f64>> {
    proptest::collection::vec(noisy_f64_strategy(), t * n).prop_map(move |v| {
        let mut arr = Array2::<f64>::zeros((t, n).f());
        for c in 0..n {
            for r in 0..t {
                arr[[r, c]] = v[c * t + r];
            }
        }
        arr
    })
}

/// 朴素切片参考实现：用于验证双栈 Welford 与单调队列增量算法。
#[allow(clippy::type_complexity)]
fn ref_ts_mean_std_var_sum_zscore(
    x: &Array2<f64>,
    d: usize,
) -> (
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
) {
    let (t, n) = x.dim();
    let mut sum_out = alloc_nan_matrix(t, n);
    let mut mean_out = alloc_nan_matrix(t, n);
    let mut var_out = alloc_nan_matrix(t, n);
    let mut std_out = alloc_nan_matrix(t, n);
    let mut z_out = alloc_nan_matrix(t, n);

    if d == 0 || d > t {
        return (sum_out, mean_out, var_out, std_out, z_out);
    }

    for col in 0..n {
        for row in (d - 1)..t {
            let win_start = row + 1 - d;
            let mut valid = Vec::with_capacity(d);
            for s in win_start..=row {
                let v = x[[s, col]];
                if v.is_finite() {
                    valid.push(v);
                }
            }
            let k = valid.len();
            if k >= 1 {
                let sum: f64 = valid.iter().sum();
                let mean = sum / (k as f64);
                sum_out[[row, col]] = clean_f64(sum);
                mean_out[[row, col]] = clean_f64(mean);
                if k >= 2 && d >= 2 {
                    let m2: f64 = valid.iter().map(|&v| (v - mean) * (v - mean)).sum();
                    let scale = 1.0_f64.max(mean.abs());
                    let m2_c = if m2 <= VAR_EPS * (k as f64) * scale * scale {
                        0.0
                    } else {
                        m2
                    };
                    let var = clean_f64(m2_c / ((k - 1) as f64));
                    var_out[[row, col]] = var;
                    if var.is_finite() {
                        let std = var.sqrt();
                        std_out[[row, col]] = std;
                        let cur = x[[row, col]];
                        if cur.is_finite() && std > STD_EPS * scale {
                            z_out[[row, col]] = clean_f64((cur - mean) / std);
                        }
                    }
                }
            }
        }
    }
    (sum_out, mean_out, var_out, std_out, z_out)
}

#[allow(clippy::type_complexity)]
fn ref_ts_extrema_and_rank(
    x: &Array2<f64>,
    d: usize,
) -> (
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
    Array2<f64>,
) {
    let (t, n) = x.dim();
    let mut min_out = alloc_nan_matrix(t, n);
    let mut max_out = alloc_nan_matrix(t, n);
    let mut argmin_out = alloc_nan_matrix(t, n);
    let mut argmax_out = alloc_nan_matrix(t, n);
    let mut rank_out = alloc_nan_matrix(t, n);

    if d == 0 || d > t {
        return (min_out, max_out, argmin_out, argmax_out, rank_out);
    }

    for col in 0..n {
        for row in (d - 1)..t {
            let win_start = row + 1 - d;
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            let mut min_pos = None;
            let mut max_pos = None;
            let mut valid = Vec::with_capacity(d);

            for (offset, s) in (win_start..=row).enumerate() {
                let v = x[[s, col]];
                if v.is_finite() {
                    valid.push(v);
                    if v < min_v {
                        min_v = v;
                        min_pos = Some(offset);
                    }
                    if v > max_v {
                        max_v = v;
                        max_pos = Some(offset);
                    }
                }
            }
            if let Some(p) = min_pos {
                min_out[[row, col]] = min_v;
                argmin_out[[row, col]] = p as f64;
            }
            if let Some(p) = max_pos {
                max_out[[row, col]] = max_v;
                argmax_out[[row, col]] = p as f64;
            }
            let cur = x[[row, col]];
            if cur.is_finite() {
                let k = valid.len();
                if k == 1 {
                    rank_out[[row, col]] = 0.5;
                } else if k >= 2 {
                    let c_less = valid.iter().filter(|&&v| v < cur).count() as f64;
                    let c_eq = valid.iter().filter(|&&v| v == cur).count() as f64;
                    rank_out[[row, col]] = (c_less + 0.5 * (c_eq - 1.0)) / ((k - 1) as f64);
                }
            }
        }
    }
    (min_out, max_out, argmin_out, argmax_out, rank_out)
}

fn ref_ts_bivariate(
    x: &Array2<f64>,
    y: &Array2<f64>,
    d: usize,
) -> (Array2<f64>, Array2<f64>, Array2<f64>, Array2<f64>) {
    let (t, n) = x.dim();
    let mut cov_out = alloc_nan_matrix(t, n);
    let mut corr_out = alloc_nan_matrix(t, n);
    let mut beta_out = alloc_nan_matrix(t, n);
    let mut resid_out = alloc_nan_matrix(t, n);

    if d < 2 || d > t {
        return (cov_out, corr_out, beta_out, resid_out);
    }

    for col in 0..n {
        for row in (d - 1)..t {
            let win_start = row + 1 - d;
            let mut pairs = Vec::with_capacity(d);
            for s in win_start..=row {
                let vx = x[[s, col]];
                let vy = y[[s, col]];
                if vx.is_finite() && vy.is_finite() {
                    pairs.push((vx, vy));
                }
            }
            let k = pairs.len();
            if k >= 2 {
                let kf = k as f64;
                let mx: f64 = pairs.iter().map(|p| p.0).sum::<f64>() / kf;
                let my: f64 = pairs.iter().map(|p| p.1).sum::<f64>() / kf;
                let mut m2_x = 0.0;
                let mut m2_y = 0.0;
                let mut c_xy = 0.0;
                for &(vx, vy) in &pairs {
                    let dx = vx - mx;
                    let dy = vy - my;
                    m2_x += dx * dx;
                    m2_y += dy * dy;
                    c_xy += dx * dy;
                }
                if c_xy.is_finite() {
                    cov_out[[row, col]] = clean_f64(c_xy / ((k - 1) as f64));
                }
                let sx = 1.0_f64.max(mx.abs());
                let sy = 1.0_f64.max(my.abs());
                if m2_y.is_finite() && c_xy.is_finite() && m2_y > VAR_EPS * kf * sy * sy {
                    let beta = clean_f64(c_xy / m2_y);
                    beta_out[[row, col]] = beta;
                    let cur_x = x[[row, col]];
                    let cur_y = y[[row, col]];
                    if cur_x.is_finite() && cur_y.is_finite() {
                        resid_out[[row, col]] =
                            clean_f64((cur_x - mx) - (c_xy / m2_y) * (cur_y - my));
                    }
                    if m2_x.is_finite() && m2_x > VAR_EPS * kf * sx * sx {
                        let denom = (m2_x * m2_y).sqrt();
                        if denom > 0.0 && denom.is_finite() {
                            corr_out[[row, col]] = clean_f64((c_xy / denom).clamp(-1.0, 1.0));
                        }
                    }
                }
            }
        }
    }
    (cov_out, corr_out, beta_out, resid_out)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn prop_ts_welford_and_monotonic_queue(
        x in matrix_strategy(35, 6),
        d in 1usize..15usize,
    ) {
        let (exp_sum, exp_mean, exp_var, exp_std, exp_z) = ref_ts_mean_std_var_sum_zscore(&x, d);
        assert_matrices_close(&ts::op_ts_sum(&x, d), &exp_sum, 1e-9, "ts_sum");
        assert_matrices_close(&ts::op_ts_mean(&x, d), &exp_mean, 1e-9, "ts_mean");
        assert_matrices_close(&ts::op_ts_var(&x, d), &exp_var, 1e-9, "ts_var");
        assert_matrices_close(&ts::op_ts_std(&x, d), &exp_std, 1e-9, "ts_std");
        assert_matrices_close(&ts::op_ts_zscore(&x, d), &exp_z, 1e-9, "ts_zscore");

        let (exp_min, exp_max, exp_argmin, exp_argmax, exp_rank) = ref_ts_extrema_and_rank(&x, d);
        assert_matrices_close(&ts::op_ts_min(&x, d), &exp_min, 1e-12, "ts_min");
        assert_matrices_close(&ts::op_ts_max(&x, d), &exp_max, 1e-12, "ts_max");
        assert_matrices_close(&ts::op_ts_argmin(&x, d), &exp_argmin, 1e-12, "ts_argmin");
        assert_matrices_close(&ts::op_ts_argmax(&x, d), &exp_argmax, 1e-12, "ts_argmax");
        assert_matrices_close(&ts::op_ts_rank(&x, d), &exp_rank, 1e-12, "ts_rank");
    }

    #[test]
    fn prop_ts_bivariate_welford(
        x in matrix_strategy(30, 5),
        y in matrix_strategy(30, 5),
        d in 2usize..12usize,
    ) {
        let (exp_cov, exp_corr, exp_beta, exp_resid) = ref_ts_bivariate(&x, &y, d);
        assert_matrices_close(&ts::op_ts_cov(&x, &y, d), &exp_cov, 1e-9, "ts_cov");
        assert_matrices_close(&ts::op_ts_corr(&x, &y, d), &exp_corr, 1e-9, "ts_corr");
        assert_matrices_close(&ts::op_ts_beta(&x, &y, d), &exp_beta, 1e-9, "ts_beta");
        assert_matrices_close(&ts::op_ts_resid(&x, &y, d), &exp_resid, 1e-9, "ts_resid");
    }

    #[test]
    fn prop_elem_and_cs_identities(
        x in matrix_strategy(20, 8),
        y in matrix_strategy(20, 8),
    ) {
        // add 交换律
        assert_matrices_close(&elem::op_add(&x, &y), &elem::op_add(&y, &x), 1e-12, "add commutative");
        // mul 交换律
        assert_matrices_close(&elem::op_mul(&x, &y), &elem::op_mul(&y, &x), 1e-12, "mul commutative");
        // max2 & min2 交换律
        assert_matrices_close(&elem::op_max2(&x, &y), &elem::op_max2(&y, &x), 1e-12, "max2 commutative");
        assert_matrices_close(&elem::op_min2(&x, &y), &elem::op_min2(&y, &x), 1e-12, "min2 commutative");
        // neg(neg(x)) == clean(x)
        let clean_x = into_fortran_f64(&x);
        assert_matrices_close(&elem::op_neg(&elem::op_neg(&x)), &clean_x, 1e-12, "neg(neg(x))");
        // abs(neg(x)) == abs(x)
        assert_matrices_close(&elem::op_abs(&elem::op_neg(&x)), &elem::op_abs(&x), 1e-12, "abs(neg(x))");
        // cs_rank 幂等性: cs_rank(cs_rank(x)) == cs_rank(x)
        let r1 = cs::op_cs_rank(&x);
        let r2 = cs::op_cs_rank(&r1);
        assert_matrices_close(&r1, &r2, 1e-12, "cs_rank idempotency");
        // cs_rank 保序性: cs_rank(slog(x)) == cs_rank(x)
        let r_slog = cs::op_cs_rank(&elem::op_slog(&x));
        assert_matrices_close(&r1, &r_slog, 1e-12, "cs_rank(slog(x))");
        // cs_demean 幂等性
        let d1 = cs::op_cs_demean(&x);
        let d2 = cs::op_cs_demean(&d1);
        assert_matrices_close(&d1, &d2, 1e-9, "cs_demean idempotency");
    }

    #[test]
    fn prop_postprocess_operators_invariants(
        x in matrix_strategy(20, 8),
        y in matrix_strategy(20, 8),
        d in 1usize..8usize,
    ) {
        // zScore (ddof=0) 幂等性
        let z1 = postprocess::pp_zscore(&x);
        let z2 = postprocess::pp_zscore(&z1);
        assert_matrices_close(&z1, &z2, 1e-9, "pp_zscore idempotency");

        // rank 范围在 (0, 1] 且不含 Inf
        let r1 = postprocess::pp_rank(&x);
        for &v in r1.iter() {
            if !v.is_nan() {
                prop_assert!(v > 0.0 && v <= 1.0);
            }
        }

        // MAD & winsor 稳定性 (无 panic、无 Inf)
        let m1 = postprocess::pp_mad(&x, 3.0);
        let w1 = postprocess::pp_winsor(&x, 0.1);
        for &v in m1.iter().chain(w1.iter()) {
            prop_assert!(!v.is_infinite());
        }

        // indNeut 幂等性 (使用正整数行业编码)
        let grp = elem::op_add(&elem::op_abs(&y), &Array2::from_elem(y.dim(), 1.0));
        let in1 = postprocess::pp_ind_neut(&x, &grp);
        let in2 = postprocess::pp_ind_neut(&in1, &grp);
        assert_matrices_close(&in1, &in2, 1e-9, "pp_ind_neut idempotency");

        // decay & emadecay 稳定性
        let dec = postprocess::pp_decay(&x, d);
        let ema = postprocess::pp_emadecay(&x, d);
        for &v in dec.iter().chain(ema.iter()) {
            prop_assert!(!v.is_infinite());
        }
    }
}

#[test]
fn test_all_factorlab_operators_registered() {
    // 严格对齐 `docs/factorlab_mcp_catalog.md` 第四章的 106 个 1d 表达式算子
    let ops = list_all_operators();
    assert_eq!(
        ops.len(),
        REGISTERED_OP_COUNT,
        "注册算子总数必须与 REGISTERED_OP_COUNT 一致"
    );
    assert!(
        ops.len() >= 106,
        "注册算子数 ({}) 必须完整覆盖 FactorLab MCP 目录的 106 个算子",
        ops.len()
    );
    let names: std::collections::HashSet<&str> = ops.iter().map(|o| o.name).collect();
    assert_eq!(names.len(), ops.len(), "算子名称必须全局唯一");

    // FactorLab MCP 目录第四章全量算子名（含别名解析目标名）必须全部可被 from_name 解析
    const FACTORLAB_1D_OPS: &[&str] = &[
        // 4.1 逐元素运算
        "add",
        "div",
        "max2",
        "min2",
        "mul",
        "spow",
        "sub",
        // 4.2 条件与比较
        "where",
        // 4.3 数学变换
        "abs",
        "ceil",
        "clip",
        "exp",
        "slog",
        "perc_long",
        "round",
        "cs_scale",
        "sign",
        "sign_power",
        "ssqrt",
        "unique_count",
        // 4.4 缺失值与极值处理
        "fillna",
        "is_inf",
        "is_nan",
        "purify",
        "zero_to_nan",
        // 4.5 截面运算
        "cs_argmax",
        "cs_argmin",
        "cs_beta",
        "cs_corr",
        "cs_cov",
        "cs_dense_pct_rank",
        "cs_dense_rank",
        "cs_group",
        "cs_kurt",
        "cs_mad",
        "cs_max",
        "cs_mean",
        "cs_median",
        "cs_min",
        "cs_multi_beta",
        "cs_multi_resi",
        "cs_multi_wls_beta",
        "cs_multi_wls_resi",
        "cs_nonan_num",
        "cs_pct_rank",
        "cs_quantile",
        "cs_rank",
        "cs_skew",
        "cs_std",
        "cs_sum",
        "cs_var",
        "cs_zscore",
        // 4.6 时序位移与差分
        "delta",
        "pct_change",
        "ts_roll",
        "delay",
        // 4.7 时序窗口滚动
        "ts_mean",
        "dense_rank_ts",
        "ts_decay_linear",
        "pct_dense_rank_ts",
        "pct_rank_ts",
        "rank_ts",
        "ts_argmax",
        "ts_argmin",
        "ts_beta",
        "ts_corr",
        "ts_cov",
        "ts_cumprod",
        "ts_cumsum",
        "ts_dense_rank",
        "ts_dw",
        "ts_ema",
        "ts_ffill",
        "ts_group",
        "ts_kurt",
        "ts_mad",
        "ts_max",
        "ts_median",
        "ts_min",
        "ts_multi_beta",
        "ts_multi_resi",
        "ts_multi_wls_beta",
        "ts_multi_wls_resi",
        "ts_nonan_num",
        "ts_pct_dense_rank",
        "ts_pct_rank",
        "ts_prod",
        "ts_quantile",
        "ts_rank",
        "ts_skew",
        "ts_std",
        "ts_sum",
        "ts_var",
        // 4.8 因子复合处理（表达式形态）
        "barra5_zScore",
        "MAD",
        "winsor",
        "cs_neutralize",
        "group_demean",
    ];
    for name in FACTORLAB_1D_OPS {
        assert!(names.contains(name), "缺少 FactorLab MCP 算子: {name}");
    }
}

#[test]
fn test_typechecker_blocks_all_whitepaper_illegal_examples() {
    let fields: HashSet<String> = ["open", "high", "low", "close", "volume", "sector_id"]
        .into_iter()
        .map(String::from)
        .collect();
    let labels: HashSet<String> = ["y_1", "y_5", "custom_label"]
        .into_iter()
        .map(String::from)
        .collect();

    // 白皮书 7.2 节表格中的全部 10 个非法用法示例 + 未来函数标签访问测试
    let illegal_cases = [
        "abs(20)",
        "add(close, 10)",
        "spow(close, open)",
        "where(close, open, high)",
        "delay(close, open)",
        "ts_mean(20, close)",
        "ts_rank(close, -5)",
        "ts_corr(close, 20, volume)",
        "cs_rank(20)",
        "cs_neutralize(close, 10)",
        "gt(close, open)", // 根节点为 BoolCond 而非 Series
        "y_5",
        "ts_mean(y_1, 5)",
        "r_exec_next",
        "ts_mean(r_exec_next, 5)",
        "add(close, custom_label)",
        "unknown_field_xyz",
    ];

    for expr in illegal_cases {
        let res = parse_expr(expr).map_err(|e| e.to_string()).and_then(|ast| {
            typecheck_factor_expr(&ast, Some(&fields), Some(&labels)).map_err(|e| e.to_string())
        });
        assert!(res.is_err(), "期望非法表达式 '{expr}' 被阻断，但通过了检查");
    }
}

#[test]
fn test_canonicalization_and_degenerate_pruning() {
    // 1. 交换律归一化
    let c1 = canonicalize(&parse_expr("add(volume, close)").unwrap());
    let c2 = canonicalize(&parse_expr("add(close, volume)").unwrap());
    assert_eq!(c1.canon_expr, c2.canon_expr);
    assert_eq!(c1.canon_hash, c2.canon_hash);

    // ts_corr 前两个参数交换律
    let tc1 = canonicalize(&parse_expr("ts_corr(volume, close, 20)").unwrap());
    let tc2 = canonicalize(&parse_expr("ts_corr(close, volume, 20)").unwrap());
    assert_eq!(tc1.canon_expr, tc2.canon_expr);
    assert_eq!(tc1.canon_hash, tc2.canon_hash);

    // 2. 幂等性与代数恒等化简
    let id1 = canonicalize(&parse_expr("cs_rank(cs_rank(close))").unwrap());
    assert_eq!(id1.canon_expr, "cs_rank(close)");

    let id2 = canonicalize(&parse_expr("abs(neg(abs(close)))").unwrap());
    assert_eq!(id2.canon_expr, "abs(close)");

    let id3 = canonicalize(&parse_expr("neg(neg(close))").unwrap());
    assert_eq!(id3.canon_expr, "close");

    let id4 = canonicalize(&parse_expr("delay(delay(close, 5), 10)").unwrap());
    assert_eq!(id4.canon_expr, "delay(close, 15)");

    // 3. 单调不变性压缩
    let m1 = canonicalize(&parse_expr("slog(cs_rank(close))").unwrap());
    assert_eq!(m1.canon_expr, "cs_rank(close)");

    let m2 = canonicalize(&parse_expr("cs_rank(ssqrt(close))").unwrap());
    assert_eq!(m2.canon_expr, "cs_rank(close)");

    // P0-04: 单调压缩不得越界递归穿透至二元/三元子节点
    let m3 = canonicalize(&parse_expr("sub(cube(cs_rank(close)), cs_rank(open))").unwrap());
    assert_eq!(m3.canon_expr, "sub(cube(cs_rank(close)), cs_rank(open))");

    let m4 = canonicalize(&parse_expr("ts_mean(slog(cs_rank(close)), 10)").unwrap());
    assert_eq!(m4.canon_expr, "ts_mean(slog(cs_rank(close)), 10)");

    let m5 = canonicalize(&parse_expr("slog(ssqrt(cs_rank(close)))").unwrap());
    assert_eq!(m5.canon_expr, "cs_rank(close)");

    let m6 = canonicalize(&parse_expr("cs_rank(slog(cube(close)))").unwrap());
    assert_eq!(m6.canon_expr, "cs_rank(close)");

    // P0-04: inv(inv(x)) 不得化简为 x，保证零点奇点 NaN 掩码不被篡改
    let inv_node = canonicalize(&parse_expr("inv(inv(close))").unwrap());
    assert_eq!(inv_node.canon_expr, "inv(inv(close))");

    // 4. 退化结构阻断
    let d1 = canonicalize(&parse_expr("sub(close, close)").unwrap());
    assert!(d1.is_degenerate);

    let d2 = canonicalize(&parse_expr("div(add(open, close), add(close, open))").unwrap());
    assert!(d2.is_degenerate);

    let d3 = canonicalize(&parse_expr("ts_corr(close, close, 20)").unwrap());
    assert!(d3.is_degenerate);
}

#[test]
fn test_dag_eval_batch_and_lru_cache() {
    let t = 50;
    let n = 8;
    let dates: Vec<String> = (0..t).map(|i| format!("2024-01-{i:02}")).collect();
    let symbols: Vec<String> = (0..n).map(|j| format!("S{j}")).collect();
    let mask = Array2::from_elem((t, n).f(), true);

    let mut close = Array2::<f64>::zeros((t, n).f());
    let mut open = Array2::<f64>::zeros((t, n).f());
    let mut grp = Array2::<f64>::zeros((t, n).f());
    for c in 0..n {
        for r in 0..t {
            close[[r, c]] = 100.0 + (r as f64) * 0.5 + (c as f64) * 3.0;
            open[[r, c]] = 99.5 + (r as f64) * 0.45 + (c as f64) * 3.0;
            grp[[r, c]] = (c % 2) as f64;
        }
    }

    let mut fields = HashMap::new();
    fields.insert("close".to_string(), Arc::new(close));
    fields.insert("open".to_string(), Arc::new(open));
    fields.insert("grp".to_string(), Arc::new(grp));

    let panel = Panel::new(dates, symbols, fields, mask, HashMap::new()).unwrap();
    let cache = SubExprCache::from_megabytes(16);

    let exprs = vec![
        "cs_rank(ts_mean(close, 10))".to_string(),
        "cs_zscore(ts_mean(close, 10))".to_string(),
        "add(ts_mean(close, 10), ts_std(open, 10))".to_string(),
        "group_demean(ts_mean(close, 10), grp)".to_string(),
        "where(gt(close, open), ts_mean(close, 10), ts_std(open, 10))".to_string(),
    ];

    let batch_res = eval_batch_str(&exprs, &panel, Some(&cache), false);
    assert_eq!(batch_res.len(), 5);
    for (idx, r) in batch_res.iter().enumerate() {
        let mat = r.as_ref().unwrap();
        let single = eval_expr_str(&exprs[idx], &panel, None, false).unwrap();
        assert_matrices_close(mat, &single, 1e-12, &exprs[idx]);
    }

    let stats = cache.stats();
    assert!(stats.entries >= 5);
    assert!(stats.hits >= 4);
}

#[test]
fn test_canonicalization_value_equivalence() {
    let t = 30;
    let n = 6;
    let dates: Vec<String> = (0..t).map(|i| format!("2024-01-{i:02}")).collect();
    let symbols: Vec<String> = (0..n).map(|j| format!("S{j}")).collect();
    let mask = Array2::from_elem((t, n).f(), true);

    let mut close = Array2::<f64>::zeros((t, n).f());
    let mut open = Array2::<f64>::zeros((t, n).f());
    for c in 0..n {
        for r in 0..t {
            close[[r, c]] = 10.0 + (r as f64) * 0.2 + (c as f64) * 1.5;
            open[[r, c]] = 9.8 + (r as f64) * 0.22 + (c as f64) * 1.4;
        }
    }
    // 设置奇异点：close[0, 0] = 0.0，检验 inv(inv(close)) 是否正确保留 NaN
    close[[0, 0]] = 0.0;

    let mut fields = HashMap::new();
    fields.insert("close".to_string(), Arc::new(close));
    fields.insert("open".to_string(), Arc::new(open));

    let panel = Panel::new(dates, symbols, fields, mask, HashMap::new()).unwrap();

    let test_exprs = vec![
        "sub(cube(cs_rank(close)), cs_rank(open))",
        "ts_mean(slog(cs_rank(close)), 5)",
        "add(ts_std(close, 5), cs_rank(open))",
        "where(gt(close, open), mulc(close, 2.0), sub(close, open))",
        "cs_demean(sub(cube(close), open))",
        "inv(inv(close))",
    ];

    for expr in test_exprs {
        let val_false = eval_expr_str(expr, &panel, None, false).unwrap();
        let val_true = eval_expr_str(expr, &panel, None, true).unwrap();
        assert_matrices_close(&val_true, &val_false, 1e-12, expr);
    }

    // 独立核查奇异点 NaN
    let inv_res = eval_expr_str("inv(inv(close))", &panel, None, true).unwrap();
    assert!(
        inv_res[[0, 0]].is_nan(),
        "inv(inv(0.0)) 必须为 NaN，不能被化简为 0.0"
    );
    assert!(
        (inv_res[[1, 0]] - (10.0 + 0.2)).abs() < 1e-9,
        "非零元素 inv(inv(x)) 保持数学数值等价"
    );
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(40))]

    #[test]
    fn prop_forward_returns_causality_and_strictness(
        t in 6usize..24,
        n in 2usize..8,
        h in 1usize..5,
        seed_prices in proptest::collection::vec(1.0f64..200.0, 24 * 8),
        seed_flags in proptest::collection::vec(any::<bool>(), 24 * 8 * 2),
    ) {
        use factorlib_core::labels::forward_returns;
        let mut price = Array2::<f64>::zeros((t, n).f());
        let mut entry_ok = Array2::<bool>::from_elem((t, n).f(), true);
        let mut exit_ok = Array2::<bool>::from_elem((t, n).f(), true);
        for c in 0..n {
            for r in 0..t {
                price[[r, c]] = seed_prices[(r * n + c) % seed_prices.len()];
                entry_ok[[r, c]] = seed_flags[(r * n + c) % seed_flags.len()];
                exit_ok[[r, c]] = seed_flags[((r * n + c) + t * n) % seed_flags.len()];
            }
        }

        let res_strict = forward_returns(
            price.view(),
            price.view(),
            entry_ok.view(),
            exit_ok.view(),
            &[h],
            true,
        );
        let res_defer = forward_returns(
            price.view(),
            price.view(),
            entry_ok.view(),
            exit_ok.view(),
            &[h],
            false,
        );

        // 1. 因果性：改变 T 及以前的价格，y_h[T] 不得变化 (y_h[T] 仅依赖 T+1 及以后)
        let eval_t = 1usize;
        if eval_t + 1 + h < t {
            let mut price_pert = price.clone();
            for c in 0..n {
                for r in 0..=eval_t {
                    price_pert[[r, c]] *= 2.5;
                }
            }
            let res_pert = forward_returns(
                price_pert.view(),
                price_pert.view(),
                entry_ok.view(),
                exit_ok.view(),
                &[h],
                true,
            );
            for c in 0..n {
                let a = res_strict[0][[eval_t, c]];
                let b = res_pert[0][[eval_t, c]];
                if a.is_nan() {
                    prop_assert!(b.is_nan());
                } else {
                    prop_assert!((a - b).abs() < 1e-12);
                }
            }
        }

        // 2. 边界与尾部 NaN 约束: t + 1 + h >= t_len 必须全为 NaN
        for row in t.saturating_sub(1 + h)..t {
            for c in 0..n {
                prop_assert!(res_strict[0][[row, c]].is_nan());
                prop_assert!(res_defer[0][[row, c]].is_nan());
            }
        }

        // 3. 若严格模式有效，顺延模式必与严格模式完全相等
        for r in 0..t {
            for c in 0..n {
                let vs = res_strict[0][[r, c]];
                let vd = res_defer[0][[r, c]];
                if vs.is_finite() {
                    prop_assert!((vs - vd).abs() < 1e-12);
                }
            }
        }
    }
}
