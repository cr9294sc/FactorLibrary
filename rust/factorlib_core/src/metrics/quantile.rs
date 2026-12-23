//! 分位数收益与多空对冲组合评价 (metrics/quantile.rs)。
//!
//! 严格遵循白皮书 8.2 节规范：
//! - 每日将有效标的按因子值从小到大均分为 $K$ 组（默认 $K=5$）；
//! - 分组只使用当日掩码与有限因子值，随后对各组可观测的有限收益取等权均值；
//! - 多空对冲收益：若因子正向（sign=1）则多最高组、空最低组；若反向（sign=-1）则多最低组、空最高组；
//! - 年化收益率 $\text{Ret}_{\text{LS}} = 252 \times \mu_{\text{LS}}$；
//! - 多空夏普比率 $\text{Sharpe}_{\text{LS}} = \sqrt{252} \times \mu_{\text{LS}} / \sigma_{\text{LS}}$；
//! - 多空最大回撤 $\text{MaxDD}_{\text{LS}}$ 基于累计复利净值曲线；
//! - 单调性得分 $\text{Monotonicity}$：各组累计年化收益率与分位序号的 Spearman 秩相关系数。

use crate::metrics::ic::{compute_fractional_ranks, pearson_correlation};
use ndarray::{ArrayBase, Data, Ix2};
use rayon::prelude::*;

/// 分位数分组与多空组合评估指标。
#[derive(Debug, Clone, PartialEq)]
pub struct QuantileMetrics {
    /// 分位数分组数 K (例如 5)
    pub n_quantiles: usize,
    /// 各组逐日收益时序 [K][T]
    pub group_daily_returns: Vec<Vec<f64>>,
    /// 各组日度均值收益 (长度 K)
    pub group_returns: Vec<f64>,
    /// 各组年化均值收益 (252 * group_returns, 长度 K)
    pub group_annual_returns: Vec<f64>,
    /// 多空对冲逐日收益序列 (长度 T)
    pub ls_daily_returns: Vec<f64>,
    /// 多空日度收益均值
    pub ls_mean: f64,
    /// 多空日度收益样本标准差 (ddof=1)
    pub ls_std: f64,
    /// 多空年化收益率 (252 * ls_mean)
    pub ls_annual_ret: f64,
    /// 多空年化夏普比率
    pub ls_sharpe: f64,
    /// 多空累计复利最大回撤 (0.0 ~ 1.0)
    pub ls_max_dd: f64,
    /// 各组收益率关于分位序号的单调性等级相关系数 (-1.0 ~ 1.0)
    pub monotonicity: f64,
    /// 多空两端均有可观测收益的有效交易日数
    pub valid_days: usize,
    /// 多头 Top 分位日度单边持仓权重换手率时序 (长度 T, 首日与无效跃迁日填充 NaN)
    pub top_turnover_series: Vec<f64>,
    /// 多头 Top 分位单边换手率均值 (基于有效跃迁日样本的 nanmean)
    pub mean_top_turnover: f64,
    /// 存在有效持仓跃迁的换手率计算日数
    pub top_turnover_valid_days: usize,
}

/// 计算两组有序标的集合之间的等权单边持仓权重换手率: 0.5 * sum |w_curr - w_prev|
#[inline]
pub fn calc_one_way_weight_turnover(prev: &[usize], curr: &[usize]) -> f64 {
    if prev.is_empty() || curr.is_empty() {
        return f64::NAN;
    }
    let mut i = 0;
    let mut j = 0;
    let mut overlap = 0;
    while i < prev.len() && j < curr.len() {
        match prev[i].cmp(&curr[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                overlap += 1;
                i += 1;
                j += 1;
            }
        }
    }
    let k_p = prev.len() as f64;
    let k_c = curr.len() as f64;
    let o = overlap as f64;
    let sum_diff = o * (1.0 / k_c - 1.0 / k_p).abs() + (1.0 - o / k_c) + (1.0 - o / k_p);
    (0.5 * sum_diff).clamp(0.0, 1.0)
}

/// 多头 Top 分位组合单边换手率指标。
#[derive(Debug, Clone, PartialEq)]
pub struct TopQuantileTurnoverMetrics {
    /// 日度平均单边换手率 (nanmean)
    pub turnover: f64,
    /// 每日单边换手率时序 (长度 T, 首日与无效跃迁日填充 NaN)
    pub daily_turnover: Vec<f64>,
    /// 有效跃迁计算日数
    pub valid_days: usize,
}

fn ranked_names(factor: &[f64], mask: &[bool], groups: usize, min_names: usize) -> Vec<usize> {
    let mut indices: Vec<_> = (0..factor.len())
        .filter(|&i| mask[i] && factor[i].is_finite())
        .collect();
    if groups < 2 || indices.len() < min_names.max(groups) {
        return Vec::new();
    }
    // 稳定排序保留下标顺序，+0.0 与 -0.0 同秩。
    indices.sort_by(|&a, &b| {
        factor[a]
            .partial_cmp(&factor[b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    indices
}

fn quantile_group(indices: &[usize], q: usize, groups: usize) -> &[usize] {
    let boundary = |i: usize| (i as f64 * indices.len() as f64 / groups as f64).round() as usize;
    &indices[boundary(q)..boundary(q + 1)]
}

fn sorted_top(indices: &[usize], groups: usize, sign: i32) -> Vec<usize> {
    if indices.is_empty() {
        return Vec::new();
    }
    let q = if sign >= 0 { groups - 1 } else { 0 };
    let mut top = quantile_group(indices, q, groups).to_vec();
    top.sort_unstable();
    top
}

fn finite_mean(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut count = 0usize;
    for value in values.filter(|v| v.is_finite()) {
        sum += value;
        count += 1;
    }
    if count > 0 {
        sum / count as f64
    } else {
        f64::NAN
    }
}

/// 计算单个交易日截面上的分位数分组收益与多空利差，并返回多头 Top 组标的下标列表。
pub fn calc_daily_quantile_returns(
    factor_row: &[f64],
    ret_row: &[f64],
    mask_row: &[bool],
    n_quantiles: usize,
    min_names: usize,
    sign: i32,
) -> (Vec<f64>, f64, Vec<usize>) {
    let indices = ranked_names(factor_row, mask_row, n_quantiles, min_names);
    if indices.is_empty() {
        return (vec![f64::NAN; n_quantiles], f64::NAN, Vec::new());
    }

    let top_indices = sorted_top(&indices, n_quantiles, sign);
    let g_rets: Vec<_> = (0..n_quantiles)
        .map(|q| {
            let group = quantile_group(&indices, q, n_quantiles);
            finite_mean(group.iter().map(|&i| ret_row[i]))
        })
        .collect();

    // 多空收益计算
    let r_bottom = g_rets[0];
    let r_top = g_rets[n_quantiles - 1];
    let ls = if r_bottom.is_finite() && r_top.is_finite() {
        if sign >= 0 {
            r_top - r_bottom
        } else {
            r_bottom - r_top
        }
    } else {
        f64::NAN
    };

    (g_rets, ls, top_indices)
}

/// 全量面板多日分位数与多空收益计算。
pub fn calc_quantile_metrics<S1, S2, S3>(
    factor: &ArrayBase<S1, Ix2>,
    forward_ret: &ArrayBase<S2, Ix2>,
    mask: &ArrayBase<S3, Ix2>,
    n_quantiles: usize,
    min_names: usize,
    sign: i32,
) -> QuantileMetrics
where
    S1: Data<Elem = f64> + Sync,
    S2: Data<Elem = f64> + Sync,
    S3: Data<Elem = bool> + Sync,
{
    let (t, n) = factor.dim();
    assert_eq!(
        forward_ret.dim(),
        (t, n),
        "factor 与 forward_ret 矩阵形状必须一致"
    );
    assert_eq!(mask.dim(), (t, n), "factor 与 mask 矩阵形状必须一致");
    assert!(n_quantiles >= 2, "n_quantiles 必须 >= 2");

    struct RowBuf {
        f: Vec<f64>,
        r: Vec<f64>,
        m: Vec<bool>,
    }

    // 并行计算每日的分组收益、多空收益与 Top 分位标的索引
    let daily_results: Vec<(Vec<f64>, f64, Vec<usize>)> = (0..t)
        .into_par_iter()
        .map_init(
            || RowBuf {
                f: vec![0.0; n],
                r: vec![0.0; n],
                m: vec![false; n],
            },
            |buf, row| {
                for col in 0..n {
                    buf.f[col] = factor[[row, col]];
                    buf.r[col] = forward_ret[[row, col]];
                    buf.m[col] = mask[[row, col]];
                }
                calc_daily_quantile_returns(&buf.f, &buf.r, &buf.m, n_quantiles, min_names, sign)
            },
        )
        .collect();

    let mut group_daily_returns: Vec<Vec<f64>> = vec![vec![f64::NAN; t]; n_quantiles];
    let mut ls_daily_returns = vec![f64::NAN; t];
    let mut top_turnover_series = vec![f64::NAN; t];

    for row in 0..t {
        let (ref grets, ls, _) = daily_results[row];
        for q in 0..n_quantiles {
            group_daily_returns[q][row] = grets[q];
        }
        ls_daily_returns[row] = ls;
        if row > 0 {
            let prev_top = &daily_results[row - 1].2;
            let curr_top = &daily_results[row].2;
            top_turnover_series[row] = calc_one_way_weight_turnover(prev_top, curr_top);
        }
    }

    let valid_to_vals: Vec<f64> = top_turnover_series
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let top_turnover_valid_days = valid_to_vals.len();
    let mean_top_turnover = if top_turnover_valid_days > 0 {
        valid_to_vals.iter().sum::<f64>() / (top_turnover_valid_days as f64)
    } else {
        0.0
    };

    // 统计有效日
    let valid_indices: Vec<usize> = (0..t)
        .filter(|&row| ls_daily_returns[row].is_finite())
        .collect();
    let m = valid_indices.len();

    // 各组的可观测日期不同，不依赖多空两端是否同时有收益。
    let group_returns: Vec<_> = group_daily_returns
        .iter()
        .map(|row| finite_mean(row.iter().copied()))
        .collect();
    let group_annual_returns: Vec<_> = group_returns.iter().map(|r| r * 252.0).collect();

    let ls_sum: f64 = valid_indices.iter().map(|&row| ls_daily_returns[row]).sum();
    let ls_mean = if m > 0 { ls_sum / m as f64 } else { 0.0 };

    let ls_std = if m > 1 {
        let var_sum: f64 = valid_indices
            .iter()
            .map(|&row| (ls_daily_returns[row] - ls_mean).powi(2))
            .sum();
        (var_sum / ((m - 1) as f64)).sqrt()
    } else {
        0.0
    };

    let ls_annual_ret = ls_mean * 252.0;
    let ls_sharpe = if ls_std > 1e-12 {
        (252.0_f64).sqrt() * ls_mean / ls_std
    } else {
        0.0
    };

    // 计算累计复利最大回撤
    let mut wealth = 1.0_f64;
    let mut peak = 1.0_f64;
    let mut max_dd = 0.0_f64;

    for &row in &valid_indices {
        let r = ls_daily_returns[row];
        wealth = (wealth * (1.0 + r)).max(0.0);
        if wealth > peak {
            peak = wealth;
        }
        if peak > 0.0 {
            let dd = (peak - wealth) / peak;
            if dd > max_dd {
                max_dd = dd;
            }
        }
    }

    let monotonicity = if group_annual_returns.iter().all(|r| r.is_finite()) {
        let q_indices: Vec<f64> = (0..n_quantiles).map(|i| i as f64).collect();
        let mut r_ranks = vec![0.0_f64; n_quantiles];
        let mut buf = Vec::with_capacity(n_quantiles);
        compute_fractional_ranks(&group_annual_returns, &mut r_ranks, &mut buf);
        if sign < 0 {
            r_ranks.reverse();
        }
        let mono = pearson_correlation(&q_indices, &r_ranks);
        if mono.is_finite() {
            mono
        } else {
            0.0
        }
    } else {
        f64::NAN
    };

    QuantileMetrics {
        n_quantiles,
        group_daily_returns,
        group_returns,
        group_annual_returns,
        ls_daily_returns,
        ls_mean,
        ls_std,
        ls_annual_ret,
        ls_sharpe,
        ls_max_dd: max_dd,
        monotonicity,
        valid_days: m,
        top_turnover_series,
        mean_top_turnover,
        top_turnover_valid_days,
    }
}

/// 提取单日因子截面上的多头 Top 分位有效标的下标列表（升序排列）。
pub fn extract_daily_top_indices(
    factor_row: &[f64],
    mask_row: &[bool],
    n_quantiles: usize,
    min_names: usize,
    sign: i32,
) -> Vec<usize> {
    let indices = ranked_names(factor_row, mask_row, n_quantiles, min_names);
    sorted_top(&indices, n_quantiles, sign)
}

/// 全量面板多日 Top 分位组合单边换手率计算。
pub fn calc_top_quantile_turnover<S1, S2>(
    factor: &ArrayBase<S1, Ix2>,
    mask: &ArrayBase<S2, Ix2>,
    n_quantiles: usize,
    min_names: usize,
    sign: i32,
) -> TopQuantileTurnoverMetrics
where
    S1: Data<Elem = f64> + Sync,
    S2: Data<Elem = bool> + Sync,
{
    let (t, n) = factor.dim();
    assert_eq!(mask.dim(), (t, n), "factor 与 mask 矩阵形状必须一致");
    assert!(n_quantiles >= 2, "n_quantiles 必须 >= 2");

    if t < 2 {
        return TopQuantileTurnoverMetrics {
            turnover: 0.0,
            daily_turnover: vec![f64::NAN; t],
            valid_days: 0,
        };
    }

    struct RowBuf {
        f: Vec<f64>,
        m: Vec<bool>,
    }

    let daily_tops: Vec<Vec<usize>> = (0..t)
        .into_par_iter()
        .map_init(
            || RowBuf {
                f: vec![0.0; n],
                m: vec![false; n],
            },
            |buf, row| {
                for col in 0..n {
                    buf.f[col] = factor[[row, col]];
                    buf.m[col] = mask[[row, col]];
                }
                extract_daily_top_indices(&buf.f, &buf.m, n_quantiles, min_names, sign)
            },
        )
        .collect();

    let mut daily_turnover = vec![f64::NAN; t];
    for row in 1..t {
        let prev = &daily_tops[row - 1];
        let curr = &daily_tops[row];
        daily_turnover[row] = calc_one_way_weight_turnover(prev, curr);
    }

    let valid_vals: Vec<f64> = daily_turnover
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let m = valid_vals.len();
    let turnover = if m > 0 {
        valid_vals.iter().sum::<f64>() / (m as f64)
    } else {
        0.0
    };

    TopQuantileTurnoverMetrics {
        turnover,
        daily_turnover,
        valid_days: m,
    }
}
