use super::array::{arc_matrix_to_pyarray, view_to_fortran_bool, view_to_fortran_f64};
use crate::error::CoreError;
use crate::expr::canon::{canonicalize, CanonResult};
use crate::expr::parser::parse_expr;
use crate::expr::typecheck::{collect_type_warnings, infer_type, typecheck_factor_expr};
use crate::labels::{compound_chained_returns, forward_returns};
use crate::metrics::corr::{cross_correlation_matrix, cross_correlation_pairwise};
use crate::metrics::ic::{calc_ic_metrics, calc_ic_series, IcMetrics};
use crate::metrics::quantile::{
    calc_quantile_metrics, calc_top_quantile_turnover as rust_calc_top_quantile_turnover,
    QuantileMetrics, TopQuantileTurnoverMetrics,
};
use crate::metrics::spanning::{calc_spanning_metrics, SpanningMetrics};
use crate::metrics::turnover::{calc_turnover_metrics, TurnoverMetrics};
use crate::ops::list_all_operators;
use crate::ops::postprocess::{
    pp_decay, pp_drop_new_stock, pp_emadecay, pp_ind_neut, pp_mad, pp_mask_mul, pp_rank,
    pp_risk_neut, pp_risk_neut_multi, pp_winsor, pp_zscore,
};
use ndarray::{Array2, ArrayView2};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashSet;
use std::sync::Arc;

pub(super) fn canon_result_to_pydict<'py>(
    py: Python<'py>,
    cr: &CanonResult,
    ret_type: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("canon_expr", &cr.canon_expr)?;
    d.set_item("canon_hash", &cr.canon_hash_hex)?;
    d.set_item("hash_u64", cr.canon_hash)?;
    d.set_item("is_degenerate", cr.is_degenerate)?;
    d.set_item("degenerate_reason", &cr.degenerate_reason)?;
    d.set_item("n_nodes", cr.n_nodes)?;
    d.set_item("depth", cr.depth)?;
    d.set_item("return_type", ret_type)?;
    Ok(d)
}

pub(super) fn ic_metrics_to_pydict<'py>(
    py: Python<'py>,
    m: &IcMetrics,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("ic_mean", m.ic_mean)?;
    d.set_item("ic_std", m.ic_std)?;
    d.set_item("ic_ir", m.ic_ir)?;
    d.set_item("ic_t", m.ic_t)?;
    d.set_item("ic_win_rate", m.ic_win_rate)?;
    d.set_item("coverage", m.coverage)?;
    d.set_item("valid_days", m.valid_days)?;
    d.set_item("daily_ic", PyArray1::from_slice_bound(py, &m.daily_ic))?;
    Ok(d)
}

pub(super) fn spanning_metrics_to_pydict<'py>(
    py: Python<'py>,
    m: &SpanningMetrics,
    row_offset: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("valid_days", m.valid_days)?;
    d.set_item("n_days", m.valid_days)?;
    d.set_item("effective_n", m.effective_n)?;
    d.set_item("mean_ic", m.mean_ic)?;
    d.set_item("mean", m.mean_ic)?;
    d.set_item("std_ic", m.std_ic)?;
    d.set_item("std", m.std_ic)?;
    d.set_item("icir", m.icir)?;
    d.set_item("t_stat", m.t_stat)?;
    d.set_item("t_stat_adj", m.t_stat_adj)?;

    let daily_arr = PyArray1::from_slice_bound(py, &m.daily_ic);
    let _ = daily_arr.readwrite().make_nonwriteable();
    d.set_item("daily_ic", daily_arr)?;

    let cum_arr = PyArray1::from_slice_bound(py, &m.cum_ic);
    let _ = cum_arr.readwrite().make_nonwriteable();
    d.set_item("cum_ic", cum_arr)?;

    let shifted_rows: Vec<usize> = m
        .valid_row_indices
        .iter()
        .map(|&r| r + row_offset)
        .collect();
    d.set_item("row_indices", PyList::new_bound(py, &shifted_rows))?;
    Ok(d)
}

pub(super) fn quantile_metrics_to_pydict<'py>(
    py: Python<'py>,
    m: &QuantileMetrics,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("n_quantiles", m.n_quantiles)?;
    d.set_item("group_returns", PyList::new_bound(py, &m.group_returns))?;
    d.set_item(
        "group_annual_returns",
        PyList::new_bound(py, &m.group_annual_returns),
    )?;
    d.set_item("ls_mean", m.ls_mean)?;
    d.set_item("ls_std", m.ls_std)?;
    d.set_item("ls_annual_ret", m.ls_annual_ret)?;
    d.set_item("ls_sharpe", m.ls_sharpe)?;
    d.set_item("ls_max_dd", m.ls_max_dd)?;
    d.set_item("monotonicity", m.monotonicity)?;
    d.set_item("valid_days", m.valid_days)?;
    d.set_item(
        "ls_daily_returns",
        PyArray1::from_slice_bound(py, &m.ls_daily_returns),
    )?;
    let g_daily_list = PyList::empty_bound(py);
    for g in &m.group_daily_returns {
        g_daily_list.append(PyArray1::from_slice_bound(py, g))?;
    }
    d.set_item("group_daily_returns", g_daily_list)?;
    d.set_item("top_turnover", m.mean_top_turnover)?;
    d.set_item("mean_top_turnover", m.mean_top_turnover)?;
    d.set_item("top_turnover_valid_days", m.top_turnover_valid_days)?;
    d.set_item(
        "top_turnover_series",
        PyArray1::from_slice_bound(py, &m.top_turnover_series),
    )?;
    Ok(d)
}

pub(super) fn turnover_metrics_to_pydict<'py>(
    py: Python<'py>,
    m: &TurnoverMetrics,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("turnover", m.turnover)?;
    d.set_item("rank_autocorr", m.rank_autocorr)?;
    d.set_item("rank_autocorr_turnover", m.rank_autocorr_turnover)?;
    d.set_item("valid_days", m.valid_days)?;
    d.set_item(
        "daily_autocorr",
        PyArray1::from_slice_bound(py, &m.daily_autocorr),
    )?;
    Ok(d)
}

pub(super) fn top_quantile_turnover_to_pydict<'py>(
    py: Python<'py>,
    m: &TopQuantileTurnoverMetrics,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("turnover", m.turnover)?;
    d.set_item("mean_top_turnover", m.turnover)?;
    d.set_item("valid_days", m.valid_days)?;
    d.set_item(
        "daily_turnover",
        PyArray1::from_slice_bound(py, &m.daily_turnover),
    )?;
    Ok(d)
}

/// 无需实例化 `Engine` 的静态表达式解析与代数规范化函数。
#[pyfunction]
#[pyo3(signature = (expr, available_fields=None))]
pub fn parse_and_canonicalize<'py>(
    py: Python<'py>,
    expr: &str,
    available_fields: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ast = parse_expr(expr).map_err(CoreError::from)?;
    let fields_set: Option<HashSet<String>> = available_fields.map(|v| v.into_iter().collect());
    let ret_ty = typecheck_factor_expr(&ast, fields_set.as_ref(), None).map_err(CoreError::from)?;
    let cr = canonicalize(&ast);
    canon_result_to_pydict(py, &cr, ret_ty.as_str())
}

/// 静态表达式语法与类型检查函数（无需 `Panel` 实例即可校验任意子表达式或完整因子表达式）。
#[pyfunction]
#[pyo3(signature = (expr, available_fields=None, require_series_root=true))]
pub fn check_expr<'py>(
    py: Python<'py>,
    expr: &str,
    available_fields: Option<Vec<String>>,
    require_series_root: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    let fields_set: Option<HashSet<String>> = available_fields.map(|v| v.into_iter().collect());
    match parse_expr(expr) {
        Ok(ast) => {
            let ty_res = if require_series_root {
                typecheck_factor_expr(&ast, fields_set.as_ref(), None)
            } else {
                infer_type(&ast, fields_set.as_ref(), None)
            };
            match ty_res {
                Ok(ty) => {
                    let cr = canonicalize(&ast);
                    let (lb, f_wins, ops_used) = ast.analyze_lookback();
                    let fw_dict = PyDict::new_bound(py);
                    for (k, w) in f_wins {
                        fw_dict.set_item(k, w)?;
                    }
                    d.set_item("valid", true)?;
                    d.set_item("return_type", ty.as_str())?;
                    d.set_item("error", py.None())?;
                    d.set_item("warnings", collect_type_warnings(&ast))?;
                    d.set_item("n_nodes", ast.node_count())?;
                    d.set_item("depth", ast.depth())?;
                    d.set_item("canon_expr", cr.canon_expr)?;
                    d.set_item("canon_hash", cr.canon_hash_hex)?;
                    d.set_item("is_degenerate", cr.is_degenerate)?;
                    d.set_item("lookback", lb)?;
                    d.set_item("field_windows", fw_dict)?;
                    d.set_item("operators", ops_used)?;
                }
                Err(te) => {
                    d.set_item("valid", false)?;
                    d.set_item("return_type", py.None())?;
                    d.set_item("error", te.to_string())?;
                    d.set_item("warnings", Vec::<String>::new())?;
                }
            }
        }
        Err(pe) => {
            d.set_item("valid", false)?;
            d.set_item("return_type", py.None())?;
            d.set_item("error", pe.to_string())?;
            d.set_item("warnings", Vec::<String>::new())?;
        }
    }
    Ok(d)
}

/// 列出内核注册的全部算子规格列表（`UnaryOp` + `BinaryOp` + `TernaryOp` + `NaryOp`）。
#[pyfunction]
pub fn list_operators<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
    let specs = list_all_operators();
    let out = PyList::empty_bound(py);
    for sp in specs {
        let d = PyDict::new_bound(py);
        d.set_item("name", sp.name)?;
        d.set_item("category", sp.category)?;
        let args: Vec<&str> = sp.arg_types.iter().map(|t| t.as_str()).collect();
        d.set_item("arg_types", args)?;
        d.set_item("return_type", sp.return_type.as_str())?;
        d.set_item("commutative", sp.commutative)?;
        d.set_item("variadic", sp.variadic)?;
        out.append(d)?;
    }
    Ok(out)
}

/// 计算两个矩阵在指定掩码下的截面 IC 序列与多维评价指标。
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (factor, label, mask, min_names=5, rank=true, horizon=1))]
pub fn calc_ic<'py>(
    py: Python<'py>,
    factor: PyReadonlyArray2<'_, f64>,
    label: PyReadonlyArray2<'_, f64>,
    mask: PyReadonlyArray2<'_, bool>,
    min_names: usize,
    rank: bool,
    horizon: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let f_view = factor.as_array();
    let l_view = label.as_array();
    let m_view = mask.as_array();

    let (t, n) = f_view.dim();
    if l_view.dim() != (t, n) || m_view.dim() != (t, n) {
        return Err(CoreError::Shape("factor, label 与 mask 矩阵维度必须完全一致".into()).into());
    }

    let metrics = py.allow_threads(|| {
        let mut valid_f = 0;
        let mut total_univ = 0;
        for row in 0..t {
            for col in 0..n {
                if m_view[[row, col]] {
                    total_univ += 1;
                    if f_view[[row, col]].is_finite() {
                        valid_f += 1;
                    }
                }
            }
        }
        let daily = calc_ic_series(&f_view, &l_view, &m_view, min_names, rank);
        calc_ic_metrics(&daily, horizon, t, valid_f, total_univ)
    });

    ic_metrics_to_pydict(py, &metrics)
}

/// 计算因子矩阵在指定收益标签下的分位数分组与多空组合指标。
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (factor, forward_ret, mask, n_quantiles=5, min_names=5, sign=1))]
pub fn calc_quantile_returns<'py>(
    py: Python<'py>,
    factor: PyReadonlyArray2<'_, f64>,
    forward_ret: PyReadonlyArray2<'_, f64>,
    mask: PyReadonlyArray2<'_, bool>,
    n_quantiles: usize,
    min_names: usize,
    sign: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let f_view = factor.as_array();
    let r_view = forward_ret.as_array();
    let m_view = mask.as_array();

    let (t, n) = f_view.dim();
    if r_view.dim() != (t, n) || m_view.dim() != (t, n) {
        return Err(
            CoreError::Shape("factor, forward_ret 与 mask 矩阵维度必须完全一致".into()).into(),
        );
    }
    if n_quantiles < 2 {
        return Err(CoreError::InvalidArgument("n_quantiles 必须 >= 2".into()).into());
    }

    let metrics = py.allow_threads(|| {
        calc_quantile_metrics(&f_view, &r_view, &m_view, n_quantiles, min_names, sign)
    });

    quantile_metrics_to_pydict(py, &metrics)
}

/// 计算因子多头 Top 分位日度单边持仓权重换手率。
#[pyfunction]
#[pyo3(signature = (factor, mask, n_quantiles=5, min_names=5, sign=1))]
pub fn calc_top_quantile_turnover<'py>(
    py: Python<'py>,
    factor: PyReadonlyArray2<'_, f64>,
    mask: PyReadonlyArray2<'_, bool>,
    n_quantiles: usize,
    min_names: usize,
    sign: i32,
) -> PyResult<Bound<'py, PyDict>> {
    let f_view = factor.as_array();
    let m_view = mask.as_array();

    let (t, n) = f_view.dim();
    if m_view.dim() != (t, n) {
        return Err(CoreError::Shape("factor 与 mask 矩阵维度必须完全一致".into()).into());
    }
    if n_quantiles < 2 {
        return Err(CoreError::InvalidArgument("n_quantiles 必须 >= 2".into()).into());
    }

    let metrics = py.allow_threads(|| {
        rust_calc_top_quantile_turnover(&f_view, &m_view, n_quantiles, min_names, sign)
    });

    top_quantile_turnover_to_pydict(py, &metrics)
}

/// 计算因子横截面排名自相关与日度换手率代理指标。
#[pyfunction]
#[pyo3(signature = (factor, mask, min_names=5))]
pub fn calc_turnover<'py>(
    py: Python<'py>,
    factor: PyReadonlyArray2<'_, f64>,
    mask: PyReadonlyArray2<'_, bool>,
    min_names: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let f_view = factor.as_array();
    let m_view = mask.as_array();

    let (t, n) = f_view.dim();
    if m_view.dim() != (t, n) {
        return Err(CoreError::Shape("factor 与 mask 矩阵维度必须完全一致".into()).into());
    }

    let metrics = py.allow_threads(|| calc_turnover_metrics(&f_view, &m_view, min_names));

    turnover_metrics_to_pydict(py, &metrics)
}

/// 计算两个因子矩阵之间的横截面相关系数均值。
#[pyfunction]
#[pyo3(signature = (factor_a, factor_b, mask, min_names=5, rank=true))]
pub fn calc_pairwise_correlation<'py>(
    py: Python<'py>,
    factor_a: PyReadonlyArray2<'_, f64>,
    factor_b: PyReadonlyArray2<'_, f64>,
    mask: PyReadonlyArray2<'_, bool>,
    min_names: usize,
    rank: bool,
) -> PyResult<f64> {
    let fa = factor_a.as_array();
    let fb = factor_b.as_array();
    let m = mask.as_array();

    let (t, n) = fa.dim();
    if fb.dim() != (t, n) || m.dim() != (t, n) {
        return Err(
            CoreError::Shape("factor_a, factor_b 与 mask 矩阵维度必须完全一致".into()).into(),
        );
    }

    let rho = py.allow_threads(|| cross_correlation_pairwise(&fa, &fb, &m, min_names, rank));

    Ok(rho)
}

/// 计算多个因子矩阵之间的 M x M 截面相关系数矩阵。
#[pyfunction]
#[pyo3(signature = (factors, mask, min_names=5, rank=true))]
pub fn calc_correlation_matrix<'py>(
    py: Python<'py>,
    factors: Vec<PyReadonlyArray2<'_, f64>>,
    mask: PyReadonlyArray2<'_, bool>,
    min_names: usize,
    rank: bool,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let m_view = mask.as_array();
    let (t, n) = m_view.dim();

    let mut f_views: Vec<ArrayView2<'_, f64>> = Vec::with_capacity(factors.len());
    for f in &factors {
        let view = f.as_array();
        if view.dim() != (t, n) {
            return Err(
                CoreError::Shape("所有因子矩阵的维度必须与 mask 矩阵严格一致".into()).into(),
            );
        }
        f_views.push(view);
    }

    let mat = py.allow_threads(|| {
        let refs: Vec<&ArrayView2<'_, f64>> = f_views.iter().collect();
        cross_correlation_matrix(&refs, &m_view, min_names, rank)
    });

    Ok(PyArray2::from_owned_array_bound(py, mat))
}

/// 独立矩阵级多因子正交残差检验 (Spanning Test)。
#[pyfunction]
#[pyo3(signature = (target, benchmarks, label, mask, min_names=5, horizon=5))]
pub fn calc_spanning_test<'py>(
    py: Python<'py>,
    target: PyReadonlyArray2<'_, f64>,
    benchmarks: Vec<PyReadonlyArray2<'_, f64>>,
    label: PyReadonlyArray2<'_, f64>,
    mask: PyReadonlyArray2<'_, bool>,
    min_names: usize,
    horizon: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let t_view = target.as_array();
    let l_view = label.as_array();
    let m_view = mask.as_array();
    let (t, n) = t_view.dim();
    if l_view.dim() != (t, n) || m_view.dim() != (t, n) {
        return Err(CoreError::Shape("target, label 与 mask 矩阵维度必须完全一致".into()).into());
    }

    let mut b_views: Vec<ArrayView2<'_, f64>> = Vec::with_capacity(benchmarks.len());
    for b in &benchmarks {
        let bv = b.as_array();
        if bv.dim() != (t, n) {
            return Err(
                CoreError::Shape("所有 benchmark 矩阵的维度必须与 target 严格一致".into()).into(),
            );
        }
        b_views.push(bv);
    }

    let metrics = py.allow_threads(|| {
        calc_spanning_metrics(&t_view, &b_views, &l_view, &m_view, min_names, horizon)
    });
    spanning_metrics_to_pydict(py, &metrics, 0)
}

/// 执行单个声明式后处理算子（12 项 C++ 精度对齐算子，全程释放 Python GIL）。
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (op_name, x1, x2=None, exposures=None, param=None))]
pub fn apply_postprocess_op<'py>(
    py: Python<'py>,
    op_name: &str,
    x1: PyReadonlyArray2<'_, f64>,
    x2: Option<PyReadonlyArray2<'_, f64>>,
    exposures: Option<Vec<PyReadonlyArray2<'_, f64>>>,
    param: Option<f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let m1_view = x1.as_array();
    let (t, n) = m1_view.dim();

    let m2_opt = match x2.as_ref() {
        Some(arr) => {
            let v = arr.as_array();
            if v.dim() != (t, n) {
                return Err(CoreError::Shape(format!(
                    "后处理算子 '{op_name}' 的 x2 维度 {:?} 与 x1 维度 ({t}, {n}) 不一致",
                    v.dim()
                ))
                .into());
            }
            Some(v)
        }
        None => None,
    };

    let exp_views: Vec<ArrayView2<'_, f64>> = match exposures.as_ref() {
        Some(list) => {
            let mut v = Vec::with_capacity(list.len());
            for arr in list {
                let av = arr.as_array();
                if av.dim() != (t, n) {
                    return Err(CoreError::Shape(format!(
                        "后处理算子 '{op_name}' 的暴露矩阵维度 {:?} 与 x1 维度 ({t}, {n}) 不一致",
                        av.dim()
                    ))
                    .into());
                }
                v.push(av);
            }
            v
        }
        None => Vec::new(),
    };

    let res_mat: Result<Array2<f64>, String> = py.allow_threads(|| match op_name {
        "baseUniMask" | "trdMask" => {
            let m2 = m2_opt
                .as_ref()
                .ok_or_else(|| format!("算子 '{op_name}' 需要提供掩码矩阵 x2"))?;
            Ok(pp_mask_mul(&m1_view, m2))
        }
        "dropNewStock" => {
            let m2 = m2_opt
                .as_ref()
                .ok_or_else(|| "算子 'dropNewStock' 需要提供上市天数矩阵 x2".to_string())?;
            let min_days = param.unwrap_or(60.0);
            Ok(pp_drop_new_stock(&m1_view, m2, min_days))
        }
        "MAD" => {
            let threshold = param.unwrap_or(3.0);
            Ok(pp_mad(&m1_view, threshold))
        }
        "winsor" => {
            let quantile = param.unwrap_or(0.025);
            Ok(pp_winsor(&m1_view, quantile))
        }
        "indNeut" => {
            let m2 = m2_opt
                .as_ref()
                .ok_or_else(|| "算子 'indNeut' 需要提供板块/行业编码矩阵 x2".to_string())?;
            Ok(pp_ind_neut(&m1_view, m2))
        }
        "riskNeut" => {
            if !exp_views.is_empty() {
                let mut curr = pp_risk_neut(&m1_view, &exp_views[0]);
                for exp in &exp_views[1..] {
                    curr = pp_risk_neut(&curr, exp);
                }
                Ok(curr)
            } else {
                let m2 = m2_opt
                    .as_ref()
                    .ok_or_else(|| "算子 'riskNeut' 需要提供风险暴露矩阵 x2".to_string())?;
                Ok(pp_risk_neut(&m1_view, m2))
            }
        }
        "riskNeutMulti" => {
            if !exp_views.is_empty() {
                let refs: Vec<&ArrayView2<'_, f64>> = exp_views.iter().collect();
                Ok(pp_risk_neut_multi(&m1_view, &refs))
            } else if let Some(ref m2) = m2_opt {
                let refs = vec![m2];
                Ok(pp_risk_neut_multi(&m1_view, &refs))
            } else {
                Err("算子 'riskNeutMulti' 需要提供至少一个风险暴露矩阵".to_string())
            }
        }
        "zScore" => Ok(pp_zscore(&m1_view)),
        "rank" => Ok(pp_rank(&m1_view)),
        "decay" => {
            let w = param.unwrap_or(5.0).max(1.0) as usize;
            Ok(pp_decay(&m1_view, w))
        }
        "emadecay" => {
            let w = param.unwrap_or(5.0).max(1.0) as usize;
            Ok(pp_emadecay(&m1_view, w))
        }
        _ => Err(format!("未知的后处理算子: '{op_name}'")),
    });

    let out = res_mat.map_err(CoreError::InvalidArgument)?;
    Ok(PyArray2::from_owned_array_bound(py, out))
}

/// 统一构建点对点 T+1 前向收益标签字典 (`{horizon: (T, N) readonly F-order ndarray}`)。
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (entry_price, exit_price, entry_ok, exit_ok, horizons, strict=true))]
pub fn build_forward_labels<'py>(
    py: Python<'py>,
    entry_price: PyReadonlyArray2<'_, f64>,
    exit_price: PyReadonlyArray2<'_, f64>,
    entry_ok: PyReadonlyArray2<'_, bool>,
    exit_ok: PyReadonlyArray2<'_, bool>,
    horizons: Vec<usize>,
    strict: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let ep_view = entry_price.as_array();
    let xp_view = exit_price.as_array();
    let eok_view = entry_ok.as_array();
    let xok_view = exit_ok.as_array();

    let (t, n) = ep_view.dim();
    if xp_view.dim() != (t, n) || eok_view.dim() != (t, n) || xok_view.dim() != (t, n) {
        return Err(CoreError::Shape(
            "build_forward_labels 所有输入矩阵维度必须完全一致 (T, N)".into(),
        )
        .into());
    }

    let ep_mat = view_to_fortran_f64(ep_view);
    let xp_mat = view_to_fortran_f64(xp_view);
    let eok_mat = view_to_fortran_bool(eok_view);
    let xok_mat = view_to_fortran_bool(xok_view);

    let mats = py.allow_threads(|| {
        forward_returns(
            ep_mat.view(),
            xp_mat.view(),
            eok_mat.view(),
            xok_mat.view(),
            &horizons,
            strict,
        )
    });

    let out = PyDict::new_bound(py);
    for (h, mat) in horizons.into_iter().zip(mats) {
        let py_arr = arc_matrix_to_pyarray(py, Arc::new(mat))?;
        out.set_item(h, py_arr)?;
    }
    Ok(out)
}

/// 基于链式单步收益计算 `r_exec_next` 与多期复合标签 (`{"r_exec_next": ..., "y_{h}": ...}`)。
#[pyfunction]
#[pyo3(signature = (step_returns, horizons))]
pub fn compound_forward_labels<'py>(
    py: Python<'py>,
    step_returns: PyReadonlyArray2<'_, f64>,
    horizons: Vec<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let step_mat = view_to_fortran_f64(step_returns.as_array());
    let (r_exec_next, mats) =
        py.allow_threads(|| compound_chained_returns(step_mat.view(), &horizons));

    let out = PyDict::new_bound(py);
    out.set_item(
        "r_exec_next",
        arc_matrix_to_pyarray(py, Arc::new(r_exec_next))?,
    )?;
    for (h, mat) in horizons.into_iter().zip(mats) {
        out.set_item(format!("y_{h}"), arc_matrix_to_pyarray(py, Arc::new(mat))?)?;
    }
    Ok(out)
}
