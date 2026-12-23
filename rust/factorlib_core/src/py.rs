//! PyO3 Python 绑定与 `Engine` 导出封装 (py.rs)。
//!
//! 严格对应白皮书 6.3 节、14.1 节与 P2 清单设计：
//! - 导出 `Engine` 类，接收 `fields`、`mask`、`labels`、`dates`、`symbols`、`cache_mb`、`n_threads`；
//! - 在执行密集计算（`eval`、`eval_batch`、`eval_batch_safe`、`canonicalize_batch`）前，
//!   统一通过 `py.allow_threads(...)` 显式释放 Python GIL；
//! - 导出模块级辅助函数：`parse_and_canonicalize`、`validate_expr`、`list_operators`。

use crate::backtest::fast::{run_fast_backtest as run_fast_backtest_impl, FastBacktestConfig};
use crate::backtest::futures::{
    run_futures_backtest_v2 as run_futures_backtest_v2_impl, FeeType, FuturesBacktestConfig,
    FuturesDynamicInputs, RoundingMode, SymbolSpec,
};
use crate::backtest::stocks::{run_stock_backtest as run_stock_backtest_impl, StockBacktestConfig};
use crate::expr::cache::SubExprCache;
use crate::expr::canon::{canonicalize, CanonResult};
use crate::expr::eval::{eval_batch_str, eval_expr_str};
use crate::expr::parser::parse_expr;
use crate::expr::typecheck::{collect_type_warnings, infer_type, typecheck_factor_expr};
use crate::labels::{compound_chained_returns, forward_returns};
use crate::metrics::corr::{
    calc_daily_factor_correlation_with_scratch, cross_correlation_matrix,
    cross_correlation_pairwise, cross_correlation_prepared_seq, CorrScratch, PreparedCandidate,
    PreparedFactor,
};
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
use crate::panel::Panel;
use ndarray::{s, Array2, ArrayView2, ShapeBuilder};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

fn view_to_fortran_f64(view: ArrayView2<'_, f64>) -> Array2<f64> {
    let (t, n) = view.dim();
    let mut f_arr = Array2::<f64>::zeros((t, n).f());
    if view.t().is_standard_layout() {
        if let (Some(src), Some(dst)) = (
            view.as_slice_memory_order(),
            f_arr.as_slice_memory_order_mut(),
        ) {
            if src.iter().all(|v| v.is_finite() || v.is_nan()) {
                dst.copy_from_slice(src);
            } else {
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = if s.is_finite() { s } else { f64::NAN };
                }
            }
            return f_arr;
        }
    }
    for col in 0..n {
        let src_col = view.column(col);
        let mut dst_col = f_arr.column_mut(col);
        for row in 0..t {
            let v = src_col[row];
            dst_col[row] = if v.is_finite() { v } else { f64::NAN };
        }
    }
    f_arr
}

fn view_to_fortran_bool(view: ArrayView2<'_, bool>) -> Array2<bool> {
    let (t, n) = view.dim();
    let mut f_arr = Array2::<bool>::from_elem((t, n).f(), false);
    if view.t().is_standard_layout() {
        if let (Some(src), Some(dst)) = (
            view.as_slice_memory_order(),
            f_arr.as_slice_memory_order_mut(),
        ) {
            dst.copy_from_slice(src);
            return f_arr;
        }
    }
    for col in 0..n {
        let src_col = view.column(col);
        let mut dst_col = f_arr.column_mut(col);
        for row in 0..t {
            dst_col[row] = src_col[row];
        }
    }
    f_arr
}

fn extract_string_seq(obj: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let mut out = Vec::new();
    for item in obj.iter()? {
        let elem = item?;
        if let Ok(s) = elem.extract::<String>() {
            out.push(s);
        } else {
            out.push(elem.str()?.to_str()?.to_string());
        }
    }
    Ok(out)
}

fn canon_result_to_pydict<'py>(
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

fn ic_metrics_to_pydict<'py>(py: Python<'py>, m: &IcMetrics) -> PyResult<Bound<'py, PyDict>> {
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

fn spanning_metrics_to_pydict<'py>(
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

fn quantile_metrics_to_pydict<'py>(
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

fn turnover_metrics_to_pydict<'py>(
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

fn top_quantile_turnover_to_pydict<'py>(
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

/// 零拷贝持有 `Arc<Array2<f64>>` 的 Python 容器对象，作为 `PyArray2::borrow_from_array_bound` 的生命周期宿主。
#[pyclass(frozen)]
pub struct PyArcMatrix {
    #[allow(dead_code)]
    inner: Arc<Array2<f64>>,
}

#[inline]
fn arc_matrix_to_pyarray<'py>(
    py: Python<'py>,
    mat_arc: Arc<Array2<f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let ptr: *const Array2<f64> = Arc::as_ptr(&mat_arc);
    let container = Bound::new(py, PyArcMatrix { inner: mat_arc })?;
    // SAFETY: `container` 持有 `Arc<Array2<f64>>`，且 NumPy 数组的 base 指针绑定到 `container`，
    // 在 Python GC 销毁该 NumPy 数组前，`ptr` 指向的堆内存始终有效且不可变。
    let py_arr = unsafe { PyArray2::borrow_from_array_bound(&*ptr, container.into_any()) };
    py_arr.readwrite().make_nonwriteable();
    Ok(py_arr)
}

#[pyclass(name = "Engine")]
pub struct PyEngine {
    panel: Arc<Panel>,
    cache: Arc<SubExprCache>,
    pool: Option<Arc<ThreadPool>>,
    n_threads: usize,
}

#[pymethods]
impl PyEngine {
    #[new]
    #[pyo3(signature = (fields, mask, labels=None, dates=None, symbols=None, cache_mb=4096, n_threads=0))]
    pub fn new(
        fields: &Bound<'_, PyDict>,
        mask: PyReadonlyArray2<'_, bool>,
        labels: Option<&Bound<'_, PyDict>>,
        dates: Option<&Bound<'_, PyAny>>,
        symbols: Option<Vec<String>>,
        cache_mb: usize,
        n_threads: usize,
    ) -> PyResult<Self> {
        let mask_arr = view_to_fortran_bool(mask.as_array());
        let (t, n) = mask_arr.dim();

        let dates_vec = match dates {
            Some(d_obj) => extract_string_seq(d_obj)?,
            None => (0..t).map(|i| format!("d_{i}")).collect(),
        };
        let symbols_vec = symbols.unwrap_or_else(|| (0..n).map(|j| format!("s_{j}")).collect());

        let mut fields_map: HashMap<String, Arc<Array2<f64>>> =
            HashMap::with_capacity(fields.len());
        for (k, v) in fields.iter() {
            let key: String = k.extract()?;
            let arr_ro: PyReadonlyArray2<'_, f64> = v.extract().map_err(|_| {
                PyValueError::new_err(format!("字段 '{key}' 必须为二维 float64 NumPy 数组"))
            })?;
            let f_mat = view_to_fortran_f64(arr_ro.as_array());
            fields_map.insert(key, Arc::new(f_mat));
        }

        let mut labels_map: HashMap<String, Arc<Array2<f64>>> = HashMap::new();
        if let Some(lbl_dict) = labels {
            for (k, v) in lbl_dict.iter() {
                let key: String = k.extract()?;
                let arr_ro: PyReadonlyArray2<'_, f64> = v.extract().map_err(|_| {
                    PyValueError::new_err(format!("标签 '{key}' 必须为二维 float64 NumPy 数组"))
                })?;
                let f_mat = view_to_fortran_f64(arr_ro.as_array());
                labels_map.insert(key, Arc::new(f_mat));
            }
        }

        let panel = Panel::new(dates_vec, symbols_vec, fields_map, mask_arr, labels_map)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;

        let pool = if n_threads > 0 {
            let tp = ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .map_err(|e| PyValueError::new_err(format!("构建 Rayon 线程池失败: {e}")))?;
            Some(Arc::new(tp))
        } else {
            None
        };

        let effective_threads = if n_threads > 0 {
            n_threads
        } else {
            rayon::current_num_threads()
        };

        Ok(Self {
            panel: Arc::new(panel),
            cache: Arc::new(SubExprCache::from_megabytes(cache_mb)),
            pool,
            n_threads: effective_threads,
        })
    }

    #[getter]
    pub fn shape(&self) -> (usize, usize) {
        self.panel.shape()
    }

    #[getter]
    pub fn dates(&self) -> Vec<String> {
        self.panel.dates.clone()
    }

    #[getter]
    pub fn symbols(&self) -> Vec<String> {
        self.panel.symbols.clone()
    }

    #[getter]
    pub fn n_threads(&self) -> usize {
        self.n_threads
    }

    #[getter]
    pub fn field_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.panel.fields.keys().cloned().collect();
        names.sort();
        names
    }

    #[getter]
    pub fn label_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.panel.labels.keys().cloned().collect();
        names.sort();
        names
    }

    /// 求值单个 DSL 表达式，显式释放 Python GIL，零拷贝返回 `(T, N)` Fortran 列优先 NumPy 矩阵。
    #[pyo3(signature = (expr, use_cache=true, canonicalize=false))]
    pub fn eval<'py>(
        &self,
        py: Python<'py>,
        expr: &str,
        use_cache: bool,
        canonicalize: bool,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let panel = Arc::clone(&self.panel);
        let cache = if use_cache {
            Some(Arc::clone(&self.cache))
        } else {
            None
        };
        let expr_owned = expr.to_string();

        let res = py.allow_threads(move || {
            let cache_ref = cache.as_deref();
            eval_expr_str(&expr_owned, &panel, cache_ref, canonicalize)
        });

        let mat_arc = res.map_err(|e| PyValueError::new_err(e.to_string()))?;
        arc_matrix_to_pyarray(py, mat_arc)
    }

    /// 并行批求值一组 DSL 表达式，显式释放 Python GIL 并利用自底向上分层 DAG 共享子表达式缓存。
    #[pyo3(signature = (exprs, use_cache=true, canonicalize=false))]
    pub fn eval_batch<'py>(
        &self,
        py: Python<'py>,
        exprs: Vec<String>,
        use_cache: bool,
        canonicalize: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let panel = Arc::clone(&self.panel);
        let cache = if use_cache {
            Some(Arc::clone(&self.cache))
        } else {
            None
        };
        let pool = self.pool.clone();

        let batch_results = py.allow_threads(move || {
            let cache_ref = cache.as_deref();
            match pool {
                Some(tp) => tp.install(|| eval_batch_str(&exprs, &panel, cache_ref, canonicalize)),
                None => eval_batch_str(&exprs, &panel, cache_ref, canonicalize),
            }
        });

        let out_list = PyList::empty_bound(py);
        for res in batch_results {
            let mat_arc = res.map_err(|e| PyValueError::new_err(e.to_string()))?;
            let py_arr = arc_matrix_to_pyarray(py, mat_arc)?;
            out_list.append(py_arr)?;
        }
        Ok(out_list)
    }

    /// 容错批求值：若批次中某个体退化或非法，对应位置返回 `None` 而不中断整批求值（专为 GP 演化设计）。
    #[pyo3(signature = (exprs, use_cache=true, canonicalize=true))]
    pub fn eval_batch_safe<'py>(
        &self,
        py: Python<'py>,
        exprs: Vec<String>,
        use_cache: bool,
        canonicalize: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let panel = Arc::clone(&self.panel);
        let cache = if use_cache {
            Some(Arc::clone(&self.cache))
        } else {
            None
        };
        let pool = self.pool.clone();

        let batch_results = py.allow_threads(move || {
            let cache_ref = cache.as_deref();
            match pool {
                Some(tp) => tp.install(|| eval_batch_str(&exprs, &panel, cache_ref, canonicalize)),
                None => eval_batch_str(&exprs, &panel, cache_ref, canonicalize),
            }
        });

        let out_list = PyList::empty_bound(py);
        for res in batch_results {
            match res {
                Ok(mat_arc) => {
                    let py_arr = arc_matrix_to_pyarray(py, mat_arc)?;
                    out_list.append(py_arr)?;
                }
                Err(_) => {
                    out_list.append(py.None())?;
                }
            }
        }
        Ok(out_list)
    }

    /// 对表达式执行静态类型检查与代数规范化，返回包含 `canon_expr`、`canon_hash`、`is_degenerate` 等信息的字典。
    pub fn canonicalize<'py>(&self, py: Python<'py>, expr: &str) -> PyResult<Bound<'py, PyDict>> {
        let ast = parse_expr(expr).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let fields = self.panel.field_names_set();
        let labels = self.panel.label_names_set();
        let ret_ty = typecheck_factor_expr(&ast, Some(&fields), Some(&labels))
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let cr = canonicalize(&ast);
        canon_result_to_pydict(py, &cr, ret_ty.as_str())
    }

    /// 并行对大批量表达式执行规范化化简与指纹计算。
    pub fn canonicalize_batch<'py>(
        &self,
        py: Python<'py>,
        exprs: Vec<String>,
    ) -> PyResult<Bound<'py, PyList>> {
        let fields = self.panel.field_names_set();
        let labels = self.panel.label_names_set();
        let pool = self.pool.clone();

        let results: Vec<Result<(CanonResult, &'static str), String>> =
            py.allow_threads(move || {
                let work = || {
                    exprs
                        .par_iter()
                        .map(|e| {
                            let ast = parse_expr(e).map_err(|err| err.to_string())?;
                            let ty = typecheck_factor_expr(&ast, Some(&fields), Some(&labels))
                                .map_err(|err| err.to_string())?;
                            Ok((canonicalize(&ast), ty.as_str()))
                        })
                        .collect()
                };
                match pool {
                    Some(tp) => tp.install(work),
                    None => work(),
                }
            });

        let out = PyList::empty_bound(py);
        for item in results {
            let (cr, ty_str) = item.map_err(PyValueError::new_err)?;
            out.append(canon_result_to_pydict(py, &cr, ty_str)?)?;
        }
        Ok(out)
    }

    /// 校验表达式语法、类型及防未来函数约束（不抛出异常，返回包含 `valid` 与 `error` 的字典）。
    pub fn validate_expr<'py>(&self, py: Python<'py>, expr: &str) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new_bound(py);
        match parse_expr(expr) {
            Ok(ast) => {
                let fields = self.panel.field_names_set();
                let labels = self.panel.label_names_set();
                match typecheck_factor_expr(&ast, Some(&fields), Some(&labels)) {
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
                        d.set_item("n_nodes", ast.node_count())?;
                        d.set_item("depth", ast.depth())?;
                    }
                }
            }
            Err(pe) => {
                d.set_item("valid", false)?;
                d.set_item("return_type", py.None())?;
                d.set_item("error", pe.to_string())?;
                d.set_item("warnings", Vec::<String>::new())?;
                d.set_item("n_nodes", 0usize)?;
                d.set_item("depth", 0usize)?;
            }
        }
        Ok(d)
    }

    /// 获取全局子表达式缓存统计指标（条目数、占用字节、最大字节、命中次数、未命中次数）。
    pub fn cache_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.cache.stats();
        let d = PyDict::new_bound(py);
        d.set_item("entries", st.entries)?;
        d.set_item("memory_bytes", st.current_memory_bytes)?;
        d.set_item("max_memory_bytes", st.max_memory_bytes)?;
        d.set_item("hits", st.hits)?;
        d.set_item("misses", st.misses)?;
        Ok(d)
    }

    /// 清空子表达式缓存。
    pub fn clear_cache(&self) {
        self.cache.clear();
    }

    /// 评估因子截面 Spearman Rank IC 或 Pearson IC 时序与多维统计指标。
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (factor, label_name="y_5", min_names=5, rank=true, horizon=1, start_row=None, end_row=None))]
    pub fn rank_ic<'py>(
        &self,
        py: Python<'py>,
        factor: &Bound<'_, PyAny>,
        label_name: &str,
        min_names: usize,
        rank: bool,
        horizon: usize,
        start_row: Option<usize>,
        end_row: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let f_raw = self.resolve_factor_mat(py, factor)?;
        let (f_mat, s_row, e_row) = self.align_factor_slice(f_raw, start_row, end_row)?;
        let label_arc = self
            .panel
            .labels
            .get(label_name)
            .ok_or_else(|| {
                PyValueError::new_err(format!("未在面板中找到预测标签: '{label_name}'"))
            })?
            .clone();
        let label_sub = label_arc.slice(s![s_row..e_row, ..]);
        let mask_sub = self.panel.universe_mask.slice(s![s_row..e_row, ..]);

        let metrics = py.allow_threads(|| {
            let (t, n) = f_mat.dim();
            let mut valid_f = 0;
            let mut total_univ = 0;
            for row in 0..t {
                for col in 0..n {
                    if mask_sub[[row, col]] {
                        total_univ += 1;
                        if f_mat[[row, col]].is_finite() {
                            valid_f += 1;
                        }
                    }
                }
            }
            let daily = calc_ic_series(&f_mat, &label_sub, &mask_sub, min_names, rank);
            calc_ic_metrics(&daily, horizon, t, valid_f, total_univ)
        });

        ic_metrics_to_pydict(py, &metrics)
    }

    /// 评估因子分位数分组收益与多空对冲收益时序指标。
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (factor, ret_name=None, n_quantiles=5, min_names=5, sign=1, start_row=None, end_row=None))]
    pub fn quantile_returns<'py>(
        &self,
        py: Python<'py>,
        factor: &Bound<'_, PyAny>,
        ret_name: Option<&str>,
        n_quantiles: usize,
        min_names: usize,
        sign: i32,
        start_row: Option<usize>,
        end_row: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let f_raw = self.resolve_factor_mat(py, factor)?;
        let (f_mat, s_row, e_row) = self.align_factor_slice(f_raw, start_row, end_row)?;
        if n_quantiles < 2 {
            return Err(PyValueError::new_err("n_quantiles 必须 >= 2"));
        }
        let r_name = ret_name.unwrap_or("y_1");
        let ret_arc = self
            .panel
            .labels
            .get(r_name)
            .or_else(|| self.panel.labels.get("r_exec_next"))
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "未在面板中找到用于分位数评估的收益标签: '{r_name}'"
                ))
            })?
            .clone();
        let ret_sub = ret_arc.slice(s![s_row..e_row, ..]);
        let mask_sub = self.panel.universe_mask.slice(s![s_row..e_row, ..]);

        let metrics = py.allow_threads(|| {
            calc_quantile_metrics(&f_mat, &ret_sub, &mask_sub, n_quantiles, min_names, sign)
        });

        quantile_metrics_to_pydict(py, &metrics)
    }

    /// 评估因子横截面排名自相关与日度换手率代理指标。
    #[pyo3(signature = (factor, min_names=5, start_row=None, end_row=None))]
    pub fn factor_turnover<'py>(
        &self,
        py: Python<'py>,
        factor: &Bound<'_, PyAny>,
        min_names: usize,
        start_row: Option<usize>,
        end_row: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let f_raw = self.resolve_factor_mat(py, factor)?;
        let (f_mat, s_row, e_row) = self.align_factor_slice(f_raw, start_row, end_row)?;
        let mask_sub = self.panel.universe_mask.slice(s![s_row..e_row, ..]);

        let metrics = py.allow_threads(|| calc_turnover_metrics(&f_mat, &mask_sub, min_names));

        turnover_metrics_to_pydict(py, &metrics)
    }

    /// 评估因子多头 Top 分位日度单边持仓权重换手率。
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (factor, n_quantiles=5, min_names=5, sign=1, start_row=None, end_row=None))]
    pub fn top_quantile_turnover<'py>(
        &self,
        py: Python<'py>,
        factor: &Bound<'_, PyAny>,
        n_quantiles: usize,
        min_names: usize,
        sign: i32,
        start_row: Option<usize>,
        end_row: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let f_raw = self.resolve_factor_mat(py, factor)?;
        let (f_mat, s_row, e_row) = self.align_factor_slice(f_raw, start_row, end_row)?;
        let mask_sub = self.panel.universe_mask.slice(s![s_row..e_row, ..]);

        if n_quantiles < 2 {
            return Err(PyValueError::new_err("n_quantiles 必须 >= 2"));
        }

        let metrics = py.allow_threads(|| {
            rust_calc_top_quantile_turnover(&f_mat, &mask_sub, n_quantiles, min_names, sign)
        });

        top_quantile_turnover_to_pydict(py, &metrics)
    }

    /// 因子多维度综合评估（单次调用同时计算 IC、分位数多空、换手率，全程释放 GIL）。
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (factor, label_name="y_5", ret_name=None, horizon=5, n_quantiles=5, min_names=5, sign=1, start_row=None, end_row=None))]
    pub fn factor_metrics<'py>(
        &self,
        py: Python<'py>,
        factor: &Bound<'_, PyAny>,
        label_name: &str,
        ret_name: Option<&str>,
        horizon: usize,
        n_quantiles: usize,
        min_names: usize,
        sign: i32,
        start_row: Option<usize>,
        end_row: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let f_raw = self.resolve_factor_mat(py, factor)?;
        let (f_mat, s_row, e_row) = self.align_factor_slice(f_raw, start_row, end_row)?;
        if n_quantiles < 2 {
            return Err(PyValueError::new_err("n_quantiles 必须 >= 2"));
        }
        let label_arc = self
            .panel
            .labels
            .get(label_name)
            .ok_or_else(|| {
                PyValueError::new_err(format!("未在面板中找到预测标签: '{label_name}'"))
            })?
            .clone();
        let r_name = ret_name.unwrap_or("y_1");
        let ret_arc = self
            .panel
            .labels
            .get(r_name)
            .or_else(|| self.panel.labels.get("r_exec_next"))
            .unwrap_or(&label_arc)
            .clone();
        let label_sub = label_arc.slice(s![s_row..e_row, ..]);
        let ret_sub = ret_arc.slice(s![s_row..e_row, ..]);
        let mask_sub = self.panel.universe_mask.slice(s![s_row..e_row, ..]);

        let (ic_m, q_m, to_m) = py.allow_threads(|| {
            let (t, n) = f_mat.dim();
            let mut valid_f = 0;
            let mut total_univ = 0;
            for row in 0..t {
                for col in 0..n {
                    if mask_sub[[row, col]] {
                        total_univ += 1;
                        if f_mat[[row, col]].is_finite() {
                            valid_f += 1;
                        }
                    }
                }
            }
            let daily = calc_ic_series(&f_mat, &label_sub, &mask_sub, min_names, true);
            let ic_res = calc_ic_metrics(&daily, horizon, t, valid_f, total_univ);
            let q_res =
                calc_quantile_metrics(&f_mat, &ret_sub, &mask_sub, n_quantiles, min_names, sign);
            let to_res = calc_turnover_metrics(&f_mat, &mask_sub, min_names);
            (ic_res, q_res, to_res)
        });

        let d = PyDict::new_bound(py);
        d.set_item("ic", ic_metrics_to_pydict(py, &ic_m)?)?;
        d.set_item("quantile", quantile_metrics_to_pydict(py, &q_m)?)?;
        d.set_item("turnover", turnover_metrics_to_pydict(py, &to_m)?)?;
        d.set_item("ic_mean", ic_m.ic_mean)?;
        d.set_item("ic_std", ic_m.ic_std)?;
        d.set_item("ic_ir", ic_m.ic_ir)?;
        d.set_item("ic_t", ic_m.ic_t)?;
        d.set_item("ic_win_rate", ic_m.ic_win_rate)?;
        d.set_item("coverage", ic_m.coverage)?;
        d.set_item("turnover_val", q_m.mean_top_turnover)?;
        d.set_item("top_turnover", q_m.mean_top_turnover)?;
        d.set_item("rank_autocorr_turnover", to_m.turnover)?;
        d.set_item("ls_sharpe", q_m.ls_sharpe)?;
        d.set_item("ls_annual_ret", q_m.ls_annual_ret)?;
        d.set_item("ls_max_dd", q_m.ls_max_dd)?;
        d.set_item("monotonicity", q_m.monotonicity)?;
        Ok(d)
    }

    /// 计算两个因子在有效标的池上的平均横截面相关系数。
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (factor_a, factor_b, min_names=5, rank=true, start_row=None, end_row=None))]
    pub fn cross_correlation<'py>(
        &self,
        py: Python<'py>,
        factor_a: &Bound<'_, PyAny>,
        factor_b: &Bound<'_, PyAny>,
        min_names: usize,
        rank: bool,
        start_row: Option<usize>,
        end_row: Option<usize>,
    ) -> PyResult<f64> {
        let fa_raw = self.resolve_factor_mat(py, factor_a)?;
        let fb_raw = self.resolve_factor_mat(py, factor_b)?;
        let (fa, s_row, e_row) = self.align_factor_slice(fa_raw, start_row, end_row)?;
        let (fb, s_b, e_b) = self.align_factor_slice(fb_raw, Some(s_row), Some(e_row))?;
        if (s_row, e_row) != (s_b, e_b) || fa.dim() != fb.dim() {
            return Err(PyValueError::new_err(
                "factor_a 与 factor_b 的行切片维度不一致",
            ));
        }
        let mask_sub = self.panel.universe_mask.slice(s![s_row..e_row, ..]);

        let rho =
            py.allow_threads(|| cross_correlation_pairwise(&fa, &fb, &mask_sub, min_names, rank));
        Ok(rho)
    }

    /// 并行计算一组因子的 M x M 截面相关系数矩阵。
    #[pyo3(signature = (factors, min_names=5, rank=true, start_row=None, end_row=None))]
    pub fn factor_correlation_matrix<'py>(
        &self,
        py: Python<'py>,
        factors: Vec<PyReadonlyArray2<'_, f64>>,
        min_names: usize,
        rank: bool,
        start_row: Option<usize>,
        end_row: Option<usize>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let panel_t = self.panel.shape().0;
        let s_row = start_row.unwrap_or(0);
        let e_row = end_row.unwrap_or_else(|| {
            if let Some(first) = factors.first() {
                let r = first.as_array().dim().0;
                if r < panel_t && start_row.is_none() {
                    r
                } else {
                    panel_t
                }
            } else {
                panel_t
            }
        });
        if s_row > e_row || e_row > panel_t {
            return Err(PyValueError::new_err("无效的行切片范围"));
        }

        let mut f_views: Vec<ArrayView2<'_, f64>> = Vec::with_capacity(factors.len());
        for f in &factors {
            let v = f.as_array();
            let (sliced, _, _) = self.align_factor_view(v, Some(s_row), Some(e_row))?;
            f_views.push(sliced);
        }
        let mask_sub = self.panel.universe_mask.slice(s![s_row..e_row, ..]);

        let mat = py.allow_threads(|| {
            let refs: Vec<&ArrayView2<'_, f64>> = f_views.iter().collect();
            cross_correlation_matrix(&refs, &mask_sub, min_names, rank)
        });

        Ok(PyArray2::from_owned_array_bound(py, mat))
    }

    /// 多因子正交残差检验 (Spanning Test)：每日截面对基准因子做 OLS 回归并计算残差 RankIC 序列与统计量。
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (target, benchmarks, label_name="y_5", min_names=5, horizon=5, start_row=None, end_row=None))]
    pub fn spanning_test<'py>(
        &self,
        py: Python<'py>,
        target: &Bound<'_, PyAny>,
        benchmarks: Vec<PyReadonlyArray2<'_, f64>>,
        label_name: &str,
        min_names: usize,
        horizon: usize,
        start_row: Option<usize>,
        end_row: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let tgt_raw = self.resolve_factor_mat(py, target)?;
        let (tgt_slice, s_row, e_row) = self.align_factor_slice(tgt_raw, start_row, end_row)?;

        let label_mat =
            self.panel.labels.get(label_name).ok_or_else(|| {
                PyValueError::new_err(format!("Engine 中不存在标签 '{label_name}'"))
            })?;
        let label_sub = label_mat.slice(s![s_row..e_row, ..]);
        let mask_sub = self.panel.universe_mask.slice(s![s_row..e_row, ..]);

        let mut b_views: Vec<ArrayView2<'_, f64>> = Vec::with_capacity(benchmarks.len());
        for b in &benchmarks {
            let v = b.as_array();
            let (sliced, sb, eb) = self.align_factor_view(v, Some(s_row), Some(e_row))?;
            if (sb, eb) != (s_row, e_row) {
                return Err(PyValueError::new_err(
                    "benchmark 与 target 的行切片区间不一致",
                ));
            }
            b_views.push(sliced);
        }

        let metrics = py.allow_threads(|| {
            calc_spanning_metrics(
                &tgt_slice, &b_views, &label_sub, &mask_sub, min_names, horizon,
            )
        });
        spanning_metrics_to_pydict(py, &metrics, s_row)
    }

    /// 遗传规划 (STGP) 专用高并发批求值与适应度指标计算（单次释放 GIL 完成 DAG 求值 + 切片 RankIC + 库内相关性）。
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (exprs, label_name="y_5", start_row=0, end_row=None, min_names=5, horizon=5, library_factors=None, use_cache=true))]
    pub fn eval_gp_batch<'py>(
        &self,
        py: Python<'py>,
        exprs: Vec<String>,
        label_name: &str,
        start_row: usize,
        end_row: Option<usize>,
        min_names: usize,
        horizon: usize,
        library_factors: Option<Vec<PyReadonlyArray2<'_, f64>>>,
        use_cache: bool,
    ) -> PyResult<Bound<'py, PyList>> {
        let (panel_t, panel_n) = self.panel.shape();
        let e_row = end_row.unwrap_or(panel_t).min(panel_t);
        let s_row = start_row.min(e_row);

        let label_arc = self
            .panel
            .labels
            .get(label_name)
            .ok_or_else(|| {
                PyValueError::new_err(format!("未在面板中找到预测标签: '{label_name}'"))
            })?
            .clone();

        let mut lib_views: Vec<ArrayView2<'_, f64>> = Vec::new();
        if let Some(ref libs) = library_factors {
            lib_views.reserve(libs.len());
            for lf in libs {
                let (sliced, _, _) =
                    self.align_factor_view(lf.as_array(), Some(s_row), Some(e_row))?;
                lib_views.push(sliced);
            }
        }

        let panel = Arc::clone(&self.panel);
        let cache = if use_cache {
            Some(Arc::clone(&self.cache))
        } else {
            None
        };
        let pool = self.pool.clone();

        struct GpEvalItem {
            valid: bool,
            ic_mean: f64,
            ic_std: f64,
            ic_ir: f64,
            ic_t: f64,
            ic_win_rate: f64,
            coverage: f64,
            valid_days: usize,
            max_abs_corr: f64,
            mean_abs_corr: f64,
            error: Option<String>,
        }

        struct GpThreadScratch {
            f_row: Vec<f64>,
            l_row: Vec<f64>,
            m_row: Vec<bool>,
            cand: PreparedCandidate,
            corr: CorrScratch,
        }

        let batch_items: Vec<GpEvalItem> = py.allow_threads(|| {
            let work = || {
                let cache_ref = cache.as_deref();
                let eval_res = eval_batch_str(&exprs, &panel, cache_ref, true);

                let t_sub = e_row - s_row;
                let label_view = label_arc.slice(s![s_row..e_row, ..]);
                let mask_view = panel.universe_mask.slice(s![s_row..e_row, ..]);

                let mut mask_rm = vec![false; t_sub * panel_n];
                let mut total_univ = 0usize;
                for r in 0..t_sub {
                    let base = r * panel_n;
                    for c in 0..panel_n {
                        let m = mask_view[[r, c]];
                        mask_rm[base + c] = m;
                        if m {
                            total_univ += 1;
                        }
                    }
                }

                // 预转换库内因子为行连续 (T, N) 预备表示，消除内层并行与逐日堆分配
                let prepared_libs: Vec<PreparedFactor> = lib_views
                    .par_iter()
                    .map(|lv| PreparedFactor::from_matrix(lv, &mask_view, min_names, true))
                    .collect();

                eval_res
                    .into_par_iter()
                    .map_init(
                        || GpThreadScratch {
                            f_row: vec![0.0_f64; panel_n],
                            l_row: vec![0.0_f64; panel_n],
                            m_row: vec![false; panel_n],
                            cand: PreparedCandidate::default(),
                            corr: CorrScratch::default(),
                        },
                        |scratch, res| match res {
                            Ok(mat_arc) => {
                                let f_view = mat_arc.slice(s![s_row..e_row, ..]);
                                let mut valid_f = 0usize;
                                let mut daily_ic = Vec::with_capacity(t_sub);
                                for r in 0..t_sub {
                                    let base = r * panel_n;
                                    for c in 0..panel_n {
                                        let fv = f_view[[r, c]];
                                        let m = mask_rm[base + c];
                                        if m && fv.is_finite() {
                                            valid_f += 1;
                                        }
                                        scratch.f_row[c] = fv;
                                        scratch.l_row[c] = label_view[[r, c]];
                                        scratch.m_row[c] = m;
                                    }
                                    daily_ic.push(calc_daily_factor_correlation_with_scratch(
                                        &scratch.f_row,
                                        &scratch.l_row,
                                        &scratch.m_row,
                                        min_names,
                                        true,
                                        &mut scratch.corr,
                                    ));
                                }
                                let ic_m =
                                    calc_ic_metrics(&daily_ic, horizon, t_sub, valid_f, total_univ);

                                let mut max_abs_corr = 0.0_f64;
                                let mut sum_abs_corr = 0.0_f64;
                                if !prepared_libs.is_empty() && ic_m.valid_days > 0 {
                                    scratch
                                        .cand
                                        .fill_from_matrix(&f_view, &mask_rm, min_names, true);
                                    for lib_p in &prepared_libs {
                                        let rho = cross_correlation_prepared_seq(
                                            &scratch.cand,
                                            lib_p,
                                            min_names,
                                            true,
                                            &mut scratch.corr,
                                        )
                                        .abs();
                                        if rho.is_finite() {
                                            if rho > max_abs_corr {
                                                max_abs_corr = rho;
                                            }
                                            sum_abs_corr += rho;
                                        }
                                    }
                                }
                                let mean_abs_corr = if !prepared_libs.is_empty() {
                                    sum_abs_corr / (prepared_libs.len() as f64)
                                } else {
                                    0.0
                                };

                                GpEvalItem {
                                    valid: true,
                                    ic_mean: ic_m.ic_mean,
                                    ic_std: ic_m.ic_std,
                                    ic_ir: ic_m.ic_ir,
                                    ic_t: ic_m.ic_t,
                                    ic_win_rate: ic_m.ic_win_rate,
                                    coverage: ic_m.coverage,
                                    valid_days: ic_m.valid_days,
                                    max_abs_corr,
                                    mean_abs_corr,
                                    error: None,
                                }
                            }
                            Err(e) => GpEvalItem {
                                valid: false,
                                ic_mean: 0.0,
                                ic_std: 0.0,
                                ic_ir: 0.0,
                                ic_t: 0.0,
                                ic_win_rate: 0.0,
                                coverage: 0.0,
                                valid_days: 0,
                                max_abs_corr: 0.0,
                                mean_abs_corr: 0.0,
                                error: Some(e.to_string()),
                            },
                        },
                    )
                    .collect()
            };

            match pool {
                Some(tp) => tp.install(work),
                None => work(),
            }
        });

        let out_list = PyList::empty_bound(py);
        for item in batch_items {
            let d = PyDict::new_bound(py);
            d.set_item("valid", item.valid)?;
            d.set_item("ic_mean", item.ic_mean)?;
            d.set_item("ic_std", item.ic_std)?;
            d.set_item("ic_ir", item.ic_ir)?;
            d.set_item("ic_t", item.ic_t)?;
            d.set_item("ic_win_rate", item.ic_win_rate)?;
            d.set_item("coverage", item.coverage)?;
            d.set_item("valid_days", item.valid_days)?;
            d.set_item("max_abs_corr", item.max_abs_corr)?;
            d.set_item("mean_abs_corr", item.mean_abs_corr)?;
            d.set_item("error", item.error)?;
            out_list.append(d)?;
        }
        Ok(out_list)
    }
}

impl PyEngine {
    fn resolve_factor_mat<'py>(
        &self,
        py: Python<'py>,
        factor_obj: &Bound<'py, PyAny>,
    ) -> PyResult<Array2<f64>> {
        if let Ok(expr_str) = factor_obj.extract::<String>() {
            let p = Arc::clone(&self.panel);
            let c = Arc::clone(&self.cache);
            let res = py.allow_threads(move || eval_expr_str(&expr_str, &p, Some(&c), false));
            let arc_mat = res.map_err(|e| PyValueError::new_err(e.to_string()))?;
            Ok((*arc_mat).clone())
        } else if let Ok(ro_arr) = factor_obj.extract::<PyReadonlyArray2<'_, f64>>() {
            Ok(view_to_fortran_f64(ro_arr.as_array()))
        } else {
            Err(PyValueError::new_err(
                "factor 必须为 DSL 表达式文本或二维 float64 NumPy 数组",
            ))
        }
    }

    fn align_factor_view<'a>(
        &self,
        f_view: ArrayView2<'a, f64>,
        start_row: Option<usize>,
        end_row: Option<usize>,
    ) -> PyResult<(ArrayView2<'a, f64>, usize, usize)> {
        let (panel_t, panel_n) = self.panel.shape();
        let (f_t, f_n) = f_view.dim();
        if f_n != panel_n {
            return Err(PyValueError::new_err(format!(
                "因子列数 ({f_n}) 与面板品种数 ({panel_n}) 不一致"
            )));
        }
        let s_row = start_row.unwrap_or(0);
        let e_row = end_row.unwrap_or(if f_t < panel_t && start_row.is_none() {
            f_t
        } else {
            panel_t
        });
        if s_row > e_row || e_row > panel_t {
            return Err(PyValueError::new_err(format!(
                "无效的行切片范围: [{s_row}, {e_row}), 面板总行数={panel_t}"
            )));
        }
        let expected_sub = e_row - s_row;
        if f_t == expected_sub {
            Ok((f_view, s_row, e_row))
        } else if f_t == panel_t {
            Ok((f_view.slice_move(s![s_row..e_row, ..]), s_row, e_row))
        } else {
            Err(PyValueError::new_err(format!(
                "因子行数 ({f_t}) 与预期切片行数 ({expected_sub}) 或面板行数 ({panel_t}) 不匹配"
            )))
        }
    }

    fn align_factor_slice(
        &self,
        f_mat: Array2<f64>,
        start_row: Option<usize>,
        end_row: Option<usize>,
    ) -> PyResult<(Array2<f64>, usize, usize)> {
        let (panel_t, panel_n) = self.panel.shape();
        let (f_t, f_n) = f_mat.dim();
        if f_n != panel_n {
            return Err(PyValueError::new_err(format!(
                "因子列数 ({f_n}) 与面板品种数 ({panel_n}) 不一致"
            )));
        }
        let s_row = start_row.unwrap_or(0);
        let e_row = end_row.unwrap_or(if f_t < panel_t && start_row.is_none() {
            f_t
        } else {
            panel_t
        });
        if s_row > e_row || e_row > panel_t {
            return Err(PyValueError::new_err(format!(
                "无效的行切片范围: [{s_row}, {e_row}), 面板总行数={panel_t}"
            )));
        }
        let expected_sub = e_row - s_row;
        if f_t == expected_sub {
            Ok((f_mat, s_row, e_row))
        } else if f_t == panel_t {
            let sliced = view_to_fortran_f64(f_mat.slice(s![s_row..e_row, ..]));
            Ok((sliced, s_row, e_row))
        } else {
            Err(PyValueError::new_err(format!(
                "因子行数 ({f_t}) 与预期切片行数 ({expected_sub}) 或面板行数 ({panel_t}) 不匹配"
            )))
        }
    }
}

/// 无需实例化 `Engine` 的静态表达式解析与代数规范化函数。
#[pyfunction]
#[pyo3(signature = (expr, available_fields=None))]
pub fn parse_and_canonicalize<'py>(
    py: Python<'py>,
    expr: &str,
    available_fields: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let ast = parse_expr(expr).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let fields_set: Option<HashSet<String>> = available_fields.map(|v| v.into_iter().collect());
    let ret_ty = typecheck_factor_expr(&ast, fields_set.as_ref(), None)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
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
        return Err(PyValueError::new_err(
            "factor, label 与 mask 矩阵维度必须完全一致",
        ));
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
        return Err(PyValueError::new_err(
            "factor, forward_ret 与 mask 矩阵维度必须完全一致",
        ));
    }
    if n_quantiles < 2 {
        return Err(PyValueError::new_err("n_quantiles 必须 >= 2"));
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
        return Err(PyValueError::new_err("factor 与 mask 矩阵维度必须完全一致"));
    }
    if n_quantiles < 2 {
        return Err(PyValueError::new_err("n_quantiles 必须 >= 2"));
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
        return Err(PyValueError::new_err("factor 与 mask 矩阵维度必须完全一致"));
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
        return Err(PyValueError::new_err(
            "factor_a, factor_b 与 mask 矩阵维度必须完全一致",
        ));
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
            return Err(PyValueError::new_err(
                "所有因子矩阵的维度必须与 mask 矩阵严格一致",
            ));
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
        return Err(PyValueError::new_err(
            "target, label 与 mask 矩阵维度必须完全一致",
        ));
    }

    let mut b_views: Vec<ArrayView2<'_, f64>> = Vec::with_capacity(benchmarks.len());
    for b in &benchmarks {
        let bv = b.as_array();
        if bv.dim() != (t, n) {
            return Err(PyValueError::new_err(
                "所有 benchmark 矩阵的维度必须与 target 严格一致",
            ));
        }
        b_views.push(bv);
    }

    let metrics = py.allow_threads(|| {
        calc_spanning_metrics(&t_view, &b_views, &l_view, &m_view, min_names, horizon)
    });
    spanning_metrics_to_pydict(py, &metrics, 0)
}

/// 快速连续权重回测函数。
#[pyfunction]
#[pyo3(signature = (weights, returns, fee_rate=0.0001, slippage_bps=1.0, init_cash=10000000.0))]
pub fn run_fast_backtest<'py>(
    py: Python<'py>,
    weights: PyReadonlyArray2<'_, f64>,
    returns: PyReadonlyArray2<'_, f64>,
    fee_rate: f64,
    slippage_bps: f64,
    init_cash: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let w_mat = view_to_fortran_f64(weights.as_array());
    let r_mat = view_to_fortran_f64(returns.as_array());
    if w_mat.dim() != r_mat.dim() {
        return Err(PyValueError::new_err("weights 与 returns 维度必须一致"));
    }

    let cfg = FastBacktestConfig {
        fee_rate,
        slippage_bps,
        init_cash,
    };

    let res = py.allow_threads(move || run_fast_backtest_impl(&w_mat, &r_mat, &cfg));

    let out = PyDict::new_bound(py);
    out.set_item("equity", PyArray1::from_vec_bound(py, res.equity))?;
    out.set_item(
        "daily_returns",
        PyArray1::from_vec_bound(py, res.daily_returns),
    )?;
    out.set_item("turnover", PyArray1::from_vec_bound(py, res.turnover))?;
    out.set_item("fees", PyArray1::from_vec_bound(py, res.fees))?;
    out.set_item("slippage", PyArray1::from_vec_bound(py, res.slippage))?;

    let m = PyDict::new_bound(py);
    m.set_item("total_return", res.total_return)?;
    m.set_item("annual_return", res.annual_return)?;
    m.set_item("annual_volatility", res.annual_volatility)?;
    m.set_item("sharpe", res.sharpe)?;
    m.set_item("sortino", res.sortino)?;
    m.set_item("calmar", res.calmar)?;
    m.set_item("max_drawdown", res.max_drawdown)?;
    m.set_item("max_drawdown_days", res.max_drawdown_days)?;
    m.set_item("win_rate", res.win_rate)?;
    m.set_item("daily_turnover_mean", res.daily_turnover_mean)?;
    m.set_item("annual_turnover", res.annual_turnover)?;
    out.set_item("metrics", m)?;

    Ok(out)
}

/// 期货实盘离散手数与逐日盯市回测函数 (支持动态 2D 规格、延迟换月与平费率对账)。
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    target_weights,
    exec_price,
    exec_price_old,
    settle_price,
    limit_up,
    limit_down,
    is_unilateral,
    is_roll,
    specs,
    init_cash=10000000.0,
    max_margin_ratio=0.50,
    margin_safety_multiplier=1.1,
    lot_rounding="round",
    multiplier_mat=None,
    prev_multiplier_mat=None,
    margin_rate_mat=None,
    settle_price_old=None,
    limit_up_old=None,
    limit_down_old=None,
    is_unilateral_old=None,
    flat_fee_rate=0.0,
    slip_bps=0.0
))]
pub fn run_futures_backtest<'py>(
    py: Python<'py>,
    target_weights: PyReadonlyArray2<'_, f64>,
    exec_price: PyReadonlyArray2<'_, f64>,
    exec_price_old: PyReadonlyArray2<'_, f64>,
    settle_price: PyReadonlyArray2<'_, f64>,
    limit_up: PyReadonlyArray2<'_, f64>,
    limit_down: PyReadonlyArray2<'_, f64>,
    is_unilateral: PyReadonlyArray2<'_, bool>,
    is_roll: PyReadonlyArray2<'_, bool>,
    specs: Vec<Bound<'py, PyDict>>,
    init_cash: f64,
    max_margin_ratio: f64,
    margin_safety_multiplier: f64,
    lot_rounding: &str,
    multiplier_mat: Option<PyReadonlyArray2<'_, f64>>,
    prev_multiplier_mat: Option<PyReadonlyArray2<'_, f64>>,
    margin_rate_mat: Option<PyReadonlyArray2<'_, f64>>,
    settle_price_old: Option<PyReadonlyArray2<'_, f64>>,
    limit_up_old: Option<PyReadonlyArray2<'_, f64>>,
    limit_down_old: Option<PyReadonlyArray2<'_, f64>>,
    is_unilateral_old: Option<PyReadonlyArray2<'_, bool>>,
    flat_fee_rate: f64,
    slip_bps: f64,
) -> PyResult<Bound<'py, PyDict>> {
    if flat_fee_rate < 0.0 || slip_bps < 0.0 {
        return Err(PyValueError::new_err(
            "flat_fee_rate 与 slip_bps 不得为负数",
        ));
    }

    let w_mat = view_to_fortran_f64(target_weights.as_array());
    let ep_mat = view_to_fortran_f64(exec_price.as_array());
    let epo_mat = view_to_fortran_f64(exec_price_old.as_array());
    let sp_mat = view_to_fortran_f64(settle_price.as_array());
    let lu_mat = view_to_fortran_f64(limit_up.as_array());
    let ld_mat = view_to_fortran_f64(limit_down.as_array());
    let iu_mat = view_to_fortran_bool(is_unilateral.as_array());
    let ir_mat = view_to_fortran_bool(is_roll.as_array());

    let (t, n) = w_mat.dim();
    if ep_mat.dim() != (t, n)
        || epo_mat.dim() != (t, n)
        || sp_mat.dim() != (t, n)
        || lu_mat.dim() != (t, n)
        || ld_mat.dim() != (t, n)
        || iu_mat.dim() != (t, n)
        || ir_mat.dim() != (t, n)
    {
        return Err(PyValueError::new_err(
            "所有行情与执行矩阵维度必须完全一致 (T, N)",
        ));
    }

    let convert_opt_f64 =
        |opt: Option<PyReadonlyArray2<'_, f64>>, name: &str| -> PyResult<Option<Array2<f64>>> {
            match opt {
                Some(arr) => {
                    let mat = view_to_fortran_f64(arr.as_array());
                    if mat.dim() != (t, n) {
                        return Err(PyValueError::new_err(format!(
                            "可选矩阵 {name} 维度 {:?} 必须与主矩阵 ({t}, {n}) 一致",
                            mat.dim()
                        )));
                    }
                    Ok(Some(mat))
                }
                None => Ok(None),
            }
        };

    let mult_opt = convert_opt_f64(multiplier_mat, "multiplier_mat")?;
    let prev_mult_opt = convert_opt_f64(prev_multiplier_mat, "prev_multiplier_mat")?;
    let margin_opt = convert_opt_f64(margin_rate_mat, "margin_rate_mat")?;
    let settle_old_opt = convert_opt_f64(settle_price_old, "settle_price_old")?;
    let lu_old_opt = convert_opt_f64(limit_up_old, "limit_up_old")?;
    let ld_old_opt = convert_opt_f64(limit_down_old, "limit_down_old")?;
    let iu_old_opt = match is_unilateral_old {
        Some(arr) => {
            let mat = view_to_fortran_bool(arr.as_array());
            if mat.dim() != (t, n) {
                return Err(PyValueError::new_err(format!(
                    "可选矩阵 is_unilateral_old 维度 {:?} 必须与主矩阵 ({t}, {n}) 一致",
                    mat.dim()
                )));
            }
            Some(mat)
        }
        None => None,
    };

    if specs.len() != n {
        return Err(PyValueError::new_err(format!(
            "specs 长度 ({}) 必须与标的列数 N ({}) 严格相等",
            specs.len(),
            n
        )));
    }

    let mut rust_specs = Vec::with_capacity(n);
    for d in specs {
        let symbol: String = d
            .get_item("symbol")?
            .map(|v| v.extract())
            .unwrap_or(Ok("".to_string()))?;
        let multiplier: f64 = d
            .get_item("multiplier")?
            .map(|v| v.extract())
            .unwrap_or(Ok(10.0))?;
        let margin_rate: f64 = d
            .get_item("margin_rate")?
            .map(|v| v.extract())
            .unwrap_or(Ok(0.10))?;
        let fee_type_str: String = d
            .get_item("fee_type")?
            .map(|v| v.extract())
            .unwrap_or(Ok("rate".to_string()))?;
        let open_fee: f64 = d
            .get_item("open_fee")?
            .map(|v| v.extract())
            .unwrap_or(Ok(0.00005))?;
        let close_fee: f64 = d
            .get_item("close_fee")?
            .map(|v| v.extract())
            .unwrap_or(Ok(0.00005))?;
        let close_today_fee: f64 = d
            .get_item("close_today_fee")?
            .map(|v| v.extract())
            .unwrap_or(Ok(close_fee))?;
        let tick_size: f64 = d
            .get_item("tick_size")?
            .map(|v| v.extract())
            .unwrap_or(Ok(1.0))?;
        let slip_ticks: f64 = d
            .get_item("slip_ticks")?
            .map(|v| v.extract())
            .unwrap_or(Ok(1.0))?;

        rust_specs.push(SymbolSpec {
            symbol,
            multiplier,
            margin_rate,
            fee_type: FeeType::parse(&fee_type_str),
            open_fee,
            close_fee,
            close_today_fee,
            tick_size,
            slip_ticks,
        });
    }

    let cfg = FuturesBacktestConfig {
        init_cash,
        max_margin_ratio,
        margin_safety_multiplier,
        lot_rounding: RoundingMode::parse(lot_rounding),
        flat_fee_rate,
        slip_bps,
    };

    let res = py.allow_threads(move || {
        let dyn_inputs = FuturesDynamicInputs {
            multiplier: mult_opt.as_ref(),
            prev_multiplier: prev_mult_opt.as_ref(),
            margin_rate: margin_opt.as_ref(),
            settle_price_old: settle_old_opt.as_ref(),
            limit_up_old: lu_old_opt.as_ref(),
            limit_down_old: ld_old_opt.as_ref(),
            is_unilateral_old: iu_old_opt.as_ref(),
        };
        run_futures_backtest_v2_impl(
            &w_mat,
            &ep_mat,
            &epo_mat,
            &sp_mat,
            &lu_mat,
            &ld_mat,
            &iu_mat,
            &ir_mat,
            &rust_specs,
            &cfg,
            &dyn_inputs,
        )
    });

    let out = PyDict::new_bound(py);
    out.set_item("equity", PyArray1::from_vec_bound(py, res.equity))?;
    out.set_item("returns", PyArray1::from_vec_bound(py, res.returns))?;
    out.set_item("cash", PyArray1::from_vec_bound(py, res.cash))?;
    out.set_item("margin_used", PyArray1::from_vec_bound(py, res.margin_used))?;
    out.set_item("leverage", PyArray1::from_vec_bound(py, res.leverage))?;
    out.set_item("gross_pnl", PyArray1::from_vec_bound(py, res.gross_pnl))?;
    out.set_item("net_pnl", PyArray1::from_vec_bound(py, res.net_pnl))?;
    out.set_item("fee", PyArray1::from_vec_bound(py, res.fee))?;
    out.set_item("slippage", PyArray1::from_vec_bound(py, res.slippage))?;
    out.set_item("roll_cost", PyArray1::from_vec_bound(py, res.roll_cost))?;
    out.set_item("turnover", PyArray1::from_vec_bound(py, res.turnover))?;
    out.set_item(
        "positions",
        PyArray2::from_owned_array_bound(py, res.positions),
    )?;
    out.set_item(
        "pending_roll_positions",
        PyArray2::from_owned_array_bound(py, res.pending_roll_positions),
    )?;
    out.set_item(
        "blocked_orders",
        PyArray1::from_vec_bound(py, res.blocked_orders),
    )?;
    out.set_item(
        "blocked_limit_up",
        PyArray1::from_vec_bound(py, res.blocked_limit_up),
    )?;
    out.set_item(
        "blocked_limit_down",
        PyArray1::from_vec_bound(py, res.blocked_limit_down),
    )?;
    out.set_item(
        "blocked_unilateral",
        PyArray1::from_vec_bound(py, res.blocked_unilateral),
    )?;
    out.set_item(
        "blocked_no_volume",
        PyArray1::from_vec_bound(py, res.blocked_no_volume),
    )?;
    out.set_item(
        "blocked_roll",
        PyArray1::from_vec_bound(py, res.blocked_roll),
    )?;
    out.set_item("trade_count", PyArray1::from_vec_bound(py, res.trade_count))?;
    out.set_item("roll_count", PyArray1::from_vec_bound(py, res.roll_count))?;
    out.set_item(
        "long_notional",
        PyArray1::from_vec_bound(py, res.long_notional),
    )?;
    out.set_item(
        "short_notional",
        PyArray1::from_vec_bound(py, res.short_notional),
    )?;
    out.set_item(
        "net_exposure",
        PyArray1::from_vec_bound(py, res.net_exposure),
    )?;

    let m = PyDict::new_bound(py);
    m.set_item("total_return", res.metrics.total_return)?;
    m.set_item("annual_return", res.metrics.annual_return)?;
    m.set_item("annual_volatility", res.metrics.annual_volatility)?;
    m.set_item("sharpe", res.metrics.sharpe)?;
    m.set_item("sortino", res.metrics.sortino)?;
    m.set_item("calmar", res.metrics.calmar)?;
    m.set_item("max_drawdown", res.metrics.max_drawdown)?;
    m.set_item("max_drawdown_days", res.metrics.max_drawdown_days)?;
    m.set_item("win_rate", res.metrics.win_rate)?;
    m.set_item("profit_loss_ratio", res.metrics.profit_loss_ratio)?;
    m.set_item("daily_turnover_mean", res.metrics.daily_turnover_mean)?;
    m.set_item("annual_turnover", res.metrics.annual_turnover)?;
    m.set_item("total_fees", res.metrics.total_fees)?;
    m.set_item("total_slippage", res.metrics.total_slippage)?;
    m.set_item("total_roll_cost", res.metrics.total_roll_cost)?;
    m.set_item("max_margin_utilization", res.metrics.max_margin_utilization)?;
    m.set_item("max_leverage", res.metrics.max_leverage)?;
    m.set_item("avg_margin_utilization", res.metrics.avg_margin_utilization)?;
    m.set_item("avg_leverage", res.metrics.avg_leverage)?;
    m.set_item("total_trades", res.metrics.total_trades)?;
    m.set_item("total_rolls", res.metrics.total_rolls)?;
    m.set_item("total_blocked_orders", res.metrics.total_blocked_orders)?;
    m.set_item("total_blocked_limit_up", res.metrics.total_blocked_limit_up)?;
    m.set_item(
        "total_blocked_limit_down",
        res.metrics.total_blocked_limit_down,
    )?;
    m.set_item(
        "total_blocked_unilateral",
        res.metrics.total_blocked_unilateral,
    )?;
    m.set_item(
        "total_blocked_no_volume",
        res.metrics.total_blocked_no_volume,
    )?;
    m.set_item("total_blocked_roll", res.metrics.total_blocked_roll)?;
    m.set_item("forced_deleverage_days", res.metrics.forced_deleverage_days)?;
    m.set_item("is_bankrupt", res.metrics.is_bankrupt)?;
    out.set_item("metrics", m)?;

    Ok(out)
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
                return Err(PyValueError::new_err(format!(
                    "后处理算子 '{op_name}' 的 x2 维度 {:?} 与 x1 维度 ({t}, {n}) 不一致",
                    v.dim()
                )));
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
                    return Err(PyValueError::new_err(format!(
                        "后处理算子 '{op_name}' 的暴露矩阵维度 {:?} 与 x1 维度 ({t}, {n}) 不一致",
                        av.dim()
                    )));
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

    let out = res_mat.map_err(PyValueError::new_err)?;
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
        return Err(PyValueError::new_err(
            "build_forward_labels 所有输入矩阵维度必须完全一致 (T, N)",
        ));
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

/// 执行 A 股持仓级向量化回测状态机（T+1、100 股整手买入/清仓零股、涨跌停阻断、停牌盯市、非对称税费）。
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    target_weights,
    exec_price,
    close_price,
    can_buy_mask,
    can_sell_mask,
    is_suspended,
    benchmark_returns=None,
    init_cash=10000000.0,
    lot_size=100,
    t_plus_one=true,
    allow_short=false,
    commission_rate=0.0001,
    min_commission=5.0,
    stamp_duty_rate=0.0005,
    transfer_fee_rate=0.00001,
    slip_ticks=1.0,
    tick_size=0.01,
    slip_bps=0.0,
    flat_fee_rate=0.0
))]
pub fn run_stock_backtest<'py>(
    py: Python<'py>,
    target_weights: PyReadonlyArray2<'_, f64>,
    exec_price: PyReadonlyArray2<'_, f64>,
    close_price: PyReadonlyArray2<'_, f64>,
    can_buy_mask: PyReadonlyArray2<'_, bool>,
    can_sell_mask: PyReadonlyArray2<'_, bool>,
    is_suspended: PyReadonlyArray2<'_, bool>,
    benchmark_returns: Option<PyReadonlyArray1<'_, f64>>,
    init_cash: f64,
    lot_size: i64,
    t_plus_one: bool,
    allow_short: bool,
    commission_rate: f64,
    min_commission: f64,
    stamp_duty_rate: f64,
    transfer_fee_rate: f64,
    slip_ticks: f64,
    tick_size: f64,
    slip_bps: f64,
    flat_fee_rate: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let w_mat = view_to_fortran_f64(target_weights.as_array());
    let ep_mat = view_to_fortran_f64(exec_price.as_array());
    let cp_mat = view_to_fortran_f64(close_price.as_array());
    let cb_mat = view_to_fortran_bool(can_buy_mask.as_array());
    let cs_mat = view_to_fortran_bool(can_sell_mask.as_array());
    let sp_mat = view_to_fortran_bool(is_suspended.as_array());
    let bench_vec: Option<Vec<f64>> = benchmark_returns.map(|b| b.as_array().to_vec());

    let cfg = StockBacktestConfig {
        init_cash,
        lot_size,
        t_plus_one,
        allow_short,
        commission_rate,
        min_commission,
        stamp_duty_rate,
        transfer_fee_rate,
        slip_ticks,
        tick_size,
        slip_bps,
        flat_fee_rate,
    };

    let res = py
        .allow_threads(move || {
            run_stock_backtest_impl(
                &w_mat,
                &ep_mat,
                &cp_mat,
                &cb_mat,
                &cs_mat,
                &sp_mat,
                bench_vec.as_deref(),
                &cfg,
            )
        })
        .map_err(PyValueError::new_err)?;

    let out = PyDict::new_bound(py);
    out.set_item("equity", PyArray1::from_vec_bound(py, res.equity))?;
    out.set_item("returns", PyArray1::from_vec_bound(py, res.returns))?;
    out.set_item("cash", PyArray1::from_vec_bound(py, res.cash))?;
    out.set_item("leverage", PyArray1::from_vec_bound(py, res.leverage))?;
    out.set_item("gross_pnl", PyArray1::from_vec_bound(py, res.gross_pnl))?;
    out.set_item("net_pnl", PyArray1::from_vec_bound(py, res.net_pnl))?;
    out.set_item("fee", PyArray1::from_vec_bound(py, res.fee))?;
    out.set_item("slippage", PyArray1::from_vec_bound(py, res.slippage))?;
    out.set_item("tax", PyArray1::from_vec_bound(py, res.tax))?;
    out.set_item("turnover", PyArray1::from_vec_bound(py, res.turnover))?;
    out.set_item(
        "blocked_orders",
        PyArray1::from_vec_bound(py, res.blocked_orders),
    )?;
    out.set_item("blocked_t1", PyArray1::from_vec_bound(py, res.blocked_t1))?;
    out.set_item(
        "blocked_susp",
        PyArray1::from_vec_bound(py, res.blocked_susp),
    )?;
    out.set_item(
        "blocked_limit",
        PyArray1::from_vec_bound(py, res.blocked_limit),
    )?;
    out.set_item(
        "excess_returns",
        PyArray1::from_vec_bound(py, res.excess_returns),
    )?;
    out.set_item(
        "positions",
        PyArray2::from_owned_array_bound(py, res.positions),
    )?;

    let m = PyDict::new_bound(py);
    m.set_item("total_return", res.metrics.total_return)?;
    m.set_item("annual_return", res.metrics.annual_return)?;
    m.set_item("annual_volatility", res.metrics.annual_volatility)?;
    m.set_item("sharpe", res.metrics.sharpe)?;
    m.set_item("sortino", res.metrics.sortino)?;
    m.set_item("calmar", res.metrics.calmar)?;
    m.set_item("max_drawdown", res.metrics.max_drawdown)?;
    m.set_item("max_drawdown_days", res.metrics.max_drawdown_days)?;
    m.set_item("win_rate", res.metrics.win_rate)?;
    m.set_item("profit_loss_ratio", res.metrics.profit_loss_ratio)?;
    m.set_item("daily_turnover_mean", res.metrics.daily_turnover_mean)?;
    m.set_item("annual_turnover", res.metrics.annual_turnover)?;
    m.set_item("total_fees", res.metrics.total_fees)?;
    m.set_item("total_slippage", res.metrics.total_slippage)?;
    m.set_item("total_tax", res.metrics.total_tax)?;
    m.set_item("total_blocked_orders", res.metrics.total_blocked_orders)?;
    m.set_item("total_blocked_t1", res.metrics.total_blocked_t1)?;
    m.set_item("total_blocked_susp", res.metrics.total_blocked_susp)?;
    m.set_item("total_blocked_limit", res.metrics.total_blocked_limit)?;
    m.set_item("max_leverage", res.metrics.max_leverage)?;
    m.set_item("stat_start", res.metrics.stat_start)?;
    m.set_item("n_active_days", res.metrics.n_active_days)?;
    m.set_item("metrics_schema_version", "active_v1")?;
    let aliases = PyDict::new_bound(py);
    aliases.set_item("annual_excess_return", "annualized_active_return")?;
    aliases.set_item("excess_sharpe", "information_ratio")?;
    m.set_item("metric_aliases", aliases)?;
    m.set_item("benchmark_available", res.metrics.benchmark_available)?;
    m.set_item(
        "annualized_active_return",
        res.metrics.annualized_active_return,
    )?;
    m.set_item(
        "annualized_relative_return",
        res.metrics.annualized_relative_return,
    )?;
    m.set_item("tracking_error", res.metrics.tracking_error)?;
    m.set_item("information_ratio", res.metrics.information_ratio)?;
    m.set_item("active_max_drawdown", res.metrics.active_max_drawdown)?;
    m.set_item("additive_max_drawdown", res.metrics.additive_max_drawdown)?;
    m.set_item("bench_total_return", res.metrics.bench_total_return)?;
    m.set_item("bench_annual_return", res.metrics.bench_annual_return)?;
    m.set_item("annual_excess_return", res.metrics.annual_excess_return)?;
    m.set_item("excess_sharpe", res.metrics.excess_sharpe)?;
    out.set_item("metrics", m)?;

    Ok(out)
}
