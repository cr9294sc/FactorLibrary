use super::array::{arc_matrix_to_pyarray, view_to_fortran_bool, view_to_fortran_f64};
use super::metrics::{
    canon_result_to_pydict, ic_metrics_to_pydict, quantile_metrics_to_pydict,
    spanning_metrics_to_pydict, top_quantile_turnover_to_pydict, turnover_metrics_to_pydict,
};
use crate::error::CoreError;
use crate::expr::cache::SubExprCache;
use crate::expr::canon::{canonicalize, CanonResult};
use crate::expr::eval::{eval_batch_str, eval_expr_str, EvalError};
use crate::expr::parser::parse_expr;
use crate::expr::typecheck::{collect_type_warnings, typecheck_factor_expr};
use crate::metrics::corr::{
    calc_daily_factor_correlation_with_scratch, cross_correlation_matrix,
    cross_correlation_pairwise, cross_correlation_prepared_seq, CorrScratch, PreparedCandidate,
    PreparedFactor,
};
use crate::metrics::ic::{calc_ic_metrics, calc_ic_series};
use crate::metrics::quantile::{
    calc_quantile_metrics, calc_top_quantile_turnover as rust_calc_top_quantile_turnover,
};
use crate::metrics::spanning::calc_spanning_metrics;
use crate::metrics::turnover::calc_turnover_metrics;
use crate::panel::Panel;
use ndarray::{s, Array2, ArrayView2};
use numpy::{PyArray2, PyReadonlyArray2};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::collections::HashMap;
use std::sync::Arc;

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
                CoreError::InvalidArgument(format!("字段 '{key}' 必须为二维 float64 NumPy 数组"))
            })?;
            let f_mat = view_to_fortran_f64(arr_ro.as_array());
            fields_map.insert(key, Arc::new(f_mat));
        }

        let mut labels_map: HashMap<String, Arc<Array2<f64>>> = HashMap::new();
        if let Some(lbl_dict) = labels {
            for (k, v) in lbl_dict.iter() {
                let key: String = k.extract()?;
                let arr_ro: PyReadonlyArray2<'_, f64> = v.extract().map_err(|_| {
                    CoreError::InvalidArgument(format!(
                        "标签 '{key}' 必须为二维 float64 NumPy 数组"
                    ))
                })?;
                let f_mat = view_to_fortran_f64(arr_ro.as_array());
                labels_map.insert(key, Arc::new(f_mat));
            }
        }

        let panel = Panel::new(dates_vec, symbols_vec, fields_map, mask_arr, labels_map)
            .map_err(CoreError::from)?;

        let pool = if n_threads > 0 {
            let tp = ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .map_err(|e| CoreError::State(format!("构建 Rayon 线程池失败: {e}")))?;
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

        let mat_arc = res.map_err(CoreError::from)?;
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
        let batch_results = self.evaluate_batch(py, &exprs, use_cache, canonicalize);
        let out_list = PyList::empty_bound(py);
        for res in batch_results {
            let mat_arc = res.map_err(CoreError::from)?;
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
        let batch_results = self.evaluate_batch(py, &exprs, use_cache, canonicalize);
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
        let ast = parse_expr(expr).map_err(CoreError::from)?;
        let fields = self.panel.field_names_set();
        let labels = self.panel.label_names_set();
        let ret_ty =
            typecheck_factor_expr(&ast, Some(&fields), Some(&labels)).map_err(CoreError::from)?;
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

        let results: Vec<Result<(CanonResult, &'static str), CoreError>> =
            py.allow_threads(move || {
                let work = || {
                    exprs
                        .par_iter()
                        .map(|e| {
                            let ast = parse_expr(e)?;
                            let ty = typecheck_factor_expr(&ast, Some(&fields), Some(&labels))?;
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
            let (cr, ty_str) = item?;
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
                CoreError::MissingLabel(format!("未在面板中找到预测标签: '{label_name}'"))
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
            return Err(CoreError::InvalidArgument("n_quantiles 必须 >= 2".into()).into());
        }
        let ret_arc = self.return_label(ret_name, None)?;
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
            return Err(CoreError::InvalidArgument("n_quantiles 必须 >= 2".into()).into());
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
            return Err(CoreError::InvalidArgument("n_quantiles 必须 >= 2".into()).into());
        }
        let label_arc = self
            .panel
            .labels
            .get(label_name)
            .ok_or_else(|| {
                CoreError::MissingLabel(format!("未在面板中找到预测标签: '{label_name}'"))
            })?
            .clone();
        let ret_arc = self.return_label(ret_name, Some(&label_arc))?;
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
            return Err(CoreError::Shape("factor_a 与 factor_b 的行切片维度不一致".into()).into());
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
            return Err(CoreError::InvalidArgument("无效的行切片范围".into()).into());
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

        let label_mat = self.panel.labels.get(label_name).ok_or_else(|| {
            CoreError::MissingLabel(format!("Engine 中不存在标签 '{label_name}'"))
        })?;
        let label_sub = label_mat.slice(s![s_row..e_row, ..]);
        let mask_sub = self.panel.universe_mask.slice(s![s_row..e_row, ..]);

        let mut b_views: Vec<ArrayView2<'_, f64>> = Vec::with_capacity(benchmarks.len());
        for b in &benchmarks {
            let v = b.as_array();
            let (sliced, sb, eb) = self.align_factor_view(v, Some(s_row), Some(e_row))?;
            if (sb, eb) != (s_row, e_row) {
                return Err(
                    CoreError::Shape("benchmark 与 target 的行切片区间不一致".into()).into(),
                );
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
                CoreError::MissingLabel(format!("未在面板中找到预测标签: '{label_name}'"))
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
    // 仅省略 ret_name 时才按既有默认顺序选择收益标签。
    fn return_label<'a>(
        &'a self,
        ret_name: Option<&str>,
        fallback: Option<&'a Arc<Array2<f64>>>,
    ) -> Result<&'a Arc<Array2<f64>>, CoreError> {
        let labels = &self.panel.labels;
        let selected = match ret_name {
            Some(name) => labels.get(name),
            None => labels
                .get("y_1")
                .or_else(|| labels.get("r_exec_next"))
                .or(fallback),
        };
        selected.ok_or_else(|| {
            CoreError::MissingLabel(format!(
                "未在面板中找到用于分位数评估的收益标签: '{}'",
                ret_name.unwrap_or("y_1")
            ))
        })
    }

    fn evaluate_batch(
        &self,
        py: Python<'_>,
        exprs: &[String],
        use_cache: bool,
        canonicalize: bool,
    ) -> Vec<Result<Arc<Array2<f64>>, EvalError>> {
        let cache = use_cache.then_some(self.cache.as_ref());
        py.allow_threads(|| {
            let work = || eval_batch_str(exprs, &self.panel, cache, canonicalize);
            match &self.pool {
                Some(pool) => pool.install(work),
                None => work(),
            }
        })
    }

    fn resolve_factor_mat<'py>(
        &self,
        py: Python<'py>,
        factor_obj: &Bound<'py, PyAny>,
    ) -> PyResult<Array2<f64>> {
        if let Ok(expr_str) = factor_obj.extract::<String>() {
            let p = Arc::clone(&self.panel);
            let c = Arc::clone(&self.cache);
            let res = py.allow_threads(move || eval_expr_str(&expr_str, &p, Some(&c), false));
            let arc_mat = res.map_err(CoreError::from)?;
            Ok((*arc_mat).clone())
        } else if let Ok(ro_arr) = factor_obj.extract::<PyReadonlyArray2<'_, f64>>() {
            Ok(view_to_fortran_f64(ro_arr.as_array()))
        } else {
            Err(CoreError::InvalidArgument(
                "factor 必须为 DSL 表达式文本或二维 float64 NumPy 数组".into(),
            )
            .into())
        }
    }

    fn align_factor_view<'a>(
        &self,
        f_view: ArrayView2<'a, f64>,
        start_row: Option<usize>,
        end_row: Option<usize>,
    ) -> Result<(ArrayView2<'a, f64>, usize, usize), CoreError> {
        let (panel_t, panel_n) = self.panel.shape();
        let (f_t, f_n) = f_view.dim();
        if f_n != panel_n {
            return Err(CoreError::Shape(format!(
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
            return Err(CoreError::InvalidArgument(format!(
                "无效的行切片范围: [{s_row}, {e_row}), 面板总行数={panel_t}"
            )));
        }
        let expected_sub = e_row - s_row;
        if f_t == expected_sub {
            Ok((f_view, s_row, e_row))
        } else if f_t == panel_t {
            Ok((f_view.slice_move(s![s_row..e_row, ..]), s_row, e_row))
        } else {
            Err(CoreError::Shape(format!(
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
        let (view, start, end) = self.align_factor_view(f_mat.view(), start_row, end_row)?;
        let aligned = if view.dim() == f_mat.dim() {
            f_mat
        } else {
            view_to_fortran_f64(view)
        };
        Ok((aligned, start, end))
    }
}
