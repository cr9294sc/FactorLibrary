//! FactorLibrary Rust 极速计算内核 (`factorlib_core`)。
//!
//! 模块组成：
//! - `nan`：NaN 安全浮点运算与双栈 $O(1)$ Welford 状态机
//! - `panel`：Fortran 列优先面板矩阵容器与未来标签隔离
//! - `ops`：128 个逐元素、时序滚动、横截面、分组与变参多元回归向量化算子\n//!   （完整覆盖 `docs/factorlab_mcp_catalog.md` 的 106 个 FactorLab 1d 算子）
//! - `expr`：DSL 词法/语法分析器、强类型检查、代数规范化与子表达式 LRU 缓存
//! - `py`：PyO3 导出类 `Engine` 与工具函数

#![allow(clippy::useless_conversion)]
#![cfg_attr(not(test), deny(clippy::unwrap_used))]

pub mod backtest;
pub mod error;
pub mod expr;
pub mod labels;
pub mod metrics;
pub mod nan;
pub mod ops;
pub mod panel;
pub mod py;

use pyo3::prelude::*;

#[pymodule]
fn factorlib_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<py::PyEngine>()?;
    m.add_class::<py::PyStockLedger>()?;
    m.add_function(wrap_pyfunction!(py::parse_and_canonicalize, m)?)?;
    m.add_function(wrap_pyfunction!(py::check_expr, m)?)?;
    m.add_function(wrap_pyfunction!(py::list_operators, m)?)?;
    m.add_function(wrap_pyfunction!(py::calc_ic, m)?)?;
    m.add_function(wrap_pyfunction!(py::calc_quantile_returns, m)?)?;
    m.add_function(wrap_pyfunction!(py::calc_top_quantile_turnover, m)?)?;
    m.add_function(wrap_pyfunction!(py::calc_turnover, m)?)?;
    m.add_function(wrap_pyfunction!(py::calc_pairwise_correlation, m)?)?;
    m.add_function(wrap_pyfunction!(py::calc_correlation_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(py::calc_spanning_test, m)?)?;
    m.add_function(wrap_pyfunction!(py::run_fast_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(py::run_futures_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(py::run_stock_backtest, m)?)?;
    m.add_function(wrap_pyfunction!(py::build_forward_labels, m)?)?;
    m.add_function(wrap_pyfunction!(py::compound_forward_labels, m)?)?;
    m.add_function(wrap_pyfunction!(py::apply_postprocess_op, m)?)?;
    Ok(())
}
