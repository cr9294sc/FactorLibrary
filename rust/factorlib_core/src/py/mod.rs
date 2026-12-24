//! PyO3 绑定。Python 公开符号由 crate 根模块按既有顺序注册。

mod array;
mod backtest;
mod engine;
mod error;
mod metrics;

pub use array::PyArcMatrix;
pub use backtest::{run_fast_backtest, run_futures_backtest, run_stock_backtest, PyStockLedger};
pub use engine::PyEngine;
pub use metrics::{
    apply_postprocess_op, build_forward_labels, calc_correlation_matrix, calc_ic,
    calc_pairwise_correlation, calc_quantile_returns, calc_spanning_test,
    calc_top_quantile_turnover, calc_turnover, check_expr, compound_forward_labels, list_operators,
    parse_and_canonicalize,
};
