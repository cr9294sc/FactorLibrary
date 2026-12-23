//! Python 异常契约（PyO3 自身的参数提取错误仍由 PyO3 处理）。
//!
//! - Engine 构造、表达式解析/类型/禁用标签、指标与标签矩阵形状、后处理参数和
//!   三种回测校验失败均抛 ValueError。查找不到字段或标签时抛 KeyError。
//! - 数值计算、缓存或线程池等内部状态异常抛 RuntimeError。
//! - eval / canonicalize 直接抛错。eval_batch / canonicalize_batch 按输入顺序
//!   抛首个错误。eval_batch_safe 在求值失败位置填 None，eval_gp_batch 逐项
//!   返回 valid=false 与 error。公共参数和结果导出失败仍中断整批。
//! - check_expr / validate_expr 将 DSL 诊断写入 valid 和 error，不抛领域异常。

use crate::error::CoreError;
use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyValueError};
use pyo3::PyErr;

impl From<CoreError> for PyErr {
    fn from(err: CoreError) -> Self {
        match err {
            CoreError::MissingField(_) | CoreError::MissingLabel(_) => {
                PyKeyError::new_err(err.to_string())
            }
            CoreError::Shape(_)
            | CoreError::Parse(_)
            | CoreError::Type(_)
            | CoreError::InvalidArgument(_)
            | CoreError::Backtest(_) => PyValueError::new_err(err.to_string()),
            CoreError::Numerical(_) | CoreError::Cache(_) | CoreError::State(_) => {
                PyRuntimeError::new_err(err.to_string())
            }
        }
    }
}
