//! 跨模块的领域错误。保留内核诊断，异常类型由调用边界决定。

use crate::expr::{eval::EvalError, parser::ParseError, typecheck::TypeError};
use crate::panel::PanelError;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("{0}")]
    Shape(String),
    #[error("{0}")]
    MissingField(String),
    #[error("{0}")]
    MissingLabel(String),
    #[error(transparent)]
    Parse(#[from] ParseError),
    #[error(transparent)]
    Type(TypeError),
    #[error("{0}")]
    InvalidArgument(String),
    #[error("{0}")]
    Backtest(String),
    #[error("{0}")]
    Numerical(String),
    #[error("{0}")]
    Cache(String),
    #[error("{0}")]
    State(String),
}

impl From<TypeError> for CoreError {
    fn from(err: TypeError) -> Self {
        match err {
            TypeError::UnknownField(_) => Self::MissingField(err.to_string()),
            _ => Self::Type(err),
        }
    }
}

impl From<PanelError> for CoreError {
    fn from(err: PanelError) -> Self {
        match err {
            PanelError::FieldNotFound(_) => Self::MissingField(err.to_string()),
            PanelError::DimensionMismatch { .. } => Self::Shape(err.to_string()),
            PanelError::ForbiddenLabelAccess(name) => {
                Self::Type(TypeError::ForbiddenLabelAccess(name))
            }
        }
    }
}

impl From<EvalError> for CoreError {
    fn from(err: EvalError) -> Self {
        match err {
            EvalError::Parse(e) => e.into(),
            EvalError::Type(e) => e.into(),
            EvalError::Panel(e) => e.into(),
            EvalError::ExpectedWindow(_)
            | EvalError::ExpectedConstant(_)
            | EvalError::CannotEvalScalarLeaf(_)
            | EvalError::InvalidNaryArgs { .. }
            | EvalError::DegenerateExpression(_) => Self::InvalidArgument(err.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_fields_and_forbidden_labels_remain_distinct() {
        for err in [
            EvalError::Type(TypeError::UnknownField("missing".into())),
            EvalError::Panel(PanelError::FieldNotFound("missing".into())),
        ] {
            let message = err.to_string();
            let domain = CoreError::from(err);
            assert!(matches!(domain, CoreError::MissingField(_)));
            assert_eq!(domain.to_string(), message);
        }
        let forbidden = EvalError::Panel(PanelError::ForbiddenLabelAccess("y_1".into()));
        assert!(matches!(CoreError::from(forbidden), CoreError::Type(_)));
    }
}
