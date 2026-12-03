use thiserror::Error;

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum StatError {
    #[error("empty data")]
    EmptyData,

    #[error("insufficient data: at least {required} values required, got {got}")]
    InsufficientData { required: usize, got: usize },

    #[error("length mismatch: {a} and {b}")]
    LengthMismatch { a: usize, b: usize },

    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("numerical error: {0}")]
    Numerical(String),
}
