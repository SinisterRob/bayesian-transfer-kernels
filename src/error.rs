//! Errors returned by all checked operations.
/// Input and numerical failures.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Error {
    /// A parameter is outside its mathematical support.
    Invalid(&'static str),
    /// Incompatible dimensions.
    Shape,
    /// An invalid symmetric covariance or scale matrix.
    Covariance,
    /// Values exceed numerical range or iteration failed.
    Numerical,
    /// A requested moment or fit is undefined.
    Undefined,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
/// Checked kernel result.
pub type Result<T> = std::result::Result<T, Error>;
