//! Errors returned by all checked operations.
/// Input and numerical failures.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Error {
    /// Unsupported, truncated, or noncanonical external record.
    Record,
    /// External record exceeds the published decoding or computation budget.
    Limit,
    /// Required source observations or baseline are unavailable.
    MissingEvidence,
    /// Evidence identity occurs more than once.
    Overlap,
    /// Conditional independence and disjointness were not declared.
    Undeclared,
    /// Incompatible baseline, coordinates, ordering, or likelihood.
    Incompatible,
    /// Reconstructed law disagrees with the supplied posterior.
    ReplayMismatch,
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
