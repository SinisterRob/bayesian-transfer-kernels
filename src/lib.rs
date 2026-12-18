#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs, clippy::unwrap_used, clippy::expect_used, clippy::panic)]
pub mod adaptive;
pub mod conjugate;
pub mod cross_family;
pub mod diagnostics;
pub mod distributions;
pub mod dynamics;
pub mod error;
pub mod exchange;
pub mod fusion;
pub mod gaussian;
pub mod hierarchical;
pub mod learned;
pub mod multifidelity;
mod numerics;
pub mod predictive;
pub mod regression;
pub mod scoring;
pub mod transfer;
/// Common models, operators, and traits.
pub mod prelude {
    pub use crate::{
        conjugate::*, cross_family::*, diagnostics::*, distributions::*, error::*, hierarchical::*,
        predictive::*, scoring::*, transfer::*,
    };
}
use numerics::*;
use prelude::*;
