//! Combine approximations of different cost and accuracy.
//!
//! [CoKriging] predicts a response at an input. [Pilot] designs a two-model
//! control variate for a population mean. [multilevel] estimates a finest-level
//! expectation from independent batches of coupled differences.
//! Sampling and simulator execution stay with the caller.
mod sampling;
mod surrogate;
pub use sampling::*;
pub use surrogate::*;
