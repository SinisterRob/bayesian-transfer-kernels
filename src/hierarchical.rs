//! Empirical Bayes estimates from independent task summaries.
use crate::*;
/// Method-of-moments population prior for latent means observed with known variances.
/// Subtracts mean measurement variance from the sample variance of estimates.
/// Returns Undefined at the zero-heterogeneity boundary.
pub fn fit_normal(tasks: &[Normal]) -> Result<TransferResult<Normal>> {
    if tasks.len() < 2 {
        return Err(Error::Undefined);
    }
    let n = tasks.len() as f64;
    let m = finite(sum(tasks.iter().map(|x| x.mean / n)))?;
    let v = finite(sum(tasks
        .iter()
        .map(|x| (x.mean - m).powi(2) / (n - 1.) - x.variance / n)))?;
    if v <= 0. {
        return Err(Error::Undefined);
    }
    Ok(TransferResult {
        prior: Normal::new(m, v)?,
        weights: vec![1. / n; tasks.len()],
        approximate: true,
    })
}
/// Moment fit to independent task counts with unequal known exposures.
pub fn fit_rates(tasks: &[Count]) -> Result<TransferResult<GammaPoisson>> {
    let mut estimates = Vec::new();
    for t in tasks {
        let r = count(t.events)? / pos(t.exposure)?;
        estimates.push((r, r / t.exposure));
    }
    if tasks.len() < 2 {
        return Err(Error::Undefined);
    }
    let n = tasks.len() as f64;
    let m = finite(sum(estimates.iter().map(|(r, _)| r / n)))?;
    let v = finite(sum(estimates
        .iter()
        .map(|(r, s)| (r - m).powi(2) / (n - 1.) - s / n)))?;
    if v <= 0. {
        return Err(Error::Undefined);
    }
    Ok(TransferResult {
        prior: GammaPoisson::new(m * (m / v), m / v)?,
        weights: vec![1. / n; tasks.len()],
        approximate: true,
    })
}
