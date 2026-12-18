//! Proper predictive losses. Smaller is better.
use crate::*;
/// Loss for one predictive distribution and realization.
pub trait ScoringRule<P, Y> {
    /// Evaluate a loss.
    fn loss(&self, prediction: &P, y: &Y) -> Result<f64>;
}
/// Negative natural log predictive mass or density.
pub struct LogLoss;
impl<P: PosteriorPredictive> ScoringRule<P, P::Outcome> for LogLoss {
    fn loss(&self, p: &P, y: &P::Outcome) -> Result<f64> {
        Ok(-p.log_predictive(y)?)
    }
}
/// Continuous ranked probability score for a Gaussian predictive distribution.
pub struct Crps;
impl ScoringRule<Normal, f64> for Crps {
    fn loss(&self, p: &Normal, y: &f64) -> Result<f64> {
        let sd = p.variance.sqrt();
        let z = (y - p.mean) / sd;
        finite(sd * (z * (2. * cdf(z) - 1.) + 2. * phi(z) - 1. / std::f64::consts::PI.sqrt()))
    }
}
/// CRPS for equally weighted predictive draws, computed in O(n log n).
pub fn empirical_crps(draws: &[f64], y: f64) -> Result<f64> {
    if draws.is_empty() {
        return Err(Error::Shape);
    }
    let mut xs = draws.to_vec();
    let mut scale = finite(y)?.abs();
    for &x in &xs {
        scale = scale.max(finite(x)?.abs())
    }
    if scale == 0. {
        return Ok(0.);
    }
    xs.sort_by(f64::total_cmp);
    let n = xs.len() as f64;
    let z = y / scale;
    finite(
        scale
            * sum(xs.iter().enumerate().map(|(i, x)| {
                let d = x / scale - z;
                let f = if d < 0. {
                    (2. * i as f64 + 1.) / n
                } else {
                    (2. * (n - i as f64) - 1.) / n
                };
                d.abs() * f / n
            })),
    )
}
