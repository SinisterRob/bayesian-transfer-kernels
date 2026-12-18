//! Prequential comparisons and calibration diagnostics.
use crate::*;
/// Losses scored before observing the next outcome.
#[derive(Debug, Clone, Copy)]
pub struct Comparison {
    /// Loss under the target-only model.
    pub baseline: f64,
    /// Loss under transfer.
    pub transferred: f64,
}
impl Comparison {
    /// Compare two frozen predictive laws on the same outcome and observation design.
    pub fn score<Y>(
        baseline: &impl PosteriorPredictive<Outcome = Y>,
        transferred: &impl PosteriorPredictive<Outcome = Y>,
        outcome: &Y,
    ) -> Result<Self> {
        Ok(Self {
            baseline: -baseline.log_predictive(outcome)?,
            transferred: -transferred.log_predictive(outcome)?,
        })
    }
    /// Positive values indicate negative transfer.
    pub fn delta(&self) -> f64 {
        self.transferred - self.baseline
    }
}
/// Evaluate two priors on identical observations, scoring before each update.
pub fn sequential<M: BayesianModel>(
    mut baseline: M,
    mut transferred: M,
    data: &[M::Observation],
) -> Result<Vec<Comparison>> {
    let mut rows = vec![];
    for y in data {
        rows.push(Comparison::score(&baseline, &transferred, y)?);
        baseline = baseline.update(y)?;
        transferred = transferred.update(y)?;
    }
    Ok(rows)
}
/// Fit a fresh population prior excluding each entire task. Rows retain input order.
pub fn leave_one_task_out<M: BayesianModel>(
    baseline: &M,
    tasks: &[Vec<M::Observation>],
    fit: impl Fn(&[&[M::Observation]]) -> Result<M>,
) -> Result<Vec<Vec<Comparison>>> {
    if tasks.len() < 2 || tasks.iter().any(Vec::is_empty) {
        return Err(Error::Shape);
    }
    tasks
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let train: Vec<_> = tasks
                .iter()
                .enumerate()
                .filter_map(|(j, s)| (i != j).then_some(s.as_slice()))
                .collect();
            sequential(baseline.clone(), fit(&train)?, t)
        })
        .collect()
}
/// Gaussian predictive calibration for one realized outcome.
#[derive(Debug, Clone, Copy)]
pub struct Calibration {
    /// Probability integral transform.
    pub pit: f64,
    /// Central predictive interval includes the outcome.
    pub covered: bool,
    /// Two-sided predictive tail probability.
    pub conflict_p: f64,
}
/// Evaluate a predictive distribution, including observation noise.
pub fn calibration(p: Normal, y: f64, level: f64) -> Result<Calibration> {
    if unit(level)? == 0. || level == 1. {
        return Err(Error::Invalid("interior level required"));
    }
    let pit = p.cdf(y)?;
    let conflict_p = 2. * cdf(-((y - p.mean) / p.variance.sqrt()).abs());
    Ok(Calibration {
        pit,
        covered: conflict_p >= 1. - level,
        conflict_p,
    })
}
/// Prior precision in units of measurements with the specified noise variance.
pub fn effective_observations(p: Normal, noise: f64) -> Result<f64> {
    finite(pos(noise)? / p.variance)
}

/// Expected log loss of a Gaussian forecast after a fixed number of observations.
/// All observations, including the future outcome, independently have the same
/// unknown mean and known noise variance. Shift is measured from the prior mean.
#[derive(Debug, Clone, Copy)]
pub struct GaussianRisk {
    centered: f64,
    penalty: f64,
    n: u32,
    noise: f64,
}
impl GaussianRisk {
    /// Construct the risk curve for a fixed Gaussian prior. Zero observations are allowed.
    pub fn new(prior_variance: f64, noise: f64, n: u32) -> Result<Self> {
        let v = pos(prior_variance)?;
        pos(noise)?;
        let (source, target, posterior) = if n == 0 {
            (1., 0., v)
        } else {
            let r = pos(noise / f64::from(n))?;
            let scale = v.max(r);
            let denom = v / scale + r / scale;
            (r / scale / denom, v / scale / denom, v.min(r) / denom)
        };
        let predictive = pos(noise + posterior)?;
        let sampling = if n == 0 {
            0.
        } else {
            target.powi(2) * (noise / f64::from(n))
        };
        let centered =
            finite(0.5 * (LOG_TAU + predictive.ln() + noise / predictive + sampling / predictive))?;
        let penalty = pos(0.5 * (source / predictive.sqrt()).powi(2))?;
        Ok(Self {
            centered,
            penalty,
            n,
            noise,
        })
    }
    /// Expected negative log predictive density in nats.
    pub fn loss(self, shift: f64) -> Result<f64> {
        finite(self.centered + self.penalty * finite(shift)? * shift)
    }
    /// Unique positive crossing with a comparator centered at the same prior mean.
    /// None means no isolated positive crossing. Noise and prefix length must match.
    pub fn crossing(self, other: Self) -> Result<Option<f64>> {
        if self.n != other.n || self.noise != other.noise {
            return Err(Error::Incompatible);
        }
        let a = other.centered - self.centered;
        let b = self.penalty - other.penalty;
        if a == 0. || b == 0. || a.signum() != b.signum() {
            return Ok(None);
        }
        Ok(Some(pos(a.abs().sqrt() / b.abs().sqrt())?))
    }
}
