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
        rows.push(Comparison {
            baseline: LogLoss.loss(&baseline, y)?,
            transferred: LogLoss.loss(&transferred, y)?,
        });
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
