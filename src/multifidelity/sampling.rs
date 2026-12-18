use crate::{Error, Result, numerics::*};

/// Evaluations on the same random input, including shared latent randomness.
#[derive(Clone, Copy, Debug)]
pub struct Pair {
    /// Cheaper or coarser output.
    pub low: f64,
    /// Reference or next-finer output.
    pub high: f64,
}

/// Mean and estimated sampling variance of that mean.
#[derive(Debug, Clone, Copy)]
pub struct Estimate {
    /// Estimate of the reference expectation.
    pub mean: f64,
    /// Estimated variance of the estimator, not the variance of a single response.
    pub sampling_variance: f64,
}
impl Estimate {
    /// Ordinary Monte Carlo baseline for independent reference runs.
    pub fn direct(samples: &[f64]) -> Result<Self> {
        let stats = Stats::from(samples.iter().copied())?;
        Ok(Self {
            mean: stats.mean,
            sampling_variance: stats.variance / samples.len() as f64,
        })
    }
    /// Estimated Monte Carlo standard error. Excludes simulator bias.
    pub fn standard_error(&self) -> f64 {
        self.sampling_variance.sqrt()
    }
}

struct Stats {
    origin: f64,
    delta: f64,
    mean: f64,
    variance: f64,
}
impl Stats {
    fn centered(&self, x: f64) -> f64 {
        (x - self.origin) - self.delta
    }
    // Center before summing to preserve small fluctuations on a large offset.
    fn from(mut values: impl Clone + ExactSizeIterator<Item = f64>) -> Result<Self> {
        let n = values.len();
        if n < 2 {
            return Err(Error::Invalid("at least two independent samples required"));
        }
        let all = values.clone();
        let origin = finite(values.next().ok_or(Error::Shape)?)?;
        let n = count(n as u64)?;
        let delta = finite(sum(values.map(|x| (x - origin) / n)))?;
        let variance = finite(sum(all.map(|x| ((x - origin) - delta).powi(2))) / (n - 1.))?;
        Ok(Self {
            origin,
            delta,
            mean: finite(origin + delta)?,
            variance,
        })
    }
}

/// Paired pilot statistics used to plan a fresh production experiment.
#[derive(Debug, Clone, Copy)]
pub struct Pilot {
    high_variance: f64,
    explained: f64,
    residual: f64,
    coefficient: f64,
    correlation: Option<f64>,
}
impl Pilot {
    /// Fit a control coefficient on a separate pilot of at least three independent pairs.
    /// The low response need not be unbiased for the reference.
    pub fn fit(pairs: &[Pair]) -> Result<Self> {
        if pairs.len() < 3 {
            return Err(Error::Invalid("at least three pilot pairs required"));
        }
        let low = Stats::from(pairs.iter().map(|p| p.low))?;
        let high = Stats::from(pairs.iter().map(|p| p.high))?;
        let mut pilot = Self {
            high_variance: high.variance,
            explained: 0.,
            residual: high.variance,
            coefficient: 0.,
            correlation: None,
        };
        if low.variance == 0. || high.variance == 0. {
            return Ok(pilot);
        }
        let df = (pairs.len() - 1) as f64;
        let cov = finite(
            sum(pairs
                .iter()
                .map(|p| low.centered(p.low) * high.centered(p.high)))
                / df,
        )?;
        let coefficient = finite(cov / low.variance)?;
        let r = finite(cov / low.variance.sqrt() / high.variance.sqrt())?;
        if r.abs() > 1. + 128. * f64::EPSILON {
            return Err(Error::Numerical);
        }
        pilot.correlation = Some(r.clamp(-1., 1.));
        pilot.coefficient = coefficient;
        pilot.explained = finite(coefficient * cov)?;
        pilot.residual = Stats::from(
            pairs
                .iter()
                .map(|p| high.centered(p.high) - coefficient * low.centered(p.low)),
        )?
        .variance;
        Ok(pilot)
    }
    /// Estimated signed correlation, undefined if either pilot series is constant.
    pub fn correlation(&self) -> Option<f64> {
        self.correlation
    }
    /// Frozen control coefficient. A constant pilot series disables borrowing.
    pub fn coefficient(&self) -> f64 {
        self.coefficient
    }

    /// Estimate from fresh independent pairs and a separate sample of low-only runs
    /// from the same input law. Pilot observations must not be reused.
    pub fn estimate(&self, paired: &[Pair], extra_low: &[f64]) -> Result<Estimate> {
        let extra = Stats::from(extra_low.iter().copied())?;
        let n = paired.len() as f64;
        let k = extra_low.len() as f64;
        let weight = self.coefficient * (k / (n + k));
        let adjusted = Stats::from(
            paired
                .iter()
                .map(|p| p.high - weight * extra.centered(p.low)),
        )?;
        let extra_se = weight * (extra.variance / k).sqrt();
        Ok(Estimate {
            mean: adjusted.mean,
            sampling_variance: finite(adjusted.variance / n + extra_se.powi(2))?,
        })
    }

    /// Choose a production design with integer costs per evaluation (pilot cost excluded).
    /// Compare rounded candidates near the continuous optimum with reference-only sampling.
    /// For up to 100,000 affordable high runs the integer search is exhaustive.
    pub fn plan(&self, budget: u64, high_cost: u64, low_cost: u64) -> Result<Allocation> {
        if high_cost == 0 || low_cost == 0 {
            return Err(Error::Invalid("evaluation cost must be positive"));
        }
        let b = count(budget)?;
        let direct = budget / high_cost;
        if direct < 2 {
            return Err(Error::Invalid("budget cannot fund two reference runs"));
        }
        let baseline = self.high_variance / direct as f64;
        let mut best = Allocation {
            high_runs: direct,
            low_runs: 0,
            cost: direct * high_cost,
            predicted_variance: baseline,
            reference_variance: baseline,
        };
        if self.explained == 0. || low_cost > budget / 4 {
            return Ok(best);
        }
        let max_pairs = (budget - 2 * low_cost) / (high_cost + low_cost);
        if max_pairs < 2 {
            return Ok(best);
        }
        let mut consider = |n: u64| {
            let m = (budget - n * high_cost) / low_cost;
            let v = self.residual / n as f64 + self.explained / m as f64;
            if v < best.predicted_variance {
                best.high_runs = n;
                best.low_runs = m;
                best.cost = n * high_cost + m * low_cost;
                best.predicted_variance = v;
            }
        };
        if direct <= 100_000 {
            for n in 2..=max_pairs {
                consider(n);
            }
        } else {
            let h = high_cost as f64;
            let l = low_cost as f64;
            let ratio = (self.explained / self.residual).sqrt() * (h / l).sqrt();
            let optimum = (b / (h + l * ratio)).clamp(2., max_pairs as f64);
            for n in [2, optimum.floor() as u64, optimum.ceil() as u64, max_pairs] {
                consider(n);
            }
        }
        Ok(best)
    }
}

/// Pilot-based production recommendation. Predicted variances are plug-in estimates.
#[derive(Debug, Clone, Copy)]
pub struct Allocation {
    /// Reference runs. Pair each with a low run when using the control.
    pub high_runs: u64,
    /// Total low runs, including the paired subset. Zero selects reference only.
    pub low_runs: u64,
    /// Total production cost, excluding the pilot.
    pub cost: u64,
    /// Predicted sampling variance with this design.
    pub predicted_variance: f64,
    /// Predicted variance of spending the production budget on reference runs alone.
    pub reference_variance: f64,
}

/// A multilevel estimate, decomposed into the coarsest mean and successive corrections.
#[derive(Debug, Clone)]
pub struct MultilevelEstimate {
    /// Estimate at the finest supplied resolution.
    pub total: Estimate,
    /// Coarsest term followed by each finer-minus-coarser term.
    pub terms: Vec<Estimate>,
}

/// Telescope coupled differences. Each level must have an independent batch of
/// inputs. Adjacent batches must agree on the marginal law of their shared level.
pub fn multilevel(coarse: &[f64], corrections: &[&[Pair]]) -> Result<MultilevelEstimate> {
    let mut terms = vec![Estimate::direct(coarse)?];
    for batch in corrections {
        let diff = Stats::from(batch.iter().map(|p| p.high - p.low))?;
        terms.push(Estimate {
            mean: diff.mean,
            sampling_variance: diff.variance / batch.len() as f64,
        });
    }
    let total = Estimate {
        mean: finite(sum(terms.iter().map(|t| t.mean)))?,
        sampling_variance: finite(sum(terms.iter().map(|t| t.sampling_variance)))?,
    };
    Ok(MultilevelEstimate { terms, total })
}

/// Per-sample variance and cost at a level. For corrections use the variance
/// of the paired difference and the full cost of simulating the pair.
#[derive(Debug, Clone, Copy)]
pub struct Level {
    /// Pilot estimate of variance per sample.
    pub variance: f64,
    /// Positive cost per sample.
    pub cost: f64,
}
/// Round the continuous minimum-cost multilevel allocation up to at least
/// two samples per level for a specified Monte Carlo standard error.
/// No discretization bias or pilot uncertainty is included.
pub fn allocate_levels(levels: &[Level], target_se: f64) -> Result<Vec<u64>> {
    if levels.is_empty() {
        return Err(Error::Shape);
    }
    let se = pos(target_se)?;
    for l in levels {
        if finite(l.variance)? < 0. {
            return Err(Error::Invalid("negative level variance"));
        }
        pos(l.cost)?;
    }
    let scale = finite(sum(levels.iter().map(|l| l.variance.sqrt() * l.cost.sqrt())) / se)?;
    levels
        .iter()
        .map(|l| {
            let n = finite((scale / se) * (l.variance.sqrt() / l.cost.sqrt()))?.ceil();
            if n > (1u64 << 53) as f64 {
                return Err(Error::Limit);
            }
            Ok(n.max(2.) as u64)
        })
        .collect()
}
