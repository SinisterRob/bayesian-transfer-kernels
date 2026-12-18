//! Bayesian scalar affine maps calibrated on independent noisy pairs.
//! The latent source population is supplied by the caller. Slope and
//! offset have independent proper Gaussian priors. Intrinsic scatter has
//! a finite prior on variances. See the learned-map guide for assumptions.
use crate::{
    adaptive::{Quadrature, quadrature},
    *,
};

/// Measurements of one latent pair. Measurement errors may be correlated
/// within this pair, independently of the latent values and intrinsic scatter.
#[derive(Clone, Copy, Debug)]
pub struct CalibrationPair {
    /// Observed source estimate.
    pub source: f64,
    /// Observed target estimate.
    pub target: f64,
    /// Known variance of source measurement error. Zero allows exact inputs.
    pub source_variance: f64,
    /// Known variance of target measurement error.
    pub target_variance: f64,
    /// Known cross-covariance of the two measurement errors.
    pub covariance: f64,
}

/// Assumptions for the latent map target = slope * source + offset + noise.
#[derive(Clone, Copy, Debug)]
pub struct AffinePrior {
    /// Latent population of calibration sources before measurement.
    pub population: Normal,
    /// Independent prior on the slope.
    pub slope: Normal,
    /// Independent prior on the offset.
    pub offset: Normal,
}

/// A conditional offset law at one slope and residual variance.
#[derive(Clone, Copy, Debug)]
pub struct MapNode {
    /// Quadrature abscissa, in slope units.
    pub slope: f64,
    /// Offset posterior conditional on the slope and residual variance.
    pub offset: Normal,
    /// Intrinsic variance in target units squared.
    pub variance: f64,
}

/// Numerical diagnostics and model probability for one residual variance.
#[derive(Clone, Copy, Debug)]
pub struct VarianceFit {
    /// Intrinsic variance.
    pub variance: f64,
    /// Normalized prior probability.
    pub prior_weight: f64,
    /// Probability given the calibration pairs.
    pub posterior_weight: f64,
    /// Conditional log marginal likelihood of measured targets given measured sources.
    pub log_evidence: f64,
    /// Maximum estimated relative discrepancy for mass, absolute slope and squared slope.
    pub estimated_relative_error: f64,
    /// Number of slope evaluations, including refinement.
    pub evaluations: usize,
}

/// Joint posterior summaries. The prediction uses all nodes including the
/// dependence between slope, offset and scatter.
#[derive(Clone, Debug)]
pub struct LearnedAffine {
    /// Calibration assumptions.
    pub prior: AffinePrior,
    /// Mixture of slope nodes with analytically updated conditional offsets.
    pub nodes: Mixture<MapNode>,
    /// Diagnostics in input variance order.
    pub variances: Vec<VarianceFit>,
    /// Posterior mean of slope and offset in that order.
    pub mean: [f64; 2],
    /// Row-major posterior covariance of slope and offset.
    pub covariance: [f64; 4],
    /// Log of the conditional evidence averaged over the prior on intrinsic variance.
    pub log_evidence: f64,
    /// Approximate null direction of the conditional mean design if the
    /// calibrated sources have no numerically resolved spread.
    null_direction: Option<[f64; 2]>,
}

// After conditioning the joint measurement model on the measured source,
// the remaining source and target errors share one standard Normal factor.
struct Conditional {
    x: f64,
    y: f64,
    source_sd: f64,
    shared: f64,
    independent: f64,
}
impl CalibrationPair {
    fn condition(&self, pop: Normal) -> Result<Conditional> {
        let r = self.source_variance;
        let c = self.covariance;
        let l = factor(&[r, c, c, self.target_variance], 2, true)?;
        let total = pos(pop.variance + r)?;
        let delta = finite(self.source - pop.mean)?;
        let ratio = (pop.variance / total).sqrt();
        Ok(Conditional {
            x: finite(if r == 0. {
                self.source
            } else {
                (r / total) * pop.mean + (pop.variance / total) * self.source
            })?,
            y: finite(self.target - (c / total) * delta)?,
            source_sd: finite(ratio * l[0])?,
            shared: finite(ratio * l[2])?,
            independent: finite(l[3] * l[3])?,
        })
    }
}
impl AffinePrior {
    /// Fit a map to distinct calibration tasks. The grid contains
    /// (intrinsic variance, positive prior weight) pairs. A singleton fixes
    /// the variance. Evidence excludes the source-only observation density.
    pub fn fit(
        &self,
        pairs: &[CalibrationPair],
        grid: &[(f64, f64)],
        policy: Quadrature,
    ) -> Result<LearnedAffine> {
        if pairs.is_empty() {
            return Err(Error::MissingEvidence);
        }
        if grid.is_empty() {
            return Err(Error::Shape);
        }
        if grid.len() > 16 || pairs.len() > 4096 || pairs.len() * grid.len() > 8192 {
            return Err(Error::Limit);
        }
        let data = pairs
            .iter()
            .map(|p| p.condition(self.population))
            .collect::<Result<Vec<_>>>()?;
        let mut logs = Vec::with_capacity(grid.len());
        for (i, &(q, w)) in grid.iter().enumerate() {
            if finite(q)? < 0. || grid[..i].iter().any(|&(v, _)| v == q) {
                return Err(Error::Invalid(
                    "distinct nonnegative intrinsic variances required",
                ));
            }
            for row in &data {
                pos(q + row.independent)?;
            }
            logs.push(pos(w)?.ln());
        }
        let (prior_logs, _) = transfer::normalize(logs)?;
        let sd = self.slope.variance.sqrt();
        let mut components = vec![];
        let mut log_weights = vec![];
        let mut variances = vec![];
        let mut model_logs = vec![];
        for (&(q, _), &log_prior) in grid.iter().zip(&prior_logs) {
            let result = quadrature::integrate(policy, |u| {
                // Monotone map from the open unit interval onto the real line.
                let left = 1. / u;
                let right = 1. / (1. - u);
                let z = right - left;
                let slope = finite(self.slope.mean + sd * z)?;
                let lp = -0.5 * (LOG_TAU + z * z) + (left * left + right * right).ln();
                let mut offset = self.offset;
                let mut terms = Vec::with_capacity(data.len());
                for row in &data {
                    let obs = Normal::new(
                        row.y - slope * row.x,
                        q + row.independent + (slope * row.source_sd - row.shared).powi(2),
                    )?;
                    terms.push(offset.log_evidence(&obs)?);
                    offset = offset.update(&obs)?;
                }
                Ok((
                    slope,
                    finite(lp + sum(terms))?,
                    MapNode {
                        slope,
                        offset,
                        variance: q,
                    },
                ))
            })?;
            let log_mass = finite(log_prior + result.log_evidence)?;
            model_logs.push(log_mass);
            log_weights.extend(result.mixture.log_weights().iter().map(|w| w + log_mass));
            components.extend_from_slice(result.mixture.components());
            variances.push(VarianceFit {
                variance: q,
                prior_weight: log_prior.exp(),
                posterior_weight: 0.,
                log_evidence: result.log_evidence,
                estimated_relative_error: result.estimated_relative_error,
                evaluations: result.evaluations,
            });
        }
        let (posterior_logs, log_evidence) = transfer::normalize(model_logs)?;
        for (v, l) in variances.iter_mut().zip(posterior_logs) {
            v.posterior_weight = l.exp();
        }
        let nodes = Mixture::from_logs(components, log_weights)?;
        let weights = nodes.weights();
        let average = |f: &dyn Fn(&MapNode) -> f64| {
            finite(sum(nodes
                .components()
                .iter()
                .zip(&weights)
                .map(|(node, w)| w * f(node))))
        };
        let a = average(&|n| n.slope)?;
        let b = average(&|n| n.offset.mean)?;
        let va = average(&|n| (n.slope - a).powi(2))?;
        let vb = average(&|n| n.offset.variance + (n.offset.mean - b).powi(2))?;
        let cov = average(&|n| (n.slope - a) * (n.offset.mean - b))?;
        let lo = data.iter().map(|p| p.x).fold(f64::INFINITY, f64::min);
        let hi = data.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max);
        let x = 0.5 * lo + 0.5 * hi;
        let constant = hi - lo <= 64. * f64::EPSILON * lo.abs().max(hi.abs()).max(1.);
        Ok(LearnedAffine {
            prior: *self,
            nodes,
            variances,
            mean: [a, b],
            covariance: [va, cov, cov, vb],
            log_evidence,
            null_direction: constant.then_some([1., -x]),
        })
    }
}

impl LearnedAffine {
    /// Slope/offset direction with no resolved effect on conditional means.
    /// The variance model may still inform slope magnitude in this case.
    pub fn null_direction(&self) -> Option<[f64; 2]> {
        self.null_direction
    }
    /// Explicit policy for an unresolved design. Otherwise propagate the
    /// independent new source posterior through the full learned mixture.
    pub fn transfer_or_target(&self, source: &Normal, target_only: Normal) -> Result<Decision> {
        if self.null_direction.is_some() {
            return Ok(Decision::TargetOnly(target_only));
        }
        Ok(Decision::Transferred(self.transfer(source)?.prior))
    }
}

impl TransferOperator<Normal> for LearnedAffine {
    type Target = Mixture<Normal>;
    fn transfer(&self, source: &Normal) -> Result<TransferResult<Self::Target>> {
        if self.null_direction.is_some() {
            return Err(Error::Undefined);
        }
        let models = self
            .nodes
            .components()
            .iter()
            .map(|n| {
                Normal::new(
                    n.slope * source.mean + n.offset.mean,
                    n.slope.powi(2) * source.variance + n.offset.variance + n.variance,
                )
            })
            .collect::<Result<_>>()?;
        let prior = Mixture::from_logs(models, self.nodes.log_weights().to_vec())?;
        Ok(TransferResult {
            weights: prior.weights(),
            prior,
            approximate: true,
        })
    }
}

/// Outcome of a rank-based abstention policy.
#[derive(Clone, Debug)]
pub enum Decision {
    /// Full learned prior over the latent target.
    Transferred(Mixture<Normal>),
    /// Fallback selected because the design lacks a direction.
    TargetOnly(Normal),
}
impl Decision {
    /// Update the selected law with one independent target measurement.
    /// The selection remains fixed through subsequent updates.
    pub fn update(&self, y: &Normal) -> Result<Self> {
        Ok(match self {
            Self::Transferred(p) => Self::Transferred(p.update(y)?),
            Self::TargetOnly(p) => Self::TargetOnly(p.update(y)?),
        })
    }
}
impl PosteriorPredictive for Decision {
    type Outcome = Normal;
    fn log_predictive(&self, y: &Normal) -> Result<f64> {
        match self {
            Self::Transferred(p) => p.log_predictive(y),
            Self::TargetOnly(p) => p.log_predictive(y),
        }
    }
}
