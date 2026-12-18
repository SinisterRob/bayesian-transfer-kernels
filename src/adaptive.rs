//! Adaptive borrowing over a single continuous hyperparameter.
//! These are deterministic quadrature approximations. Score the returned
//! mixture directly to retain uncertainty in the transfer relationship.
use crate::*;
pub(crate) mod quadrature;

/// Integration policy on the unit interval after a change of variable.
#[derive(Clone, Copy, Debug)]
pub struct Quadrature {
    /// Target relative discrepancy of embedded rules for mass and two raw moments (1e-12 to 1e-3).
    pub tolerance: f64,
    /// Maximum number of retained panels (4 to 128). Each contains 15 nodes.
    pub max_panels: usize,
}
impl Default for Quadrature {
    fn default() -> Self {
        Self {
            tolerance: 1e-9,
            max_panels: 96,
        }
    }
}

/// Numerical posterior over a scalar hyperparameter and its associated conditional laws.
#[derive(Clone, Debug)]
pub struct Integrated<M> {
    /// Posterior models (or new-task priors) with quadrature weights.
    pub mixture: Mixture<M>,
    /// Discount or between-task standard deviation at each mixture component.
    pub values: Vec<f64>,
    /// Posterior mean of the hyperparameter.
    pub mean: f64,
    /// Posterior variance of the hyperparameter.
    pub variance: f64,
    /// Approximate equal-tailed posterior interval using refined weighted nodes.
    pub interval_95: [f64; 2],
    /// Log marginal likelihood of the target prefix, or of all studies for random effects.
    pub log_evidence: f64,
    /// Maximum estimated relative integration discrepancy across mass and two raw moments.
    /// This is neither a bound nor an error estimate for a future prediction.
    pub estimated_relative_error: f64,
    /// Total integrand evaluations, including discarded parent panels.
    pub evaluations: usize,
}

/// Beta distribution on a single shared discount in `[0,1]`.
#[derive(Clone, Copy, Debug)]
pub struct DiscountPrior {
    alpha: f64,
    beta: f64,
}
impl DiscountPrior {
    /// Both shapes must be between 0.25 and 1000 inclusive.
    pub fn beta(alpha: f64, beta: f64) -> Result<Self> {
        if !(0.25..=1000.).contains(&alpha) || !(0.25..=1000.).contains(&beta) {
            return Err(Error::Invalid("discount prior shape"));
        }
        Ok(Self { alpha, beta })
    }
}

/// A model with normalized weighted updates and an explicit work estimate.
/// The estimate limits the cost of repeated likelihood replay during quadrature.
pub trait PowerModel: BayesianModel {
    /// Relative work units per observation. The default covers scalar models.
    fn work_per_row(&self) -> usize {
        1
    }
}
impl PowerModel for Normal {}
impl PowerModel for BetaBinomial {}
impl PowerModel for GammaPoisson {}
impl PowerModel for GammaExponential {}
impl PowerModel for NormalInverseGamma {}
impl PowerModel for DirichletMultinomial {
    fn work_per_row(&self) -> usize {
        self.alpha().len()
    }
}
impl PowerModel for NormalInverseWishart {
    fn work_per_row(&self) -> usize {
        self.location().len().saturating_pow(3)
    }
}
impl PowerModel for exchange::Law {
    fn work_per_row(&self) -> usize {
        match self {
            Self::Categories(model) => model.work_per_row(),
            Self::VectorScale(model) => model.work_per_row(),
            Self::Vector(model) => model.work_per_row(),
            Self::Student(_) => usize::MAX,
            _ => 1,
        }
    }
}

/// Fit a normalized power prior using historical likelihoods and an independent target prefix.
/// For each discount, weighted updates return a normalized conditional prior. Only
/// target observations contribute evidence for choosing among those priors.
/// Raw slices carry no observation IDs. Use [exchange::Fit::learn_discount] for checked reuse.
pub fn normalized_power_prior<M: PowerModel>(
    baseline: &M,
    history: &[M::Observation],
    target: &[M::Observation],
    prior: DiscountPrior,
    config: Quadrature,
) -> Result<Integrated<M>> {
    if history.is_empty() {
        return Err(Error::MissingEvidence);
    }
    let rows = history.len().saturating_add(target.len());
    if rows > 4096 || rows.saturating_mul(baseline.work_per_row()) > 65_536 {
        return Err(Error::Limit);
    }
    let DiscountPrior { alpha, beta } = prior;
    let log_norm = lg(alpha + beta) - lg(alpha) - lg(beta);
    quadrature::integrate(config, |u| {
        // a = logistic(4 logit(u)). Keep both tails on the log scale.
        let l = u.ln();
        let r = (-u).ln_1p();
        let z = (-4. * (l - r).abs()).exp().ln_1p();
        let log_a = 4. * (l - r).min(0.) - z;
        let log_b = 4. * (r - l).min(0.) - z;
        let a = log_a.exp();
        let log_prior = log_norm + alpha * log_a + beta * log_b + 4f64.ln() - l - r;
        let mut model = history
            .iter()
            .try_fold(baseline.clone(), |m, y| m.weighted(y, a))?;
        let mut evidence = Vec::with_capacity(target.len());
        for y in target {
            evidence.push(model.log_evidence(y)?);
            model = model.update(y)?;
        }
        Ok((a, log_prior + sum(evidence), model))
    })
}

/// Proper priors on between-task standard deviation, in units of the task means.
#[derive(Clone, Copy, Debug)]
pub enum Heterogeneity {
    /// Absolute value of a centered normal variate with the supplied standard deviation.
    HalfNormal(f64),
    /// Absolute value of a centered Student variate, parameterized by scale and df.
    HalfStudent {
        /// Positive scale.
        scale: f64,
        /// Degrees of freedom in [3, 1000], ensuring two finite prior moments.
        df: f64,
    },
}

/// Conditional population fit at a fixed between-task standard deviation.
#[derive(Clone, Copy, Debug)]
pub struct RandomEffects {
    /// Posterior law of the population mean.
    pub population: Normal,
    /// Prior for a new latent task mean, including population uncertainty.
    pub predictive: Normal,
    /// Log marginal density of all study estimates.
    pub log_evidence: f64,
}

/// Integrate out the population mean analytically. Inputs are independent
/// estimates with known sampling variances. Setting tau to zero pools all tasks.
pub fn random_effects_at(prior: Normal, tasks: &[Normal], tau: f64) -> Result<RandomEffects> {
    if finite(tau)? < 0. {
        return Err(Error::Invalid("negative heterogeneity"));
    }
    let v = finite(tau * tau)?;
    let mut population = prior;
    let mut terms = Vec::with_capacity(tasks.len());
    for task in tasks {
        let y = Normal::new(task.mean, task.variance + v)?;
        terms.push(population.log_evidence(&y)?);
        population = population.update(&y)?;
    }
    Ok(RandomEffects {
        population,
        predictive: Normal::new(population.mean, population.variance + v)?,
        log_evidence: finite(sum(terms))?,
    })
}

/// Integrate the new-task predictive prior over heterogeneity. Each task must
/// supply one independent estimate and its sampling variance, excluding the
/// new task. Update the mixture with its data to obtain a partially pooled fit.
pub fn random_effects(
    prior: Normal,
    tasks: &[Normal],
    heterogeneity: Heterogeneity,
    config: Quadrature,
) -> Result<Integrated<Normal>> {
    if tasks.len() > 4096 {
        return Err(Error::Limit);
    }
    let scale = pos(match heterogeneity {
        Heterogeneity::HalfNormal(s) => s,
        Heterogeneity::HalfStudent { scale, df } => {
            if !(3.0..=1000.).contains(&df) {
                return Err(Error::Invalid("heterogeneity degrees of freedom"));
            }
            scale
        }
    })?;
    quadrature::integrate(config, |u| {
        let t = u / (1. - u);
        let tau = scale * t;
        let lp = match heterogeneity {
            Heterogeneity::HalfNormal(_) => -0.5 * (LOG_TAU + t * t),
            Heterogeneity::HalfStudent { df, .. } => StudentT::new(0., 1., df)?.log_density(t)?,
        };
        let fit = random_effects_at(prior, tasks, tau)?;
        Ok((
            tau,
            fit.log_evidence + lp + 2f64.ln() - 2. * (-u).ln_1p(),
            fit.predictive,
        ))
    })
}

/// Method-of-moments benchmark for comparison with integrated random effects.
#[derive(Clone, Copy, Debug)]
pub struct PlugIn {
    /// Estimated between-task standard deviation.
    pub tau: f64,
    /// True when the unconstrained variance estimate was nonpositive.
    pub boundary: bool,
    /// Conditional fit. Its uncertainty omits uncertainty about tau.
    pub conditional: RandomEffects,
}

/// DerSimonian–Laird heterogeneity estimate with known sampling variances.
/// Truncates negative estimates to zero and records the boundary explicitly.
/// The conditional log evidence is evaluated at a data-dependent estimate.
pub fn random_effects_plugin(prior: Normal, tasks: &[Normal]) -> Result<PlugIn> {
    if tasks.len() < 2 {
        return Err(Error::Undefined);
    }
    let scale = tasks
        .iter()
        .map(|t| t.variance)
        .fold(f64::INFINITY, f64::min);
    let w = tasks.iter().map(|t| scale / t.variance).collect::<Vec<_>>();
    let total = sum(w.iter().copied());
    let center = finite(sum(tasks.iter().zip(&w).map(|(y, w)| (w / total) * y.mean)))?;
    let q = finite(sum(tasks
        .iter()
        .zip(&w)
        .map(|(y, w)| w * (y.mean - center).powi(2))))?;
    // C = sum(w) - sum(w^2)/sum(w), evaluated via pairwise cross products.
    let mut prev = 0.;
    let c =
        2. * sum(w.iter().map(|w| {
            let product = prev * w;
            prev += w;
            product
        })) / total;
    if c <= 0. {
        return Err(Error::Numerical);
    }
    let v = finite((q - (tasks.len() - 1) as f64 * scale) / c)?;
    let tau = v.max(0.).sqrt();
    Ok(PlugIn {
        tau,
        boundary: v <= 0.,
        conditional: random_effects_at(prior, tasks, tau)?,
    })
}
