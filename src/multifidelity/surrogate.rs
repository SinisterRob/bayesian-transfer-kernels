use crate::{Error, Gaussian, Normal, Result, numerics::*};

const MAX_POINTS: usize = 512;

/// Isotropic squared exponential covariance, in the supplied input units.
#[derive(Debug, Clone, Copy)]
pub struct Rbf {
    variance: f64,
    length: f64,
}
impl Rbf {
    /// Positive marginal variance and correlation length.
    pub fn new(variance: f64, length: f64) -> Result<Self> {
        Ok(Self {
            variance: pos(variance)?,
            length: pos(length)?,
        })
    }
    fn covariance(self, x: &[f64], y: &[f64]) -> Result<f64> {
        let mut r2 = 0.;
        for (&a, &b) in x.iter().zip(y) {
            let d = if (a - b).is_finite() {
                (a - b) / self.length
            } else {
                a / self.length - b / self.length
            };
            r2 += d * d;
        }
        finite(self.variance * (-0.5 * r2).exp())
    }
}

/// Simulator output to observe or predict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fidelity {
    /// Inexpensive approximation.
    Low,
    /// Reference simulator.
    High,
}

/// One location and level. Input coordinates are shared by both simulators.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Site<'a> {
    /// Input coordinates, in a single fixed order.
    pub x: &'a [f64],
    /// Which output is requested.
    pub fidelity: Fidelity,
}
impl Site<'_> {
    fn validate(self, d: usize) -> Result<()> {
        if self.x.len() != d {
            return Err(Error::Shape);
        }
        for &x in self.x {
            finite(x)?;
        }
        Ok(())
    }
}
/// A scalar run with known independent noise variance (zero for a deterministic code).
#[derive(Debug, Clone, Copy)]
pub struct Run<'a> {
    /// Location and fidelity.
    pub site: Site<'a>,
    /// Measured value.
    pub value: f64,
    /// Observation variance, in squared output units.
    pub noise: f64,
}
fn noise(x: f64) -> Result<f64> {
    if finite(x)? < 0. {
        return Err(Error::Invalid("negative noise variance"));
    }
    Ok(x)
}

/// Two independent Gaussian processes L and D with H = offset + rho L + D.
/// L and D have zero prior means. Hyperparameters are fixed by the caller.
#[derive(Debug, Clone, Copy)]
pub struct Autoregressive {
    /// Covariance of the cheap response.
    pub low: Rbf,
    /// Covariance of the residual discrepancy.
    pub discrepancy: Rbf,
    /// Slope relating the simulators. Negative values are allowed.
    pub rho: f64,
    /// Reference mean when the low response and discrepancy vanish.
    pub offset: f64,
}
impl Autoregressive {
    fn mean(self, s: Site<'_>) -> f64 {
        if s.fidelity == Fidelity::Low {
            0.
        } else {
            self.offset
        }
    }
    fn cov(self, a: Site<'_>, b: Site<'_>) -> Result<f64> {
        use Fidelity::*;
        let k = self.low.covariance(a.x, b.x)?;
        finite(match (a.fidelity, b.fidelity) {
            (Low, Low) => k,
            (High, High) => k * self.rho * self.rho + self.discrepancy.covariance(a.x, b.x)?,
            _ => k * self.rho,
        })
    }
    /// Condition on 1 to 512 runs. Training sites need not coincide across levels.
    /// The observation covariance must be positive definite. No jitter is added.
    pub fn condition<'a>(self, runs: &[Run<'a>]) -> Result<CoKriging<'a>> {
        let n = runs.len();
        let d = runs.first().ok_or(Error::MissingEvidence)?.site.x.len();
        if n > MAX_POINTS {
            return Err(Error::Limit);
        }
        if d == 0 {
            return Err(Error::Shape);
        }
        finite(self.rho)?;
        finite(self.offset)?;
        let mut a = vec![0.; n * n];
        let mut response = Vec::with_capacity(n);
        for (i, r) in runs.iter().enumerate() {
            r.site.validate(d)?;
            response.push(finite(r.value - self.mean(r.site))?);
            for j in 0..=i {
                let k = self.cov(r.site, runs[j].site)?;
                a[i * n + j] = k;
                a[j * n + i] = k;
            }
            let k = i * n + i;
            a[k] = finite(a[k] + noise(r.noise)?)?;
        }
        let l = factor(&a, n, false)?;
        // Numerical near-duplicates should not turn a negligible pivot into evidence.
        for i in 0..n {
            if l[i * n + i].powi(2) <= 64. * f64::EPSILON * a[i * n + i] {
                return Err(Error::Covariance);
            }
        }
        solve_lower(&l, &mut response)?;
        let log_evidence =
            finite(-0.5 * (dot(&response, &response) + logdet(&l, n) + n as f64 * LOG_TAU))?;
        Ok(CoKriging {
            model: self,
            d,
            runs: runs.to_vec(),
            l,
            response,
            log_evidence,
        })
    }
}

/// Dense Gaussian conditioning for a fixed two-level model.
#[derive(Debug)]
pub struct CoKriging<'a> {
    model: Autoregressive,
    d: usize,
    runs: Vec<Run<'a>>,
    l: Vec<f64>,
    response: Vec<f64>,
    log_evidence: f64,
}

/// Latent posterior moments. A deterministic prediction can have zero variance.
#[derive(Debug, Clone, Copy)]
pub struct Prediction {
    /// Conditional mean.
    pub mean: f64,
    /// Conditional variance before independent measurement noise.
    pub variance: f64,
}
impl Prediction {
    /// Observation law for scoring. A point mass has no ordinary normal density.
    pub fn observation(self, noise_variance: f64) -> Result<Normal> {
        if self.variance < 0. {
            return Err(Error::Covariance);
        }
        let v = self.variance + noise(noise_variance)?;
        if v == 0. {
            return Err(Error::Undefined);
        }
        Normal::new(self.mean, v)
    }
}

/// Expected benefit of a single new observation at one specified target site.
#[derive(Debug, Clone, Copy)]
pub struct Gain {
    /// Reduction in latent target variance.
    pub variance_reduction: f64,
    /// Variance reduction divided by incremental observation cost.
    pub per_cost: f64,
}

struct Projection {
    moments: Prediction,
    whitened: Vec<f64>,
    observed: bool,
}
impl CoKriging<'_> {
    /// Joint marginal log density of the training runs under the given hyperparameters.
    pub fn log_evidence(&self) -> f64 {
        self.log_evidence
    }

    fn project(&self, s: Site<'_>) -> Result<Projection> {
        s.validate(self.d)?;
        if let Some(run) = self.runs.iter().find(|r| r.site == s && r.noise == 0.) {
            return Ok(Projection {
                moments: Prediction {
                    mean: run.value,
                    variance: 0.,
                },
                whitened: vec![],
                observed: true,
            });
        }
        let mut v = self
            .runs
            .iter()
            .map(|r| self.model.cov(s, r.site))
            .collect::<Result<Vec<_>>>()?;
        solve_lower(&self.l, &mut v)?;
        let mean = finite(self.model.mean(s) + dot(&v, &self.response))?;
        let variance = finite(self.model.cov(s, s)? - dot(&v, &v))?;
        if variance < 0. {
            return Err(Error::Covariance);
        }
        Ok(Projection {
            moments: Prediction { mean, variance },
            whitened: v,
            observed: false,
        })
    }
    fn cross(&self, a: Site<'_>, p: &Projection, b: Site<'_>, q: &Projection) -> Result<f64> {
        if p.observed || q.observed {
            return Ok(0.);
        }
        finite(self.model.cov(a, b)? - dot(&p.whitened, &q.whitened))
    }
    /// Latent posterior at one location.
    pub fn predict(&self, site: Site<'_>) -> Result<Prediction> {
        Ok(self.project(site)?.moments)
    }
    /// Joint latent distribution including cross-fidelity and cross-site covariance.
    pub fn joint(&self, sites: &[Site<'_>]) -> Result<Gaussian> {
        let n = sites.len();
        if n == 0 {
            return Err(Error::Shape);
        }
        if n > MAX_POINTS {
            return Err(Error::Limit);
        }
        let rows = sites
            .iter()
            .map(|&s| self.project(s))
            .collect::<Result<Vec<_>>>()?;
        let mut cov = vec![0.; n * n];
        for i in 0..n {
            cov[i * n + i] = rows[i].moments.variance;
            for j in 0..i {
                let c = self.cross(sites[i], &rows[i], sites[j], &rows[j])?;
                cov[i * n + j] = c;
                cov[j * n + i] = c;
            }
        }
        Gaussian::new(rows.iter().map(|p| p.moments.mean).collect(), cov)
    }
    /// Expected reduction at a target from observing a candidate with fresh independent noise.
    pub fn gain(
        &self,
        target: Site<'_>,
        candidate: Site<'_>,
        noise_variance: f64,
        cost: f64,
    ) -> Result<Gain> {
        pos(cost)?;
        let t = self.project(target)?;
        let c = self.project(candidate)?;
        let v = finite(c.moments.variance + noise(noise_variance)?)?;
        let reduction = if v == 0. {
            0.
        } else if target == candidate && noise_variance == 0. {
            v
        } else {
            let k = self.cross(target, &t, candidate, &c)?;
            finite((k / v.sqrt()).powi(2))?
        };
        if reduction > t.moments.variance * (1. + 64. * f64::EPSILON) {
            return Err(Error::Covariance);
        }
        Ok(Gain {
            variance_reduction: reduction,
            per_cost: finite(reduction / cost)?,
        })
    }
}
