//! Exact conjugate updates. Each model is also its own posterior type.
use crate::*;
/// One observation or a sufficient statistic for independent data.
pub trait BayesianModel: Clone {
    /// Evidence in the likelihood's native units.
    type Observation;
    /// Raise only this likelihood contribution to a fixed power in `[0,1]`.
    fn weighted(&self, data: &Self::Observation, power: f64) -> Result<Self>;
    /// Log probability mass or density of the observed datum under the current prior.
    fn log_evidence(&self, data: &Self::Observation) -> Result<f64>;
    /// Full posterior update.
    fn update(&self, data: &Self::Observation) -> Result<Self> {
        self.weighted(data, 1.)
    }
    /// Sequentially consume independent observations.
    fn batch(&self, data: &[Self::Observation]) -> Result<Self> {
        data.iter().try_fold(self.clone(), |m, x| m.update(x))
    }
    /// Joint log evidence using the chain rule.
    fn log_marginal_likelihood(&self, data: &[Self::Observation]) -> Result<f64> {
        let mut m = self.clone();
        let mut terms = Vec::with_capacity(data.len());
        for x in data {
            terms.push(m.log_evidence(x)?);
            m = m.update(x)?;
        }
        finite(sum(terms))
    }
}
/// Observed count over a known amount of exposure.
#[derive(Debug, Clone, Copy)]
pub struct Count {
    /// Event count.
    pub events: u64,
    /// Positive time or other exposure.
    pub exposure: f64,
}
/// Successful trials out of a fixed total.
#[derive(Debug, Clone, Copy)]
pub struct Trials {
    /// Number of successes.
    pub successes: u64,
    /// Number of trials.
    pub total: u64,
}
impl Trials {
    fn values(self) -> Result<(f64, f64)> {
        if self.successes > self.total {
            return Err(Error::Invalid("successes exceed trials"));
        }
        Ok((count(self.successes)?, count(self.total)?))
    }
}
impl BayesianModel for Normal {
    type Observation = Normal;
    fn weighted(&self, x: &Normal, w: f64) -> Result<Self> {
        if unit(w)? == 0. {
            return Ok(*self);
        }
        let a = self.variance * w;
        let b = x.variance;
        let s = a.max(b);
        let t = a / s + b / s;
        let r = (a / s) / t;
        let v = if a > b { b / w / t } else { self.variance / t };
        Self::new((b / s / t) * self.mean + r * x.mean, v)
    }
    fn log_evidence(&self, x: &Normal) -> Result<f64> {
        self.future(x.variance)?.log_density(x.mean)
    }
}
impl Normal {
    /// Future measurement with known independent noise variance.
    pub fn future(&self, noise: f64) -> Result<Self> {
        Self::new(self.mean, self.variance + pos(noise)?)
    }
}
impl BayesianModel for BetaBinomial {
    type Observation = Trials;
    fn weighted(&self, x: &Trials, w: f64) -> Result<Self> {
        let (k, n) = x.values()?;
        Self::new(self.alpha + unit(w)? * k, self.beta + w * (n - k))
    }
    fn log_evidence(&self, x: &Trials) -> Result<f64> {
        let (k, n) = x.values()?;
        if n == 0. {
            return Ok(0.);
        }
        finite(
            choose(n, k) + rising(self.alpha, k) + rising(self.beta, n - k)
                - rising(self.alpha + self.beta, n),
        )
    }
}
impl BayesianModel for GammaPoisson {
    type Observation = Count;
    fn weighted(&self, x: &Count, w: f64) -> Result<Self> {
        Self::new(
            self.shape + unit(w)? * count(x.events)?,
            self.rate + w * pos(x.exposure)?,
        )
    }
    fn log_evidence(&self, x: &Count) -> Result<f64> {
        let k = count(x.events)?;
        let e = pos(x.exposure)?;
        finite(
            rising(self.shape, k)
                - lg(k + 1.)
                - self.shape * (e / self.rate).ln_1p()
                - k * (self.rate / e).ln_1p(),
        )
    }
}
impl BayesianModel for GammaExponential {
    type Observation = f64;
    fn weighted(&self, x: &f64, w: f64) -> Result<Self> {
        if *x < 0. {
            return Err(Error::Invalid("negative duration"));
        }
        Self::new(self.shape + unit(w)?, self.rate + w * finite(*x)?)
    }
    fn log_evidence(&self, x: &f64) -> Result<f64> {
        self.update(x)?;
        finite(self.shape.ln() - self.rate.ln() - (self.shape + 1.) * (x / self.rate).ln_1p())
    }
}
impl BayesianModel for DirichletMultinomial {
    type Observation = Vec<u64>;
    fn weighted(&self, x: &Vec<u64>, w: f64) -> Result<Self> {
        unit(w)?;
        if self.0.len() != x.len() {
            return Err(Error::Shape);
        }
        Self::new(
            self.0
                .iter()
                .zip(x)
                .map(|(a, &k)| Ok(a + w * count(k)?))
                .collect::<Result<_>>()?,
        )
    }
    fn log_evidence(&self, x: &Vec<u64>) -> Result<f64> {
        if self.0.len() != x.len() {
            return Err(Error::Shape);
        }
        let n = count(
            x.iter()
                .try_fold(0u64, |a, &k| a.checked_add(k).ok_or(Error::Numerical))?,
        )?;
        if n == 0. {
            return Ok(0.);
        }
        finite(
            lg(n + 1.) - rising(sum(self.0.iter().copied()), n)
                + sum(self
                    .0
                    .iter()
                    .zip(x)
                    .map(|(&a, &k)| rising(a, k as f64) - lg(k as f64 + 1.))),
        )
    }
}
impl BayesianModel for NormalInverseGamma {
    type Observation = f64;
    fn weighted(&self, x: &f64, w: f64) -> Result<Self> {
        finite(*x)?;
        if unit(w)? == 0. {
            return Ok(*self);
        }
        let k = self.kappa + w;
        let d = x - self.mean;
        Self::new(
            self.mean + d * (w / k),
            k,
            self.shape + w / 2.,
            self.scale + 0.5 * w * (self.kappa / k) * d * d,
        )
    }
    fn log_evidence(&self, x: &f64) -> Result<f64> {
        self.future()?.log_density(*x)
    }
}
impl BayesianModel for NormalInverseWishart {
    type Observation = Vec<f64>;
    fn weighted(&self, x: &Vec<f64>, w: f64) -> Result<Self> {
        if self.mean.len() != x.len() {
            return Err(Error::Shape);
        }
        let k = self.kappa + unit(w)?;
        let d: Vec<_> = x.iter().zip(&self.mean).map(|(x, m)| x - m).collect();
        let m = self
            .mean
            .iter()
            .zip(&d)
            .map(|(m, v)| m + (w / k) * v)
            .collect();
        let mut a = self.scale.clone();
        let n = x.len();
        for i in 0..n {
            for j in 0..=i {
                a[i * n + j] += w * (self.kappa / k) * d[i] * d[j];
                a[j * n + i] = a[i * n + j];
            }
        }
        Self::new(m, k, self.df + w, a)
    }
    fn log_evidence(&self, x: &Vec<f64>) -> Result<f64> {
        let n = self.mean.len();
        if x.len() != n {
            return Err(Error::Shape);
        }
        let d = n as f64;
        let nu = self.df - (n - 1) as f64;
        let l = factor(&self.scale, n, false)?;
        let q = quadratic(&l, x.iter().zip(&self.mean).map(|(x, m)| x - m).collect())?;
        let t = 1. + self.kappa.recip();
        finite(
            rising(nu / 2., d / 2.)
                - 0.5
                    * (d * (std::f64::consts::PI.ln() + t.ln())
                        + logdet(&l, n)
                        + (nu + d) * (q / t).ln_1p()),
        )
    }
}

impl GammaExponential {
    /// Update from completed arrivals and total time at risk, including right censoring.
    pub fn update_duration(&self, arrivals: u64, elapsed: f64) -> Result<Self> {
        if elapsed < 0. {
            return Err(Error::Invalid("negative duration"));
        }
        Self::new(self.shape + count(arrivals)?, self.rate + finite(elapsed)?)
    }
}
impl NormalInverseGamma {
    /// Update from a nonempty sample size, sample mean and sum of squared deviations about it.
    pub fn update_summary(&self, n: u64, mean: f64, scatter: f64) -> Result<Self> {
        if n == 0 || scatter < 0. || (n == 1 && scatter != 0.) {
            return Err(Error::Invalid("invalid sample summary"));
        }
        let n = count(n)?;
        let k = self.kappa + n;
        let d = finite(mean)? - self.mean;
        Self::new(
            self.mean + d * (n / k),
            k,
            self.shape + n / 2.,
            self.scale + 0.5 * (finite(scatter)? + n * (self.kappa / k) * d * d),
        )
    }
}
impl NormalInverseWishart {
    /// Update from nonempty sample size, location and row-major centered scatter (unnormalized).
    pub fn update_summary(&self, n: u64, mean: &[f64], scatter: &[f64]) -> Result<Self> {
        let p = self.mean.len();
        if n == 0 || mean.len() != p {
            return Err(Error::Shape);
        }
        let l = factor(scatter, p, true)?;
        if (0..p).filter(|&i| l[i * p + i] > 0.).count() as u64 >= n {
            return Err(Error::Invalid(
                "scatter rank exceeds sample degrees of freedom",
            ));
        }
        let n = count(n)?;
        let k = self.kappa + n;
        let d: Vec<_> = mean.iter().zip(&self.mean).map(|(x, m)| x - m).collect();
        let m = self
            .mean
            .iter()
            .zip(&d)
            .map(|(m, d)| m + (n / k) * d)
            .collect();
        let mut a = self.scale.clone();
        for i in 0..p {
            for j in 0..=i {
                a[i * p + j] += scatter[i * p + j] + n * (self.kappa / k) * d[i] * d[j];
                a[j * p + i] = a[i * p + j];
            }
        }
        Self::new(m, k, self.df + n, a)
    }
}
