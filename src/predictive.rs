//! Predictive distributions evaluated at observations, with design variables supplied alongside outcomes.
use crate::*;
/// A normalized predictive law for a specified observation space.
pub trait PosteriorPredictive {
    /// Observations, including fixed design variables such as trial totals.
    type Outcome;
    /// Natural log of predictive density or mass.
    fn log_predictive(&self, y: &Self::Outcome) -> Result<f64>;
}
impl<M: BayesianModel> PosteriorPredictive for M {
    type Outcome = M::Observation;
    fn log_predictive(&self, y: &Self::Outcome) -> Result<f64> {
        self.log_evidence(y)
    }
}

impl GammaExponential {
    /// Lomax predictive CDF of the next waiting time.
    pub fn waiting_cdf(&self, time: f64) -> Result<f64> {
        if finite(time)? <= 0. {
            return Ok(0.);
        }
        finite(-(-self.shape * (time / self.rate).ln_1p()).exp_m1())
    }
    /// Predictive waiting-time quantile, including the lower endpoint.
    pub fn waiting_quantile(&self, p: f64) -> Result<f64> {
        if unit(p)? == 1. {
            return Err(Error::Undefined);
        }
        finite(self.rate * (-(-p).ln_1p() / self.shape).exp_m1())
    }
}
impl GammaPoisson {
    /// Predictive count mean and variance including process noise.
    pub fn count_moments(&self, exposure: f64) -> Result<(f64, f64)> {
        let m = finite(pos(exposure)? * self.mean()?)?;
        Ok((m, finite(m * (1. + exposure / self.rate))?))
    }
}
impl BetaBinomial {
    /// Predictive success count mean and variance.
    pub fn count_moments(&self, trials: u64) -> Result<(f64, f64)> {
        let n = count(trials)?;
        let p = self.mean();
        Ok((
            n * p,
            n * p * (1. - p) * (1. + (n - 1.) / (self.alpha + self.beta + 1.)),
        ))
    }
}
impl NormalInverseWishart {
    /// Future vector covariance, including uncertainty in the mean.
    pub fn predictive_covariance(&self) -> Result<Vec<f64>> {
        self.expected_covariance()?
            .into_iter()
            .map(|v| finite(v * (1. + self.kappa.recip())))
            .collect()
    }
}

impl GammaExponential {
    /// Log probability of waiting at least this long. Evaluates the tail directly.
    pub fn log_survival(&self, time: f64) -> Result<f64> {
        if finite(time)? < 0. {
            return Err(Error::Invalid("negative duration"));
        }
        let ratio = time / self.rate;
        let log_ratio = if ratio.is_finite() {
            ratio.ln_1p()
        } else {
            time.ln() - self.rate.ln()
        };
        finite(-self.shape * log_ratio)
    }
}
