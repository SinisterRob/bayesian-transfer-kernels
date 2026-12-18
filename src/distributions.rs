//! Scalar and vector distributions. All constructors check parameter support.
use crate::*;
/// Gaussian distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Normal {
    pub(crate) mean: f64,
    pub(crate) variance: f64,
}
impl Normal {
    /// Construct from validated parameters in the indicated order.
    pub fn new(mean: f64, variance: f64) -> Result<Self> {
        Ok(Self {
            mean: finite(mean)?,
            variance: pos(variance)?,
        })
    }
    /// Return the mean parameter.
    pub fn mean(&self) -> f64 {
        self.mean
    }
    /// Return the variance parameter.
    pub fn variance(&self) -> f64 {
        self.variance
    }
}
/// Beta prior on a binomial success probability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BetaBinomial {
    pub(crate) alpha: f64,
    pub(crate) beta: f64,
}
impl BetaBinomial {
    /// Construct from validated parameters in the indicated order.
    pub fn new(alpha: f64, beta: f64) -> Result<Self> {
        Ok(Self {
            alpha: pos(alpha)?,
            beta: pos(beta)?,
        })
    }
    /// Return the alpha parameter.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }
    /// Return the beta parameter.
    pub fn beta(&self) -> f64 {
        self.beta
    }
}
/// Gamma prior on event intensity in shape-rate form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GammaPoisson {
    pub(crate) shape: f64,
    pub(crate) rate: f64,
}
impl GammaPoisson {
    /// Construct from validated parameters in the indicated order.
    pub fn new(shape: f64, rate: f64) -> Result<Self> {
        Ok(Self {
            shape: pos(shape)?,
            rate: pos(rate)?,
        })
    }
    /// Return the shape parameter.
    pub fn shape(&self) -> f64 {
        self.shape
    }
    /// Return the rate parameter.
    pub fn rate(&self) -> f64 {
        self.rate
    }
}
/// Gamma prior on waiting-time rate in shape-rate form.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GammaExponential {
    pub(crate) shape: f64,
    pub(crate) rate: f64,
}
impl GammaExponential {
    /// Construct from validated parameters in the indicated order.
    pub fn new(shape: f64, rate: f64) -> Result<Self> {
        Ok(Self {
            shape: pos(shape)?,
            rate: pos(rate)?,
        })
    }
    /// Return the shape parameter.
    pub fn shape(&self) -> f64 {
        self.shape
    }
    /// Return the rate parameter.
    pub fn rate(&self) -> f64 {
        self.rate
    }
}
/// Normal conditional on variance with inverse-gamma variance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalInverseGamma {
    pub(crate) mean: f64,
    pub(crate) kappa: f64,
    pub(crate) shape: f64,
    pub(crate) scale: f64,
}
impl NormalInverseGamma {
    /// Construct from validated parameters in the indicated order.
    pub fn new(mean: f64, kappa: f64, shape: f64, scale: f64) -> Result<Self> {
        Ok(Self {
            mean: finite(mean)?,
            kappa: pos(kappa)?,
            shape: pos(shape)?,
            scale: pos(scale)?,
        })
    }
    /// Return the mean parameter.
    pub fn mean(&self) -> f64 {
        self.mean
    }
    /// Return the kappa parameter.
    pub fn kappa(&self) -> f64 {
        self.kappa
    }
    /// Return the shape parameter.
    pub fn shape(&self) -> f64 {
        self.shape
    }
    /// Return the scale parameter.
    pub fn scale(&self) -> f64 {
        self.scale
    }
}
/// Location-scale Student distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudentT {
    pub(crate) location: f64,
    pub(crate) scale: f64,
    pub(crate) df: f64,
}
impl StudentT {
    /// Construct from validated parameters in the indicated order.
    pub fn new(location: f64, scale: f64, df: f64) -> Result<Self> {
        Ok(Self {
            location: finite(location)?,
            scale: pos(scale)?,
            df: pos(df)?,
        })
    }
    /// Return the location parameter.
    pub fn location(&self) -> f64 {
        self.location
    }
    /// Return the scale parameter.
    pub fn scale(&self) -> f64 {
        self.scale
    }
    /// Return the df parameter.
    pub fn df(&self) -> f64 {
        self.df
    }
}
impl Normal {
    /// Probability of a draw at or below x.
    pub fn cdf(&self, x: f64) -> Result<f64> {
        Ok(cdf((finite(x)? - self.mean) / self.variance.sqrt()))
    }
    /// Interior quantile by bisection in standardized units.
    pub fn quantile(&self, p: f64) -> Result<f64> {
        if unit(p)? == 0. || p == 1. {
            return Err(Error::Undefined);
        }
        let (mut a, mut b) = (-40., 40.);
        for _ in 0..80 {
            let m = (a + b) * 0.5;
            if cdf(m) < p { a = m } else { b = m }
        }
        finite(self.mean + self.variance.sqrt() * a)
    }
    /// Log density.
    pub fn log_density(&self, x: f64) -> Result<f64> {
        finite(
            -0.5 * (LOG_TAU
                + self.variance.ln()
                + ((x - self.mean) / self.variance.sqrt()).powi(2)),
        )
    }
}
impl StudentT {
    /// Log density with scale (distinct from standard deviation).
    pub fn log_density(&self, x: f64) -> Result<f64> {
        finite(
            rising(self.df / 2., 0.5)
                - 0.5 * (self.df.ln() + std::f64::consts::PI.ln())
                - self.scale.ln()
                - 0.5
                    * (self.df + 1.)
                    * ((((x - self.location) / self.scale).powi(2)) / self.df).ln_1p(),
        )
    }
    /// Variance when the second moment exists.
    pub fn variance(&self) -> Result<f64> {
        if self.df <= 2. {
            return Err(Error::Undefined);
        }
        finite(self.scale.powi(2) * (self.df / (self.df - 2.)))
    }
}
impl BetaBinomial {
    /// Expected success probability.
    pub fn mean(&self) -> f64 {
        let m = self.alpha.max(self.beta);
        (self.alpha / m) / (self.alpha / m + self.beta / m)
    }
    /// Variance of success probability.
    pub fn variance(&self) -> f64 {
        self.mean() * (1. - self.mean()) / (self.alpha + self.beta + 1.)
    }
}
macro_rules! rate_moments {
    ($t:ty) => {
        impl $t {
            /// Expected intensity.
            pub fn mean(&self) -> Result<f64> {
                finite(self.shape / self.rate)
            }
            /// Variance of intensity.
            pub fn variance(&self) -> Result<f64> {
                finite(self.mean()? / self.rate)
            }
        }
    };
}
rate_moments!(GammaPoisson);
rate_moments!(GammaExponential);
impl NormalInverseGamma {
    /// Expected observation variance.
    pub fn expected_variance(&self) -> Result<f64> {
        if self.shape <= 1. {
            return Err(Error::Undefined);
        }
        finite(self.scale / (self.shape - 1.))
    }
    /// Marginal distribution of the latent mean.
    pub fn marginal_mean(&self) -> Result<StudentT> {
        StudentT::new(
            self.mean,
            (self.scale / self.shape / self.kappa).sqrt(),
            2. * self.shape,
        )
    }
    /// Distribution of one future observation.
    pub fn future(&self) -> Result<StudentT> {
        StudentT::new(
            self.mean,
            (self.scale / self.shape * (1. + 1. / self.kappa)).sqrt(),
            2. * self.shape,
        )
    }
}
/// Dirichlet prior on category probabilities.
#[derive(Debug, Clone, PartialEq)]
pub struct DirichletMultinomial(pub(crate) Vec<f64>);
impl DirichletMultinomial {
    /// At least two strictly positive concentrations.
    pub fn new(alpha: Vec<f64>) -> Result<Self> {
        if alpha.len() < 2 {
            return Err(Error::Shape);
        }
        for &a in &alpha {
            pos(a)?;
        }
        finite(sum(alpha.iter().copied()))?;
        Ok(Self(alpha))
    }
    /// Concentration vector.
    pub fn alpha(&self) -> &[f64] {
        &self.0
    }
    /// Expected probability vector.
    pub fn mean(&self) -> Vec<f64> {
        let s = sum(self.0.iter().copied());
        self.0.iter().map(|a| a / s).collect()
    }
    /// Full covariance in row-major order.
    pub fn covariance(&self) -> Vec<f64> {
        let p = self.mean();
        let t = sum(self.0.iter().copied()) + 1.;
        let mut out = vec![];
        for (i, &x) in p.iter().enumerate() {
            for (j, &y) in p.iter().enumerate() {
                out.push((if i == j { x } else { 0. } - x * y) / t)
            }
        }
        out
    }
}
/// Multivariate normal, allowing degenerate projections.
#[derive(Debug, Clone, PartialEq)]
pub struct Gaussian {
    pub(crate) mean: Vec<f64>,
    pub(crate) cov: Vec<f64>,
}
impl Gaussian {
    /// Row-major symmetric positive-semidefinite covariance.
    pub fn new(mean: Vec<f64>, cov: Vec<f64>) -> Result<Self> {
        for &m in &mean {
            finite(m)?;
        }
        factor(&cov, mean.len(), true)?;
        Ok(Self { mean, cov })
    }
    /// Location vector.
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }
    /// Row-major covariance.
    pub fn covariance(&self) -> &[f64] {
        &self.cov
    }
}
/// Normal-inverse-Wishart prior for unknown location and covariance.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalInverseWishart {
    pub(crate) mean: Vec<f64>,
    pub(crate) kappa: f64,
    pub(crate) df: f64,
    pub(crate) scale: Vec<f64>,
}
impl NormalInverseWishart {
    /// Construct with degrees of freedom exceeding dimension minus one and SPD scale.
    pub fn new(mean: Vec<f64>, kappa: f64, df: f64, scale: Vec<f64>) -> Result<Self> {
        factor(&scale, mean.len(), false)?;
        pos(kappa)?;
        pos(df - (mean.len() - 1) as f64)?;
        for &m in &mean {
            finite(m)?;
        }
        Ok(Self {
            mean,
            kappa,
            df,
            scale,
        })
    }
    /// Location parameter.
    pub fn location(&self) -> &[f64] {
        &self.mean
    }
    /// Conditional precision multiplier.
    pub fn kappa(&self) -> f64 {
        self.kappa
    }
    /// Degrees of freedom.
    pub fn df(&self) -> f64 {
        self.df
    }
    /// Inverse-Wishart scale matrix.
    pub fn scale(&self) -> &[f64] {
        &self.scale
    }
    /// Expected covariance of the observations conditional on the parameters.
    pub fn expected_covariance(&self) -> Result<Vec<f64>> {
        let d = self.df - self.mean.len() as f64 - 1.;
        if d <= 0. {
            return Err(Error::Undefined);
        }
        self.scale.iter().map(|x| finite(x / d)).collect()
    }
}
