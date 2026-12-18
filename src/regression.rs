//! Bayesian linear regression on a fixed ordered design. Include a column of
//! ones explicitly for an intercept. Scalar errors are conditionally independent.
//! Use [Gaussian] for known variance or [NormalInverseGammaRegression] for a
//! common unknown variance multiplier.
use crate::*;
use gaussian::MAX_DIM;

/// One linear observation with a positive noise variance (or variance multiplier).
#[derive(Clone, Debug, PartialEq)]
pub struct RegressionRow {
    x: Vec<f64>,
    y: f64,
    variance: f64,
}
impl RegressionRow {
    /// The model is y = x' beta + noise. All entries must be finite.
    pub fn new(x: Vec<f64>, y: f64, variance: f64) -> Result<Self> {
        check_dim(x.len())?;
        for &v in &x {
            finite(v)?;
        }
        Ok(Self {
            x,
            y: finite(y)?,
            variance: pos(variance)?,
        })
    }
    /// Feature values in coefficient order.
    pub fn features(&self) -> &[f64] {
        &self.x
    }
    /// Observed response.
    pub fn response(&self) -> f64 {
        self.y
    }
    /// Known variance or relative variance under the unknown-scale model.
    pub fn variance(&self) -> f64 {
        self.variance
    }

    fn innovation(&self, prior: &Gaussian, w: f64) -> Result<Option<gaussian::Innovation>> {
        if self.x.len() != prior.mean.len() {
            return Err(Error::Shape);
        }
        if unit(w)? == 0. {
            return Ok(None);
        }
        Ok(Some(prior.innovation(
            &self.x,
            &[pos(self.variance / w)?],
            &[self.y],
        )?))
    }
}
fn check_dim(d: usize) -> Result<()> {
    if d == 0 {
        return Err(Error::Shape);
    }
    if d > MAX_DIM {
        return Err(Error::Limit);
    }
    Ok(())
}

fn diagonal(d: usize, v: f64) -> Vec<f64> {
    let mut a = vec![0.; d * d];
    for k in 0..d {
        a[k * d + k] = v;
    }
    a
}

impl Gaussian {
    /// Zero-centered independent coefficient prior with a common variance.
    pub fn ridge(features: usize, variance: f64) -> Result<Self> {
        check_dim(features)?;
        Self::new(vec![0.; features], diagonal(features, pos(variance)?))
    }
    /// Observation distribution including independent measurement noise.
    pub fn predict_linear(&self, x: &[f64], variance: f64) -> Result<Normal> {
        let d = self.mean.len();
        check_dim(d)?;
        if x.len() != d {
            return Err(Error::Shape);
        }
        let l = factor(&self.cov, d, true)?;
        let v = sum((0..d).map(|j| sum((j..d).map(|i| x[i] * l[i * d + j])).powi(2)));
        Normal::new(dot(x, &self.mean), pos(variance)? + v)
    }
}
impl BayesianModel for Gaussian {
    type Observation = RegressionRow;
    fn weighted(&self, y: &RegressionRow, w: f64) -> Result<Self> {
        Ok(match y.innovation(self, w)? {
            None => self.clone(),
            Some(step) => step.fit.posterior,
        })
    }
    fn log_evidence(&self, y: &RegressionRow) -> Result<f64> {
        self.predict_linear(&y.x, y.variance)?.log_density(y.y)
    }
}
impl adaptive::PowerModel for Gaussian {
    fn work_per_row(&self) -> usize {
        self.mean.len().saturating_pow(3)
    }
}

/// Conditional coefficient law beta | s² ~ N(m, s² V), s² ~ inverse-gamma(a,b).
#[derive(Clone, Debug, PartialEq)]
pub struct NormalInverseGammaRegression {
    coefficients: Gaussian,
    shape: f64,
    scale: f64,
}
impl NormalInverseGammaRegression {
    /// Supply the Gaussian coefficient law at unit variance, shape and inverse-gamma scale.
    pub fn new(coefficients: Gaussian, shape: f64, scale: f64) -> Result<Self> {
        check_dim(coefficients.mean.len())?;
        Ok(Self {
            coefficients,
            shape: pos(shape)?,
            scale: pos(scale)?,
        })
    }
    /// Coefficient law conditional on a unit variance multiplier.
    pub fn unit_law(&self) -> &Gaussian {
        &self.coefficients
    }
    /// Inverse-gamma shape.
    pub fn shape(&self) -> f64 {
        self.shape
    }
    /// Inverse-gamma scale.
    pub fn scale(&self) -> f64 {
        self.scale
    }
    /// Predict a scalar response with relative variance v, including noise.
    pub fn predict_linear(&self, x: &[f64], v: f64) -> Result<StudentT> {
        let n = self.coefficients.predict_linear(x, v)?;
        StudentT::new(
            n.mean,
            (n.variance * (self.scale / self.shape)).sqrt(),
            2. * self.shape,
        )
    }
    fn updated(&self, coefficients: Gaussian, weight: f64, square: f64) -> Result<Self> {
        Self::new(
            coefficients,
            self.shape + 0.5 * weight,
            self.scale + 0.5 * square,
        )
    }
}
impl BayesianModel for NormalInverseGammaRegression {
    type Observation = RegressionRow;
    fn weighted(&self, y: &RegressionRow, w: f64) -> Result<Self> {
        match y.innovation(&self.coefficients, w)? {
            None => Ok(self.clone()),
            Some(step) => self.updated(step.fit.posterior, w, step.square),
        }
    }
    fn log_evidence(&self, y: &RegressionRow) -> Result<f64> {
        self.predict_linear(&y.x, y.variance)?.log_density(y.y)
    }
}
impl adaptive::PowerModel for NormalInverseGammaRegression {
    fn work_per_row(&self) -> usize {
        self.coefficients.work_per_row()
    }
}

/// Posterior and joint log marginal likelihood in the original response units.
#[derive(Clone, Debug)]
pub struct RegressionFit<M> {
    /// Updated coefficient model.
    pub posterior: M,
    /// Includes noise normalizers and residual variation after compression.
    pub log_evidence: f64,
}

/// Mergeable square-root sufficient statistics of independent unpowered rows.
/// The upper triangular factor summarizes the augmented, whitened design [X y].
/// These statistics contain no observation IDs. Only merge disjoint partitions.
#[derive(Clone, Debug)]
pub struct RegressionStats {
    width: usize,
    root: Vec<f64>,
    rows: u64,
    log_noise: f64,
}
impl RegressionStats {
    /// Empty summary for a fixed number of predictors (including any intercept).
    pub fn new(features: usize) -> Result<Self> {
        check_dim(features)?;
        let width = features + 1;
        Ok(Self {
            width,
            root: vec![0.; width * width],
            rows: 0,
            log_noise: 0.,
        })
    }
    /// Number of observations accumulated.
    pub fn rows(&self) -> u64 {
        self.rows
    }
    /// Insert a row using orthogonal rotations. Failure leaves the summary unchanged.
    pub fn push(&mut self, row: &RegressionRow) -> Result<()> {
        if row.x.len() + 1 != self.width {
            return Err(Error::Shape);
        }
        let mut next = self.clone();
        next.rows += 1;
        count(next.rows)?;
        next.log_noise = finite(next.log_noise + row.variance.ln())?;
        let sd = row.variance.sqrt();
        let mut x: Vec<_> = row.x.iter().chain([&row.y]).map(|v| v / sd).collect();
        next.rotate(&mut x)?;
        *self = next;
        Ok(())
    }
    fn rotate(&mut self, x: &mut [f64]) -> Result<()> {
        for (j, r) in self.root.chunks_exact_mut(self.width).enumerate() {
            if x[j] == 0. {
                continue;
            }
            let norm = finite(r[j].hypot(x[j]))?;
            let (c, s) = (r[j] / norm, x[j] / norm);
            r[j] = norm;
            for k in j + 1..self.width {
                (r[k], x[k]) = (finite(c * r[k] + s * x[k])?, finite(c * x[k] - s * r[k])?);
            }
        }
        Ok(())
    }
    /// Combine two summaries in the same design and units.
    pub fn merge(&self, other: &Self) -> Result<Self> {
        if self.width != other.width {
            return Err(Error::Shape);
        }
        let mut out = self.clone();
        out.rows += other.rows;
        count(out.rows)?;
        out.log_noise = finite(out.log_noise + other.log_noise)?;
        for row in other.root.chunks_exact(self.width) {
            out.rotate(&mut row.to_vec())?;
        }
        Ok(out)
    }

    fn reduce(&self, prior: &Gaussian) -> Result<(Gaussian, f64, f64)> {
        let d = self.width - 1;
        if d != prior.mean.len() {
            return Err(Error::Shape);
        }
        if self.rows == 0 {
            return Ok((prior.clone(), 0., 0.));
        }
        let mut h = Vec::with_capacity(d * d);
        let mut y = Vec::with_capacity(d);
        for row in self.root.chunks_exact(self.width).take(d) {
            h.extend_from_slice(&row[..d]);
            y.push(row[d]);
        }
        let step = prior.innovation(&h, &diagonal(d, 1.), &y)?;
        let residual = self.root[self.root.len() - 1];
        Ok((
            step.fit.posterior,
            finite(step.square + residual * residual)?,
            finite(step.log_det + self.log_noise)?,
        ))
    }
    /// Condition a known-variance coefficient prior once on the entire summary.
    pub fn fit(&self, prior: &Gaussian) -> Result<RegressionFit<Gaussian>> {
        let (posterior, q, ld) = self.reduce(prior)?;
        Ok(RegressionFit {
            posterior,
            log_evidence: finite(-0.5 * (count(self.rows)? * LOG_TAU + ld + q))?,
        })
    }
    /// Integrate out the common variance multiplier analytically.
    pub fn fit_unknown(
        &self,
        prior: &NormalInverseGammaRegression,
    ) -> Result<RegressionFit<NormalInverseGammaRegression>> {
        let (coefficients, q, ld) = self.reduce(prior.unit_law())?;
        let n = count(self.rows)?;
        let posterior = prior.updated(coefficients, n, q)?;
        let log_evidence = finite(
            rising(prior.shape, n / 2.)
                - 0.5 * (n * (LOG_TAU + prior.scale.ln()) + ld)
                - posterior.shape * (0.5 * q / prior.scale).ln_1p(),
        )?;
        Ok(RegressionFit {
            posterior,
            log_evidence,
        })
    }
}

/// An explicit affine coefficient map between ordered designs. Matrix rows
/// follow the target axes, columns follow the source axes. The caller owns
/// unit conversions, intercept conventions and the independent noise assumption.
#[derive(Clone, Debug)]
pub struct CoefficientMap {
    /// Required source coordinates, including units.
    pub source: exchange::Coordinates,
    /// Declared target coordinates in output order.
    pub target: exchange::Coordinates,
    /// Linear transform, offset and additional independent covariance.
    pub affine: Affine,
    /// Scientific justification for transferring these coefficients.
    pub assumption: String,
}

/// A mapped coefficient law and its provenance. Source evidence remains
/// attached to the input and cannot be replayed as target observations.
#[derive(Clone, Debug)]
pub struct CoefficientTransfer {
    /// Original source fit, possibly containing data.
    pub input: exchange::Fit,
    /// Mapping and both coordinate contracts.
    pub mapping: CoefficientMap,
    /// Law-only target prior.
    pub prior: exchange::Fit,
}
impl CoefficientMap {
    /// Check the ordered coordinates before applying the bridge.
    pub fn apply(&self, input: &exchange::Fit) -> Result<CoefficientTransfer> {
        if input.coordinates() != &self.source {
            return Err(Error::Incompatible);
        }
        self.target.validate()?;
        exchange::label(&self.assumption)?;
        let exchange::Law::Vector(coefficients) = input.law() else {
            return Err(Error::Incompatible);
        };
        if self.target.axes.len() != self.affine.b.len() {
            return Err(Error::Shape);
        }
        let law = self.affine.transfer(coefficients)?.prior;
        let prior = exchange::Fit::external(self.target.clone(), exchange::Law::Vector(law))?;
        Ok(CoefficientTransfer {
            input: input.clone(),
            mapping: self.clone(),
            prior,
        })
    }
}
