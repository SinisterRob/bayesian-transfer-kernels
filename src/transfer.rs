//! Typed operators on distributions and learning from independent historical evidence.
use crate::*;
/// Result of an explicit mapping.
#[derive(Clone, Debug)]
pub struct TransferResult<T> {
    /// Prior in target coordinates.
    pub prior: T,
    /// Source weights when defined. Their interpretation depends on the operator.
    pub weights: Vec<f64>,
    /// Whether this operator uses an approximation.
    pub approximate: bool,
}
impl<T> TransferResult<T> {
    pub(crate) fn exact(prior: T) -> Self {
        Self {
            prior,
            weights: vec![],
            approximate: false,
        }
    }
}
/// Transform a source distribution into a target prior.
pub trait TransferOperator<S> {
    /// Resulting distribution.
    type Target;
    /// Apply a checked transformation.
    fn transfer(&self, source: &S) -> Result<TransferResult<Self::Target>>;
}
/// Reuse an unchanged posterior.
pub struct Identity;
impl<S: Clone> TransferOperator<S> for Identity {
    type Target = S;
    fn transfer(&self, s: &S) -> Result<TransferResult<S>> {
        Ok(TransferResult::exact(s.clone()))
    }
}
/// Independent additive Gaussian uncertainty, parameterized by variance.
pub struct Commensurate(pub f64);
impl TransferOperator<Normal> for Commensurate {
    type Target = Normal;
    fn transfer(&self, s: &Normal) -> Result<TransferResult<Normal>> {
        if finite(self.0)? < 0. {
            return Err(Error::Invalid("negative variance"));
        }
        Ok(TransferResult::exact(Normal::new(
            s.mean,
            s.variance + self.0,
        )?))
    }
}
/// Posterior and normalized scalar precision weights, source first.
pub fn blend(s: Normal, target: Normal) -> Result<TransferResult<Normal>> {
    let m = s.variance.max(target.variance);
    let total = s.variance / m + target.variance / m;
    Ok(TransferResult {
        prior: s.update(&target)?,
        weights: vec![target.variance / m / total, s.variance / m / total],
        approximate: false,
    })
}
/// Affine Gaussian map with independent noise. Matrices use row-major storage.
#[derive(Clone, Debug)]
pub struct Affine {
    /// Target-by-source linear map.
    pub a: Vec<f64>,
    /// Target offsets.
    pub b: Vec<f64>,
    /// Target noise covariance.
    pub q: Vec<f64>,
}
impl TransferOperator<Gaussian> for Affine {
    type Target = Gaussian;
    fn transfer(&self, s: &Gaussian) -> Result<TransferResult<Gaussian>> {
        let n = s.mean.len();
        let m = self.b.len();
        if n.checked_mul(m) != Some(self.a.len()) {
            return Err(Error::Shape);
        }
        factor(&self.q, m, true)?;
        let mut ac = vec![0.; self.a.len()];
        let mut y = self.b.clone();
        for (i, row) in self.a.chunks_exact(n).enumerate() {
            y[i] += dot(row, &s.mean);
            for (j, col) in s.cov.chunks_exact(n).enumerate() {
                ac[i * n + j] = dot(row, col);
            }
        }
        let mut v = self.q.clone();
        for i in 0..m {
            for j in 0..=i {
                v[i * m + j] += dot(&ac[i * n..(i + 1) * n], &self.a[j * n..(j + 1) * n]);
                v[j * m + i] = v[i * m + j];
            }
        }
        Ok(TransferResult::exact(Gaussian::new(y, v)?))
    }
}
/// Historical observations and their common fixed likelihood exponent.
pub struct History<'a, O> {
    /// Independent records.
    pub data: &'a [O],
    /// Borrowing fraction.
    pub power: f64,
}
/// Update one baseline using independent sources. Each source contributes its likelihood exactly once.
pub fn power_prior<M: BayesianModel>(
    base: &M,
    sources: &[History<'_, M::Observation>],
) -> Result<TransferResult<M>> {
    let mut prior = base.clone();
    let mut weights = vec![];
    for h in sources {
        weights.push(unit(h.power)?);
        if h.power == 0. {
            continue;
        }
        for y in h.data {
            prior = prior.weighted(y, h.power)?;
        }
    }
    Ok(TransferResult {
        prior,
        weights,
        approximate: false,
    })
}
pub(crate) fn normalize(mut v: Vec<f64>) -> Result<(Vec<f64>, f64)> {
    let m = finite(v.iter().copied().fold(f64::NEG_INFINITY, f64::max))?;
    let z = sum(v.iter().map(|a| (a - m).exp())).ln();
    for x in &mut v {
        *x = (*x - m) - z;
    }
    Ok((v, finite(m + z)?))
}
/// Finite mixture of competing models with the same observation space.
/// Log weights preserve the possibility of recovery after strong conflicting evidence.
#[derive(Debug, Clone)]
pub struct Mixture<M> {
    components: Vec<M>,
    logs: Vec<f64>,
}
impl<M> Mixture<M> {
    pub(crate) fn from_logs(components: Vec<M>, logs: Vec<f64>) -> Result<Self> {
        if components.len() != logs.len() || logs.is_empty() {
            return Err(Error::Shape);
        }
        Ok(Self {
            components,
            logs: normalize(logs)?.0,
        })
    }
    /// Normalize nonnegative weights and retain all components.
    pub fn new(models: Vec<(f64, M)>) -> Result<Self> {
        let mut components = vec![];
        let mut v = vec![];
        for (w, m) in models {
            if finite(w)? < 0. {
                return Err(Error::Invalid("negative weight"));
            }
            v.push(w.ln());
            components.push(m);
        }
        if v.iter().all(|x| x.is_infinite()) {
            return Err(Error::Invalid("zero mass"));
        }
        Ok(Self {
            components,
            logs: normalize(v)?.0,
        })
    }
    /// Transfer component followed by a weak component.
    pub fn robust(transfer: M, weak: M, w: f64) -> Result<Self> {
        Self::new(vec![(unit(w)?, transfer), (1. - w, weak)])
    }
    /// Normalized log probabilities, retaining components too small to exponentiate.
    pub fn log_weights(&self) -> &[f64] {
        &self.logs
    }
    /// Normalized posterior model probabilities.
    pub fn weights(&self) -> Vec<f64> {
        self.logs.iter().map(|l| l.exp()).collect()
    }
    /// Current component posteriors.
    pub fn components(&self) -> &[M] {
        &self.components
    }
}
impl<M: BayesianModel> Mixture<M> {
    fn evidence(&self, y: &M::Observation) -> Result<(Vec<f64>, f64)> {
        normalize(
            self.components
                .iter()
                .zip(&self.logs)
                .map(|(m, w)| Ok(m.log_evidence(y)? + w))
                .collect::<Result<_>>()?,
        )
    }
    /// Update all components and posterior model probabilities.
    pub fn update(&self, y: &M::Observation) -> Result<Self> {
        let logs = self.evidence(y)?.0;
        let components = self
            .components
            .iter()
            .map(|m| m.update(y))
            .collect::<Result<_>>()?;
        Ok(Self { logs, components })
    }
}
impl<M: BayesianModel> PosteriorPredictive for Mixture<M> {
    type Outcome = M::Observation;
    fn log_predictive(&self, y: &M::Observation) -> Result<f64> {
        Ok(self.evidence(y)?.1)
    }
}
impl Mixture<Normal> {
    /// Approximate the mixture by one Gaussian with the same first two moments.
    pub fn moment_match(&self) -> Result<TransferResult<Normal>> {
        let weights = self.weights();
        let m = sum(weights
            .iter()
            .zip(&self.components)
            .map(|(w, c)| w * c.mean));
        let v = sum(weights
            .iter()
            .zip(&self.components)
            .map(|(w, c)| w * (c.variance + (c.mean - m).powi(2))));
        Ok(TransferResult {
            prior: Normal::new(m, v)?,
            weights,
            approximate: true,
        })
    }
}
