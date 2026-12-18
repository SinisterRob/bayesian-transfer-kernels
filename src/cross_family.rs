//! Exact bridges. The caller establishes parameter identity and disjoint evidence.
use crate::*;
/// Reuse a common homogeneous Poisson-process intensity with the same units.
pub struct SharedRate;
macro_rules! bridge {
    ($a:ty,$b:ty) => {
        impl TransferOperator<$a> for SharedRate {
            type Target = $b;
            fn transfer(&self, s: &$a) -> Result<TransferResult<$b>> {
                Ok(TransferResult::exact(<$b>::new(s.shape, s.rate)?))
            }
        }
    };
}
bridge!(GammaPoisson, GammaExponential);
bridge!(GammaExponential, GammaPoisson);
/// Partition categories into a success subset and its complement.
pub struct Group(pub Vec<bool>);
impl TransferOperator<DirichletMultinomial> for Group {
    type Target = BetaBinomial;
    fn transfer(&self, s: &DirichletMultinomial) -> Result<TransferResult<BetaBinomial>> {
        if self.0.len() != s.0.len() {
            return Err(Error::Shape);
        }
        let mass = |flag| {
            sum(s
                .0
                .iter()
                .zip(&self.0)
                .filter_map(|(&a, &b)| (b == flag).then_some(a)))
        };
        Ok(TransferResult::exact(BetaBinomial::new(
            mass(true),
            mass(false),
        )?))
    }
}
/// Independent conditional Dirichlet allocations, successes followed by failures.
/// The concentrations within each block must sum to the corresponding Beta parameter.
pub struct Allocate {
    /// Success block.
    pub success: Vec<f64>,
    /// Failure block.
    pub failure: Vec<f64>,
}
impl TransferOperator<BetaBinomial> for Allocate {
    type Target = DirichletMultinomial;
    fn transfer(&self, s: &BetaBinomial) -> Result<TransferResult<DirichletMultinomial>> {
        for (a, v) in [(s.alpha, &self.success), (s.beta, &self.failure)] {
            if v.is_empty() || (sum(v.iter().copied()) - a).abs() > 1e-13 * a {
                return Err(Error::Invalid("incompatible allocation"));
            }
        }
        Ok(TransferResult::exact(DirichletMultinomial::new(
            [self.success.as_slice(), self.failure.as_slice()].concat(),
        )?))
    }
}
/// Scalar linear functional of a Gaussian vector.
pub struct Project(pub Vec<f64>);
impl TransferOperator<Gaussian> for Project {
    type Target = Normal;
    fn transfer(&self, s: &Gaussian) -> Result<TransferResult<Normal>> {
        let g = Affine {
            a: self.0.clone(),
            b: vec![0.],
            q: vec![0.],
        }
        .transfer(s)?
        .prior;
        Ok(TransferResult::exact(Normal::new(g.mean[0], g.cov[0])?))
    }
}
/// Integrate out unknown variance to obtain a Student law for the latent mean.
pub struct MarginalMean;
impl TransferOperator<NormalInverseGamma> for MarginalMean {
    type Target = StudentT;
    fn transfer(&self, s: &NormalInverseGamma) -> Result<TransferResult<StudentT>> {
        Ok(TransferResult::exact(s.marginal_mean()?))
    }
}

/// A binary split of a simplex with independent conditional allocations.
/// Observing only the event updates the root without inventing fine counts.
/// Category order is inherited from the original Dirichlet law.
#[derive(Clone, Debug)]
pub struct DirichletTree {
    event: Vec<bool>,
    root: BetaBinomial,
    conditional: DirichletMultinomial,
}
impl DirichletTree {
    /// Retain the within-group shape vectors when grouping categories.
    pub fn split(prior: DirichletMultinomial, group: Group) -> Result<Self> {
        let root = group.transfer(&prior)?.prior;
        Ok(Self {
            event: group.0,
            root,
            conditional: prior,
        })
    }
    /// Distribution of total mass assigned to the selected categories.
    pub fn event_mass(&self) -> BetaBinomial {
        self.root
    }
    /// Update from binary outcomes alone.
    pub fn observe_event(&self, trials: Trials) -> Result<Self> {
        Ok(Self {
            root: self.root.update(&trials)?,
            ..self.clone()
        })
    }
    /// Recover an ordinary Dirichlet only when the allocation totals agree.
    /// A singleton has no internal variation and can adopt any positive shape.
    pub fn flatten(&self) -> Result<DirichletMultinomial> {
        let mut alpha = self.conditional.alpha().to_vec();
        for (flag, target) in [(true, self.root.alpha()), (false, self.root.beta())] {
            let mut indices = self
                .event
                .iter()
                .enumerate()
                .filter_map(|(i, &f)| (f == flag).then_some(i));
            let first = indices.next().ok_or(Error::Shape)?;
            if indices.clone().next().is_none() {
                alpha[first] = target;
            } else if sum(std::iter::once(first).chain(indices).map(|i| alpha[i])) != target {
                return Err(Error::Incompatible);
            }
        }
        DirichletMultinomial::new(alpha)
    }
    /// Category means and full row-major covariance from total covariance.
    pub fn moments(&self) -> Result<(Vec<f64>, Vec<f64>)> {
        let a = self.conditional.alpha();
        let n = a.len();
        let size = n
            .checked_mul(n)
            .filter(|&s| s <= isize::MAX as usize / 8)
            .ok_or(Error::Limit)?;
        let mut cov = Vec::new();
        cov.try_reserve_exact(size).map_err(|_| Error::Limit)?;
        let block = Group(self.event.clone()).transfer(&self.conditional)?.prior;
        let total = |b| if b { block.alpha() } else { block.beta() };
        let mass = |b| {
            if b {
                self.root.mean()
            } else {
                1. - self.root.mean()
            }
        };
        let v = self.root.variance();
        let shares: Vec<_> = a
            .iter()
            .zip(&self.event)
            .map(|(x, &b)| x / total(b))
            .collect();
        let means = shares
            .iter()
            .zip(&self.event)
            .map(|(x, &b)| x * mass(b))
            .collect();
        for (i, &u) in shares.iter().enumerate() {
            let b = self.event[i];
            for (j, &z) in shares.iter().enumerate() {
                let prod = u * z;
                cov.push(if b == self.event[j] {
                    let within = ((if i == j { u } else { 0. }) - prod) / (total(b) + 1.);
                    v * prod + (v + mass(b).powi(2)) * within
                } else {
                    -v * prod
                });
            }
        }
        Ok((means, cov))
    }
    fn partition(&self, x: &[u64]) -> Result<Trials> {
        if x.len() != self.event.len() {
            return Err(Error::Shape);
        }
        let mut t = Trials {
            successes: 0,
            total: 0,
        };
        for (&k, &flag) in x.iter().zip(&self.event) {
            t.total = t.total.checked_add(k).ok_or(Error::Numerical)?;
            if flag {
                t.successes += k
            }
        }
        Ok(t)
    }
}
impl BayesianModel for DirichletTree {
    type Observation = Vec<u64>;
    fn weighted(&self, x: &Vec<u64>, w: f64) -> Result<Self> {
        Ok(Self {
            event: self.event.clone(),
            root: self.root.weighted(&self.partition(x)?, w)?,
            conditional: self.conditional.weighted(x, w)?,
        })
    }
    fn log_evidence(&self, x: &Vec<u64>) -> Result<f64> {
        let mut log = self.root.log_evidence(&self.partition(x)?)?;
        for flag in [true, false] {
            let mut shapes = vec![];
            let mut counts = vec![];
            for ((&b, &a), &k) in self.event.iter().zip(self.conditional.alpha()).zip(x) {
                if b == flag {
                    shapes.push(a);
                    counts.push(k);
                }
            }
            if shapes.len() > 1 {
                log += DirichletMultinomial::new(shapes)?.log_evidence(&counts)?;
            }
        }
        finite(log)
    }
}
