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
