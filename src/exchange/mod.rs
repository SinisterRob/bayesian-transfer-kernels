//! External fits with explicit coordinates and optional replayable evidence.
//!
//! Use [Fit::external] for a posterior alone. Use [Fit::replay] for a
//! reproducible fit, then [pool] to combine disjoint histories under one prior.
//! A declaration records the caller's assumptions, not empirical proof.
use crate::*;
use std::collections::BTreeSet;

mod wire;
const MAX_ROWS: usize = 4096;
const MAX_AXES: usize = 128;
const MAX_BYTES: usize = 4 * 1024 * 1024;

pub(crate) fn label(s: &str) -> Result<()> {
    if s.is_empty() || s.len() > 255 || s.trim() != s || s.chars().any(char::is_control) {
        return Err(Error::Record);
    }
    Ok(())
}

/// Parameter identity, physical unit and ordered vector or category labels.
/// For rates, the unit is the duration unit in the denominator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Coordinates {
    /// Common latent quantity, distinct from any observation identifier.
    pub latent: String,
    /// Exact unit identifier. Use "1" for dimensionless values.
    pub unit: String,
    /// Empty for scalars, otherwise one unique label per coordinate.
    pub axes: Vec<String>,
}
impl Coordinates {
    /// Scalar coordinates. Validated on entry to a fit.
    pub fn scalar(latent: &str, unit: &str) -> Self {
        Self {
            latent: latent.into(),
            unit: unit.into(),
            axes: vec![],
        }
    }
    pub(crate) fn validate(&self) -> Result<()> {
        label(&self.latent)?;
        label(&self.unit)?;
        if self.axes.len() > MAX_AXES {
            return Err(Error::Limit);
        }
        let mut seen = BTreeSet::new();
        for axis in &self.axes {
            label(axis)?;
            if !seen.insert(axis) {
                return Err(Error::Incompatible);
            }
        }
        Ok(())
    }
}

/// The imported family fixes parameter conventions, support and observation design.
#[derive(Clone, Debug, PartialEq)]
pub enum Law {
    /// Known-variance mean.
    Normal(Normal),
    /// Success probability.
    Beta(BetaBinomial),
    /// Intensity for event counts.
    CountRate(GammaPoisson),
    /// Intensity for waiting times.
    WaitRate(GammaExponential),
    /// Unknown mean and variance.
    LocationScale(NormalInverseGamma),
    /// Ordered category probabilities.
    Categories(DirichletMultinomial),
    /// Unknown vector mean and covariance.
    VectorScale(NormalInverseWishart),
    /// Gaussian coefficients, possibly singular, with optional linear observations.
    Vector(Gaussian),
    /// Student location-scale law. Law-only import.
    Student(StudentT),
}

/// One observed outcome including its fixed design. Each row is an indivisible partition.
#[derive(Clone, Debug)]
pub enum Observation {
    /// Estimate and known sampling variance.
    Estimate(Normal),
    /// Binomial trials.
    Binary(Trials),
    /// Count and exposure.
    Events(Count),
    /// Complete waiting time.
    Wait(f64),
    /// Right-censored duration, with an independent censoring mechanism.
    Censored(f64),
    /// Scalar Gaussian observation.
    Scalar(f64),
    /// Ordered category counts.
    Histogram(Vec<u64>),
    /// Scalar regression response with design vector and known variance.
    Linear(regression::RegressionRow),
    /// Gaussian vector observation.
    Vector(Vec<f64>),
}
impl Law {
    fn same_prior(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::CountRate(x), Self::WaitRate(y)) | (Self::WaitRate(y), Self::CountRate(x)) => {
                x.shape() == y.shape() && x.rate() == y.rate()
            }
            _ => self == other,
        }
    }
    fn validate(&self, c: &Coordinates) -> Result<()> {
        let size = match self {
            Self::Categories(x) => x.alpha().len(),
            Self::VectorScale(x) => x.location().len(),
            Self::Vector(x) => x.mean().len(),
            _ => 0,
        };
        if size != c.axes.len()
            || (matches!(self, Self::Beta(_) | Self::Categories(_)) && c.unit != "1")
        {
            return Err(Error::Incompatible);
        }
        Ok(())
    }
    fn apply_weight(&self, y: &Observation, w: f64) -> Result<Self> {
        use Observation::*;
        Ok(match (self, y) {
            (Self::Normal(p), Estimate(x)) => Self::Normal(p.weighted(x, w)?),
            (Self::Beta(p), Binary(x)) => Self::Beta(p.weighted(x, w)?),
            (Self::CountRate(p), Events(x)) => Self::CountRate(p.weighted(x, w)?),
            (Self::WaitRate(p), Wait(x)) => Self::WaitRate(p.weighted(x, w)?),
            (Self::WaitRate(p), Censored(t)) => {
                Self::WaitRate(p.update_duration(0, weighted_duration(*t, w)?)?)
            }
            (Self::CountRate(p), Censored(t)) => Self::CountRate(GammaPoisson::new(
                p.shape(),
                p.rate() + weighted_duration(*t, w)?,
            )?),
            (Self::CountRate(p), Wait(x)) => Self::CountRate(
                SharedRate
                    .transfer(&SharedRate.transfer(p)?.prior.weighted(x, w)?)?
                    .prior,
            ),
            (Self::WaitRate(p), Events(x)) => Self::WaitRate(
                SharedRate
                    .transfer(&SharedRate.transfer(p)?.prior.weighted(x, w)?)?
                    .prior,
            ),
            (Self::LocationScale(p), Scalar(x)) => Self::LocationScale(p.weighted(x, w)?),
            (Self::Categories(p), Histogram(x)) => Self::Categories(p.weighted(x, w)?),
            (Self::Vector(p), Linear(x)) => Self::Vector(p.weighted(x, w)?),
            (Self::VectorScale(p), Vector(x)) => Self::VectorScale(p.weighted(x, w)?),
            _ => return Err(Error::Incompatible),
        })
    }
    /// Log predictive mass or density in the outcome's original measure.
    pub fn log_predictive(&self, y: &Observation) -> Result<f64> {
        use Observation::*;
        match (self, y) {
            (Self::Normal(p), Estimate(x)) => p.log_evidence(x),
            (Self::Beta(p), Binary(x)) => p.log_evidence(x),
            (Self::CountRate(p), Events(x)) => p.log_evidence(x),
            (Self::WaitRate(p), Wait(x)) => p.log_evidence(x),
            (Self::WaitRate(p), Censored(t)) => p.log_survival(*t),
            (Self::CountRate(p), Censored(t)) => SharedRate.transfer(p)?.prior.log_survival(*t),
            (Self::CountRate(p), Wait(x)) => SharedRate.transfer(p)?.prior.log_evidence(x),
            (Self::WaitRate(p), Events(x)) => SharedRate.transfer(p)?.prior.log_evidence(x),
            (Self::LocationScale(p), Scalar(x)) => p.log_evidence(x),
            (Self::Categories(p), Histogram(x)) => p.log_evidence(x),
            (Self::Vector(p), Linear(x)) => p.log_evidence(x),
            (Self::VectorScale(p), Vector(x)) => p.log_evidence(x),
            _ => Err(Error::Incompatible),
        }
    }
}

/// A stable atomic observation ID, outcome, and fixed power.
#[derive(Clone, Debug)]
pub struct Atom {
    /// Unique observation ID across all source and target partitions.
    pub id: String,
    /// Outcome in the declared coordinates.
    pub observation: Observation,
    /// Likelihood power, excluding the baseline.
    pub power: f64,
}
impl Atom {
    /// Full-weight evidence.
    pub fn new(id: &str, observation: Observation) -> Self {
        Self {
            id: id.into(),
            observation,
            power: 1.,
        }
    }
}

/// Inputs sufficient to rebuild the posterior from a single baseline.
#[derive(Clone, Debug)]
pub struct History {
    /// Identity of the common prior.
    pub baseline_id: String,
    /// Prior before any evidence was applied.
    pub baseline: Law,
    /// Source declarations, including disjointness and conditional independence.
    pub assumptions: Vec<String>,
    /// Ordered partitions, each with its own stable ID.
    pub atoms: Vec<Atom>,
}
impl History {
    fn check(&self, coords: &Coordinates) -> Result<()> {
        label(&self.baseline_id)?;
        self.baseline.validate(coords)?;
        if self.atoms.len() > MAX_ROWS || self.assumptions.len() > MAX_ROWS {
            return Err(Error::Limit);
        }
        if self.assumptions.is_empty() {
            return Err(Error::Undeclared);
        }
        for a in &self.assumptions {
            label(a)?;
        }
        if matches!(self.baseline, Law::Student(_)) {
            return Err(Error::Incompatible);
        }
        if matches!(self.baseline, Law::VectorScale(_) | Law::Vector(_))
            && (self.atoms.len() as u64) * (coords.axes.len() as u64).pow(3) > 64_000_000
        {
            return Err(Error::Limit);
        }
        let mut seen = BTreeSet::new();
        for atom in &self.atoms {
            label(&atom.id)?;
            unit(atom.power)?;
            if !seen.insert(&atom.id) {
                return Err(Error::Overlap);
            }
        }
        Ok(())
    }
}

/// A validated external distribution. History is available only after replay.
#[derive(Clone, Debug)]
pub struct Fit {
    coords: Coordinates,
    law: Law,
    history: Option<History>,
}
impl Fit {
    /// Accept a law without claiming its likelihood can be recovered.
    pub fn external(coords: Coordinates, law: Law) -> Result<Self> {
        coords.validate()?;
        law.validate(&coords)?;
        Ok(Self {
            coords,
            law,
            history: None,
        })
    }
    /// Rebuild a posterior in row order. Reject repeated identities before updating.
    pub fn replay(coords: Coordinates, history: History) -> Result<Self> {
        coords.validate()?;
        history.check(&coords)?;
        let mut law = history.baseline.clone();
        for a in &history.atoms {
            law = law.weighted(&a.observation, a.power)?;
        }
        Ok(Self {
            coords,
            law,
            history: Some(history),
        })
    }
    /// Current parameter law.
    pub fn law(&self) -> &Law {
        &self.law
    }
    /// Validated coordinates.
    pub fn coordinates(&self) -> &Coordinates {
        &self.coords
    }
    /// Read-only source declarations and evidence, if available.
    pub fn history(&self) -> Result<&History> {
        self.history.as_ref().ok_or(Error::MissingEvidence)
    }
    /// Recompute excluding one partition, rejecting unknown identifiers.
    pub fn without(&self, id: &str) -> Result<Self> {
        let mut h = self.history()?.clone();
        let n = h.atoms.len();
        h.atoms.retain(|a| a.id != id);
        if h.atoms.len() == n {
            return Err(Error::MissingEvidence);
        }
        Self::replay(self.coords.clone(), h)
    }
    /// Joint log evidence of the original ordered observations for a full-weight fit.
    /// Powered likelihoods are not ordinary observation probabilities.
    pub fn log_evidence(&self) -> Result<f64> {
        let h = self.history()?;
        let mut law = h.baseline.clone();
        let mut terms = Vec::with_capacity(h.atoms.len());
        for a in &h.atoms {
            if a.power != 1. {
                return Err(Error::Invalid("powered history"));
            }
            terms.push(law.log_predictive(&a.observation)?);
            law = law.weighted(&a.observation, 1.)?;
        }
        finite(sum(terms))
    }
    /// Append independent target observations in the same coordinates, keeping their identities.
    pub fn extend(
        &self,
        coords: &Coordinates,
        rows: Vec<Atom>,
        relationship: Dependence<'_>,
    ) -> Result<Self> {
        if coords != &self.coords {
            return Err(Error::Incompatible);
        }
        let attestation = relationship.require_independent()?;
        let mut h = self.history()?.clone();
        if rows.len() > MAX_ROWS - h.atoms.len() {
            return Err(Error::Limit);
        }
        h.atoms.extend(rows);
        h.assumptions.push(attestation.into());
        Self::replay(coords.clone(), h)
    }
    /// Change the duration unit of a homogeneous rate. For hours to minutes use 60.
    /// The count exposure and waits change with the unit, while counts stay fixed.
    pub fn rescale_time(&self, target_unit: &str, units_per_old: f64) -> Result<Self> {
        let k = pos(units_per_old)?;
        let mut c = self.coords.clone();
        c.unit = target_unit.into();
        c.validate()?;
        if self.coords.unit == target_unit && k != 1. {
            return Err(Error::Incompatible);
        }
        let convert = |law: &Law| match law {
            Law::CountRate(p) => Ok(Law::CountRate(GammaPoisson::new(p.shape(), p.rate() * k)?)),
            Law::WaitRate(p) => Ok(Law::WaitRate(GammaExponential::new(
                p.shape(),
                p.rate() * k,
            )?)),
            _ => Err(Error::Incompatible),
        };
        let Some(mut h) = self.history.clone() else {
            return Self::external(c, convert(&self.law)?);
        };
        h.baseline = convert(&h.baseline)?;
        for a in &mut h.atoms {
            match &mut a.observation {
                Observation::Events(x) => x.exposure = pos(x.exposure * k)?,
                Observation::Wait(t) | Observation::Censored(t) => {
                    let new = finite(*t * k)?;
                    if *t > 0. && new == 0. {
                        return Err(Error::Numerical);
                    }
                    *t = new
                }
                _ => return Err(Error::Incompatible),
            }
        }
        h.assumptions
            .push(format!("duration x {k:e} from {}", self.coords.unit));
        Self::replay(c, h)
    }
}

/// Pool disjoint independent fits, multiplying each row's power by its source power.
/// The attestation declares that IDs use one partition scheme and the observations
/// are conditionally independent. Zero-power sources contribute no rows.
pub fn pool(sources: &[(&Fit, f64)], relationship: Dependence<'_>) -> Result<Fit> {
    let attestation = relationship.require_independent()?;
    if sources.len() > MAX_ROWS {
        return Err(Error::Limit);
    }
    let first = sources
        .iter()
        .find(|(_, w)| *w != 0.)
        .or_else(|| sources.first())
        .ok_or(Error::MissingEvidence)?
        .0;
    let base = first.history()?;
    let mut combined = History {
        baseline_id: base.baseline_id.clone(),
        baseline: base.baseline.clone(),
        assumptions: vec![attestation.into()],
        atoms: vec![],
    };
    for &(fit, w) in sources {
        if unit(w)? == 0. {
            continue;
        }
        let h = fit.history()?;
        if fit.coords != first.coords
            || h.baseline_id != base.baseline_id
            || !h.baseline.same_prior(&base.baseline)
        {
            return Err(Error::Incompatible);
        }
        if h.atoms.len() > MAX_ROWS - combined.atoms.len()
            || h.assumptions.len() > MAX_ROWS - combined.assumptions.len()
        {
            return Err(Error::Limit);
        }
        combined.assumptions.extend_from_slice(&h.assumptions);
        for a in &h.atoms {
            let mut row = a.clone();
            row.power *= w;
            if row.power == 0. && a.power != 0. {
                return Err(Error::Numerical);
            }
            combined.atoms.push(row);
        }
    }
    Fit::replay(first.coords.clone(), combined)
}

/// Relationship among the evidence partitions being combined.
#[derive(Clone, Copy, Debug)]
pub enum Dependence<'a> {
    /// Available information cannot establish disjointness or conditional independence.
    Unknown,
    /// Intersecting observation partitions.
    Overlapping,
    /// The caller attests both properties and supplies the reason.
    DisjointIndependent(&'a str),
}
impl<'a> Dependence<'a> {
    fn require_independent(self) -> Result<&'a str> {
        match self {
            Self::Unknown => Err(Error::Undeclared),
            Self::Overlapping => Err(Error::Overlap),
            Self::DisjointIndependent(reason) => {
                if reason.trim().is_empty() {
                    return Err(Error::Undeclared);
                }
                label(reason)?;
                Ok(reason)
            }
        }
    }
}

fn weighted_duration(t: f64, w: f64) -> Result<f64> {
    if finite(t)? < 0. {
        return Err(Error::Invalid("negative duration"));
    }
    Ok(t * w)
}

impl BayesianModel for Law {
    type Observation = Observation;
    fn weighted(&self, y: &Observation, w: f64) -> Result<Self> {
        self.apply_weight(y, unit(w)?)
    }
    fn log_evidence(&self, y: &Observation) -> Result<f64> {
        self.log_predictive(y)
    }
}

/// Inputs and result of a checked normalized power analysis. The two fits
/// retain their histories separately so the target prefix stays identifiable.
#[derive(Clone, Debug)]
pub struct DiscountAnalysis {
    /// Historical observations subject to a common power.
    pub source: Fit,
    /// Undiscounted observations used to learn that power.
    pub target: Fit,
    /// Disjointness and independence declaration supplied by the caller.
    pub assumption: String,
    /// Prior used for the learned power.
    pub prior: adaptive::DiscountPrior,
    /// Quadrature policy used in this analysis.
    pub policy: adaptive::Quadrature,
    /// Adaptive posterior retaining a mixture over discounts.
    pub posterior: adaptive::Integrated<Law>,
}

impl Fit {
    /// Learn a shared historical discount from independent target evidence.
    /// Both fits must be replayable from a common baseline with unit powers.
    pub fn learn_discount(
        &self,
        target: &Fit,
        relationship: Dependence<'_>,
        prior: adaptive::DiscountPrior,
        policy: adaptive::Quadrature,
    ) -> Result<DiscountAnalysis> {
        let assumption = relationship.require_independent()?.to_owned();
        let source = self.history()?;
        let prefix = target.history()?;
        if source
            .atoms
            .iter()
            .chain(&prefix.atoms)
            .any(|a| a.power != 1.)
        {
            return Err(Error::Invalid("powered history"));
        }
        // Reuse the exact pooling checks, including coordinates, baseline and atomic IDs.
        pool(&[(self, 1.), (target, 1.)], relationship)?;
        let rows = |h: &History| {
            h.atoms
                .iter()
                .map(|a| a.observation.clone())
                .collect::<Vec<_>>()
        };
        let posterior = adaptive::normalized_power_prior(
            &source.baseline,
            &rows(source),
            &rows(prefix),
            prior,
            policy,
        )?;
        Ok(DiscountAnalysis {
            source: self.clone(),
            target: target.clone(),
            assumption,
            prior,
            policy,
            posterior,
        })
    }
}
