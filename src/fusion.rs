//! Checked Gaussian fusion and sensitivity to unknown cross-covariance.
//! Fusion concerns repeated evidence about one quantity. Joint laws describe
//! how two different quantities co-vary, including through a shared ancestor.
use crate::{
    exchange::{Dependence, Fit, Law, pool},
    *,
};

/// Shared-baseline fusion verified against a second calculation in information form.
#[derive(Clone, Debug)]
pub struct GaussianFusion {
    /// Replayed fit retaining the common baseline, evidence IDs and assumptions.
    pub replay: Fit,
    /// Independent natural-parameter calculation. Scalars have one coordinate.
    pub natural: Gaussian,
    /// Maximum absolute discrepancy divided by one plus the absolute replay value.
    pub max_scaled_discrepancy: f64,
}

fn parameters(law: &Law) -> Result<(&[f64], &[f64])> {
    match law {
        Law::Normal(n) => Ok((
            std::slice::from_ref(&n.mean),
            std::slice::from_ref(&n.variance),
        )),
        Law::Vector(g) => Ok((&g.mean, &g.cov)),
        _ => Err(Error::Incompatible),
    }
}

// (m,P) -> (P^-1 m,P^-1) is an involution. Build the symmetric matrix
// from the Gram matrix of whitened basis vectors, without a general inverse.
fn dual(m: &[f64], p: &[f64]) -> Result<(Vec<f64>, Vec<f64>)> {
    let d = m.len();
    let l = factor(p, d, false)?;
    let mut cols = vec![0.; d * d];
    let mut v = m.to_vec();
    solve_lower(&l, &mut v)?;
    for (j, col) in cols.chunks_exact_mut(d).enumerate() {
        col[j] = 1.;
        solve_lower(&l, col)?;
    }
    let mut a = vec![0.; d * d];
    let mut b = vec![0.; d];
    for (i, col) in cols.chunks_exact(d).enumerate() {
        b[i] = finite(dot(col, &v))?;
        for j in 0..=i {
            let x = finite(dot(col, &cols[j * d..(j + 1) * d]))?;
            a[i * d + j] = x;
            a[j * d + i] = x;
        }
    }
    Ok((b, a))
}

/// Combine disjoint scalar or vector Gaussian fits using a common proper baseline.
/// Requires replayable evidence and a disjointness and independence declaration.
/// The baseline appears once in the result. Singular laws are supported by
/// [pool] alone. An unstable or discrepant information calculation fails.
pub fn fuse(sources: &[&Fit], relationship: Dependence<'_>) -> Result<GaussianFusion> {
    let first = sources.first().ok_or(Error::MissingEvidence)?;
    let d = parameters(first.law())?.0.len();
    if sources.len() > 4096 || sources.len() as u64 * (d as u64).pow(3) > 64_000_000 {
        return Err(Error::Limit);
    }
    let inputs: Vec<_> = sources.iter().map(|&s| (s, 1.)).collect();
    let replay = pool(&inputs, relationship)?;
    let (m, p) = parameters(&replay.history()?.baseline)?;
    let (base_h, base_q) = dual(m, p)?;
    let mut h = base_h.clone();
    let mut q = base_q.clone();
    for s in sources {
        let (m, p) = parameters(s.law())?;
        let (hi, qi) = dual(m, p)?;
        for ((out, x), b) in h
            .iter_mut()
            .chain(&mut q)
            .zip(hi.iter().chain(&qi))
            .zip(base_h.iter().chain(&base_q))
        {
            *out = finite(*out + (x - b))?;
        }
    }
    let (mean, cov) = dual(&h, &q)?;
    let natural = Gaussian::new(mean, cov)?;
    let (ref_m, ref_p) = parameters(replay.law())?;
    let mut max_scaled_discrepancy = 0_f64;
    for (a, b) in natural
        .mean
        .iter()
        .chain(&natural.cov)
        .zip(ref_m.iter().chain(ref_p))
    {
        max_scaled_discrepancy =
            max_scaled_discrepancy.max(finite((a - b).abs() / (1. + b.abs()))?);
    }
    if max_scaled_discrepancy > 1e-9 {
        return Err(Error::Numerical);
    }
    Ok(GaussianFusion {
        replay,
        natural,
        max_scaled_discrepancy,
    })
}

/// Joint Gaussian in left-then-right coordinate order. Cross covariance is
/// row-major with one row per left coordinate and one column per right coordinate.
/// The entire block matrix must be positive semidefinite.
pub fn joint(left: &Gaussian, right: &Gaussian, cross: &[f64]) -> Result<Gaussian> {
    let (n, m) = (left.mean.len(), right.mean.len());
    let d = n.checked_add(m).ok_or(Error::Limit)?;
    if d > gaussian::MAX_DIM {
        return Err(Error::Limit);
    }
    if cross.len() != n * m {
        return Err(Error::Shape);
    }
    let mut cov = vec![0.; d * d];
    for i in 0..n {
        cov[i * d..i * d + n].copy_from_slice(&left.cov[i * n..(i + 1) * n]);
        for j in 0..m {
            cov[i * d + n + j] = cross[i * m + j];
            cov[(n + j) * d + i] = cross[i * m + j];
        }
    }
    for j in 0..m {
        cov[(n + j) * d + n..(n + j + 1) * d].copy_from_slice(&right.cov[j * m..(j + 1) * m]);
    }
    Gaussian::new([left.mean.as_slice(), right.mean.as_slice()].concat(), cov)
}

/// One declared dependence scenario and its projected law.
#[derive(Clone, Debug)]
pub struct Scenario {
    /// Cross block used to construct the joint covariance.
    pub cross: Vec<f64>,
    /// Transformed latent distribution, including the map's independent noise.
    pub prediction: Gaussian,
}

/// Propagate each proposed cross-covariance through a common affine map.
/// Input order is preserved. An invalid scenario rejects the whole grid.
pub fn sensitivity_grid(
    left: &Gaussian,
    right: &Gaussian,
    grid: &[&[f64]],
    map: &Affine,
) -> Result<Vec<Scenario>> {
    let d = left.mean.len().saturating_add(right.mean.len());
    let k = map.b.len();
    if grid.is_empty() || k == 0 {
        return Err(Error::Shape);
    }
    if grid.len() > 4096
        || d > gaussian::MAX_DIM
        || k > gaussian::MAX_DIM
        || grid.len() as u64 * (d.max(k) as u64).pow(3) > 256_000_000
    {
        return Err(Error::Limit);
    }
    grid.iter()
        .map(|&cross| {
            let law = joint(left, right, cross)?;
            let prediction = map.transfer(&law)?.prior;
            Ok(Scenario {
                cross: cross.to_vec(),
                prediction,
            })
        })
        .collect()
}

/// Attainable standard deviations of a sum of two scalar projections.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SdBounds {
    /// Perfect negative correlation between the projections.
    pub lower: f64,
    /// Perfect positive correlation between the projections.
    pub upper: f64,
}

/// Sharp SD range of a' X + b' Y over all Gaussian couplings of the two
/// supplied marginals. No restrictions on cross-covariance are assumed.
pub fn sum_sd_bounds(left: &Gaussian, a: &[f64], right: &Gaussian, b: &[f64]) -> Result<SdBounds> {
    let x = left.projected_sd(a)?;
    let y = right.projected_sd(b)?;
    Ok(SdBounds {
        lower: (x - y).abs(),
        upper: finite(x + y)?,
    })
}
