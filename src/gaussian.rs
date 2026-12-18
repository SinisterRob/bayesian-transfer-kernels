//! Dense Gaussian conditioning with independent, possibly singular observation noise.
//! Matrices are row-major. All observation innovations must have positive variance.
use crate::*;

/// A full conditional distribution and the evidence for the observed vector.
#[derive(Clone, Debug)]
pub struct Conditioned {
    /// Remaining coordinates for exact subset conditioning, all coordinates for a linear observation.
    pub posterior: Gaussian,
    /// Joint log density in the original observation coordinates.
    pub log_evidence: f64,
}

pub(crate) const MAX_DIM: usize = 512;

pub(crate) struct Innovation {
    pub fit: Conditioned,
    pub square: f64,
    pub log_det: f64,
}

fn dimensions(n: usize, m: usize) -> Result<()> {
    if n == 0 || m == 0 {
        return Err(Error::Shape);
    }
    if n > MAX_DIM || m > MAX_DIM {
        return Err(Error::Limit);
    }
    Ok(())
}

// Orthogonal column rotations on a joint square root. The first m rows are
// observations. After elimination their first m columns form the innovation
// factor. The trailing state block is a square root of the conditional law.
fn eliminate(root: &mut [f64], d: usize, m: usize) -> Result<()> {
    for i in 0..m {
        let scale = root[i * d..(i + 1) * d]
            .iter()
            .fold(0_f64, |a, b| a.hypot(*b));
        for j in (i + 1..d).rev() {
            let (x, y) = (root[i * d + i], root[i * d + j]);
            if y == 0. {
                continue;
            }
            let r = finite(x.hypot(y))?;
            let (c, s) = (x / r, y / r);
            root[i * d + i] = r;
            root[i * d + j] = 0.;
            for row in root.chunks_exact_mut(d).skip(i + 1) {
                let (a, b) = (row[i], row[j]);
                row[i] = finite(c * a + s * b)?;
                row[j] = finite(c * b - s * a)?;
            }
        }
        // Reject redundant or numerically unresolved observations, without jitter.
        if root[i * d + i] <= 32. * d as f64 * f64::EPSILON * scale {
            return Err(Error::Covariance);
        }
    }
    Ok(())
}

impl Gaussian {
    /// Standard deviation of a linear functional, excluding measurement noise.
    pub fn projected_sd(&self, x: &[f64]) -> Result<f64> {
        let d = self.mean.len();
        if x.len() != d {
            return Err(Error::Shape);
        }
        if d > MAX_DIM {
            return Err(Error::Limit);
        }
        let l = factor(&self.cov, d, true)?;
        let mut sd = 0_f64;
        for j in 0..d {
            sd = sd.hypot(finite(sum((j..d).map(|i| x[i] * l[i * d + j])))?);
        }
        finite(sd)
    }

    /// Marginal law in the requested order. Coordinates are zero-based and unique.
    pub fn marginal(&self, indices: &[usize]) -> Result<Self> {
        let n = self.mean.len();
        dimensions(n, indices.len())?;
        let mut seen = vec![false; n];
        let mut mean = Vec::with_capacity(indices.len());
        for &i in indices {
            if i >= n || seen[i] {
                return Err(Error::Shape);
            }
            seen[i] = true;
            mean.push(self.mean[i]);
        }
        let cov = indices
            .iter()
            .flat_map(|&i| indices.iter().map(move |&j| self.cov[i * n + j]))
            .collect();
        Self::new(mean, cov)
    }

    /// Observe a nonempty proper subset exactly. Return its complement in source order.
    pub fn condition_on(&self, indices: &[usize], values: &[f64]) -> Result<Conditioned> {
        let (n, m) = (self.mean.len(), indices.len());
        dimensions(n, m)?;
        if m >= n || values.len() != m {
            return Err(Error::Shape);
        }
        let mut used = vec![false; n];
        let mut h = vec![0.; m * n];
        for (k, &i) in indices.iter().enumerate() {
            if i >= n || used[i] {
                return Err(Error::Shape);
            }
            used[i] = true;
            h[k * n + i] = 1.;
        }
        let remaining: Vec<_> = (0..n).filter(|&i| !used[i]).collect();
        Ok(self
            .condition(&h, &vec![0.; m * m], values, &remaining, None)?
            .fit)
    }

    /// Condition on values of H X + e, with independent centered Gaussian noise e.
    /// H has one row per value and one column per state coordinate. Noise is
    /// the full covariance of e. Both dimensions are limited to 512.
    pub fn condition_linear(
        &self,
        h: &[f64],
        noise: &[f64],
        values: &[f64],
    ) -> Result<Conditioned> {
        Ok(self.innovation(h, noise, values)?.fit)
    }

    pub(crate) fn innovation(
        &self,
        h: &[f64],
        noise: &[f64],
        values: &[f64],
    ) -> Result<Innovation> {
        let n = self.mean.len();
        dimensions(n, values.len())?;
        self.condition(h, noise, values, &(0..n).collect::<Vec<_>>(), None)
    }

    // X | F X + e at the predicted mean, and its regression on the innovation.
    pub(crate) fn backward(&self, transition: &Affine) -> Result<Affine> {
        let n = self.mean.len();
        let m = transition.b.len();
        dimensions(n, m)?;
        if transition.a.len() != n * m {
            return Err(Error::Shape);
        }
        let center: Vec<_> = transition
            .a
            .chunks_exact(n)
            .map(|row| dot(row, &self.mean))
            .collect();
        let mut gain = vec![0.; n * m];
        let step = self.condition(
            &transition.a,
            &transition.q,
            &center,
            &(0..n).collect::<Vec<_>>(),
            Some(&mut gain),
        )?;
        Ok(Affine {
            a: gain,
            b: self.mean.clone(),
            q: step.fit.posterior.cov,
        })
    }

    fn condition(
        &self,
        h: &[f64],
        noise: &[f64],
        values: &[f64],
        keep: &[usize],
        gain: Option<&mut [f64]>,
    ) -> Result<Innovation> {
        let (n, m) = (self.mean.len(), values.len());
        if h.len() != n * m || noise.len() != m * m {
            return Err(Error::Shape);
        }
        let r = factor(noise, m, true)?;
        let f = factor(&self.cov, n, true)?;
        let d = n + m;
        let mut root = vec![0.; d * (m + keep.len())];
        let mut residual = Vec::with_capacity(m);
        for (i, row) in h.chunks_exact(n).enumerate() {
            residual.push(finite(values[i] - dot(row, &self.mean))?);
            let block = &mut root[i * d..(i + 1) * d];
            block[..m].copy_from_slice(&r[i * m..(i + 1) * m]);
            for j in 0..n {
                block[m + j] = finite(sum((j..n).map(|k| row[k] * f[k * n + j])))?;
            }
        }
        for (i, &k) in keep.iter().enumerate() {
            root[(m + i) * d + m..(m + i + 1) * d].copy_from_slice(&f[k * n..(k + 1) * n]);
        }
        eliminate(&mut root, d, m)?;
        if let Some(gain) = gain {
            // For joint square root [L 0; B C], solve G L = B row by row.
            for (i, g) in gain.chunks_exact_mut(m).enumerate() {
                for j in (0..m).rev() {
                    let tail = sum((j + 1..m).map(|k| g[k] * root[k * d + j]));
                    g[j] = finite((root[(m + i) * d + j] - tail) / root[j * d + j])?;
                }
            }
        }
        let mut log_diag = 0.;
        for i in 0..m {
            let diag = root[i * d + i];
            residual[i] =
                finite((residual[i] - dot(&root[i * d..i * d + i], &residual[..i])) / diag)?;
            log_diag += diag.ln();
        }
        let square = finite(dot(&residual, &residual))?;
        let log_evidence = finite(-0.5 * (m as f64 * LOG_TAU + square) - log_diag)?;
        let p = keep.len();
        let mut mean = Vec::with_capacity(p);
        let mut cov = vec![0.; p * p];
        let state = &root[m * d..];
        for (i, &k) in keep.iter().enumerate() {
            mean.push(self.mean[k] + dot(&state[i * d..i * d + m], &residual));
            for j in 0..=i {
                let v = dot(
                    &state[i * d + m..(i + 1) * d],
                    &state[j * d + m..(j + 1) * d],
                );
                cov[i * p + j] = v;
                cov[j * p + i] = v;
            }
        }
        Ok(Innovation {
            fit: Conditioned {
                posterior: Self::new(mean, cov)?,
                log_evidence,
            },
            square,
            log_det: 2. * log_diag,
        })
    }
}
