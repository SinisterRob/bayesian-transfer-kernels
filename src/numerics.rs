use crate::{Error, Result};
pub(crate) const LOG_TAU: f64 = 1.8378770664093453;
pub(crate) fn finite(x: f64) -> Result<f64> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(Error::Numerical)
    }
}
pub(crate) fn pos(x: f64) -> Result<f64> {
    if finite(x)? > 0. {
        Ok(x)
    } else {
        Err(Error::Invalid("expected positive value"))
    }
}
pub(crate) fn unit(x: f64) -> Result<f64> {
    if (0.0..=1.).contains(&x) {
        Ok(x)
    } else {
        Err(Error::Invalid("expected probability"))
    }
}
pub(crate) fn count(x: u64) -> Result<f64> {
    if x > 1 << 53 {
        Err(Error::Numerical)
    } else {
        Ok(x as f64)
    }
}
pub(crate) fn sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let (mut s, mut c) = (0.0_f64, 0.);
    for x in xs {
        let t = s + x;
        c += if s.abs() >= x.abs() {
            (s - t) + x
        } else {
            (x - t) + s
        };
        s = t;
    }
    s + c
}
fn tail(x: f64) -> f64 {
    let q = x.recip().powi(2);
    (1. / 12.
        + q * (-1. / 360.
            + q * (1. / 1260. + q * (-1. / 1680. + q * (1. / 1188. - q * 691. / 360360.)))))
        / x
}
pub(crate) fn lg(mut x: f64) -> f64 {
    // Recurrence before the Stirling expansion. Callers supply positive arguments.
    let mut shift = 0.;
    while x < 12. {
        shift -= x.ln();
        x += 1.;
    }
    shift + (x - 0.5) * x.ln() - x + LOG_TAU / 2. + tail(x)
}
pub(crate) fn rising(x: f64, d: f64) -> f64 {
    if d == 0. {
        0.
    } else if x < 12. {
        lg(x + d) - lg(x)
    } else {
        d * x.ln() + (x + d - 0.5) * (d / x).ln_1p() - d + tail(x + d) - tail(x)
    }
}
pub(crate) fn choose(n: f64, k: f64) -> f64 {
    let k = k.min(n - k);
    rising(n - k + 1., k) - lg(k + 1.)
}
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    sum(a.iter().zip(b).map(|(x, y)| x * y))
}
pub(crate) fn factor(a: &[f64], n: usize, allow_singular: bool) -> Result<Vec<f64>> {
    if n == 0 || n.checked_mul(n) != Some(a.len()) {
        return Err(Error::Shape);
    }
    let mut l = vec![0.; a.len()];
    for i in 0..n {
        for j in 0..=i {
            let k = i * n + j;
            let x = finite(a[k])?;
            if x != a[j * n + i] {
                return Err(Error::Covariance);
            }
            let r = finite(x - dot(&l[i * n..i * n + j], &l[j * n..j * n + j]))?;
            l[k] = if i == j {
                if r > 0. {
                    r.sqrt()
                } else if allow_singular && r >= -1e-14 * x.abs() {
                    0.
                } else {
                    return Err(Error::Covariance);
                }
            } else if l[j * n + j] > 0. {
                finite(r / l[j * n + j])?
            } else if r == 0. {
                0.
            } else {
                return Err(Error::Covariance);
            };
        }
    }
    Ok(l)
}
pub(crate) fn solve_lower(l: &[f64], v: &mut [f64]) -> Result<()> {
    let n = v.len();
    for i in 0..n {
        v[i] = finite((v[i] - dot(&l[i * n..i * n + i], &v[..i])) / l[i * n + i])?;
    }
    Ok(())
}
pub(crate) fn quadratic(l: &[f64], mut v: Vec<f64>) -> Result<f64> {
    solve_lower(l, &mut v)?;
    finite(dot(&v, &v))
}
pub(crate) fn logdet(l: &[f64], n: usize) -> f64 {
    2. * sum((0..n).map(|i| l[i * n + i].ln()))
}
// Standard normal CDF. Expand around zero, then use the Mills ratio continued fraction.
pub(crate) fn phi(x: f64) -> f64 {
    (-0.5 * (x * x + LOG_TAU)).exp()
}
pub(crate) fn cdf(x: f64) -> f64 {
    let z = x.abs();
    if z < 2. {
        let mut v = z;
        let mut s = v;
        for i in 1..40 {
            v *= z * z / (2 * i + 1) as f64;
            s += v;
        }
        0.5 + x.signum() * phi(z) * s
    } else {
        let mut f = 0.;
        for i in (1..=128).rev() {
            f = i as f64 / (z + f);
        }
        let t = phi(z) / (z + f);
        if x < 0. { t } else { 1. - t }
    }
}
