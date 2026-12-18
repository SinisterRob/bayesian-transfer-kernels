//! Positive integrals on (0,1). The embedded Gaussian rule shares seven nodes
//! with the Kronrod rule. Entries are abscissa, Kronrod weight, Gaussian weight.
use super::*;

const RULE: [(f64, f64, f64); 8] = [
    (0.9914553711208126, 0.022935322010529225, 0.),
    (0.9491079123427585, 0.06309209262997855, 0.1294849661688697),
    (0.8648644233597691, 0.10479001032225018, 0.),
    (0.7415311855993945, 0.14065325971552592, 0.27970539148927667),
    (0.5860872354676911, 0.1690047266392679, 0.),
    (0.4058451513773972, 0.19035057806478542, 0.3818300505051189),
    (0.20778495500789848, 0.20443294007529889, 0.),
    (0., 0.20948214108472782, 0.4179591836734694),
];

struct Node<M> {
    x: f64,
    log_weight: f64,
    model: M,
}

struct Panel<M> {
    left: f64,
    right: f64,
    nodes: Vec<Node<M>>,
    // Raw integrals of 1, |x|, x^2 in log space.
    high: [f64; 3],
    low: [f64; 3],
}

fn panel<M>(left: f64, right: f64, f: &impl Fn(f64) -> Result<(f64, f64, M)>) -> Result<Panel<M>> {
    let mut nodes = Vec::with_capacity(15);
    let mut ratios = Vec::with_capacity(15);
    let half = (right - left) * 0.5;
    let center = left + half;
    for i in 0..15 {
        let (z, w, g) = RULE[i.min(14 - i)];
        let u = if i < 7 {
            center - half * z
        } else {
            center + half * z
        };
        if !(left < u && u < right) {
            return Err(Error::Numerical);
        }
        let (x, log_density, model) = f(u)?;
        finite(x)?;
        nodes.push(Node {
            x,
            log_weight: finite(log_density + (half * w).ln())?,
            model,
        });
        ratios.push(g / w);
    }
    let mut high = [0.; 3];
    let mut low = [0.; 3];
    for k in 0..3 {
        // For signed hyperparameters monitor absolute first moments to avoid
        // cancellation in the relative convergence criterion.
        let log_term = |a: &Node<M>| {
            if k == 0 {
                a.log_weight
            } else {
                a.log_weight + k as f64 * a.x.abs().ln()
            }
        };
        let max = nodes.iter().map(log_term).fold(f64::NEG_INFINITY, f64::max);
        if max == f64::NEG_INFINITY {
            high[k] = max;
            low[k] = max;
            continue;
        }
        let terms = nodes.iter().map(|a| (log_term(a) - max).exp());
        high[k] = finite(max + sum(terms.clone()).ln())?;
        low[k] = max + sum(terms.zip(&ratios).map(|(v, r)| v * r)).ln();
    }
    Ok(Panel {
        left,
        right,
        nodes,
        high,
        low,
    })
}

pub(crate) fn integrate<M>(
    config: Quadrature,
    f: impl Fn(f64) -> Result<(f64, f64, M)>,
) -> Result<Integrated<M>> {
    if !(1e-12..=1e-3).contains(&config.tolerance) || !(4..=128).contains(&config.max_panels) {
        return Err(Error::Invalid("quadrature settings"));
    }
    let mut panels = Vec::new();
    for i in 0..4 {
        panels.push(panel(i as f64 / 4., (i + 1) as f64 / 4., &f)?);
    }
    let (error, log_evidence) = loop {
        let mut scores = vec![0.; panels.len()];
        let mut error = 0_f64;
        let mut log_z = 0.;
        for k in 0..3 {
            let (_, total) = transfer::normalize(panels.iter().map(|p| p.high[k]).collect())?;
            if k == 0 {
                log_z = total;
            }
            let mut residual = 0.;
            for (score, p) in scores.iter_mut().zip(&panels) {
                let delta = ((p.high[k] - total).exp() - (p.low[k] - total).exp()).abs();
                residual += delta;
                *score = f64::max(*score, delta);
            }
            error = error.max(residual);
        }
        // Resolve the two equal-tail quantiles as well as integral accuracy.
        let mut cumulative = 0.;
        for (p, s) in panels.iter().zip(&mut scores) {
            let mass = (p.high[0] - log_z).exp();
            if mass > 1e-4
                && [0.025, 0.975]
                    .iter()
                    .any(|&q| cumulative < q && cumulative + mass >= q)
            {
                *s = s.max(2. * config.tolerance);
            }
            cumulative += mass;
        }
        let (i, &worst) = scores
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .ok_or(Error::Numerical)?;
        if error <= config.tolerance && worst <= config.tolerance {
            break (error, log_z);
        }
        if panels.len() >= config.max_panels {
            return Err(Error::Limit);
        }
        let p = panels.remove(i);
        let mid = (p.left + p.right) * 0.5;
        panels.insert(i, panel(p.left, mid, &f)?);
        panels.insert(i + 1, panel(mid, p.right, &f)?);
    };
    let evaluations = (panels.len() * 2 - 4) * 15;
    let mut models = vec![];
    let mut logs = vec![];
    let mut values = vec![];
    for n in panels.into_iter().flat_map(|p| p.nodes) {
        models.push(n.model);
        logs.push(n.log_weight);
        values.push(n.x);
    }
    let mixture = Mixture::from_logs(models, logs)?;
    let weights = mixture.weights();
    let mean = finite(dot(&weights, &values))?;
    let variance = finite(sum(weights
        .iter()
        .zip(&values)
        .map(|(w, x)| w * (x - mean).powi(2))))?;
    let quantile = |q: f64| -> Result<f64> {
        let mut c = 0.;
        for (&w, &x) in weights.iter().zip(&values) {
            c += w;
            if c >= q {
                return Ok(x);
            }
        }
        Err(Error::Numerical)
    };
    let interval_95 = [quantile(0.025)?, quantile(0.975)?];
    Ok(Integrated {
        mixture,
        values,
        mean,
        variance,
        interval_95,
        log_evidence,
        estimated_relative_error: error,
        evaluations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_rules_integrate_their_polynomial_moments() {
        for degree in (0..=22).step_by(2) {
            let expected = 2. / f64::from(degree + 1);
            let moment = |gauss: bool| {
                sum(RULE.iter().map(|&(z, k, g)| {
                    let multiplicity = if z == 0. { 1. } else { 2. };
                    multiplicity * z.powi(degree) * if gauss { g } else { k }
                }))
            };
            assert!((moment(false) - expected).abs() < 1e-14);
            if degree <= 12 {
                assert!((moment(true) - expected).abs() < 1e-14);
            }
        }
    }
}
