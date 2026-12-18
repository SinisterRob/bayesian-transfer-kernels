use bayesian_transfer_kernels::{adaptive::*, prelude::*};
fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 2e-9 * (1. + y.abs()), "{x} != {y}");
}
fn uniform() -> DiscountPrior {
    DiscountPrior::beta(1., 1.).unwrap()
}
fn success(k: u64, n: u64) -> Trials {
    Trials {
        successes: k,
        total: n,
    }
}

#[test]
fn normalized_discount_with_no_target_retains_hyperprior() -> Result<()> {
    let base = BetaBinomial::new(2., 2.)?;
    for (a, b) in [(1., 1.), (0.25, 0.5), (2., 5.), (900., 1000.)] {
        let p = normalized_power_prior(
            &base,
            &[success(8, 10)],
            &[],
            DiscountPrior::beta(a, b)?,
            Quadrature::default(),
        )?;
        close(p.log_evidence, 0.);
        close(p.mean, a / (a + b));
        close(p.variance, a * b / ((a + b).powi(2) * (a + b + 1.)));
        assert_eq!(p.values.len(), p.mixture.components().len());
        if a == 1. {
            assert!((p.interval_95[0] - 0.025).abs() < 1e-4);
            assert!((p.interval_95[1] - 0.975).abs() < 1e-4);
        }
    }
    Ok(())
}

#[test]
fn conflicting_bernoulli_has_logarithmic_normalizer() -> Result<()> {
    // Uniform baseline and power. After a historical success, the target
    // failure has probability 1/(2+a). Its integral from 0 to 1 is ln(3/2).
    let base = BetaBinomial::new(1., 1.)?;
    let p = normalized_power_prior(
        &base,
        &[success(1, 1)],
        &[success(0, 1)],
        uniform(),
        Quadrature::default(),
    )?;
    let z = 1.5f64.ln();
    close(p.log_evidence, z.ln());
    close(p.mean, 1. / z - 2.);
    close(p.variance + p.mean * p.mean, 4. - 1.5 / z);
    // Two consecutive failures have probability 2/((2+a)(3+a)).
    close(
        p.mixture.log_predictive(&success(0, 1))?.exp(),
        2. * (9_f64 / 8.).ln() / z,
    );
    assert!(p.estimated_relative_error <= 1e-9);
    assert!(p.evaluations < 15 * 192);
    Ok(())
}

#[test]
fn sequential_reweighting_matches_new_integration() -> Result<()> {
    fn check<M: PowerModel>(
        base: M,
        s: M::Observation,
        t: M::Observation,
        y: M::Observation,
    ) -> Result<()> {
        let p = normalized_power_prior(
            &base,
            std::slice::from_ref(&s),
            &[],
            uniform(),
            Quadrature::default(),
        )?;
        let q = normalized_power_prior(
            &base,
            &[s],
            std::slice::from_ref(&t),
            uniform(),
            Quadrature::default(),
        )?;
        close(p.mixture.log_predictive(&t)?, q.log_evidence);
        close(
            p.mixture.update(&t)?.log_predictive(&y)?,
            q.mixture.log_predictive(&y)?,
        );
        Ok(())
    }
    check(
        Normal::new(0., 5.)?,
        Normal::new(1., 2.)?,
        Normal::new(2., 1.)?,
        Normal::new(3., 2.)?,
    )?;
    check(
        GammaPoisson::new(2., 3.)?,
        Count {
            events: 8,
            exposure: 4.,
        },
        Count {
            events: 1,
            exposure: 1.,
        },
        Count {
            events: 3,
            exposure: 2.,
        },
    )?;
    check(GammaExponential::new(2., 1.)?, 2., 0.5, 1.)?;
    check(
        DirichletMultinomial::new(vec![1., 3.])?,
        vec![3, 1],
        vec![0, 2],
        vec![2, 1],
    )?;
    check(NormalInverseGamma::new(0., 1., 2., 3.)?, 2., 4., 1.)?;
    check(
        NormalInverseWishart::new(vec![0.], 1., 4., vec![6.])?,
        vec![2.],
        vec![4.],
        vec![1.],
    )?;
    Ok(())
}

#[test]
fn zero_heterogeneity_is_complete_pooling() -> Result<()> {
    let base = Normal::new(1., 4.)?;
    let y = [Normal::new(2., 1.)?, Normal::new(3., 2.)?];
    let p = random_effects_at(base, &y, 0.)?;
    assert_eq!(p.predictive, base.batch(&y)?);
    assert_eq!(p.population, p.predictive);
    close(p.log_evidence, base.log_marginal_likelihood(&y)?);
    Ok(())
}

#[test]
fn prior_moments_and_new_task_uncertainty() -> Result<()> {
    let prior = Normal::new(1., 3.)?;
    for (h, mean, second) in [
        (
            Heterogeneity::HalfNormal(2.),
            2. * (2. / std::f64::consts::PI).sqrt(),
            4.,
        ),
        (
            Heterogeneity::HalfStudent { scale: 1., df: 3. },
            2. * 3_f64.sqrt() / std::f64::consts::PI,
            3.,
        ),
    ] {
        let p = random_effects(prior, &[], h, Quadrature::default())?;
        close(p.log_evidence, 0.);
        close(p.mean, mean);
        close(p.variance + p.mean * p.mean, second);
        close(p.mixture.moment_match()?.prior.variance(), 3. + second);
    }
    Ok(())
}

#[test]
fn random_effects_independent_batch_reference() -> Result<()> {
    // 45-digit integration of N(y | 0, diag(s^2+tau^2)+4*11') over a half-normal.
    let tasks = [
        Normal::new(2., 1.)?,
        Normal::new(0., 2.)?,
        Normal::new(5., 3.)?,
    ];
    let prior = Normal::new(0., 4.)?;
    let p = random_effects(
        prior,
        &tasks,
        Heterogeneity::HalfNormal(2.),
        Quadrature::default(),
    )?;
    close(p.log_evidence, -7.502348065473772);
    close(p.mean, 1.5145259121560274);
    close(p.variance + p.mean * p.mean, 3.3747872701386767);
    let matched = p.mixture.moment_match()?.prior;
    close(matched.mean(), 1.5416782201907273);
    close(
        matched.variance() + matched.mean().powi(2),
        6.880920710536812,
    );
    let y = Normal::new(4., 1.)?;
    close(p.mixture.log_predictive(&y)?.exp(), 0.08494977289495466);
    let extended = random_effects(
        prior,
        &[tasks[0], tasks[1], tasks[2], y],
        Heterogeneity::HalfNormal(2.),
        Quadrature::default(),
    )?;
    close(
        extended.log_evidence,
        p.log_evidence + p.mixture.log_predictive(&y)?,
    );
    Ok(())
}

#[test]
fn invalid_or_over_budget_analyses_fail() -> Result<()> {
    let base = Normal::new(0., 1.)?;
    assert!(DiscountPrior::beta(0., 1.).is_err());
    assert!(matches!(
        normalized_power_prior(&base, &[], &[base], uniform(), Quadrature::default()),
        Err(Error::MissingEvidence)
    ));
    assert!(matches!(
        random_effects(
            base,
            &[],
            Heterogeneity::HalfNormal(1.),
            Quadrature {
                max_panels: 4,
                ..Quadrature::default()
            }
        ),
        Err(Error::Limit)
    ));
    assert!(
        random_effects(
            base,
            &[],
            Heterogeneity::HalfStudent { scale: 1., df: 2. },
            Quadrature::default()
        )
        .is_err()
    );
    assert!(random_effects_at(base, &[], -1.).is_err());
    assert!(
        random_effects(
            base,
            &[],
            Heterogeneity::HalfNormal(f64::NAN),
            Quadrature::default()
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn plugin_discloses_complete_pooling_boundary() -> Result<()> {
    let prior = Normal::new(0., 4.)?;
    let a = Normal::new(2., 1.)?;
    let fit = random_effects_plugin(prior, &[a, a, a])?;
    assert!(fit.boundary);
    assert_eq!(fit.conditional.predictive, prior.batch(&[a, a, a])?);
    let b = Normal::new(6., 3.)?;
    let separated = random_effects_plugin(prior, &[a, b])?;
    assert!(!separated.boundary);
    close(separated.tau.powi(2), (16. - 1. - 3.) / 2.);
    Ok(())
}

#[test]
fn vector_cost_checked_before_replaying_rows() -> Result<()> {
    let base = DirichletMultinomial::new(vec![1.; 1024])?;
    let malformed = vec![vec![]; 65];
    assert!(matches!(
        normalized_power_prior(&base, &malformed, &[], uniform(), Quadrature::default()),
        Err(Error::Limit)
    ));
    Ok(())
}

#[test]
fn moderate_shift_can_hurt_despite_a_reduced_discount() -> Result<()> {
    let base = Normal::new(0., 100.)?;
    let sources = [-0.5, 0.75, -0.25, 0.].map(|m| Normal::new(m, 0.25).unwrap());
    let prefix = [2.25, 1.5, 2.75, 1.75].map(|m| Normal::new(m, 1.).unwrap());
    let fit = normalized_power_prior(&base, &sources, &prefix, uniform(), Quadrature::default())?;
    let baseline = base.batch(&prefix)?;
    let row = Comparison::score(&baseline, &fit.mixture, &Normal::new(2., 1.)?)?;
    assert!((0.12..0.14).contains(&fit.mean));
    assert!((0.11..0.13).contains(&row.delta()));
    Ok(())
}
