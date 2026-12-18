use bayesian_transfer_kernels::{
    adaptive::Quadrature, learned::*, prelude::*, regression::RegressionRow,
};
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-9 * (1. + b.abs()), "{a} vs {b}");
}
fn prior() -> Result<AffinePrior> {
    Ok(AffinePrior {
        population: Normal::new(0., 2.)?,
        slope: Normal::new(0., 2.)?,
        offset: Normal::new(0., 1.)?,
    })
}
fn exact(x: f64, y: f64) -> CalibrationPair {
    CalibrationPair {
        source: x,
        target: y,
        source_variance: 0.,
        target_variance: 0.5,
        covariance: 0.,
    }
}
fn noisy() -> [CalibrationPair; 3] {
    [
        CalibrationPair {
            source_variance: 0.5,
            covariance: 0.125,
            ..exact(-2., 2.)
        },
        CalibrationPair {
            source_variance: 0.25,
            covariance: -0.125,
            ..exact(0., 0.)
        },
        CalibrationPair {
            source_variance: 1.,
            target_variance: 0.25,
            covariance: 0.125,
            ..exact(2., -1.)
        },
    ]
}
const GRID: &[(f64, f64)] = &[(0.25, 2.), (1., 1.)];

#[test]
fn noisy_pairs_match_integrated_joint_reference() -> Result<()> {
    // Independent 40-digit integration on [-20,20] at spacings 1/16 and 1/32.
    // Eliminate each latent x using its joint Gaussian covariance and apply
    // the determinant lemma to marginalize the shared random intercept.
    let map = prior()?.fit(&noisy(), GRID, Quadrature::default())?;
    close(map.log_evidence, -5.096035128932895);
    close(map.variances[1].posterior_weight, 0.2621987764884074);
    close(map.mean[0], -0.9699519729738184);
    close(map.mean[1], 0.13158705833488152);
    close(map.covariance[0], 0.27228646250671995);
    close(map.covariance[1], 0.02192153033904823);
    close(map.covariance[3], 0.2971222303122167);
    let fit = map.transfer(&Normal::new(1.5, 0.4)?)?;
    assert!(fit.approximate);
    let matched = fit.prior.moment_match()?.prior;
    close(matched.mean(), -1.323340901125846);
    close(matched.variance(), 1.907417761288796);
    close(
        fit.prior.log_predictive(&Normal::new(-1., 0.3)?)?,
        -1.2193809135659707,
    );
    assert!(
        map.variances
            .iter()
            .all(|x| x.estimated_relative_error <= 1e-9)
    );
    Ok(())
}

#[test]
fn exact_inputs_reduce_to_conjugate_regression() -> Result<()> {
    let data = [
        exact(-1., -2.),
        exact(0., 0.25),
        exact(2., 3.),
        exact(3., 4.),
    ];
    let mut p = prior()?;
    p.slope = Normal::new(-0.7, 4.)?;
    p.offset = Normal::new(0.25, 3.)?;
    let map = p.fit(&data, &[(0.25, 1.)], Quadrature::default())?;
    let model = Gaussian::new(vec![-0.7, 0.25], vec![4., 0., 0., 3.])?;
    let rows = data
        .iter()
        .map(|r| RegressionRow::new(vec![r.source, 1.], r.target, 0.75))
        .collect::<Result<Vec<_>>>()?;
    let reference = model.batch(&rows)?;
    close(map.log_evidence, model.log_marginal_likelihood(&rows)?);
    for (a, b) in map
        .mean
        .iter()
        .chain(&map.covariance)
        .zip(reference.mean().iter().chain(reference.covariance()))
    {
        close(*a, *b);
    }
    let source = Normal::new(1.5, 0.5)?;
    let transferred = map.transfer(&source)?.prior.moment_match()?.prior;
    let fixed = reference.predict_linear(&[1.5, 1.], 0.25)?;
    close(transferred.mean(), fixed.mean());
    close(
        transferred.variance(),
        fixed.variance() + 0.5 * (reference.mean()[0].powi(2) + reference.covariance()[0]),
    );
    Ok(())
}

#[test]
fn rank_failure_exposes_prior_sensitivity_and_falls_back() -> Result<()> {
    let data = [exact(2., 3.), exact(2., 4.)];
    let mut p = prior()?;
    let fit = p.fit(&data, GRID, Quadrature::default())?;
    assert_eq!(fit.null_direction(), Some([1., -2.]));
    p.slope = Normal::new(-1., 1.)?;
    let alternative = p.fit(&data, GRID, Quadrature::default())?;
    assert!((fit.mean[0] - alternative.mean[0]).abs() > 0.1);
    let x = Normal::new(0., 2.)?;
    let weak = Normal::new(0., 100.)?;
    assert_eq!(fit.transfer(&x).unwrap_err(), Error::Undefined);
    let prediction = fit.transfer_or_target(&x, weak)?;
    assert!(matches!(prediction, Decision::TargetOnly(_)));
    close(prediction.log_predictive(&x)?, weak.log_predictive(&x)?);
    let next = Normal::new(-1., 1.)?;
    close(
        prediction.update(&x)?.log_predictive(&next)?,
        weak.update(&x)?.log_predictive(&next)?,
    );
    Ok(())
}

#[test]
fn calibration_order_and_grid_weight_scale_do_not_matter() -> Result<()> {
    let mut pairs = noisy();
    let a = prior()?.fit(&pairs, GRID, Quadrature::default())?;
    pairs.reverse();
    let b = prior()?.fit(&pairs, &[(1., 10.), (0.25, 20.)], Quadrature::default())?;
    close(a.log_evidence, b.log_evidence);
    close(a.mean[0], b.mean[0]);
    close(
        a.variances[0].posterior_weight,
        b.variances[1].posterior_weight,
    );
    let x = Normal::new(-0.5, 0.2)?;
    let decision = a.transfer_or_target(&x, Normal::new(0., 5.)?)?;
    assert!(matches!(decision, Decision::Transferred(_)));
    close(
        decision.log_predictive(&x)?,
        b.transfer(&x)?.prior.log_predictive(&x)?,
    );
    Ok(())
}

#[test]
fn unsupported_designs_and_budgets_fail() -> Result<()> {
    let fit = |pairs: &[CalibrationPair], grid: &[(f64, f64)]| {
        prior()?.fit(pairs, grid, Quadrature::default())
    };
    assert_eq!(fit(&[], GRID).unwrap_err(), Error::MissingEvidence);
    let mut data = noisy();
    assert!(fit(&data, &[(0., 1.), (0., 1.)]).is_err());
    assert!(fit(&data, &[(0.5, 0.)]).is_err());
    assert!(fit(&data, &[(-1., 1.)]).is_err());
    assert_eq!(fit(&data, &[(1., 1.); 17]).unwrap_err(), Error::Limit);
    data[0].covariance = 10.;
    assert_eq!(fit(&data, GRID).unwrap_err(), Error::Covariance);
    data[0] = CalibrationPair {
        target_variance: 0.,
        ..exact(0., 0.)
    };
    assert!(fit(&data, &[(0., 1.)]).is_err());
    data[0].source = f64::NAN;
    assert!(fit(&data, GRID).is_err());
    Ok(())
}
