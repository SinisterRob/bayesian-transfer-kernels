use bayesian_transfer_kernels::prelude::*;
fn close(x: f64, y: f64) {
    assert!((x - y).abs() < 2e-12 * (1. + y.abs()), "{x} != {y}");
}

#[test]
fn condition_shared_coordinates_in_declared_order() -> Result<()> {
    // X0 = 1 + X1 + 2 X2 + e with independent unit variances.
    let joint = Gaussian::new(vec![1., 0., 0.], vec![6., 1., 2., 1., 1., 0., 2., 0., 1.])?;
    assert_eq!(joint.marginal(&[2, 0])?.covariance(), &[1., 2., 2., 6.]);
    let given = joint.condition_on(&[2, 1], &[3., 4.])?;
    close(given.posterior.mean()[0], 11.);
    close(given.posterior.covariance()[0], 1.);
    close(given.log_evidence, -std::f64::consts::TAU.ln() - 12.5);
    Ok(())
}

#[test]
fn correlated_observation_noise_matches_closed_form() -> Result<()> {
    let prior = Gaussian::new(vec![0., 0.], vec![2., 0., 0., 1.])?;
    let fit = prior.condition_linear(&[1., 1., 1., -1.], &[1., 0.5, 0.5, 1.], &[3., -1.])?;
    // Sum and difference of observations are independent with variances 11 and 5.
    close(fit.posterior.mean()[0], 8. / 11.);
    close(fit.posterior.mean()[1], 8. / 5.);
    for (&x, y) in fit
        .posterior
        .covariance()
        .iter()
        .zip([6. / 11., 0., 0., 0.2])
    {
        close(x, y);
    }
    close(
        fit.log_evidence,
        -std::f64::consts::TAU.ln() - 0.5 * (13.75f64.ln() + 4. / 11. + 16. / 5.),
    );
    Ok(())
}

#[test]
fn square_root_retains_tiny_noise_and_handles_singular_states() -> Result<()> {
    let g = Gaussian::new(vec![0.], vec![1.])?;
    let fit = g.condition_linear(&[1.], &[1e-24], &[2.])?;
    close(fit.posterior.covariance()[0] / 1e-24, 1.);
    let pair = Gaussian::new(vec![2., 2.], vec![1.; 4])?;
    let exact = pair.condition_on(&[1], &[5.])?;
    close(exact.posterior.mean()[0], 5.);
    assert_eq!(exact.posterior.covariance(), &[0.]);
    assert!(matches!(
        pair.condition_linear(&[1., 0., 0., 1.], &[0.; 4], &[3., 3.]),
        Err(Error::Covariance)
    ));
    Ok(())
}

#[test]
fn independent_observation_batches_agree() -> Result<()> {
    let g = Gaussian::new(vec![1., -1.], vec![2., 0.5, 0.5, 3.])?;
    let joint = g.condition_linear(&[1., 2., -1., 5.], &[0.1, 0., 0., 2.], &[2., 3.])?;
    let first = g.condition_linear(&[1., 2.], &[0.1], &[2.])?;
    let second = first.posterior.condition_linear(&[-1., 5.], &[2.], &[3.])?;
    close(joint.log_evidence, first.log_evidence + second.log_evidence);
    let a = joint.posterior;
    let b = second.posterior;
    for (&x, &y) in a
        .mean()
        .iter()
        .chain(a.covariance())
        .zip(b.mean().iter().chain(b.covariance()))
    {
        close(x, y);
    }
    Ok(())
}

#[test]
fn invalid_observation_designs_fail() -> Result<()> {
    let g = Gaussian::new(vec![0., 0.], vec![1., 0., 0., 1.])?;
    assert!(g.marginal(&[0, 0]).is_err());
    assert!(g.condition_on(&[2], &[3.]).is_err());
    assert!(g.condition_linear(&[1.], &[1.], &[0.]).is_err());
    assert!(g.condition_linear(&[1., 0.], &[-1.], &[0.]).is_err());
    assert!(g.condition_linear(&[1., 0.], &[1.], &[f64::NAN]).is_err());
    assert!(matches!(
        g.condition_linear(&[], &[], &[0.; 513]),
        Err(Error::Limit)
    ));
    Ok(())
}
