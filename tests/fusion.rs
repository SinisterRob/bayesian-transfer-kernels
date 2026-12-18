use bayesian_transfer_kernels::{
    exchange::{Atom, Coordinates, Dependence, Fit, History, Law, Observation, pool},
    fusion::*,
    prelude::*,
    regression::RegressionRow,
};

const ASSUME: Dependence<'static> =
    Dependence::DisjointIndependent("distinct batches with independent errors");
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-11 * (1. + b.abs()), "{a} vs {b}");
}
fn vector(id: &str, x: [f64; 2], y: f64) -> Result<Fit> {
    Fit::replay(
        Coordinates {
            latent: "latent".into(),
            unit: "u".into(),
            axes: vec!["x".into(), "y".into()],
        },
        History {
            baseline_id: "prior".into(),
            baseline: Law::Vector(Gaussian::ridge(2, 1.)?),
            assumptions: vec!["fixed design".into()],
            atoms: vec![Atom::new(
                id,
                Observation::Linear(RegressionRow::new(x.to_vec(), y, 1.)?),
            )],
        },
    )
}
#[test]
fn decoded_fits_correct_shared_baseline_and_keep_removal_history() -> Result<()> {
    let a = vector("a", [1., 0.], 2.)?;
    let b = vector("b", [1., 1.], 4.)?;
    let a = Fit::decode(&a.encode()?, a.coordinates())?;
    let b = Fit::decode(&b.encode()?, b.coordinates())?;
    for input in [[&a, &b], [&b, &a]] {
        let out = fuse(&input, ASSUME)?;
        // Correct precision [[3,1],[1,2]], information [6,4].
        for (&v, x) in out.natural.mean().iter().zip([1.6, 1.2]) {
            close(v, x);
        }
        for (&v, x) in out.natural.covariance().iter().zip([0.4, -0.2, -0.2, 0.6]) {
            close(v, x);
        }
        assert!(out.max_scaled_discrepancy < 1e-12);
        assert_eq!(out.replay.without("b")?.law(), a.law());
        let wire = out.replay.encode()?;
        assert_eq!(Fit::decode(&wire, a.coordinates())?.encode()?, wire);
        let next = Observation::Linear(RegressionRow::new(vec![1., -1.], 0., 1.)?);
        close(
            out.replay.law().log_predictive(&next)?,
            Normal::new(0.4, 2.4)?.log_density(0.)?,
        );
    }
    Ok(())
}
#[test]
fn scalar_multiple_sources_correct_each_extra_baseline() -> Result<()> {
    let single = |id: &str, y: f64| -> Result<Fit> {
        Fit::replay(
            Coordinates::scalar("x", "unit"),
            History {
                baseline_id: "a".into(),
                baseline: Law::Normal(Normal::new(2., 1.)?),
                assumptions: vec!["independent".into()],
                atoms: vec![Atom::new(id, Observation::Estimate(Normal::new(y, 1.)?))],
            },
        )
    };
    let fused = fuse(
        &[&single("a", 1.)?, &single("b", 2.)?, &single("c", 3.)?],
        ASSUME,
    )?;
    close(fused.natural.covariance()[0], 0.25);
    close(fused.natural.mean()[0], 2.);
    Ok(())
}
#[test]
fn no_double_counting_or_implicit_independence() -> Result<()> {
    let a = vector("a", [1., 0.], 2.)?;
    let b = vector("b", [1., 1.], 4.)?;
    let wrapped = Fit::decode(&a.encode()?, a.coordinates())?;
    assert_eq!(
        fuse(&[&a, &b, &wrapped], ASSUME).unwrap_err(),
        Error::Overlap
    );
    assert_eq!(
        fuse(&[&a, &b], Dependence::Unknown).unwrap_err(),
        Error::Undeclared
    );
    let law = Fit::external(a.coordinates().clone(), a.law().clone())?;
    assert_eq!(
        fuse(&[&a, &law], ASSUME).unwrap_err(),
        Error::MissingEvidence
    );
    let mut h = b.history()?.clone();
    h.baseline = Law::Vector(Gaussian::ridge(2, 3.)?);
    let other = Fit::replay(b.coordinates().clone(), h.clone())?;
    assert_eq!(
        fuse(&[&a, &other], ASSUME).unwrap_err(),
        Error::Incompatible
    );
    h.baseline = Law::Vector(Gaussian::new(vec![0.; 2], vec![1.; 4])?);
    let singular = Fit::replay(b.coordinates().clone(), h)?;
    assert!(pool(&[(&singular, 1.)], ASSUME).is_ok());
    assert_eq!(fuse(&[&singular], ASSUME).unwrap_err(), Error::Covariance);
    Ok(())
}
fn add() -> Affine {
    Affine {
        a: vec![1., 1.],
        b: vec![0.],
        q: vec![0.],
    }
}
#[test]
fn scalar_dependence_envelope_and_shared_ancestor() -> Result<()> {
    let g = Gaussian::ridge(1, 4.)?;
    let h = Gaussian::ridge(1, 9.)?;
    assert_eq!(
        sum_sd_bounds(&g, &[1.], &h, &[1.])?,
        SdBounds {
            lower: 1.,
            upper: 5.
        }
    );
    let grid = sensitivity_grid(&g, &h, &[&[-6.], &[0.], &[6.]], &add())?;
    for (out, expected) in grid.iter().zip([1., 13., 25.]) {
        close(out.prediction.covariance()[0], expected);
    }
    let shared = joint(&g, &g, &[4.])?;
    close(add().transfer(&shared)?.prior.covariance()[0], 16.);
    close(shared.projected_sd(&[1., -1.])?, 0.);
    assert_eq!(
        sensitivity_grid(&g, &h, &[&[0.], &[6.1]], &add()).unwrap_err(),
        Error::Covariance
    );
    Ok(())
}
#[test]
fn rectangular_cross_covariance_and_noise() -> Result<()> {
    let a = Gaussian::new(vec![1., 2.], vec![2., 1., 1., 2.])?;
    let b = Gaussian::new(vec![3.], vec![2.])?;
    let x = joint(&a, &b, &[0., 1.])?;
    assert_eq!(x.covariance(), &[2., 1., 0., 1., 2., 1., 0., 1., 2.]);
    let map = Affine {
        a: vec![1., -1., 2.],
        b: vec![1.],
        q: vec![0.5],
    };
    let out = sensitivity_grid(&a, &b, &[&[0., 1.]], &map)?;
    close(out[0].prediction.mean()[0], 6.);
    close(out[0].prediction.covariance()[0], 6.5);
    let bounds = sum_sd_bounds(&a, &[1., -1.], &b, &[2.])?;
    close(bounds.lower, 2f64.sqrt());
    close(bounds.upper, 3. * 2f64.sqrt());
    assert!(joint(&a, &b, &[0.]).is_err());
    assert!(joint(&a, &b, &[f64::NAN, 0.]).is_err());
    assert!(sensitivity_grid(&a, &b, &[], &map).is_err());
    assert!(sum_sd_bounds(&a, &[0.], &b, &[1.]).is_err());
    assert!(matches!(
        sensitivity_grid(&a, &b, &vec![&[0., 0.][..]; 4097], &map),
        Err(Error::Limit)
    ));
    Ok(())
}
