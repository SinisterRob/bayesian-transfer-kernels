//! Import two disjoint external fits, fuse, change basis and score a held-out response.
use bayesian_transfer_kernels::{
    exchange::{Coordinates, Dependence, Fit, Law},
    fusion::{fuse, sensitivity_grid, sum_sd_bounds},
    prelude::*,
    regression::{CoefficientMap, RegressionRow},
};
const A: &[u8] = include_bytes!("../tests/fixtures/linear-a.btkf");
const B: &[u8] = include_bytes!("../tests/fixtures/linear-b.btkf");

fn main() -> Result<()> {
    let axes = Coordinates {
        latent: "response".into(),
        unit: "unit".into(),
        axes: vec!["x".into(), "y".into()],
    };
    let a = Fit::decode(A, &axes)?;
    let b = Fit::decode(B, &axes)?;
    assert_eq!(a.encode()?, A);
    assert_eq!(b.encode()?, B);
    let relation =
        Dependence::DisjointIndependent("separate runs with independent measurement errors");
    let duplicate = Fit::decode(A, &axes)?;
    assert_eq!(
        fuse(&[&a, &b, &duplicate], relation).unwrap_err(),
        Error::Overlap
    );
    let combined = fuse(&[&a, &b], relation)?;
    assert_eq!(combined.replay.without("run-b")?.law(), a.law());
    println!(
        "Fused coefficients {:?}, max discrepancy {:.2e}",
        combined.natural.mean(),
        combined.max_scaled_discrepancy
    );

    // Retain the contrast x-y and allow independent drift of variance 0.28.
    let bridge = CoefficientMap {
        source: axes,
        target: Coordinates {
            latent: "contrast".into(),
            unit: "unit".into(),
            axes: vec!["contrast".into()],
        },
        affine: Affine {
            a: vec![1., -1.],
            b: vec![0.],
            q: vec![0.28],
        },
        assumption: "target responds to the same contrast plus independent drift".into(),
    };
    let moved = bridge.apply(&combined.replay)?;
    let Law::Vector(prior) = moved.prior.law() else {
        return Err(Error::Incompatible);
    };
    let prefix = RegressionRow::new(vec![1.], 2., 1.)?;
    let held_out = RegressionRow::new(vec![1.], 1.5, 1.)?;
    let posterior = prior.update(&prefix)?;
    let forecast = posterior.predict_linear(&[1.], 1.)?;
    assert!((forecast.mean() - 1.8).abs() < 1e-12);
    assert!((forecast.variance() - 1.5).abs() < 1e-12);
    let baseline = Gaussian::ridge(1, 10.)?.update(&prefix)?;
    let scores = Comparison::score(&baseline, &posterior, &held_out)?;
    println!(
        "Forecast {forecast:?}, excess loss {:+.6} nats",
        scores.delta()
    );

    // Separate sensitivity exercise. Vary the coupling between two latent estimates.
    let left = Gaussian::ridge(1, 4.)?;
    let right = Gaussian::ridge(1, 9.)?;
    let bounds = sum_sd_bounds(&left, &[1.], &right, &[1.])?;
    let sum = Affine {
        a: vec![1., 1.],
        b: vec![0.],
        q: vec![0.],
    };
    let grid = sensitivity_grid(&left, &right, &[&[-6.], &[0.], &[6.]], &sum)?;
    println!("SD bounds {bounds:?}");
    for case in grid {
        println!(
            "Cross covariance {:+}, SD {:.6}",
            case.cross[0],
            case.prediction.covariance()[0].sqrt()
        );
    }
    Ok(())
}
