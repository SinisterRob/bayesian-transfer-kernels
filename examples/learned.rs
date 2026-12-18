//! Learn a scalar map, freeze it and compare two possible held-out outcomes.
use bayesian_transfer_kernels::{adaptive::Quadrature, learned::*, prelude::*};

fn main() -> Result<()> {
    let calibration = [
        (-2., 2., 0.5, 0.5, 0.125),
        (0., 0., 0.25, 0.5, -0.125),
        (2., -1., 1., 0.25, 0.125),
    ]
    .map(
        |(source, target, source_variance, target_variance, covariance)| CalibrationPair {
            source,
            target,
            source_variance,
            target_variance,
            covariance,
        },
    );
    let prior = AffinePrior {
        population: Normal::new(0., 2.)?,
        slope: Normal::new(0., 2.)?,
        offset: Normal::new(0., 1.)?,
    };
    let grid = [(0.25, 2.), (1., 1.)];
    let fitted = prior.fit(&calibration, &grid, Quadrature::default())?;
    println!(
        "Mean slope {:.6}, offset {:.6}",
        fitted.mean[0], fitted.mean[1]
    );
    for r in &fitted.variances {
        println!(
            "Residual variance {:.2}, posterior weight {:.6}",
            r.variance, r.posterior_weight
        );
    }
    let source = Normal::new(1.5, 0.4)?;
    let baseline = Normal::new(0., 4.)?;
    let fixed = Normal::new(-source.mean(), source.variance() + 0.25)?;
    let learned = fitted.transfer_or_target(&source, baseline)?;
    println!("outcome  target-only  identity  fixed   learned  (loss in nats)");
    for y in [-1., 2.5] {
        let obs = Normal::new(y, 0.3)?;
        let loss = LogLoss.loss(&learned, &obs)?;
        println!(
            "{y:7.1}  {:11.4}  {:8.4}  {:6.4}  {loss:7.4}",
            LogLoss.loss(&baseline, &obs)?,
            LogLoss.loss(&source, &obs)?,
            LogLoss.loss(&fixed, &obs)?
        );
        if y < 0. {
            assert!((loss - 1.2193809135659707).abs() < 1e-9);
        } else {
            assert!(loss > LogLoss.loss(&baseline, &obs)?);
        }
    }
    // With one calibration location the design cannot separate slope and offset.
    let sparse = prior.fit(&calibration[..1], &grid, Quadrature::default())?;
    assert!(matches!(
        sparse.transfer_or_target(&source, baseline)?,
        Decision::TargetOnly(_)
    ));
    println!("Sparse design null direction {:?}", sparse.null_direction());
    Ok(())
}
