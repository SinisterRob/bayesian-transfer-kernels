//! Integrate the actual two-component predictive score on two independent normal axes.
use bayesian_transfer_kernels::prelude::*;

fn integrate(d: f64, resolution: i32) -> Result<(f64, f64)> {
    let grid: Vec<_> = (-9 * resolution..=9 * resolution)
        .map(|i| {
            let z = f64::from(i) / f64::from(resolution);
            let weight =
                (-z * z / 2.).exp() / (std::f64::consts::TAU.sqrt() * f64::from(resolution));
            Ok((Normal::new(d + z, 1.)?, weight))
        })
        .collect::<Result<_>>()?;
    let prior = Mixture::robust(Normal::new(0., 0.25)?, Normal::new(0., 100.)?, 0.5)?;
    let (mut weight, mut risk) = (0., 0.);
    for (x, px) in &grid {
        let posterior = prior.update(x)?;
        weight += px * posterior.weights()[0];
        let mut future = 0.;
        for (y, py) in &grid {
            future += py * LogLoss.loss(&posterior, y)?;
        }
        risk += px * future;
    }
    Ok((weight, risk))
}

fn main() -> Result<()> {
    let weak = GaussianRisk::new(100., 1., 1)?;
    let direct = GaussianRisk::new(0.25, 1., 1)?;
    let soft = GaussianRisk::new(1., 1., 1)?;
    println!(
        "Crossings = {:.8} and {:.8}",
        direct.crossing(weak)?.ok_or(Error::Undefined)?,
        soft.crossing(weak)?.ok_or(Error::Undefined)?
    );
    println!("shift,mean_direct_weight,baseline,direct_delta,soft_delta,mixture_delta,grid_change");
    for d in [0., 1., 2., 3., 5., 8.] {
        let coarse = integrate(d, 12)?;
        let (weight, risk) = integrate(d, 24)?;
        let reference = weak.loss(d)?;
        let change = (weight - coarse.0).abs().max((risk - coarse.1).abs());
        println!(
            "{d},{weight:.10},{reference:.10},{:.10},{:.10},{:.10},{change:.3e}",
            direct.loss(d)? - reference,
            soft.loss(d)? - reference,
            risk - reference
        );
    }
    Ok(())
}

#[test]
fn moderate_conflict_survives_refinement() -> Result<()> {
    let baseline = GaussianRisk::new(100., 1., 1)?;
    for (d, delta) in [(0., -0.2672), (2., 0.3013), (3., 0.3065), (5., 0.0209)] {
        let (wc, rc) = integrate(d, 12)?;
        let (wf, rf) = integrate(d, 24)?;
        assert!((wc - wf).abs() < 1e-11 && (rc - rf).abs() < 1e-11);
        assert!((rf - baseline.loss(d)? - delta).abs() < 0.00005);
    }
    Ok(())
}
