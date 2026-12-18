//! Import an independent fit, change observation design, and compare held-out predictions.
use bayesian_transfer_kernels::{
    exchange::{Atom, Coordinates, Dependence, Fit, Law, Observation},
    prelude::*,
};
fn main() -> Result<()> {
    let coords = Coordinates::scalar("pulse", "hour");
    let imported = Fit::decode(include_bytes!("../tests/fixtures/pulse.btkf"), &coords)?;
    let waits = [0.25, 0.75, 1.];
    let target = waits
        .iter()
        .enumerate()
        .map(|(i, &x)| Atom::new(&format!("interval-{i}"), Observation::Wait(x)))
        .collect();
    let fit = imported.extend(
        &coords,
        target,
        Dependence::DisjointIndependent(
            "independent intervals after window A at the same intensity",
        ),
    )?;
    let rebuilt = Fit::decode(&fit.encode()?, &coords)?;
    let baseline = rebuilt.without("window-A")?;
    let y = Observation::Wait(0.5);
    let transfer = -rebuilt.law().log_predictive(&y)?;
    let reference = -baseline.law().log_predictive(&y)?;
    let Law::CountRate(p) = rebuilt.law() else {
        return Err(Error::Incompatible);
    };
    // Cross-target acceptance checks using the closed-form Lomax density.
    assert_eq!(*p, GammaPoisson::new(13., 9.)?);
    assert!((transfer + (13_f64 / 9. * (9_f64 / 9.5).powi(14)).ln()).abs() < 1e-12);
    assert!((reference + (5_f64 / 5.5).powi(6).ln()).abs() < 1e-12);
    println!("Posterior rate ~ Gamma({}, {})", p.shape(), p.rate());
    println!(
        "Held-out wait loss (nats)   transfer {transfer:.6}   target only {reference:.6}   difference {:+.6}",
        transfer - reference
    );
    println!(
        "Predictive count moments over two hours = {:?}",
        p.count_moments(2.)?
    );
    Ok(())
}
