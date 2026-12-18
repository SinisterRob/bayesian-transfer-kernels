use bayesian_transfer_kernels::prelude::*;
fn main() -> Result<()> {
    let weak = Normal::new(0., 100.)?;
    let history = [Normal::new(0., 0.1)?];
    let full = weak.batch(&history)?;
    let discounted = power_prior(
        &weak,
        &[History {
            data: &history,
            power: 0.02,
        }],
    )?
    .prior;
    for center in [0., 8.] {
        let mut models = [weak, full, discounted];
        let mut robust = Mixture::robust(full, weak, 0.9)?;
        let mut losses = [0.; 4];
        for noise in [-0.5, 0.3, 0., 1., -1.] {
            let y = Normal::new(center + noise, 1.)?;
            for (i, m) in models.iter_mut().enumerate() {
                losses[i] += LogLoss.loss(m, &y)?;
                *m = m.update(&y)?;
            }
            losses[3] += LogLoss.loss(&robust, &y)?;
            robust = robust.update(&y)?;
        }
        println!(
            "shift {center}, cumulative log losses [baseline, full, discount, robust] = {losses:.3?}, final source probability = {:.3}",
            robust.weights()[0]
        );
    }
    Ok(())
}
