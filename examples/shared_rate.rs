use bayesian_transfer_kernels::prelude::*;
fn main() -> Result<()> {
    // Nonoverlapping windows, same process and time unit.
    let count_model = GammaPoisson::new(2., 3.)?.update(&Count {
        events: 4,
        exposure: 2.,
    })?;
    let wait_model = SharedRate.transfer(&count_model)?.prior;
    let posterior = wait_model.batch(&[0.25, 0.75])?;
    println!("Rate after counts and durations = {:.6}", posterior.mean()?);
    let future = SharedRate.transfer(&posterior)?.prior;
    println!(
        "P(no events in one unit) = {:.6}",
        future
            .log_predictive(&Count {
                events: 0,
                exposure: 1.
            })?
            .exp()
    );
    Ok(())
}
