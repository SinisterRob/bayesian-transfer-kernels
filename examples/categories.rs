use bayesian_transfer_kernels::prelude::*;
fn main() -> Result<()> {
    let prior = DirichletMultinomial::new(vec![1.; 4])?;
    let learned = prior.update(&vec![7, 2, 4, 3])?;
    let grouped = Group(vec![true, false, true, false])
        .transfer(&learned)?
        .prior;
    let posterior = grouped.update(&Trials {
        successes: 4,
        total: 10,
    })?;
    println!(
        "Event probability before and after new trials = {:.3}, {:.3}",
        grouped.mean(),
        posterior.mean()
    );
    Ok(())
}
