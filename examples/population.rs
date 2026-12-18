use bayesian_transfer_kernels::prelude::*;
fn main() -> Result<()> {
    let tasks = [-3., -1., 0., 1., 3.]
        .into_iter()
        .map(|m| {
            [-0.3, 0.1, 0.2]
                .into_iter()
                .map(|d| Normal::new(m + d, 1.))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let rows = leave_one_task_out(&Normal::new(0., 100.)?, &tasks, |training| {
        let summaries = training
            .iter()
            .map(|xs| {
                let (first, rest) = xs.split_first().ok_or(Error::Shape)?;
                first.batch(rest)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(fit_normal(&summaries)?.prior)
    })?;
    for (i, row) in rows.iter().enumerate() {
        println!(
            "Task {i}, loss differences = {:.3?}",
            row.iter().map(Comparison::delta).collect::<Vec<_>>()
        );
    }
    Ok(())
}
