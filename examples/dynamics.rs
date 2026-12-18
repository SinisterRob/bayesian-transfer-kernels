//! Track a drifting level and slope. Leave one observation out and forecast the next.
use bayesian_transfer_kernels::{dynamics::*, prelude::*, regression::RegressionRow};

fn main() -> Result<()> {
    let model = DynamicLinearModel::local_trend(Gaussian::ridge(2, 1.)?, 0.1, 0.01)?;
    let rows = [Some(0.3), Some(0.8), None, Some(1.9), Some(2.1)]
        .into_iter()
        .map(|y| {
            y.map(|v| RegressionRow::new(vec![1., 0.], v, 0.2))
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let trace = model.filter(&rows)?;
    let smoother = trace.smooth()?;
    println!("time   predicted   filtered   smoothed   log score");
    for (i, step) in trace.steps().iter().enumerate() {
        let score = step.innovation.as_ref().map_or_else(
            || "missing".to_owned(),
            |y| format!("{:.4}", y.log_evidence),
        );
        println!(
            "{:4}   {:9.4}  {:9.4}  {:9.4}   {score}",
            i + 1,
            step.predicted.mean()[0],
            step.filtered.mean()[0],
            smoother.states[i + 1].mean()[0]
        );
    }
    let gap = &trace.steps()[2];
    assert_eq!(gap.predicted, gap.filtered);
    assert!(smoother.states[3].covariance()[0] < gap.filtered.covariance()[0]);
    let forecast = trace
        .filter()
        .predict(model.transition())?
        .predict_linear(&[1., 0.], 0.2)?;
    println!("Next response {forecast:?}");
    println!("Held-out log loss {:.6} nats", -forecast.log_density(2.7)?);
    Ok(())
}
