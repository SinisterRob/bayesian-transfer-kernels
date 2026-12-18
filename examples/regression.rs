//! Four observations, two feature columns, known or unknown error scale.
use bayesian_transfer_kernels::{prelude::*, regression::*};
fn main() -> Result<()> {
    let rows = [(-2., -2., 0.5), (0., 1., 1.), (1., 2., 2.), (3., 7., 4.)]
        .into_iter()
        .map(|(x, y, v)| RegressionRow::new(vec![1., x], y, v))
        .collect::<Result<Vec<_>>>()?;
    let mut early = RegressionStats::new(2)?;
    let mut late = RegressionStats::new(2)?;
    for r in &rows[..2] {
        early.push(r)?;
    }
    for r in &rows[2..] {
        late.push(r)?;
    }
    let stats = early.merge(&late)?;
    let prior = Gaussian::new(vec![1., -1.], vec![3., 1., 1., 2.])?;
    let fitted = stats.fit(&prior)?;
    let forecast = fitted.posterior.predict_linear(&[1., 2.], 1.)?;
    assert!((fitted.log_evidence - prior.log_marginal_likelihood(&rows)?).abs() < 1e-11);
    println!(
        "Known noise: {:?}, prediction {forecast:?}",
        fitted.posterior.mean()
    );
    let unknown = NormalInverseGammaRegression::new(prior, 2., 3.)?;
    let t = stats.fit_unknown(&unknown)?;
    let prediction = t.posterior.predict_linear(&[1., 2.], 1.)?;
    assert!((t.log_evidence + 9.580095261578627).abs() < 1e-11);
    assert_eq!(prediction.df(), 8.);
    println!("Unknown noise scale: {prediction:?}");
    Ok(())
}
