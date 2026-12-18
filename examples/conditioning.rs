//! Condition two correlated latent quantities on a noisy sum.
use bayesian_transfer_kernels::prelude::*;
fn main() -> Result<()> {
    let joint = Gaussian::new(vec![0., 0.], vec![1., 0.5, 0.5, 1.])?;
    let fit = joint.condition_linear(&[1., 1.], &[1.], &[4.])?;
    // Each coordinate covaries with the sum by 1.5. The measured sum has variance 4.
    for &m in fit.posterior.mean() {
        assert!((m - 1.5).abs() < 1e-12);
    }
    let first = fit.posterior.marginal(&[0])?;
    assert!((first.covariance()[0] - 0.4375).abs() < 1e-12);
    let second = joint.condition_on(&[0], &[2.])?;
    assert!((second.posterior.mean()[0] - 1.).abs() < 1e-12);
    println!(
        "After the sum: {:?}, log evidence {:.6}",
        fit.posterior, fit.log_evidence
    );
    println!(
        "After observing only the first coordinate exactly: {:?}",
        second.posterior
    );
    Ok(())
}
