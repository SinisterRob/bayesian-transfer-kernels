//! One frozen sequence per shift. Reveal a prefix and predict its next observation.
use bayesian_transfer_kernels::{adaptive::*, prelude::*};

fn main() -> Result<()> {
    let base = Normal::new(0., 100.)?;
    let history = [-0.5, 0.75, -0.25, 0.0]
        .map(|x| Normal::new(x, 0.25))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    let q = Quadrature::default();
    let hierarchy = random_effects(base, &history, Heterogeneity::HalfNormal(1.), q)?;
    let plugin = random_effects_plugin(base, &history)?;
    println!(
        "Between-task SD: plug-in {:.4} (boundary {}), integrated mean {:.4}, 95% interval {:?}",
        plugin.tau, plugin.boundary, hierarchy.mean, hierarchy.interval_95
    );
    let pooled = base.batch(&history)?;
    let fixed = power_prior(
        &base,
        &[History {
            data: &history,
            power: 0.25,
        }],
    )?
    .prior;
    let robust = Mixture::robust(pooled, base, 0.5)?;
    println!(
        "shift prefix mean_power   pool    fixed   robust  learned  plug-in integrated (excess loss in nats)"
    );
    for shift in [0., 2., 6.] {
        let sequence = [0.25, -0.5, 0.75, -0.25, 0.]
            .map(|e| Normal::new(shift + e, 1.))
            .into_iter()
            .collect::<Result<Vec<_>>>()?;
        for n in [0, 1, 4] {
            let prefix = &sequence[..n];
            let baseline = base.batch(prefix)?;
            let learned =
                normalized_power_prior(&base, &history, prefix, DiscountPrior::beta(1., 1.)?, q)?;
            let adapt =
                |prior: &Mixture<Normal>| prefix.iter().try_fold(prior.clone(), |m, y| m.update(y));
            let integrated = adapt(&hierarchy.mixture)?;
            let mixture = adapt(&robust)?;
            let next = &sequence[n];
            let score =
                |model: &Normal| Comparison::score(&baseline, model, next).map(|c| c.delta());
            let delta = Comparison::score(&baseline, &learned.mixture, next)?.delta();
            println!(
                "{shift:5.1} {n:6} {:10.4} {:7.3} {:8.3} {:8.3} {:8.3} {:8.3} {:8.3}",
                learned.mean,
                score(&pooled.batch(prefix)?)?,
                score(&fixed.batch(prefix)?)?,
                Comparison::score(&baseline, &mixture, next)?.delta(),
                delta,
                score(&plugin.conditional.predictive.batch(prefix)?)?,
                Comparison::score(&baseline, &integrated, next)?.delta()
            );
            if n == 0 {
                assert_eq!(delta > 0., shift == 6.);
            }
        }
    }
    Ok(())
}
