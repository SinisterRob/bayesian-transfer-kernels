use bayesian_transfer_kernels::{
    multifidelity::{Fidelity::*, *},
    prelude::{Error, Result},
};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() <= 2e-12 * (1. + b.abs()), "{a} vs {b}");
}
fn model(rho: f64) -> Autoregressive {
    Autoregressive {
        low: Rbf::new(2., 1.).unwrap(),
        discrepancy: Rbf::new(0.5, 2.).unwrap(),
        rho,
        offset: 0.5,
    }
}
fn site(x: &[f64], fidelity: Fidelity) -> Site<'_> {
    Site { x, fidelity }
}
fn run(site: Site<'_>, value: f64, noise: f64) -> Run<'_> {
    Run { site, value, noise }
}
fn pair(low: f64, high: f64) -> Pair {
    Pair { low, high }
}

#[test]
fn non_nested_posterior_matches_direct_block_inverse() -> Result<()> {
    let data = [
        run(site(&[-1.], Low), 1., 0.),
        run(site(&[0.], Low), 2., 0.125),
        run(site(&[0.5], High), 3., 0.25),
        run(site(&[2.], High), -2., 0.125),
    ];
    let queries = [site(&[0.25], Low), site(&[0.25], High), site(&[1.], High)];
    let fitted = model(-1.5).condition(&data)?;
    let result = fitted.joint(&queries)?;
    // Independently calculated at 60 digits by dense inversion (mpmath).
    close(fitted.log_evidence(), -17.498930301939242);
    for (&m, expected) in
        result
            .mean()
            .iter()
            .zip([0.5669892585348071, 1.121727855034887, 2.484911716014405])
    {
        close(m, expected)
    }
    let expected = [
        0.10411034714928813,
        -0.03723600951777623,
        -0.06687958283504049,
        -0.03723600951777623,
        0.23517352872481577,
        0.019177580525765937,
        -0.06687958283504049,
        0.019177580525765937,
        0.5542469065358196,
    ];
    for (&v, e) in result.covariance().iter().zip(expected) {
        close(v, e);
    }
    let reversed = model(-1.5).condition(&[data[3], data[2], data[1], data[0]])?;
    for (i, &s) in queries.iter().enumerate() {
        let p = reversed.predict(s)?;
        close(p.mean, result.mean()[i]);
        close(p.variance, expected[4 * i]);
    }
    Ok(())
}

#[test]
fn discrepancy_remains_after_exact_low_run() -> Result<()> {
    let l = site(&[1., 2.], Low);
    let h = site(l.x, High);
    let fitted = model(2.).condition(&[run(l, 3., 0.)])?;
    let p = fitted.predict(h)?;
    close(p.mean, 6.5);
    close(p.variance, 0.5);
    let noisy = p.observation(1.)?;
    close(noisy.mean(), 6.5);
    close(noisy.variance(), 1.5);
    assert_eq!(fitted.predict(l)?.observation(0.), Err(Error::Undefined));
    assert_eq!(fitted.gain(h, l, 0., 2.)?.per_cost, 0.);
    close(fitted.gain(h, h, 0.5, 2.)?.per_cost, 0.125);
    let joint = fitted.joint(&[h, l, h])?;
    close(joint.covariance()[2], 0.5);
    close(joint.covariance()[1], 0.);
    Ok(())
}
#[test]
fn zero_coupling_is_high_only_and_candidate_gain_matches_refit() -> Result<()> {
    let low = site(&[0.], Low);
    let high = site(&[1.], High);
    let target = site(&[0.3], High);
    let a = run(low, 20., 0.1);
    let b = run(high, 2., 0.3);
    let independent = model(0.).condition(&[a, b])?;
    close(
        independent.predict(target)?.mean,
        model(0.).condition(&[b])?.predict(target)?.mean,
    );
    close(
        independent.gain(target, low, 0.1, 1.)?.variance_reduction,
        0.,
    );
    let before = model(1.2).condition(&[b])?;
    let after = model(1.2).condition(&[a, b])?;
    let gain = before.gain(target, low, 0.1, 3.)?;
    close(
        gain.per_cost * 3.,
        before.predict(target)?.variance - after.predict(target)?.variance,
    );
    assert!(gain.variance_reduction > 0.);
    Ok(())
}
#[test]
fn invalid_and_redundant_data_fail_explicitly() -> Result<()> {
    let a = run(site(&[0.], Low), 1., 0.);
    assert_eq!(model(1.).condition(&[a, a]).unwrap_err(), Error::Covariance);
    assert_eq!(model(1.).condition(&[a; 513]).unwrap_err(), Error::Limit);
    assert!(model(1.).condition(&[Run { noise: -0.1, ..a }]).is_err());
    assert!(model(f64::INFINITY).condition(&[a]).is_err());
    assert!(
        model(1.)
            .condition(&[a])?
            .predict(site(&[0., 1.], Low))
            .is_err()
    );
    assert!(
        model(1.)
            .condition(&[a])?
            .predict(site(&[f64::NAN], High))
            .is_err()
    );
    let repeat = Run { noise: 1., ..a };
    let noisy = model(1.).condition(&[repeat, repeat])?.predict(a.site)?;
    close(noisy.mean, 0.8);
    close(noisy.variance, 0.4);
    Ok(())
}
#[test]
fn control_is_invariant_to_a_biased_offset() -> Result<()> {
    for offset in [0., 100., 1e15] {
        let pilot = Pilot::fit(&[
            pair(offset, -1.),
            pair(offset + 1., 1.),
            pair(offset + 2., 3.),
        ])?;
        close(pilot.coefficient(), 2.);
        close(pilot.correlation().unwrap(), 1.);
        let estimate = pilot.estimate(
            &[pair(offset, 1.), pair(offset + 2., 5.)],
            &[offset + 2., offset + 4.],
        )?;
        // Mean H=3 plus 2 * (mean L_all - mean L_paired) = 5.
        close(estimate.mean, 5.);
        close(estimate.sampling_variance, 2.);
    }
    Ok(())
}

#[test]
fn independent_production_estimate_and_variance_are_unbiased() -> Result<()> {
    // Enumerate all 16 equiprobable batches. The cheap surrogate has
    // mean 10, the expensive response mean 0, and negative slope.
    let pilot = Pilot::fit(&[pair(9., 2.), pair(10., 0.), pair(11., -2.)])?;
    close(pilot.coefficient(), -2.);
    let mut avg = 0.;
    let mut second = 0.;
    let mut estimated = 0.;
    for bits in 0..16 {
        let y = |i: u32| if bits & (1 << i) == 0 { 1. } else { -1. };
        let p = |i| pair(10. + y(i), -2. * y(i));
        let e = pilot.estimate(&[p(0), p(1)], &[p(2).low, p(3).low])?;
        avg += e.mean / 16.;
        second += e.mean.powi(2) / 16.;
        estimated += e.sampling_variance / 16.;
    }
    close(avg, 0.);
    close(second, 1.);
    close(estimated, second);
    Ok(())
}

#[test]
fn avoid_irrelevant_or_overpriced_surrogates() -> Result<()> {
    let independent = Pilot::fit(&[pair(0., 1.), pair(1., 0.), pair(2., 1.)])?;
    assert_eq!(independent.plan(1000, 10, 1)?.low_runs, 0);
    let constant = Pilot::fit(&[pair(4., 1.), pair(4., 3.), pair(4., 2.)])?;
    assert_eq!(constant.correlation(), None);
    assert_eq!(constant.plan(100, 5, 2)?.high_runs, 20);
    let useful = Pilot::fit(&[pair(0., 1.), pair(1., 2.), pair(2., 3.)])?;
    assert_eq!(useful.plan(100, 2, 5)?.low_runs, 0);
    let plan = useful.plan(1000, 100, 1)?;
    assert_eq!((plan.high_runs, plan.low_runs, plan.cost), (2, 800, 1000));
    close(plan.predicted_variance, 1. / 800.);
    close(plan.reference_variance, 0.1);
    assert!(useful.plan(199, 100, 1).is_err());
    assert!(useful.plan(1 << 54, 10, 1).is_err());
    assert!(useful.estimate(&[], &[1., 2.]).is_err());
    assert!(Estimate::direct(&[f64::INFINITY, 1.]).is_err());
    Ok(())
}
#[test]
fn telescoping_adds_independent_sampling_variances() -> Result<()> {
    let coarse = [1., 3.];
    let first = [pair(10., 11.), pair(5., 8.)];
    let second = [pair(30., 29.), pair(20., 19.)];
    let est = multilevel(&coarse, &[&first, &second])?;
    close(est.total.mean, 3.);
    close(est.total.sampling_variance, 2.);
    close(est.terms[2].standard_error(), 0.);
    let levels = [
        Level {
            variance: 4.,
            cost: 1.,
        },
        Level {
            variance: 1.,
            cost: 4.,
        },
        Level {
            variance: 0.,
            cost: 16.,
        },
    ];
    assert_eq!(allocate_levels(&levels, 0.5)?, [32, 8, 2]);
    assert!(allocate_levels(&levels, 0.).is_err());
    assert!(multilevel(&coarse, &[&first[..1]]).is_err());
    Ok(())
}

proptest::proptest! {
    #[test]
    fn designs_fit_budget_and_improve_predicted_variance(b in 200u64..10_000_000,low in 1u64..120){
        let pilot=Pilot::fit(&[pair(0.,1.),pair(1.,2.),pair(2.,3.1),pair(3.,4.)]).unwrap();
        let plan=pilot.plan(b,100,low).unwrap();
        assert_eq!(plan.cost,plan.high_runs*100+plan.low_runs*low);
        assert!(plan.cost<=b);
        assert!(plan.high_runs>=2);
        assert!(plan.low_runs==0||plan.low_runs>=plan.high_runs+2);
        assert!(plan.predicted_variance<=plan.reference_variance);
    }
}

#[test]
fn integer_plan_matches_all_feasible_choices() -> Result<()> {
    // Centered samples have Var(H)=10/3, Var(L)=4/3, and Cov(H,L)=2.
    let data = [pair(-1., -2.), pair(-1., -1.), pair(1., 1.), pair(1., 2.)];
    let pilot = Pilot::fit(&data)?;
    for h in [1, 5, 13] {
        for l in [1, 2, 7] {
            for budget in 2 * h..=100 {
                let plan = pilot.plan(budget, h, l)?;
                let mut expected = (10. / 3.) / (budget / h) as f64;
                for n in 2..=budget / h {
                    for m in n + 2..=(budget - h * n) / l {
                        let v = 1. / (3. * n as f64) + 3. / m as f64;
                        expected = expected.min(v);
                    }
                }
                close(plan.predicted_variance, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn pilot_survives_large_offsets_and_limits() -> Result<()> {
    let offset = 1e16;
    let pilot = Pilot::fit(&[
        pair(offset, 0.),
        pair(offset + 2., 1.),
        pair(offset + 2., 1.),
    ])?;
    close(pilot.correlation().unwrap(), 1.);
    close(pilot.coefficient(), 0.5);
    for budget in [100_001, 10_000_000, 1 << 53] {
        let plan = pilot.plan(budget, 1, 1)?;
        assert!(plan.cost <= budget);
        assert!(plan.predicted_variance <= plan.reference_variance);
    }
    assert!(pilot.plan(1 << 53, 1, u64::MAX)?.low_runs == 0);
    assert!(pilot.plan(100, 0, 1).is_err());
    Ok(())
}

#[test]
fn shared_response_propagates_through_projection() -> Result<()> {
    use bayesian_transfer_kernels::prelude::{Project, TransferOperator};
    let data = [run(site(&[1.], Low), 0.1, 0.5)];
    let joint = model(1.5)
        .condition(&data)?
        .joint(&[site(&[0.], Low), site(&[0.], High)])?;
    // H - rho * L isolates the independent discrepancy. Treating the outputs
    // as independent would overstate this variance.
    let residual = Project(vec![-1.5, 1.]).transfer(&joint)?.prior;
    close(residual.mean(), 0.5);
    close(residual.variance(), 0.5);
    Ok(())
}

#[test]
fn wrong_coupling_can_lose_despite_smaller_variance() -> Result<()> {
    let a = run(site(&[0.], Low), 2., 0.);
    let b = run(site(&[3.], High), 0.5, 0.1);
    let target = site(a.site.x, High);
    let reference = model(-1.).condition(&[b])?.predict(target)?;
    let wrong = model(-1.).condition(&[a, b])?.predict(target)?;
    assert!(wrong.variance < reference.variance);
    assert!(
        wrong.observation(0.1)?.log_density(2.5)? < reference.observation(0.1)?.log_density(2.5)?
    );
    Ok(())
}
