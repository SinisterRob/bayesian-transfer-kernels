use bayesian_transfer_kernels::prelude::*;
use statrs::distribution::{Continuous, ContinuousCDF, Discrete};
fn close(x: f64, y: f64) {
    assert!((x - y).abs() <= 2e-12 * (1. + y.abs()), "{x} vs {y}")
}
fn n(m: f64, v: f64) -> Normal {
    Normal::new(m, v).unwrap()
}
#[test]
fn gaussian_table() -> Result<()> {
    for (d, mu) in [
        (0., 102.35294117647058),
        (5., 104.44444444444444),
        (10., 109.52380952380952),
        (20., 120.60606060606061),
        (50., 134.52991452991452),
    ] {
        let prior = Commensurate(d * d).transfer(&n(100., 25.))?.prior;
        let fit = blend(prior, n(140., 400.))?;
        close(fit.prior.mean(), mu);
        close(fit.weights[0], 400. / (425. + d * d));
        close(fit.weights.iter().sum(), 1.);
        if d == 10. {
            close(fit.prior.variance().sqrt(), 9.759000729485333);
            close(effective_observations(prior, 400.)?, 3.2);
        }
    }
    Ok(())
}
#[test]
fn counts_and_durations() -> Result<()> {
    let prior = GammaPoisson::new(2., 3.)?;
    let x = Count {
        events: 4,
        exposure: 2.,
    };
    let counts = prior.update(&x)?;
    let waits = SharedRate.transfer(&counts)?.prior.batch(&[0.25, 0.75])?;
    assert_eq!(
        SharedRate.transfer(&waits)?.prior,
        GammaPoisson::new(8., 6.)?
    );
    close(
        prior.log_evidence(&x)?.exp(),
        statrs::distribution::NegativeBinomial::new(2., 0.6)
            .unwrap()
            .pmf(4),
    );
    close(
        waits.log_evidence(&1.)?.exp(),
        8. * 6_f64.powi(8) / 7_f64.powi(9),
    );
    close(
        (0..200)
            .map(|events| {
                prior
                    .log_evidence(&Count {
                        events,
                        exposure: 2.,
                    })
                    .unwrap()
                    .exp()
            })
            .sum(),
        1.,
    );
    Ok(())
}
#[test]
fn grouped_predictive_mass() -> Result<()> {
    let p = DirichletMultinomial::new(vec![1., 2., 3.])?;
    let group = Group(vec![true, true, false]).transfer(&p)?.prior;
    assert_eq!(group, BetaBinomial::new(3., 3.)?);
    let back = Allocate {
        success: vec![1., 2.],
        failure: vec![3.],
    }
    .transfer(&group)?
    .prior;
    assert_eq!(back, p);
    let mut total = 0.;
    for k in 0..=10 {
        let expected = group
            .log_evidence(&Trials {
                successes: k,
                total: 10,
            })?
            .exp();
        let mut actual = 0.;
        for i in 0..=k {
            actual += p.log_evidence(&vec![i, k - i, 10 - k])?.exp();
        }
        close(actual, expected);
        total += actual;
    }
    close(total, 1.);
    for row in p.covariance().chunks(3) {
        close(row.iter().sum(), 0.)
    }
    Ok(())
}
#[test]
fn unknown_variance_and_vector_reduction() -> Result<()> {
    let a = NormalInverseGamma::new(2., 3., 4., 5.)?;
    let b = NormalInverseWishart::new(vec![2.], 3., 8., vec![10.])?;
    close(a.expected_variance()?, b.expected_covariance()?[0]);
    let obs = [1., 5., 7.];
    let v = obs.map(|x| vec![x]);
    close(
        a.log_marginal_likelihood(&obs)?,
        b.log_marginal_likelihood(&v)?,
    );
    let t = statrs::distribution::StudentsT::new(2., (5_f64 / 3.).sqrt(), 8.).unwrap();
    close(a.log_evidence(&7.)?, t.ln_pdf(7.));
    close(MarginalMean.transfer(&a)?.prior.variance()?, 5. / 9.);
    let z = NormalInverseWishart::new(vec![0., 0.], 1., 3., vec![1., 0., 0., 1.])?;
    close(
        z.log_evidence(&vec![0., 0.])?.exp(),
        1. / (2. * std::f64::consts::PI),
    );
    let post = z.update(&vec![2., -1.])?;
    assert_eq!(post.scale(), &[3., -1., -1., 1.5]);
    assert_eq!(post.location(), &[1., -0.5]);
    Ok(())
}
#[test]
fn rectangular_map() -> Result<()> {
    let g = Gaussian::new(vec![2., 3.], vec![4., 1., 1., 9.])?;
    let a = Affine {
        a: vec![1., 2., 0., 1., 1., 0.],
        b: vec![1., 0., 0.],
        q: vec![1., 0., 0., 0., 1., 0., 0., 0., 1.],
    }
    .transfer(&g)?
    .prior;
    assert_eq!(a.mean(), &[9., 3., 2.]);
    assert_eq!(a.covariance(), &[45., 19., 6., 19., 10., 1., 6., 1., 5.]);
    assert_eq!(Project(vec![1., 2.]).transfer(&g)?.prior, n(8., 44.));
    Ok(())
}
#[test]
fn discount_and_sources() -> Result<()> {
    let b = BetaBinomial::new(1., 2.)?;
    let x = [Trials {
        successes: 3,
        total: 5,
    }];
    let h = |power| History {
        data: x.as_slice(),
        power,
    };
    assert_eq!(power_prior(&b, &[h(0.)])?.prior, b);
    assert_eq!(power_prior(&b, &[h(1.)])?.prior, b.batch(&x)?);
    assert_eq!(
        power_prior(&b, &[h(0.5), h(0.25)])?.prior,
        BetaBinomial::new(3.25, 3.5)?
    );
    assert!(power_prior(&b, &[h(1.1)]).is_err());
    Ok(())
}
#[test]
fn conflict_reduces_borrowing() -> Result<()> {
    let weak = n(0., 100.);
    let strong = n(0., 0.1);
    let y = n(10., 1.);
    let mix = Mixture::robust(strong, weak, 0.9)?;
    let row = sequential(weak, strong, &[y])?[0];
    assert!(row.delta() > 10.);
    assert!(LogLoss.loss(&mix, &y)? < row.transferred);
    let post = mix.update(&y)?;
    assert!(post.weights()[0] < 1e-12);
    assert!(post.moment_match()?.approximate);
    close(post.weights().iter().sum(), 1.);
    Ok(())
}
#[test]
fn gaussian_calibration_and_crps() -> Result<()> {
    let g = n(0., 1.);
    let oracle = statrs::distribution::Normal::new(0., 1.).unwrap();
    for i in -80..=80 {
        let z = i as f64 / 10.;
        assert!((g.cdf(z)? - oracle.cdf(z)).abs() < 5e-11);
    }
    close(g.quantile(0.975)?, 1.959963984540054);
    assert!(!calibration(g, 2., 0.95)?.covered);
    close(Crps.loss(&g, &0.)?, 0.233694977255109);
    close(empirical_crps(&[1., 2., 3.], 2.)?, 2. / 9.);
    Ok(())
}
#[test]
fn training_excludes_target() -> Result<()> {
    let tasks: Vec<_> = [-4., 0., 4.].iter().map(|&m| vec![n(m, 1.)]).collect();
    let rows = leave_one_task_out(&n(0., 100.), &tasks, |s| {
        assert_eq!(s.len(), 2);
        Ok(fit_normal(&[s[0][0], s[1][0]])?.prior)
    })?;
    close(rows[0][0].transferred, -n(2., 8.).log_density(-4.)?);
    let fit = fit_rates(&[
        Count {
            events: 2,
            exposure: 1.,
        },
        Count {
            events: 20,
            exposure: 2.,
        },
    ])?;
    close(fit.prior.mean()?, 6.);
    close(fit.prior.variance()?, 28.5);
    Ok(())
}
#[test]
fn rejects_bad_inputs() -> Result<()> {
    assert!(Normal::new(f64::NAN, 1.).is_err());
    assert!(Gaussian::new(vec![0.; 2], vec![1., 0., 1., 1.]).is_err());
    assert!(Gaussian::new(vec![0.; 2], vec![1., 2., 2., 1.]).is_err());
    assert!(
        GammaPoisson::new(1., 1.)?
            .update(&Count {
                events: u64::MAX,
                exposure: 1.
            })
            .is_err()
    );
    assert!(
        DirichletMultinomial::new(vec![1., 1.])?
            .update(&vec![0])
            .is_err()
    );
    assert!(Mixture::new(vec![(0., n(0., 1.))]).is_err());
    assert!(fit_normal(&[n(1., 1.), n(1., 1.)]).is_err());
    assert!(
        Group(vec![true, true])
            .transfer(&DirichletMultinomial::new(vec![2., 3.])?)
            .is_err()
    );
    assert!(
        BetaBinomial::new(1., 1.)?
            .update(&Trials {
                successes: 2,
                total: 1
            })
            .is_err()
    );
    assert!(NormalInverseWishart::new(vec![0., 0.], 1., 2., vec![1., 1., 1., 1.]).is_err());
    close(n(1., 1e300).update(&n(1., 1e300))?.variance(), 5e299);
    Ok(())
}
proptest::proptest! {
#[test]
fn updates_commute(a in -1e3..1e3,b in -1e3..1e3,x in 0.01..100.,y in 0.01..100.){
let p=n(0.,10.);let first=n(a,x);let second=n(b,y);
let u=p.batch(&[first,second]).unwrap();let v=p.update(&second).unwrap().update(&first).unwrap();
close(u.mean(),v.mean());close(u.variance(),v.variance());
}
#[test]
fn empirical_score_matches_pairwise(xs in proptest::collection::vec(-100.0_f64..100.,1..50),y in -50.0_f64..50.){
let k=xs.len() as f64;
let truth=xs.iter().map(|x| (x-y).abs()-xs.iter().map(|v|(v-x).abs()).sum::<f64>()/(2.*k)).sum::<f64>()/k;
close(empirical_crps(&xs,y).unwrap(),truth);
}
}
#[test]
fn high_precision_cdf() {
    let p = n(0., 1.);
    for line in include_str!("normal_cdf.tsv").lines() {
        let (x, y) = line.split_once('\t').unwrap();
        let x = x.parse::<f64>().unwrap();
        let expected = y.parse::<f64>().unwrap();
        let actual = p.cdf(x).unwrap();
        assert!(
            (actual - expected).abs() <= 2e-14 * expected,
            "{x} {actual} {expected}"
        );
    }
}

#[test]
fn summaries_match_streaming() -> Result<()> {
    let p = NormalInverseGamma::new(4., 1., 3., 5.)?;
    let q = p.update_summary(3, 2., 2.)?;
    let r = p.batch(&[1., 2., 3.])?;
    close(q.scale(), r.scale());
    close(q.mean(), r.mean());
    close(q.kappa(), r.kappa());
    close(q.shape(), r.shape());
    let v = NormalInverseWishart::new(vec![1., 1.], 2., 5., vec![1., 0., 0., 1.])?;
    let w = v.update_summary(3, &[2., 2.], &[2., -2., -2., 2.])?;
    let s = v.batch(&[vec![1., 3.], vec![2., 2.], vec![3., 1.]])?;
    for (&x, &y) in w
        .predictive_covariance()?
        .iter()
        .zip(&s.predictive_covariance()?)
    {
        close(x, y)
    }
    let e = GammaExponential::new(2., 1.)?;
    assert_eq!(e.update_duration(2, 3.)?, e.batch(&[1., 2.])?);
    for p in [0., 0.01, 0.5, 0.999] {
        close(e.waiting_cdf(e.waiting_quantile(p)?)?, p);
    }
    Ok(())
}

#[test]
fn model_averaging_uses_joint_evidence() -> Result<()> {
    let a = BetaBinomial::new(2., 3.)?;
    let b = BetaBinomial::new(5., 1.)?;
    let mut mix = Mixture::robust(a, b, 0.4)?;
    let data = [
        Trials {
            successes: 1,
            total: 3,
        },
        Trials {
            successes: 0,
            total: 4,
        },
    ];
    let mut log_evidence = 0.;
    for y in data {
        log_evidence += mix.log_predictive(&y)?;
        mix = mix.update(&y)?;
    }
    let pa = 0.4 * a.log_marginal_likelihood(&data)?.exp();
    let pb = 0.6 * b.log_marginal_likelihood(&data)?.exp();
    close(mix.weights()[0], pa / (pa + pb));
    close(log_evidence.exp(), pa + pb);
    let (m, v) = a.count_moments(10)?;
    close(m, 4.);
    close(v, 6.);
    let (m, v) = GammaPoisson::new(4., 2.)?.count_moments(2.)?;
    close(m, 4.);
    close(v, 8.);
    Ok(())
}

#[test]
fn singular_projection_and_invalid_covariance() -> Result<()> {
    let x = Gaussian::new(vec![0.], vec![1.])?;
    let a = Affine {
        a: vec![1., 1.],
        b: vec![0., 0.],
        q: vec![0.; 4],
    };
    assert_eq!(a.transfer(&x)?.prior.covariance(), &[1.; 4]);
    let b = Affine {
        q: vec![1., 2., 2., 1.],
        ..a
    };
    assert_eq!(b.transfer(&x).unwrap_err(), Error::Covariance);
    assert!(Project(vec![0.]).transfer(&x).is_err());
    assert!(NormalInverseWishart::new(vec![0., 0.], 1., 3., vec![1., 0., 0., 1e-14]).is_ok());
    Ok(())
}
