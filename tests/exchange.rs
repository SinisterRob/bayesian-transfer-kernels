use bayesian_transfer_kernels::{
    exchange::{Atom, Coordinates, Dependence, Fit, History, Law, Observation, pool},
    prelude::*,
};
const PULSE: &[u8] = include_bytes!("fixtures/pulse.btkf");
const REASON: &str = "disjoint windows, independent given the common parameter";
const ASSUME: Dependence<'static> = Dependence::DisjointIndependent(REASON);
fn coords() -> Coordinates {
    Coordinates::scalar("pulse", "hour")
}
fn axes(names: &[&str]) -> Coordinates {
    Coordinates {
        latent: "vector".into(),
        unit: "1".into(),
        axes: names.iter().map(|x| (*x).into()).collect(),
    }
}
fn history(baseline: Law, atoms: Vec<Atom>) -> History {
    History {
        baseline_id: "prior-A".into(),
        baseline,
        assumptions: vec![REASON.into()],
        atoms,
    }
}
fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-11 * (1. + a.abs()), "{a} != {b}")
}
fn rate(a: f64, b: f64) -> Law {
    Law::CountRate(GammaPoisson::new(a, b).unwrap())
}
fn beta(a: f64, b: f64) -> Law {
    Law::Beta(BetaBinomial::new(a, b).unwrap())
}
fn binary(id: &str, k: u64) -> Atom {
    Atom::new(
        id,
        Observation::Binary(Trials {
            successes: k,
            total: 10,
        }),
    )
}
fn roundtrip(f: &Fit) -> Result<()> {
    let b = f.encode()?;
    let decoded = Fit::decode(&b, f.coordinates())?;
    assert_eq!(decoded.law(), f.law());
    assert_eq!(decoded.encode()?, b);
    Ok(())
}
#[test]
fn external_rate_replay_and_removal() -> Result<()> {
    let c = coords();
    let f = Fit::decode(PULSE, &c)?;
    assert_eq!(f.encode()?, PULSE);
    assert_eq!(f.law(), &rate(10., 7.));
    let waits = vec![
        Atom::new("b", Observation::Wait(0.25)),
        Atom::new("c", Observation::Wait(0.75)),
        Atom::new("d", Observation::Wait(1.)),
    ];
    let wait_fit = Fit::replay(
        c.clone(),
        history(Law::WaitRate(GammaExponential::new(2., 3.)?), waits.clone()),
    )?;
    let both = f.extend(&c, waits, ASSUME)?;
    assert_eq!(both.law(), &rate(13., 9.));
    let reversed = pool(&[(&wait_fit, 1.), (&f, 1.)], ASSUME)?;
    assert_eq!(
        reversed.law(),
        &Law::WaitRate(GammaExponential::new(13., 9.)?)
    );
    close(reversed.log_evidence()?, both.log_evidence()?);
    assert_eq!(both.without("window-A")?.law(), &rate(5., 5.));
    let Law::CountRate(p) = both.law() else {
        unreachable!()
    };
    let (m, v) = p.count_moments(2.)?;
    close(m, 26. / 9.);
    close(v, 286. / 81.);
    close(
        1. - SharedRate.transfer(p)?.prior.waiting_cdf(2.)?,
        (9_f64 / 11.).powi(13),
    );
    let minutes = both.rescale_time("minute", 60.)?;
    assert_eq!(minutes.law(), &rate(13., 540.));
    close(
        minutes.log_evidence()?,
        both.log_evidence()? - 3. * 60_f64.ln(),
    );
    assert_eq!(minutes.rescale_time("hour", 1. / 60.)?.law(), both.law());
    assert_eq!(
        pool(&[(&minutes, 1.), (&both, 1.)], ASSUME).unwrap_err(),
        Error::Incompatible
    );
    assert_eq!(
        both.extend(
            &c,
            vec![Atom::new("window-A", Observation::Wait(1.))],
            ASSUME
        )
        .unwrap_err(),
        Error::Overlap
    );
    roundtrip(&minutes)
}
#[test]
fn baseline_discount_and_unknown_dependence() -> Result<()> {
    let c = Coordinates::scalar("switch", "1");
    let fit = |id, k| Fit::replay(c.clone(), history(beta(2., 2.), vec![binary(id, k)]));
    let a = fit("A", 8)?;
    let b = fit("B", 3)?;
    assert_eq!(a.law(), &beta(10., 4.));
    assert_eq!(b.law(), &beta(5., 9.));
    for (w, expected) in [
        (0., beta(5., 9.)),
        (0.5, beta(9., 10.)),
        (1., beta(13., 11.)),
    ] {
        let pooled = pool(&[(&a, w), (&b, 1.)], ASSUME)?;
        assert_eq!(pooled.law(), &expected);
        assert_eq!(pooled.history()?.assumptions[0], REASON);
        if w == 0.5 {
            assert!(pooled.log_evidence().is_err())
        }
        roundtrip(&pooled)?;
    }
    assert_eq!(
        pool(&[(&a, 1.), (&b, 1.)], Dependence::Unknown).unwrap_err(),
        Error::Undeclared
    );
    let copy = Fit::decode(&a.encode()?, &c)?;
    assert_eq!(
        pool(&[(&copy, 1.), (&a, 0.1)], ASSUME).unwrap_err(),
        Error::Overlap
    );
    let only = Fit::external(c.clone(), a.law().clone())?;
    assert_eq!(
        pool(&[(&only, 0.5)], ASSUME).unwrap_err(),
        Error::MissingEvidence
    );
    assert_eq!(pool(&[(&only, 0.), (&b, 1.)], ASSUME)?.law(), b.law());
    let other = Fit::replay(c.clone(), history(beta(1., 2.), vec![binary("C", 7)]))?;
    assert_eq!(
        pool(&[(&a, 1.), (&other, 1.)], ASSUME).unwrap_err(),
        Error::Incompatible
    );
    let mut h = b.history()?.clone();
    h.baseline_id = "other".into();
    let mismatch = Fit::replay(c, h)?;
    assert_eq!(
        pool(&[(&a, 1.), (&mismatch, 1.)], ASSUME).unwrap_err(),
        Error::Incompatible
    );
    Ok(())
}
#[test]
fn all_laws_and_designs() -> Result<()> {
    let s = Coordinates::scalar("value", "1");
    let v = axes(&["h", "v"]);
    let mat = vec![2., 1., 1., 3.];
    let models = [
        (
            &s,
            Law::Normal(Normal::new(0., 1.)?),
            Observation::Estimate(Normal::new(5., 2.)?),
        ),
        (&s, beta(2., 2.), binary("a", 5).observation),
        (
            &s,
            rate(2., 3.),
            Observation::Events(Count {
                events: 1,
                exposure: 3.,
            }),
        ),
        (
            &s,
            Law::WaitRate(GammaExponential::new(1., 3.)?),
            Observation::Wait(0.75),
        ),
        (
            &s,
            Law::LocationScale(NormalInverseGamma::new(2., 1., 4., 5.)?),
            Observation::Scalar(2.2),
        ),
        (
            &v,
            Law::Categories(DirichletMultinomial::new(vec![1., 2.])?),
            Observation::Histogram(vec![3, 2]),
        ),
        (
            &v,
            Law::VectorScale(NormalInverseWishart::new(
                vec![1., 0.],
                2.,
                4.,
                mat.clone(),
            )?),
            Observation::Vector(vec![2., -1.]),
        ),
    ];
    for (c, law, y) in models {
        let a = Atom::new("a", y.clone());
        let b = Atom::new("b", y.clone());
        let single = Fit::replay(c.clone(), history(law.clone(), vec![a.clone()]))?;
        let batch = Fit::replay(c.clone(), history(law.clone(), vec![a, b.clone()]))?;
        let stream = single.extend(c, vec![b], ASSUME)?;
        assert_eq!(stream.law(), batch.law());
        close(
            batch.log_evidence()?,
            law.log_predictive(&y)? + single.law().log_predictive(&y)?,
        );
        roundtrip(&batch)?;
        roundtrip(&Fit::external(c.clone(), law)?)?;
    }
    roundtrip(&Fit::external(
        s,
        Law::Student(StudentT::new(0., 1., 0.5)?),
    )?)?;
    let g = Fit::external(v, Law::Vector(Gaussian::new(vec![0., 1.], mat)?))?;
    roundtrip(&g)?;
    assert_eq!(
        Fit::decode(&g.encode()?, &axes(&["v", "h"])).unwrap_err(),
        Error::Incompatible
    );
    Ok(())
}
#[test]
fn evidence_keeps_observation_measure() -> Result<()> {
    let c = Coordinates::scalar("switch", "1");
    let prior = beta(1., 1.);
    let singles = (0..2)
        .map(|k| {
            Atom::new(
                &k.to_string(),
                Observation::Binary(Trials {
                    successes: k,
                    total: 1,
                }),
            )
        })
        .collect();
    let pair = vec![Atom::new(
        "both",
        Observation::Binary(Trials {
            successes: 1,
            total: 2,
        }),
    )];
    let a = Fit::replay(c.clone(), history(prior.clone(), singles))?;
    let b = Fit::replay(c, history(prior, pair))?;
    assert_eq!(a.law(), b.law());
    close(b.log_evidence()? - a.log_evidence()?, 2_f64.ln());
    Ok(())
}
#[test]
fn reject_malformed_and_inconsistent_imports() {
    let decode = |s: &[u8]| Fit::decode(s, &coords()).unwrap_err();
    for i in 0..PULSE.len() {
        decode(&PULSE[..i]);
    }
    let mut b = PULSE.to_vec();
    b.push(0);
    assert_eq!(decode(&b), Error::Record);
    let mut b = PULSE.to_vec();
    b[4] = 2;
    assert_eq!(decode(&b), Error::Record);
    let mut b = PULSE.to_vec();
    b[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(decode(&b), Error::Limit);
    let mut b = PULSE.to_vec();
    let end = b.len();
    b[end - 8..].copy_from_slice(&f64::NAN.to_le_bytes());
    assert_eq!(decode(&b), Error::Numerical);
    b[end - 8..].copy_from_slice(&5_f64.to_le_bytes());
    assert_eq!(decode(&b), Error::ReplayMismatch);
    let mut b = PULSE.to_vec();
    let i = b.windows(4).position(|w| w == b"rate").unwrap();
    b[i..i + 4].copy_from_slice(b"scal");
    assert_eq!(decode(&b), Error::Record);
    assert_eq!(decode(&vec![0; 4 * 1024 * 1024 + 1]), Error::Limit);
}
#[test]
fn coarse_evidence_changes_only_root() -> Result<()> {
    let p = DirichletMultinomial::new(vec![2., 3., 5.])?;
    let tree = DirichletTree::split(p.clone(), Group(vec![true, false, true]))?;
    assert_eq!(tree.event_mass(), BetaBinomial::new(7., 3.)?);
    assert_eq!(tree.flatten()?, p);
    let (m, c) = tree.moments()?;
    for (x, y) in m.into_iter().zip(p.mean()) {
        close(x, y)
    }
    for (x, y) in c.into_iter().zip(p.covariance()) {
        close(x, y)
    }
    let y = vec![1, 2, 3];
    close(tree.log_evidence(&y)?, p.log_evidence(&y)?);
    assert_eq!(tree.update(&y)?.flatten()?, p.update(&y)?);
    let changed = tree.observe_event(Trials {
        successes: 1,
        total: 1,
    })?;
    assert_eq!(changed.flatten(), Err(Error::Incompatible));
    let (m, c) = changed.moments()?;
    close(m[0], 8. / 11. * 2. / 7.);
    close(m[2], 8. / 11. * 5. / 7.);
    close(
        c[2] + m[0] * m[2],
        8. * 9. / (11. * 12.) * 2. * 5. / (7. * 8.),
    );
    let mut total = 0.;
    for a in 0..=5 {
        for b in 0..=5 - a {
            total += changed.log_evidence(&vec![a, b, 5 - a - b])?.exp()
        }
    }
    close(total, 1.);
    Ok(())
}

#[test]
fn fixed_prior_risk_matches_integration_and_thresholds() -> Result<()> {
    let weak = GaussianRisk::new(100., 1., 1)?;
    for (v, expected) in [(0.25, 1.09058088), (1., 1.63326327)] {
        let direct = GaussianRisk::new(v, 1., 1)?;
        let crossing = direct.crossing(weak)?.unwrap();
        assert!((crossing - expected).abs() < 1e-8);
        close(direct.loss(crossing)?, weak.loss(crossing)?);
        assert!(direct.loss(crossing - 0.01)? < weak.loss(crossing - 0.01)?);
        assert!(direct.loss(crossing + 0.01)? > weak.loss(crossing + 0.01)?);
    }
    // Equal mass on +/- one standard deviation integrates any quadratic exactly.
    for n in [0, 1, 4, 16, 64] {
        for noise in [0.25_f64, 1., 2.] {
            let mut actual = 0.;
            for x in [-1., 1.] {
                let prior = Normal::new(0., 0.5)?;
                let p = if n == 0 {
                    prior
                } else {
                    let v = noise / f64::from(n);
                    prior.update(&Normal::new(2. + x * v.sqrt(), v)?)?
                };
                for y in [-1., 1.] {
                    actual -=
                        0.25 * p.log_predictive(&Normal::new(2. + y * noise.sqrt(), noise)?)?;
                }
            }
            close(GaussianRisk::new(0.5, noise, n)?.loss(2.)?, actual);
        }
    }
    assert!(weak.crossing(GaussianRisk::new(100., 1., 4)?).is_err());
    assert_eq!(weak.crossing(weak)?, None);
    Ok(())
}

proptest::proptest! {
    #[test]
    fn pooling_matches_unpartitioned_history(
        values in proptest::collection::vec(0u64..=10, 1..40),
        width in 1usize..9
    ){
        let c=Coordinates::scalar("switch","1");
        let all:Vec<_>=values.into_iter().enumerate().map(|(i,k)|binary(&i.to_string(),k)).collect();
        let fit=|rows|Fit::replay(c.clone(),history(beta(2.,2.),rows)).unwrap();
        let parts:Vec<_>=all.chunks(width).map(|part|fit(part.to_vec())).collect();
        let inputs:Vec<_>=parts.iter().map(|f|(f,1.)).collect();
        let merged=pool(&inputs,ASSUME).unwrap();
        let one=fit(all);
        assert_eq!(merged.law(),one.law());
        close(merged.log_evidence().unwrap(),one.log_evidence().unwrap());
    }
}

#[test]
fn censoring_contributes_only_elapsed_time() -> Result<()> {
    let c = coords();
    let fit = Fit::decode(PULSE, &c)?;
    let row = Atom::new("next", Observation::Censored(0.5));
    assert_eq!(
        fit.extend(&c, vec![row.clone()], Dependence::Overlapping)
            .unwrap_err(),
        Error::Overlap
    );
    let post = fit.extend(&c, vec![row], ASSUME)?;
    assert_eq!(post.law(), &rate(10., 7.5));
    close(
        post.log_evidence()? - fit.log_evidence()?,
        10. * (7_f64 / 7.5).ln(),
    );
    close(
        post.rescale_time("minute", 60.)?.log_evidence()?,
        post.log_evidence()?,
    );
    close(
        GammaExponential::new(1., 1.)?.log_survival(500_f64.exp())?,
        -500.,
    );
    roundtrip(&post)
}

#[test]
fn learned_discount_respects_partition_identity_and_units() -> Result<()> {
    use bayesian_transfer_kernels::adaptive::{DiscountPrior, Quadrature};
    let source = Fit::decode(PULSE, &coords())?;
    let wait = |id: &str| {
        Fit::replay(
            coords(),
            history(
                Law::WaitRate(GammaExponential::new(2., 3.)?),
                vec![Atom::new(id, Observation::Wait(0.5))],
            ),
        )
    };
    let target = wait("later")?;
    let learn = |s: &Fit, t: &Fit, d| {
        s.learn_discount(t, d, DiscountPrior::beta(2., 3.)?, Quadrature::default())
    };
    let fit = learn(&source, &target, ASSUME)?;
    assert_eq!(fit.assumption, REASON);
    for (law, &a) in fit
        .posterior
        .mixture
        .components()
        .iter()
        .zip(&fit.posterior.values)
    {
        let Law::CountRate(x) = law else {
            unreachable!()
        };
        close(x.shape(), 3. + 8. * a);
        close(x.rate(), 3.5 + 4. * a);
    }
    let minutes = learn(
        &source.rescale_time("minute", 60.)?,
        &target.rescale_time("minute", 60.)?,
        ASSUME,
    )?;
    close(fit.posterior.mean, minutes.posterior.mean);
    close(
        fit.posterior.log_evidence,
        minutes.posterior.log_evidence + 60_f64.ln(),
    );
    assert_eq!(
        learn(&source, &target, Dependence::Unknown).unwrap_err(),
        Error::Undeclared
    );
    assert_eq!(
        learn(&source, &wait("window-A")?, ASSUME).unwrap_err(),
        Error::Overlap
    );
    let law = Fit::external(coords(), source.law().clone())?;
    assert_eq!(
        learn(&law, &target, ASSUME).unwrap_err(),
        Error::MissingEvidence
    );
    let powered = pool(&[(&source, 0.5)], ASSUME)?;
    assert_eq!(
        learn(&powered, &target, ASSUME).unwrap_err(),
        Error::Invalid("powered history")
    );
    Ok(())
}
