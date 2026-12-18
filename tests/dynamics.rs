use bayesian_transfer_kernels::{dynamics::*, prelude::*, regression::RegressionRow};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-11 * (1. + b.abs()), "{a} vs {b}");
}
fn same(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (&x, &y) in a.iter().zip(b) {
        close(x, y);
    }
}
fn scalar(a: f64, b: f64, q: f64) -> Affine {
    Affine {
        a: vec![a],
        b: vec![b],
        q: vec![q],
    }
}
fn row(y: f64) -> Result<Option<RegressionRow>> {
    Ok(Some(RegressionRow::new(vec![1.], y, 1.)?))
}

#[test]
fn rectangular_transition_matches_dense_joint_conditioning() -> Result<()> {
    let prior = Gaussian::new(vec![0., 1.], vec![3., 1., 1., 1.])?;
    let f = Affine {
        a: vec![1., 2., 0., 1.],
        b: vec![1., -1.],
        q: vec![2., 1., 1., 2.],
    };
    let h = Affine {
        a: vec![1., 1., -1., 2.],
        b: vec![1., -1.],
        q: vec![3., 1., 1., 2.],
    };
    let g = Affine {
        a: vec![1., -1.],
        b: vec![2.],
        q: vec![1.],
    };
    let mut trace = FilterTrace::new(prior)?;
    trace.push(
        &f,
        Some(Measurement {
            model: &h,
            values: &[2., 1.],
        }),
    )?;
    trace.push(
        &g,
        Some(Measurement {
            model: &scalar(2., 1., 1.),
            values: &[4.],
        }),
    )?;
    // mpmath, 55 digits. Condition the full 5-coordinate trajectory on all
    // three observations using one dense Schur complement, without filtering.
    close(trace.filter().log_evidence(), -7.779463767521788);
    let sm = trace.smooth()?;
    same(
        sm.states[0].mean(),
        &[-1.5808726311150286, 0.39136183340678713],
    );
    same(
        sm.states[1].mean(),
        &[0.07933010136624064, 0.6046716615249008],
    );
    same(sm.states[2].mean(), &[1.494931687968268]);
    same(
        sm.states[0].covariance(),
        &[
            1.0171881886293521,
            -0.07227853680035258,
            -0.07227853680035258,
            0.3552225650066108,
        ],
    );
    same(
        sm.states[1].covariance(),
        &[
            0.8527985896870868,
            0.500220361392684,
            0.500220361392684,
            0.5905685323931247,
        ],
    );
    same(sm.states[2].covariance(), &[0.21771705597179374]);
    same(
        &sm.adjacent[0],
        &[
            0.255619215513442,
            0.059497576024680476,
            0.20713970912296166,
            0.13442044953724108,
        ],
    );
    same(
        &sm.adjacent[1],
        &[0.07051564565888056, -0.018069634200088145],
    );
    assert_eq!(&sm.states[2], trace.filter().state());
    Ok(())
}
#[test]
fn missing_measurements_predict_and_future_changes_only_smoothing() -> Result<()> {
    let model = DynamicLinearModel::local_level(Normal::new(0., 1.)?, 1.)?;
    let trace = model.filter(&[row(3.)?, None, row(1.)?])?;
    let other = model.filter(&[row(3.)?, None, row(9.)?])?;
    let first = trace.steps()[0].innovation.as_ref().unwrap();
    close(first.forecast.covariance()[0], 3.);
    close(first.square, 3.);
    close(first.residual[0], 3.);
    close(first.log_evidence, Normal::new(0., 3.)?.log_density(3.)?);
    let gap = &trace.steps()[1];
    assert!(gap.innovation.is_none());
    close(gap.predicted.mean()[0], 2.);
    close(gap.predicted.covariance()[0], 5. / 3.);
    assert_eq!(gap.filtered, other.steps()[1].filtered);
    assert_ne!(trace.smooth()?.states[2], other.smooth()?.states[2]);
    close(
        trace.filter().log_evidence(),
        first.log_evidence + Normal::new(2., 11. / 3.)?.log_density(1.)?,
    );
    Ok(())
}
#[test]
fn zero_drift_recovers_static_regression() -> Result<()> {
    let base = Gaussian::ridge(2, 3.)?;
    let rows = [(-1., -1.), (1., 3.), (0., 1.), (3., 6.)]
        .map(|(x, y)| RegressionRow::new(vec![1., x], y, 0.5).unwrap());
    let expected = base.batch(&rows)?;
    let model = DynamicLinearModel::random_walk(base.clone(), vec![0.; 4])?;
    let t = model.filter(&rows.clone().map(Some))?;
    close(
        t.filter().log_evidence(),
        base.log_marginal_likelihood(&rows)?,
    );
    let s = t.smooth()?;
    for state in s.states {
        same(state.mean(), expected.mean());
        same(state.covariance(), expected.covariance());
    }
    for cross in s.adjacent {
        same(&cross, expected.covariance());
    }
    Ok(())
}
#[test]
fn trend_forecast_and_empty_trace() -> Result<()> {
    let g = Gaussian::new(vec![2., 1.], vec![1., 0., 0., 1.])?;
    let model = DynamicLinearModel::local_trend(g.clone(), 0.5, 0.25)?;
    let empty = model.filter(&[])?;
    assert_eq!(empty.smooth()?.states, vec![g]);
    let predicted = empty.filter().predict(model.transition())?;
    same(predicted.mean(), &[3., 1.]);
    same(predicted.covariance(), &[2.5, 1., 1., 1.25]);
    assert_eq!(empty.filter().log_evidence(), 0.);
    Ok(())
}
#[test]
fn errors_are_atomic_and_singular_backward_laws_are_rejected() -> Result<()> {
    let mut trace = FilterTrace::new(Gaussian::ridge(1, 1.)?)?;
    let id = scalar(1., 0., 0.);
    trace.push(
        &id,
        Some(Measurement {
            model: &id,
            values: &[2.],
        }),
    )?;
    let saved = trace.filter().clone();
    assert!(matches!(
        trace.push(
            &id,
            Some(Measurement {
                model: &id,
                values: &[2.]
            })
        ),
        Err(Error::Covariance)
    ));
    assert!(
        trace
            .push(
                &id,
                Some(Measurement {
                    model: &id,
                    values: &[f64::NAN]
                })
            )
            .is_err()
    );
    assert!(trace.push(&scalar(1., 0., -1.), None).is_err());
    assert_eq!(trace.steps().len(), 1);
    assert_eq!(saved.state(), trace.filter().state());
    assert_eq!(saved.log_evidence(), trace.filter().log_evidence());
    trace.push(&id, None)?;
    assert!(matches!(trace.smooth(), Err(Error::Covariance)));
    assert_eq!(trace.filter().state(), saved.state());
    Ok(())
}
