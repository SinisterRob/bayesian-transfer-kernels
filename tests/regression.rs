use bayesian_transfer_kernels::{
    adaptive::{DiscountPrior, Quadrature, normalized_power_prior},
    exchange::{Atom, Coordinates, Fit, History as Replay, Law, Observation},
    prelude::*,
    regression::*,
};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-11 * (1. + b.abs()), "{a} vs {b}");
}
fn same(a: &Gaussian, b: &Gaussian) {
    assert_eq!(a.mean().len(), b.mean().len());
    for (&x, &y) in a
        .mean()
        .iter()
        .chain(a.covariance())
        .zip(b.mean().iter().chain(b.covariance()))
    {
        close(x, y);
    }
}
fn data() -> Result<Vec<RegressionRow>> {
    [(-2., -2., 0.5), (0., 1., 1.), (1., 2., 2.), (3., 7., 4.)]
        .into_iter()
        .map(|(x, y, v)| RegressionRow::new(vec![1., x], y, v))
        .collect()
}
fn stats(d: usize, rows: &[RegressionRow]) -> Result<RegressionStats> {
    let mut s = RegressionStats::new(d)?;
    for row in rows {
        s.push(row)?;
    }
    Ok(s)
}
#[test]
fn all_partitions_match_dense_reference_and_predictive_scores() -> Result<()> {
    let prior = Gaussian::new(vec![1., -1.], vec![3., 1., 1., 2.])?;
    let unknown = NormalInverseGammaRegression::new(prior.clone(), 2., 3.)?;
    let rows = data()?;
    // Independent 50-digit dense reference using (P^-1 + X' D^-1 X)^-1
    // for coefficients and D + X P X' for evidence.
    let expected = Gaussian::new(
        vec![1.13671875, 1.48046875],
        vec![227. / 768., 59. / 768., 59. / 768., 83. / 768.],
    )?;
    same(&prior.batch(&rows)?, &expected);
    let fixed_z = prior.log_marginal_likelihood(&rows)?;
    let unknown_z = unknown.log_marginal_likelihood(&rows)?;
    close(fixed_z, -9.167570874392527);
    close(unknown_z, -9.580095261578627);
    for mask in 0..16 {
        let mut parts = [RegressionStats::new(2)?, RegressionStats::new(2)?];
        for (i, r) in rows.iter().enumerate() {
            parts[(mask >> i) & 1usize].push(r)?;
        }
        let s = parts[0].merge(&parts[1])?;
        assert_eq!(s.rows(), 4);
        let fit = s.fit(&prior)?;
        same(&fit.posterior, &expected);
        close(fit.log_evidence, fixed_z);
        let t = s.fit_unknown(&unknown)?;
        same(t.posterior.unit_law(), &expected);
        close(t.posterior.shape(), 4.);
        close(t.posterior.scale(), 3. + 4.33984375 / 2.);
        close(t.log_evidence, unknown_z);
    }
    Ok(())
}

#[test]
fn intercept_only_reduces_to_scalar_for_full_and_fractional_data() -> Result<()> {
    let mut model = NormalInverseGammaRegression::new(Gaussian::new(vec![1.], vec![0.5])?, 3., 4.)?;
    let mut scalar = NormalInverseGamma::new(1., 2., 3., 4.)?;
    for (w, y) in [(0., 9.), (0.25, 3.), (0.5, -4.), (1., 5.)] {
        let row = RegressionRow::new(vec![1.], y, 1.)?;
        close(model.log_predictive(&row)?, scalar.log_predictive(&y)?);
        model = model.weighted(&row, w)?;
        scalar = scalar.weighted(&y, w)?;
        let t = model.predict_linear(&[1.], 1.)?;
        close(t.location(), scalar.mean());
        close(t.df(), scalar.future()?.df());
        close(t.scale(), scalar.future()?.scale());
    }
    Ok(())
}

#[test]
fn empty_short_and_collinear_designs_preserve_prior_uncertainty() -> Result<()> {
    let base = Gaussian::ridge(3, 2.)?;
    let mut s = RegressionStats::new(3)?;
    assert_eq!(s.fit(&base)?.posterior, base);
    close(s.fit(&base)?.log_evidence, 0.);
    let row = RegressionRow::new(vec![1., 1., 0.], 2., 1.)?;
    for i in 1..=6 {
        s.push(&row)?;
        let fit = s.fit(&base)?;
        same(&fit.posterior, &base.batch(&vec![row.clone(); i])?);
        close(
            fit.posterior.predict_linear(&[1., -1., 0.], 1.)?.variance(),
            5.,
        );
        close(
            fit.log_evidence,
            base.log_marginal_likelihood(&vec![row.clone(); i])?,
        );
    }
    let zero = RegressionRow::new(vec![0.; 3], 1., 2.)?;
    let fit = stats(3, &[zero])?.fit(&base)?;
    same(&fit.posterior, &base);
    close(fit.log_evidence, Normal::new(0., 2.)?.log_density(1.)?);
    Ok(())
}

#[test]
fn normalized_discount_reweights_coefficient_laws() -> Result<()> {
    let rows = data()?;
    let p = Gaussian::ridge(2, 1.)?;
    let beta = DiscountPrior::beta(1., 1.)?;
    let q = Quadrature::default();
    let before = normalized_power_prior(&p, &rows[..2], &[], beta, q)?;
    let after = normalized_power_prior(&p, &rows[..2], &rows[2..3], beta, q)?;
    close(before.mixture.log_predictive(&rows[2])?, after.log_evidence);
    close(
        before.mixture.update(&rows[2])?.log_predictive(&rows[3])?,
        after.mixture.log_predictive(&rows[3])?,
    );
    Ok(())
}

#[test]
fn coefficient_transfer_keeps_input_and_checks_feature_order() -> Result<()> {
    let coords = Coordinates {
        latent: "response".into(),
        unit: "m".into(),
        axes: vec!["constant".into(), "x".into()],
    };
    let history = Replay {
        baseline_id: "ridge".into(),
        baseline: Law::Vector(Gaussian::ridge(2, 1.)?),
        assumptions: vec!["independent".into()],
        atoms: vec![Atom::new(
            "a",
            Observation::Linear(RegressionRow::new(vec![0., 1.], 2., 1.)?),
        )],
    };
    let input = Fit::replay(coords.clone(), history)?;
    let encoded = input.encode()?;
    let input = Fit::decode(&encoded, &coords)?;
    assert_eq!(input.encode()?, encoded);
    let mut axes = coords.axes.clone();
    axes.push("z".into());
    let mut map = CoefficientMap {
        source: coords.clone(),
        target: Coordinates {
            axes,
            unit: "cm".into(),
            ..coords
        },
        affine: Affine {
            a: vec![100., 0., 0., 100., 0., 0.],
            b: vec![10., 0., 0.],
            q: vec![0., 0., 0., 0., 0., 0., 0., 0., 4.],
        },
        assumption: "same x, shift origin and assign independent z slope".into(),
    };
    let output = map.apply(&input)?;
    let Law::Vector(p) = output.prior.law() else {
        unreachable!()
    };
    same(
        p,
        &Gaussian::new(
            vec![10., 100., 0.],
            vec![10000., 0., 0., 0., 5000., 0., 0., 0., 4.],
        )?,
    );
    assert_eq!(output.input.history()?.atoms[0].id, "a");
    assert_eq!(output.prior.history().unwrap_err(), Error::MissingEvidence);
    map.source.axes.swap(0, 1);
    assert_eq!(map.apply(&input).unwrap_err(), Error::Incompatible);
    Ok(())
}

#[test]
fn invalid_rows_do_not_modify_summary() -> Result<()> {
    let mut s = RegressionStats::new(2)?;
    let prior = Gaussian::ridge(2, 1.)?;
    let rows = data()?;
    s.push(&rows[0])?;
    assert!(s.push(&RegressionRow::new(vec![2.], 1., 1.)?).is_err());
    assert!(
        s.push(&RegressionRow::new(vec![1., f64::MAX], 1., 1e-100)?)
            .is_err()
    );
    assert_eq!(s.rows(), 1);
    same(&s.fit(&prior)?.posterior, &prior.update(&rows[0])?);
    assert!(s.merge(&RegressionStats::new(3)?).is_err());
    assert!(RegressionRow::new(vec![1.], 1., 0.).is_err());
    assert!(RegressionRow::new(vec![f64::NAN], 1., 1.).is_err());
    assert!(matches!(
        RegressionStats::new(usize::MAX),
        Err(Error::Limit)
    ));
    assert!(prior.predict_linear(&[1.], 1.).is_err());
    Ok(())
}
