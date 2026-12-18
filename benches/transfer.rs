use bayesian_transfer_kernels::multifidelity::{
    Autoregressive, Fidelity, Pair, Pilot, Rbf, Run, Site,
};
use bayesian_transfer_kernels::prelude::*;
use criterion::{Criterion, criterion_group, criterion_main};
use std::hint::black_box;
fn benches(c: &mut Criterion) {
    let a = Normal::new(100., 125.).unwrap();
    let x = Normal::new(140., 400.).unwrap();
    c.bench_function("gaussian_update", |b| {
        b.iter(|| black_box(a).update(black_box(&x)).unwrap())
    });
    let m = Mixture::robust(a, x, 0.8).unwrap();
    c.bench_function("robust_update", |b| {
        b.iter(|| m.update(black_box(&x)).unwrap())
    });
    let counts = GammaPoisson::new(2., 3.).unwrap();
    c.bench_function("rate_bridge", |b| {
        b.iter(|| {
            SharedRate
                .transfer(black_box(&counts))
                .unwrap()
                .prior
                .update(&2.)
                .unwrap()
        })
    });
}

fn multifidelity(c: &mut Criterion) {
    let locations: Vec<_> = (0..48).map(|i| [f64::from(i) / 48.]).collect();
    let runs: Vec<_> = locations
        .iter()
        .enumerate()
        .map(|(i, x)| Run {
            site: Site {
                x,
                fidelity: if i % 4 == 0 {
                    Fidelity::High
                } else {
                    Fidelity::Low
                },
            },
            value: (6. * x[0]).sin(),
            noise: 0.001,
        })
        .collect();
    let model = Autoregressive {
        low: Rbf::new(1., 0.2).unwrap(),
        discrepancy: Rbf::new(0.25, 0.3).unwrap(),
        rho: 1.2,
        offset: 0.,
    };
    c.bench_function("cokriging_condition_48", |b| {
        b.iter(|| model.condition(black_box(&runs)).unwrap())
    });
    let fit = model.condition(&runs).unwrap();
    let query = Site {
        x: &[0.321],
        fidelity: Fidelity::High,
    };
    c.bench_function("cokriging_predict_48", |b| {
        b.iter(|| fit.predict(black_box(query)).unwrap())
    });
    let pairs: Vec<_> = (0..1024)
        .map(|i| {
            let low = f64::from(i) / 1024.;
            Pair {
                low,
                high: low.powi(2),
            }
        })
        .collect();
    c.bench_function("control_fit_1024", |b| {
        b.iter(|| Pilot::fit(black_box(&pairs)).unwrap())
    });
}

fn borrowing(c: &mut Criterion) {
    use bayesian_transfer_kernels::adaptive::*;
    let base = Normal::new(0., 100.).unwrap();
    let tasks = [-0.5, 0.75, -0.25, 0.].map(|v| Normal::new(v, 0.25).unwrap());
    let prior = DiscountPrior::beta(1., 1.).unwrap();
    let prefix = [2.25, 1.5, 2.75, 1.75].map(|v| Normal::new(v, 1.).unwrap());
    let policy = Quadrature::default();
    c.bench_function("normalized_power_4x4", |b| {
        b.iter(|| {
            normalized_power_prior(&base, black_box(&tasks), black_box(&prefix), prior, policy)
                .unwrap()
        })
    });
    c.bench_function("random_effects_4", |b| {
        b.iter(|| {
            random_effects(
                base,
                black_box(&tasks),
                Heterogeneity::HalfNormal(1.),
                policy,
            )
            .unwrap()
        })
    });
    let joint = Gaussian::new(vec![0., 0.], vec![1., 0.5, 0.5, 1.]).unwrap();
    c.bench_function("condition_linear_2x1", |b| {
        b.iter(|| {
            joint
                .condition_linear(black_box(&[1., 1.]), &[1.], black_box(&[4.]))
                .unwrap()
        })
    });
}

fn regression(c: &mut Criterion) {
    use bayesian_transfer_kernels::{
        exchange::{Coordinates, Dependence, Fit},
        fusion::*,
        regression::*,
    };
    let rows = [(-2., -2., 0.5), (0., 1., 1.), (1., 2., 2.), (3., 7., 4.)]
        .map(|(x, y, v)| RegressionRow::new(vec![1., x], y, v).unwrap());
    let prior = Gaussian::ridge(2, 1.).unwrap();
    c.bench_function("regression_4x2", |b| {
        b.iter(|| {
            let mut stats = RegressionStats::new(2).unwrap();
            for r in black_box(&rows) {
                stats.push(r).unwrap();
            }
            stats.fit(&prior).unwrap()
        })
    });
    let axes = Coordinates {
        latent: "response".into(),
        unit: "unit".into(),
        axes: vec!["x".into(), "y".into()],
    };
    let a = Fit::decode(include_bytes!("../tests/fixtures/linear-a.btkf"), &axes).unwrap();
    let b = Fit::decode(include_bytes!("../tests/fixtures/linear-b.btkf"), &axes).unwrap();
    let independent = Dependence::DisjointIndependent("disjoint independent runs");
    c.bench_function("fusion_2x2", |bench| {
        bench.iter(|| fuse(black_box(&[&a, &b]), independent).unwrap())
    });
    let x = Gaussian::ridge(1, 4.).unwrap();
    let y = Gaussian::ridge(1, 9.).unwrap();
    let map = Affine {
        a: vec![1., 1.],
        b: vec![0.],
        q: vec![0.],
    };
    c.bench_function("sensitivity_3", |b| {
        b.iter(|| sensitivity_grid(&x, &y, black_box(&[&[-6.], &[0.], &[6.]]), &map).unwrap())
    });
}
criterion_group!(kernels, benches, multifidelity, borrowing, regression);
criterion_main!(kernels);
