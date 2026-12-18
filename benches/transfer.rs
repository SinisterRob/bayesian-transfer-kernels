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
criterion_group!(kernels, benches);
criterion_main!(kernels);
