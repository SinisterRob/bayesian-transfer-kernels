<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SinisterRob/bayesian-transfer-kernels/main/assets/banner.svg" />
  <img src="https://raw.githubusercontent.com/SinisterRob/bayesian-transfer-kernels/main/assets/banner-light.svg" alt="Bayesian transfer kernels" width="100%" />
</picture>

# bayesian-transfer-kernels — Bayesian transfer learning in Rust

## Purpose

How much of a fitted model should carry over to a new problem? `bayesian-transfer-kernels` turns a source posterior into a target prior, updates it with new observations, and measures whether transfer improved prediction.

The crate implements seven conjugate families, exact mappings between compatible parameter spaces, fixed power priors, robust mixtures and empirical Bayes estimates. Everything runs in safe Rust with **zero runtime or build dependencies**. Bring a posterior from another system or fit it here.

[Mathematical guide](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/THEORY.md) · [Worked examples](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/examples/README.md) · [References](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/SOURCES.md) · [Numerical limits](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/NUMERICS.md)

## Installation

Requires Rust 1.97 or later. Add the tagged Git release to Cargo.toml.

```toml
[dependencies]
bayesian-transfer-kernels = { git = "https://github.com/SinisterRob/bayesian-transfer-kernels", tag = "v0.1.0" }
```

## Getting started

### How far can the target move?

A source fit estimates a mean of 100 with standard deviation 5. The new measurement is 140 with standard deviation 20. Allow a separate standard deviation of 10 for differences between domains. All three inputs below use **variances**.

```rust
use bayesian_transfer_kernels::prelude::*;

let source = Normal::new(100., 25.)?;
let prior = Commensurate(100.).transfer(&source)?.prior;
let measurement = Normal::new(140., 400.)?;
let fit = blend(prior, measurement)?;

assert!((fit.prior.mean() - 109.52380952).abs() < 1e-8);
assert!((fit.weights[1] - 5. / 21.).abs() < 1e-12);
# Ok::<(), Error>(())
```

| Domain difference SD | Source weight | Target weight | Posterior mean |
|---:|---:|---:|---:|
| 0 | 94.1% | 5.9% | 102.35 |
| 5 | 88.9% | 11.1% | 104.44 |
| 10 | 76.2% | 23.8% | 109.52 |
| 20 | 48.5% | 51.5% | 120.61 |
| 50 | 13.7% | 86.3% | 134.53 |

### Can counts inform waiting times?

Suppose one experiment records event counts and another records intervals. If both observe the same homogeneous Poisson process over disjoint windows in the same time unit, the two likelihoods share a rate.

```rust
use bayesian_transfer_kernels::prelude::*;

let counts = GammaPoisson::new(2., 3.)?
    .update(&Count { events: 4, exposure: 2. })?;
let times = SharedRate.transfer(&counts)?.prior;
let learned = times.batch(&[0.25, 0.75])?;

assert_eq!(learned, GammaExponential::new(8., 6.)?);
# Ok::<(), Error>(())
```

### When does borrowing hurt?

Run `cargo run --example conflict`. It scores five observations before each update. Smaller cumulative negative log predictive density is better.

| Synthetic target shift | Target only | Full transfer | Discounted | Robust mixture |
|---:|---:|---:|---:|---:|
| 0 | 8.869 | **5.966** | 7.366 | 6.065 |
| 8 | **9.185** | 111.601 | 13.751 | 11.488 |

Under the larger shift the robust model quickly abandons its source component. It still pays for its poor initial prediction. These deterministic examples illustrate a failure mode and provide no general performance guarantee.

## Development branch

The working tree adds [external fit exchange](docs/EXCHANGE.md), evidence replay and [two research checks](docs/RESEARCH_CHECKS.md). These APIs are experimental and are unavailable in the v0.1.0 tag. From this checkout run `cargo run --example replay` or `cargo run --release --example risk_surface`.

### Multi-fidelity computation

Use a cheap solver to help predict an expensive response, or to reduce sampling error in an estimate of its mean. The [multi-fidelity guide](docs/MULTIFIDELITY.md) covers co-kriging, control variates, multilevel sampling and their failure modes. These APIs are in development.

```rust
use bayesian_transfer_kernels::multifidelity::{Autoregressive, Fidelity, Rbf, Run, Site};

let model = Autoregressive {
    low: Rbf::new(1., 0.25)?,
    discrepancy: Rbf::new(0.5, 0.6)?,
    rho: 2.,
    offset: 0.5,
};
let site = Site { x: &[0.3], fidelity: Fidelity::Low };
let fit = model.condition(&[Run { site, value: 3., noise: 0. }])?;
let prediction = fit.predict(Site { fidelity: Fidelity::High, ..site })?;
assert!((prediction.mean - 6.5).abs() < 1e-12);
// Knowing the cheap output exactly still leaves uncertainty in the discrepancy.
assert!((prediction.variance - 0.5).abs() < 1e-12);
# Ok::<(), bayesian_transfer_kernels::error::Error>(())
```

Run `cargo run --release --example cokriging` to compare held-out predictions, or `cargo run --release --example multifidelity` to compare estimates at equal solver-step cost.

## Models

| Rust type | Input | Predictive law |
|---|---|---|
| `Normal` | Estimate with known noise variance | Normal |
| `NormalInverseGamma` | Scalar | Student t |
| `BetaBinomial` | Successes and total trials | Beta-binomial |
| `GammaPoisson` | Events and exposure | Negative binomial |
| `GammaExponential` | Waiting time | Lomax |
| `DirichletMultinomial` | Counts by category | Dirichlet-multinomial |
| `NormalInverseWishart` | Vector | Multivariate Student t |

## Where to start

| Module | Use |
|---|---|
| `distributions`, `conjugate` | Validate a distribution and update it with independent evidence |
| `transfer` | Reuse, discount, transform or average models |
| `multifidelity` | Condition two correlated simulators, value an additional run and allocate simulations across resolutions |
| `cross_family` | Transfer rates, aggregate and allocate categories, project vectors or integrate out variance |
| `hierarchical` | Fit population priors from independent experiments by moments |
| `predictive`, `scoring`, `diagnostics` | Score predictions, test calibration and compare held-out risks |

## Testing and performance

```sh
cargo test --locked --all-targets
cargo test --locked --doc
cargo run --locked --example population
cargo bench --locked --bench transfer
cargo tree --locked --edges normal,build
```

The library builds for `wasm32-unknown-unknown`. Benchmarks, property tests and independent distribution checks use development-only crates. See the [benchmark baseline](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/benches/BASELINE.md).

## API stability and contributions

v0.1.0 is an initial research release. Public signatures may evolve before 1.0. See the [roadmap](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/ROADMAP.md). New operators should document the shared quantity, units, independence assumptions, exactness and a test against a worked example.

## License

MIT OR Apache-2.0, at your option.
