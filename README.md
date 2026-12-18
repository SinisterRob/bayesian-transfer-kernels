<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/SinisterRob/bayesian-transfer-kernels/v0.2.0/assets/banner.svg" />
  <img src="https://raw.githubusercontent.com/SinisterRob/bayesian-transfer-kernels/v0.2.0/assets/banner-light.svg" alt="bayesian-transfer-kernels — Bayesian inference in Rust" width="100%" />
</picture>

# bayesian-transfer-kernels — Bayesian Transfer Learning in Rust

[Interactive WebAssembly demo](https://sinisterrob.github.io/methods/gaussian-transfer/) · [Benchmark chart](#performance) · [API reference](https://docs.rs/bayesian-transfer-kernels/0.2.0/)

## Purpose

`bayesian-transfer-kernels` is a pure-Rust numerical library for transferring probability distributions between statistical models. It implements conjugate Bayesian updates, linear regression, Kalman filtering and smoothing, fixed and learned power priors, robust mixtures, cross-family mappings, empirical Bayes estimation, and multi-fidelity simulation.

A source fit can come from another system. Import the posterior to predict under a new observation model, or replay its underlying evidence to discount, combine, or remove historical observations. The [mathematical guide](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/THEORY.md) gives the assumptions behind each operation. The [analytical tests](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/tests/analytical.rs) check worked examples, distribution identities, and independent numerical references.

The crate has **zero runtime or build dependencies**, forbids `unsafe` code, and builds for native Rust and WebAssembly. Linear algebra, special functions, and Gaussian process conditioning use pure Rust without external BLAS or LAPACK libraries.

## API Stability

`bayesian-transfer-kernels` is pre-1.0. The [v0.1.0 release](https://github.com/SinisterRob/bayesian-transfer-kernels/releases/tag/v0.1.0) contains the original analytical kernels. The examples below use v0.2.0, which adds external fit exchange, Dirichlet trees, Gaussian risk comparisons, adaptive borrowing, regression, Gaussian fusion, dynamic models, learned affine transfer, and multi-fidelity methods. These additions are experimental. If you match every variant of `Error` or `exchange::Observation`, update your matches for the new variants. See the [changelog](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/CHANGELOG.md) and [roadmap](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/ROADMAP.md).

## Documentation & Repository

- [Source repository](https://github.com/SinisterRob/bayesian-transfer-kernels) · [Literature and equation references](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/SOURCES.md)
- [Worked examples](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/examples/README.md) · [Numerical conventions and limits](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/NUMERICS.md)
- [External fit format and evidence replay](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/EXCHANGE.md) · [Multi-fidelity computation](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/MULTIFIDELITY.md)
- [Adaptive borrowing and Gaussian conditioning](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/ADAPTIVE.md)
- [Regression, coefficient transfer, and dependence](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/REGRESSION.md)
- [Kalman filtering and smoothing](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/DYNAMICS.md) · [Learning affine maps from noisy pairs](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/LEARNED.md)
- [Negative transfer and category aggregation](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/RESEARCH_CHECKS.md)

Read the [API documentation](https://docs.rs/bayesian-transfer-kernels/0.2.0/) or build it locally with `cargo doc --locked --no-deps --open`.

## Installation

`bayesian-transfer-kernels` requires Rust 1.97 or later.

```bash
cargo add bayesian-transfer-kernels@0.2.0
```

Or add the dependency to `Cargo.toml`.

```toml
[dependencies]
bayesian-transfer-kernels = "0.2"
```

For reproducible applications, commit `Cargo.lock` and run with `--locked`.

## Getting Started

### Gaussian Transfer & Precision Weighting

A source estimate has mean 100 and standard deviation 5. Allow an independent standard deviation of 10 for the change of domain, then observe a target estimate of 140 with standard deviation 20. Both `Normal::new` and `Commensurate` take **variances**.

```rust
use bayesian_transfer_kernels::prelude::*;

fn main() -> Result<()> {
    let source = Normal::new(100.0, 25.0)?;
    let prior = Commensurate(100.0).transfer(&source)?.prior;
    let target = Normal::new(140.0, 400.0)?;
    let fit = blend(prior, target)?;

    assert_eq!(prior.variance(), 125.0);
    assert!((fit.prior.mean() - 109.52380952).abs() < 1e-8);
    assert!((fit.weights[1] - 5.0 / 21.0).abs() < 1e-12);
    Ok(())
}
```

The [Gaussian example](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/examples/gaussian.rs) varies the domain difference while keeping both measurements fixed.

| Domain difference SD | Source weight | Target weight | Posterior mean |
| ---: | ---: | ---: | ---: |
| 0 | 94.1% | 5.9% | 102.35 |
| 5 | 88.9% | 11.1% | 104.44 |
| 10 | 76.2% | 23.8% | 109.52 |
| 20 | 48.5% | 51.5% | 120.61 |
| 50 | 13.7% | 86.3% | 134.53 |

### Poisson Counts & Exponential Waiting Times

Counts and waiting times share a rate under a homogeneous Poisson process. Use disjoint observation windows and a common time unit. The Gamma parameters below are shape and rate.

```rust
use bayesian_transfer_kernels::prelude::*;

fn main() -> Result<()> {
    let counts = GammaPoisson::new(2.0, 3.0)?
        .update(&Count { events: 4, exposure: 2.0 })?;
    let waits = SharedRate.transfer(&counts)?.prior;
    let posterior = waits.batch(&[0.25, 0.75])?;

    assert_eq!(posterior, GammaExponential::new(8.0, 6.0)?);
    let next = SharedRate.transfer(&posterior)?.prior;
    let (mean, variance) = next.count_moments(1.0)?;
    assert!((mean - 4.0 / 3.0).abs() < 1e-12);
    assert!(variance > mean);
    Ok(())
}
```

The [replay example](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/examples/replay.rs) starts from a [Python-generated fit](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/tests/fixtures/independent.py), adds three waiting times, and removes the original count window to recover a target-only comparison.

### Bayesian Linear Regression

Two independent measurements inform an intercept and a slope. The forecast includes both coefficient uncertainty and the next measurement's noise variance.

```rust
use bayesian_transfer_kernels::{prelude::*, regression::RegressionRow};

fn main() -> Result<()> {
    let prior = Gaussian::ridge(2, 1.)?;
    let posterior = prior.batch(&[
        RegressionRow::new(vec![1., 0.], 2., 1.)?,
        RegressionRow::new(vec![1., 1.], 4., 1.)?,
    ])?;
    let next = posterior.predict_linear(&[1., -1.], 1.)?;
    assert!((next.mean() - 0.4).abs() < 1e-12);
    assert!((next.variance() - 2.4).abs() < 1e-12);
    Ok(())
}
```

The [regression example](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/examples/regression.rs) merges independent data partitions and compares known and unknown noise scales. The [fusion example](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/examples/fusion.rs) imports two Python-generated fits, rejects a duplicate, transfers a coefficient contrast, and scores the next response.

### Dynamic Linear Models

The filter estimates a drifting mean using observations available at each step. The smoother revisits the missing reading after the next observation arrives.

```rust
use bayesian_transfer_kernels::{dynamics::DynamicLinearModel, prelude::*, regression::RegressionRow};

fn main() -> Result<()> {
    let model = DynamicLinearModel::local_level(Normal::new(0., 1.)?, 1.)?;
    let trace = model.filter(&[
        Some(RegressionRow::new(vec![1.], 3., 1.)?),
        None,
        Some(RegressionRow::new(vec![1.], 1., 1.)?),
    ])?;
    let gap = &trace.steps()[1].filtered;
    let smoothed = trace.smooth()?;
    assert!((gap.mean()[0] - 2.).abs() < 1e-12);
    assert!((smoothed.states[2].mean()[0] - 17. / 11.).abs() < 1e-12);
    Ok(())
}
```

The [trend example](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/examples/dynamics.rs) forecasts a held-out response. The [learned map example](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/examples/learned.rs) estimates a slope and offset from noisy pairs and shows when a target-only fallback is appropriate.

### Learning a Historical Discount

Start with a uniform success probability and one historical success. A new failure favors smaller historical weights. The posterior mean discount has a closed form in this case.

```rust
use bayesian_transfer_kernels::{adaptive::*, prelude::*};

fn main() -> Result<()> {
    let baseline = BetaBinomial::new(1., 1.)?;
    let source = [Trials { successes: 1, total: 1 }];
    let target = [Trials { successes: 0, total: 1 }];
    let fit = normalized_power_prior(
        &baseline, &source, &target, DiscountPrior::beta(1., 1.)?, Quadrature::default(),
    )?;
    assert!((fit.mean - (1. / 1.5_f64.ln() - 2.)).abs() < 1e-9);
    Ok(())
}
```

Use `fit.mixture` to score future observations. For external fits, `Fit::learn_discount` checks the baseline and evidence history before integration. The [borrowing example](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/examples/borrowing.rs) compares six methods against the same target-only forecast.

### Multi-Fidelity Gaussian Process Prediction

For a cheap response L and a reference response H, the model uses H = offset + ρL + D, where D is an independent Gaussian process for the discrepancy. Knowing L exactly still leaves uncertainty in D.

```rust
use bayesian_transfer_kernels::error::Result;
use bayesian_transfer_kernels::multifidelity::{Autoregressive, Fidelity, Rbf, Run, Site};

fn main() -> Result<()> {
    let model = Autoregressive {
        low: Rbf::new(1.0, 0.25)?,
        discrepancy: Rbf::new(0.5, 0.6)?,
        rho: 2.0,
        offset: 0.5,
    };
    let low = Site { x: &[0.3], fidelity: Fidelity::Low };
    let high = Site { fidelity: Fidelity::High, ..low };
    let fit = model.condition(&[Run { site: low, value: 3.0, noise: 0.0 }])?;
    let forecast = fit.predict(high)?;

    assert!((forecast.mean - 6.5).abs() < 1e-12);
    assert!((forecast.variance - 0.5).abs() < 1e-12);
    Ok(())
}
```

The [co-kriging example](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/examples/cokriging.rs) compares predictions on 100 held-out inputs. The [Monte Carlo example](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/examples/multifidelity.rs) compares sampling designs under the same solver-step budget, including pilot runs.

## Where to start in the source

| Task | Entry point |
| --- | --- |
| Fit a conjugate model or evaluate joint log evidence | [`BayesianModel`](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/src/conjugate.rs) |
| Transform a posterior or combine historical likelihoods | [`TransferOperator`, `power_prior`, `Mixture`](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/src/transfer.rs) |
| Learn a discount or predict a new task | [`normalized_power_prior`, `random_effects`](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/src/adaptive.rs) |
| Observe coordinates or noisy linear combinations | [`Gaussian::condition_on`, `Gaussian::condition_linear`](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/src/gaussian.rs) |
| Fit coefficients and transfer between ordered designs | [`RegressionStats`, `CoefficientMap`](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/src/regression.rs) |
| Fuse fits or vary dependence between predictions | [`fuse`, `sensitivity_grid`, `sum_sd_bounds`](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/src/fusion.rs) |
| Track a latent state or smooth a historical series | [`KalmanFilter`, `FilterTrace`, `DynamicLinearModel`](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/src/dynamics.rs) |
| Calibrate a scalar map from paired measurements | [`AffinePrior`, `LearnedAffine`](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/src/learned.rs) |
| Import evidence, pool disjoint observations, or remove a source | [`Fit`, `pool`](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/src/exchange/mod.rs) |
| Condition a two-level Gaussian process or compare observations by variance reduction per unit cost | [`Autoregressive`, `CoKriging`](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/src/multifidelity/surrogate.rs) |
| Allocate a simulation budget | [`Pilot`, `multilevel`, `allocate_levels`](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/src/multifidelity/sampling.rs) |

## Modules

| Module | Scope |
| --- | --- |
| `distributions`, `conjugate` | Validated parameter laws, streaming and batch updates, posterior moments, and log evidence |
| `transfer` | Identity, commensurate and affine Gaussian maps, fixed likelihood powers, and evidence-weighted mixtures |
| `cross_family` | Shared rates, category grouping and refinement, Dirichlet trees, scalar projections, and Student t marginalization |
| `exchange` | Versioned binary records, ordered coordinates, replay, duplicate evidence detection, and time-unit conversion |
| `adaptive` | Normalized power priors, integrated random effects, plug-in comparisons, and quadrature diagnostics |
| `gaussian` | Ordered marginals, exact subset conditioning, noisy linear measurements, and log evidence |
| `regression` | Gaussian and normal-inverse-gamma regression, mergeable summaries, and coefficient maps |
| `fusion` | Shared-baseline fusion, joint Gaussian blocks, cross-covariance grids, and bounds on standard deviation |
| `dynamics` | Time-varying Kalman filtering, dynamic regression, missing observations, and fixed-interval smoothing |
| `learned` | Scalar errors-in-variables calibration, residual variance mixtures, and rank-based abstention |
| `hierarchical` | Method-of-moments population priors for Normal means and Poisson intensities |
| `multifidelity` | Co-kriging, variance reduction per unit cost, control variates, and multilevel Monte Carlo |
| `predictive`, `scoring`, `diagnostics` | Predictive mass and density, log loss, CRPS, calibration, sequential scoring, and leave-one-task-out comparisons |

<details>
<summary>Conjugate families and predictive distributions</summary>

| Rust type | Observation | Posterior predictive law |
| --- | --- | --- |
| `Normal` | Estimate with known noise variance | Normal |
| `NormalInverseGamma` | Scalar | Student t |
| `BetaBinomial` | Successes and total trials | Beta-binomial |
| `GammaPoisson` | Events and exposure | Negative binomial |
| `GammaExponential` | Waiting time | Lomax |
| `DirichletMultinomial` | Counts by category | Dirichlet-multinomial |
| `Gaussian` | Linear response with known variance | Normal |
| `NormalInverseGammaRegression` | Linear response with unknown noise scale | Student t |
| `NormalInverseWishart` | Vector | Multivariate Student t |

</details>

## Performance

Single-threaded release Criterion medians on an Intel Core i9-14900K (Linux x86-64, Rust 1.100.1). Conditioning and prediction are measured separately. See the [benchmark protocol](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/benches/BASELINE.md) for run settings.

<p align="center">
  <img src="https://raw.githubusercontent.com/SinisterRob/bayesian-transfer-kernels/e4c7d376da7b21a129eeb4dc53bfdee2c11e38eb/assets/benchmarks.svg" alt="Median latency of fifteen Bayesian transfer kernels on a logarithmic scale" width="100%" />
</p>

<details>
<summary>Full benchmark table (15 kernels)</summary>

| Kernel | Median (i9-14900K) | Domain |
| --- | ---: | --- |
| Count-to-waiting transfer and update | 2.19 ns | Cross-family |
| Gaussian posterior update | 13.43 ns | Inference |
| Two-component mixture update | 40.13 ns | Borrowing |
| Noisy linear observation, 2 coordinates | 129.01 ns | Conditioning |
| Project 3 dependence scenarios | 234.60 ns | Sensitivity |
| Regression, 4 rows and 2 coefficients | 322.83 ns | Regression |
| Fuse 2 fits with 2 coefficients | 885.77 ns | Fusion |
| Co-kriging prediction, 48 runs | 1.78 µs | Multi-fidelity |
| Control variate fit, 1,024 pairs | 9.44 µs | Monte Carlo |
| RTS backward pass, 32 steps | 11.79 µs | Dynamics |
| Kalman forward pass, 32 steps | 14.01 µs | Dynamics |
| Co-kriging conditioning, 48 runs | 42.98 µs | Multi-fidelity |
| Integrated random effects, 4 tasks | 108.23 µs | Hierarchy |
| Learned discount, 4 + 4 observations | 155.40 µs | Borrowing |
| Learn affine map, 3 noisy pairs | 228.52 µs | Calibration |

</details>

## Verification & Determinism

The [analytical suite](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/tests/analytical.rs) checks posterior identities and independent numerical references. The [exchange suite](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/tests/exchange.rs) checks replay, unit conversion, malformed inputs, and overlapping evidence. The [multi-fidelity suite](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/tests/multifidelity.rs) compares Gaussian predictions with a high-precision matrix calculation and verifies budget allocations against exhaustive small cases.

The examples use fixed inputs or reproducible sequences. Compare floating-point results across platforms within the tolerances in the tests.

The [conflict example](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/examples/conflict.rs) scores each observation before updating. Lower cumulative negative log predictive density is better.

| Synthetic target shift | Target only | Full transfer | Discounted | Robust mixture |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 8.869 | **5.966** | 7.366 | 6.065 |
| 8 | **9.185** | 111.601 | 13.751 | 11.488 |

Under the larger shift, the mixture reduces its weight on the source after seeing the new data. The target-only model still wins by 2.303 nats over the sequence.

## Running the Tests

```bash
cargo test --locked --all-targets
cargo test --locked --doc
cargo run --locked --example replay
cargo run --locked --example borrowing
cargo run --locked --example conditioning
cargo run --locked --example regression
cargo run --locked --example fusion
cargo run --locked --example dynamics
cargo run --locked --example learned
cargo run --locked --release --example risk_surface
cargo bench --locked --bench transfer
```

## WebAssembly

```bash
rustup target add wasm32-unknown-unknown
cargo build --locked --lib --target wasm32-unknown-unknown
```

The [CI workflow](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/.github/workflows/ci.yml) runs the external fit replay, co-kriging, Monte Carlo, borrowing, conditioning, regression, fusion, dynamics, and learned map examples in WebAssembly under Node.js.

## Modeling Assumptions

A fitted posterior alone cannot establish which observations produced it. Checked pooling requires replayable evidence, matching baselines, and an explicit declaration of disjointness and conditional independence. Stable observation IDs detect repeated records. The caller must identify overlaps hidden by different IDs.

The Gaussian process model conditions on supplied hyperparameters. The Monte Carlo standard errors measure sampling variation around the chosen reference model. See [numerical limits](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/NUMERICS.md) and [multi-fidelity validation](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/docs/MULTIFIDELITY.md) before interpreting either result.

## License

Dual-licensed under [MIT](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/SinisterRob/bayesian-transfer-kernels/blob/main/LICENSE-APACHE), at your option.

## Contributions

Use [GitHub issues](https://github.com/SinisterRob/bayesian-transfer-kernels/issues) for bug reports, numerical parity checks, and feature requests. For numerical discrepancies, include a minimal synthetic input, the expected result, and the reference calculation.
