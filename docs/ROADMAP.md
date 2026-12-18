# Research roadmap

The API is pre-1.0. Only the first milestone has shipped. The working tree includes an experimental [multi-fidelity module](MULTIFIDELITY.md) with fixed model parameters. Learning those parameters from noisy pairs remains future work.

| Milestone | Research direction |
|---|---|
| 0.1 | Conjugate families, explicit parameter maps, fixed powers, mixtures and prediction diagnostics |
| 0.2 | External laws, independent replay and checked historical reuse |
| 0.3 | Random effects and integrated uncertainty in hierarchical borrowing |
| 0.4 | Held-out task comparisons and calibration across shifts |
| 0.5 | Typed execution plans and incremental recomputation |
| 0.6 | Joint Gaussian representations and dependence sensitivity |
| 0.7 | Numerical integration, sampling and explicit error reporting |
| 0.8 | Estimation and validation of maps from noisy paired observations |
| 0.9 | Migration testing and compatibility review |
| 1.0 | API stabilization, numerical audit and reproducibility benchmarks |

Each milestone should retain paired target-only comparisons and make approximations explicit.

Experimental [adaptive borrowing and Gaussian conditioning](ADAPTIVE.md) cover single-discount power priors, plug-in and integrated normal random effects, and conditional Gaussian predictions. [Regression and fusion](REGRESSION.md) add replayable Gaussian coefficient fits, shared-baseline checks, dense dependence grids and scalar projection bounds. General-purpose integration, multivariate discounts and structured covariance representations remain open.

[Dynamic models](DYNAMICS.md) support time-varying linear Gaussian filtering and smoothing. [Learned affine transfer](LEARNED.md) covers scalar pairs with supplied measurement covariance and a finite residual variance prior. Matrix-valued learned maps, general abstention policies and calibration of multi-fidelity Gaussian process hyperparameters remain open.

Longer-term research includes multitask models, more general Gaussian processes, domain adaptation and meta-learning. These topics can proceed independently of stabilization.
