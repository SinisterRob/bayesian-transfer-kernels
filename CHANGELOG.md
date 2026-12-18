# Changelog

## Unreleased

- Add Gaussian and normal-inverse-gamma regression, mergeable summaries and checked coefficient transfer.
- Fuse disjoint Gaussian fits with a common baseline. Compare joint dependence scenarios and bound the standard deviation of a sum.
- Add `exchange::Observation::Linear` and the experimental BTKF v1 `linear:variance` tag. Update exhaustive matches. Older readers reject this new tag.
- Add integrated Gaussian random effects, a plug-in comparison and normalized power priors with quadrature diagnostics.
- Check external histories with `Fit::learn_discount` and compare frozen forecasts using `Comparison::score`.
- Add Gaussian marginals and square-root conditioning for exact coordinates and noisy linear measurements.
- Add two-level Gaussian process prediction, joint uncertainty and per-cost variance reduction.
- Add control-variate planning, multilevel estimation and synthetic cross-target checks.
- Import validated laws and replay disjoint evidence with a common baseline, fixed powers and explicit rate units.
- Preserve conditional allocations after coarse category observations with `DirichletTree`.
- Compare Gaussian prediction rules using `GaussianRisk` and a synthetic mixture integration example.
- The error enum has new variants. Downstream exhaustive matches need updating.

## 0.1.0

Initial release with seven conjugate models, typed transfer operators, cross-family maps, robust mixtures, empirical Bayes estimates and predictive loss comparisons. Includes six synthetic examples, analytical tests and Criterion benchmarks.
