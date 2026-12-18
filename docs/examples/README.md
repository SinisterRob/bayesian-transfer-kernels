# Worked Examples

Run each from the repository root with `cargo run --example NAME`.

| Example | What to check |
|---|---|
| [gaussian](../../examples/gaussian.rs) | Raise the shift SD from 0 to 50. The target weight rises from 0.059 to 0.863. |
| [shared_rate](../../examples/shared_rate.rs) | Four events in two time units move Gamma(2,3) to Gamma(6,5). Two independent waits totaling one unit give Gamma(8,6). The next unit has zero events with probability (6/7)⁸. |
| [categories](../../examples/categories.rs) | Group the first and third categories. The prior after aggregation is Beta(13,7). Four successes in ten new trials give Beta(17,13). |
| [affine](../../examples/affine.rs) | The first target coordinate is X₁ + 2X₂ + 1 plus noise. Its variance is 4 + 4×9 + 4×1 + 1 = 45. |
| [conflict](../../examples/conflict.rs) | Compare target-only, full, 2% historical power and a 90% informative mixture. Change the target shift to see when borrowing becomes harmful. |
| [population](../../examples/population.rs) | Exclude each task, estimate a population prior from the other four, then reveal three measurements in order. Positive loss differences mark harmful transfer. |
| [borrowing](../../examples/borrowing.rs) | Learn one historical power and compare six methods at three prefix sizes. Check which predictions lose under moderate shift. |
| [regression](../../examples/regression.rs) | Merge two data partitions. Compare Normal and Student t forecasts using the same design. |
| [fusion](../../examples/fusion.rs) | Import two external fits, reject a duplicate, transfer their coefficient contrast, and vary dependence in a separate sum. |
| [dynamics](../../examples/dynamics.rs) | Estimate a level and slope, revisit a missing reading using the smoother, then forecast an unseen response. |
| [learned](../../examples/learned.rs) | Learn a scalar affine relationship with measurement errors, score two outcomes, and fall back on a rank-deficient example. |
| [conditioning](../../examples/conditioning.rs) | Compare a noisy sum with observing a single coordinate exactly. |
| [replay](../../examples/replay.rs) | Import a count fit, add three waits, and remove the original evidence to compare held-out scores. |
| [risk_surface](../../examples/risk_surface.rs) | Integrate the mixture loss on two grids. Look for shifts where borrowing hurts even after the source weight falls. |
| [cokriging](../../examples/cokriging.rs) | Compare a two-level Gaussian process against a model trained on the reference runs alone. |
| [multifidelity](../../examples/multifidelity.rs) | Compare estimates of the mean response of a 128-step Euler solver under a fixed computational budget. |

All inputs are synthetic. Prior settings are fixed before each comparison. Learned discounts use only the revealed target prefix.
