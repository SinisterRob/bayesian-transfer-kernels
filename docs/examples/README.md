# Six experiments

Run each from the repository root with `cargo run --example NAME`.

| Example | What to check |
|---|---|
| [gaussian](../../examples/gaussian.rs) | Raise the shift SD from 0 to 50. The target weight rises from 0.059 to 0.863. |
| [shared_rate](../../examples/shared_rate.rs) | Four events in two time units move Gamma(2,3) to Gamma(6,5). Two independent waits totaling one unit give Gamma(8,6). The next unit has zero events with probability (6/7)⁸. |
| [categories](../../examples/categories.rs) | Group the first and third categories. The prior after aggregation is Beta(13,7). Four successes in ten new trials give Beta(17,13). |
| [affine](../../examples/affine.rs) | The first target coordinate is X₁ + 2X₂ + 1 plus noise. Its variance is 4 + 4×9 + 4×1 + 1 = 45. |
| [conflict](../../examples/conflict.rs) | Compare target-only, full, 2% historical power and a 90% informative mixture. Change the target shift to see when borrowing becomes harmful. |
| [population](../../examples/population.rs) | Exclude each task, estimate a population prior from the other four, then reveal three measurements in order. Positive loss differences mark harmful transfer. |

All inputs are synthetic. The illustrative powers and mixture probabilities are fixed before evaluating the targets.
