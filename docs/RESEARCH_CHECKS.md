# Two checks on the consequences of transfer

## A binary event inside a larger category space

Suppose a three-way distribution has Dirichlet parameters (2, 3, 5). Combine the first and last categories into one event. Its mass has distribution Beta(7, 3), independent of how the mass is divided between the two categories. Observing a single occurrence of the event changes the mass distribution to Beta(8, 3). The split still has parameters (2, 5).

A single Dirichlet distribution would require the first and last parameters to sum to both 7 and 8. The `DirichletTree` representation therefore keeps a separate root and two conditional allocations. It preserves category order, supports coarse and detailed observations, and computes moments by total covariance. Its predictive probability is the product of the root count probability and the two within-group count probabilities. Singleton groups have deterministic allocations.

The [regression test](../tests/exchange.rs) checks the off-diagonal second moment, total probability over all size-five histograms and refusal to flatten an incompatible tree. See [Minka's Dirichlet-tree construction](https://tminka.github.io/papers/dirichlet/minka-dirtree.pdf).

## A synthetic stress test for borrowing

Run `cargo run --release --example risk_surface`. Each experiment adapts to one observation and predicts a second independent observation. Both are Gaussian with variance 1 and true mean equal to the shift. Predictions start with zero-centered Normal priors of variance 100 (reference), 0.25 (direct) or 1 (softened). A fourth prediction starts with equal odds on the direct and reference components and updates the odds from the first observation.

For a fixed prior and n observations, let k be the weight on the sample mean. With noise variance r, the predictive variance is r(1 + k/n). The expected squared prediction residual is r(1 + k²/n) plus the squared prior bias multiplied by (1 − k)². Substitution into Gaussian log loss gives the quadratic evaluated by `GaussianRisk`. With no observations the forecast uses the prior plus observation noise. The fixed rules cross the reference near absolute shifts 1.09058 and 1.63326 for n = 1.

The mixture depends on the observed value, so the fixed-rule calculation does not apply. The example integrates the library's updated mixture log density against the two independent Gaussian observations. It compares meshes of spacing 1/12 and 1/24 on each standardized axis from −9 to 9. The numerical agreement is a refinement check, with no certified tail or quadrature error bound.

| Shift | Expected weight on direct component | Mixture loss minus reference, nats |
|---:|---:|---:|
| 0 | 0.84627 | −0.26717 |
| 1 | 0.77745 | −0.05223 |
| 2 | 0.56951 | +0.30132 |
| 3 | 0.29359 | +0.30648 |
| 5 | 0.01801 | +0.02089 |
| 8 | 0.000005 | +0.000005 |

The mixture is most costly among these cases at shift 3. Looking only at the largest shift would miss this failure. These numbers are conditional on the chosen priors and data-generating process. They do not establish a recommendation for new tasks.
