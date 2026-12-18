# Multi-fidelity computation

The `multifidelity` module answers three different questions. All routines consume numbers, so the user controls simulator execution, cost units and randomness.

| Question | Kernel | Source of uncertainty |
|---|---|---|
| What would a detailed solver return at this input? | `Autoregressive::condition` | Conditional Gaussian process uncertainty |
| How can I estimate the detailed solver's mean under a cost budget? | `Pilot::plan`, `Pilot::estimate` | Sampling error of the control-variate estimate |
| How can I combine a ladder of mesh sizes or resolutions? | `multilevel`, `allocate_levels` | Sampling error of independent correction batches |

The most detailed solver defines the reference. Its systematic physical or numerical error needs a separate study. These functions do not certify the quality of that solver.

## 1. Predict a response with two correlated Gaussian processes

Let $L(x)$ and $D(x)$ be independent centered Gaussian processes. Define the reference response by

$$
H(x) = b + \rho L(x) + D(x).
$$

Each process has its own squared-exponential kernel $k(x,y)=v\exp(-\lVert x-y\rVert^2/(2\ell^2))$. In low/high order the four covariance blocks are

$$
\begin{pmatrix}
K_L & \rho K_L \\
\rho K_L & \rho^2 K_L + K_D
\end{pmatrix}.
$$

Evaluate each block at the corresponding pair of input sets. The two levels can use different sites. Add the specified independent observation variances to the training diagonal. The slope is a regression coefficient and can be negative or larger than one. Scale input coordinates consistently before fitting. Center the low response if its prior mean is nonzero.

Conditioning uses a Cholesky factor and triangular solves. `predict` returns a latent mean and variance. `observation` adds independent measurement variance for scoring a future outcome. A zero-variance latent value is valid, but has no ordinary Gaussian density. `joint` keeps the shared uncertainty and feeds the existing Gaussian projection operators. For example, a projection with coefficients (−ρ, 1) retains the discrepancy in H − ρL.

To choose the next run, let T be a target and C a candidate. Given the existing data, the conditional variance reduction is

$$
\Delta V_T=\frac{\mathrm{Cov}(T,C)^2}{\mathrm{Var}(C)+v_{\mathrm{noise}}}.
$$

`gain` also reports this quantity per unit of incremental cost. A fully known candidate has zero value. This is a one-step objective for a specific target with fixed model parameters. It ignores possible learning about the slope and kernel parameters.

**Limits.** The user supplies all hyperparameters. The joint training covariance must be numerically positive definite. Redundant noiseless runs and unstable pivots are rejected without jitter. Consolidate duplicates or model genuine observation noise. There is a limit of 512 training runs and 512 sites per joint request. Training uses quadratic memory and cubic factorization time. The query cost for a single site is quadratic in training size.

### Falsification example

Run `cargo run --release --example cokriging`. The cheap response is sin(6x) and the reference is 1.2 sin(6x) + 0.3 cos(2x). The example trains on three reference runs and optionally six cheap runs, then evaluates the same 100 unseen inputs. The high-only prior is identical in all three comparisons because changing the sign of ρ preserves its marginal covariance.

| Training design | Held-out RMSE |
|---|---:|
| Reference only | 0.470849 |
| Both levels, true slope supplied | 0.015683 |
| Both levels, reversed sign | 1.089450 |

This example intentionally supplies the correct slope in one run. Use independent validation data when selecting a relationship. Greater posterior precision alone cannot demonstrate better prediction.

## 2. Estimate a mean with a control variate

Use independent pilot pairs to fit $\beta=s_{HL}/s_L^2$. Freeze it before collecting production data. Generate n pairs and m−n independent cheap-only evaluations. Each pair must share its random input. The marginal distribution of the cheap output must match across both groups.

$$
\hat\mu = \bar H_n + \beta (\bar L_m-\bar L_n).
$$

The two cheap means have equal expectations. The estimator therefore targets E[H] even if the cheap model is biased, provided the coefficient and design are fixed independently of production draws. A constant pilot series disables the control. Reusing the pilot, changing the low simulator between groups or concentrating extra runs in a different input region can break the argument. The raw arrays carry no IDs and the caller owns these sampling conditions.

For a frozen coefficient, the variance is

$$
\frac{\mathrm{Var}(H-\beta L)}{n}
+\frac{2\beta\,\mathrm{Cov}(H,L)-\beta^2\mathrm{Var}(L)}{m}.
$$

The planner substitutes pilot moments and compares feasible integer allocations with spending the same production budget entirely on the reference. It enumerates affordable paired counts up to 100,000 affordable reference runs. For larger budgets it checks the endpoints and rounded continuous optimum. The large-budget search has no integer optimality guarantee. Costs are positive integer ticks and the budget cannot exceed 2⁵³. A design with `low_runs == 0` calls for `Estimate::direct`. Otherwise supply `high_runs` pairs and exactly `low_runs - high_runs` additional cheap observations to `Pilot::estimate`. Both production groups need at least two observations. Deduct pilot cost before planning.

The returned sampling variance uses fresh observations. With $w=\beta(m-n)/m$ it is $s^2_{H-wL}/n+w^2s^2_{L,\mathrm{extra}}/(m-n)$. This handles the dependence between the paired and all-low sample means. It is an estimate, not a bound.

## 3. Telescope coupled resolutions

For outputs at levels 0 through J,

$$
E[Y_J]=E[Y_0]+\sum_{j=1}^J E[Y_j-Y_{j-1}].
$$

Use common random inputs within each pair and independent batches across levels. Each shared resolution must have the same marginal law on both sides of the telescoping sum. With per-sample correction variance $V_j$, cost $C_j$ and target sampling standard error $s$, the continuous allocation is

$$
n_j = s^{-2}\sqrt{V_j/C_j}\sum_i\sqrt{V_i C_i}.
$$

`allocate_levels` rounds up with a two-sample minimum. A correction's cost includes both evaluations. Use a pilot separate from the production batches. Pilot variances may underestimate rare variation. No guarantee on total numerical error follows from meeting the estimated sampling target.

### Reproducible solver experiment

Run `cargo run --release --example multifidelity`. For a uniform rate x in [0,2], approximate the solution at time 1 of y′ = −xy with y(0) = 1. The N-step Euler response is $(1-x/N)^N$. Its mean is available by direct integration. The four-step mean is 0.3875000, the 128-step reference mean is 0.4310655 and the continuous solution's mean is 0.4323324.

For 200 independent-design repetitions from a fixed pseudorandom stream, each method gets 128,000 Euler steps. The controlled method pays for 32 pilot pairs in every repetition. The direct design uses 1,000 reference draws. The controlled design averages 72.9 production reference draws plus cheap runs.

| Estimate | RMSE against the 128-step mean |
|---|---:|
| Direct | 0.0086226 |
| Controlled | 0.0015741 |

These results compare equal step budgets on this smooth synthetic example. Wall time includes overhead that the step count omits. The separate multilevel demonstration uses 4, 16 and 128 steps and reports the estimate and its sampling error. It is outside the equal-budget comparison.

## References and verification

- [Kennedy and O’Hagan, Predicting the output from a complex computer code when fast approximations are available](https://doi.org/10.1093/biomet/87.1.1) motivates the autoregressive coupling.
- [Peherstorfer, Willcox and Gunzburger, Optimal Model Management for Multifidelity Monte Carlo Estimation](https://doi.org/10.1137/15M1046472) develops the control-variate allocation framework.
- [Giles, Multilevel Monte Carlo methods](https://people.maths.ox.ac.uk/gilesm/mlmc.html) gives the coupled-difference construction.

The [test suite](../tests/multifidelity.rs) compares the Gaussian posterior against a separate 60-digit dense matrix calculation, enumerates a finite control-variate experiment, checks small integer budgets exhaustively and tests the cost of a false transfer assumption.
