# Regression, coefficient transfer and Gaussian fusion

Use the [regression example](../examples/regression.rs) to compare two observation models. The [fusion example](../examples/fusion.rs) starts with independently encoded fits and ends with a scored forecast.

## Regression on a fixed design

A `RegressionRow` contains an ordered vector $x_i$, a response $y_i$ and a positive variance term $v_i$. Supply an explicit column of ones for an intercept. The observation model is

$$
y_i=x_i^\top\beta+\epsilon_i,\qquad
\epsilon_i\mid s^2\sim N(0,s^2 v_i).
$$

Errors must be independent given the coefficients and scale. With correlated measurement errors and known covariance, use `Gaussian::condition_linear` with the full covariance. Treating two correlated measurements as independent can overstate precision.

| Input type | Meaning of $v_i$ | Coefficient prior | Forecast |
|---|---|---|---|
| `Gaussian` | Known noise variance, $s^2=1$ | $N(m,V)$ | $N(x^\top m,v+x^\top Vx)$ |
| `NormalInverseGammaRegression` | Relative variance | $N(m,s^2V)$ given $s^2\sim IG(a,b)$ | Student t with $2a$ degrees of freedom and squared scale $(b/a)(v+x^\top Vx)$ |

The table uses the current model parameters. `Gaussian::ridge` puts the same zero-centered prior variance on every coefficient, including an intercept. Supply a custom Gaussian for different variances or correlated coefficients. `projected_sd` measures uncertainty in the latent linear functional. `predict_linear` adds future response noise.

For one row with likelihood power $w>0$, use noise $v_i/w$ in the Gaussian conditioning step. With unknown scale the inverse-gamma shape increases by $w/2$ and its scale increases by half the squared standardized innovation. At zero power the model is unchanged. Both models support [adaptive discounts](ADAPTIVE.md).

### Streaming and merge

`RegressionStats` accumulates the triangular factor of the whitened augmented design $[X\ y]$ with orthogonal rotations. It also retains the row count and $\sum_i\log v_i$. Summaries have quadratic storage in the feature count, independent of the number of rows. Merging inserts the triangular rows of one summary into another. Only merge independent, disjoint rows under identical column and unit conventions. Summaries contain no IDs or labels.

Write $D=\mathrm{diag}(v_i)$ and $S=D+XVX^\top$. The compressed solve computes $q=(y-Xm)^\top S^{-1}(y-Xm)$ and $\ell=\log|S|$ without forming the full observation covariance. The last triangular residual contributes to $q$ even if some design columns are redundant. Known-scale log evidence is $-(n\log(2\pi)+\ell+q)/2$. For unknown scale, with $a'=a+n/2$ and $b'=b+q/2$, it is

$$
\log\Gamma(a')-\log\Gamma(a)+a\log b-a'\log b'
-\tfrac12(n\log(2\pi)+\ell).
$$

The [regression tests](../tests/regression.rs) compare all 16 two-way partitions of four observations with a dense 50-digit reference and sequential predictive scores. Raw designs allow up to 512 coefficients. The merged state represents unpowered observations. For observation-level discounting, retain the original rows.

## Moving coefficients between designs

`CoefficientMap::apply` validates the source fit against the declared coordinates, then maps its Gaussian vector using $\beta_T=A\beta_S+b+e$ with independent $e\sim N(0,Q)$. Rows of $A$ are in target order and columns are in source order. The output covariance is $AVA^\top+Q$. Use $Q$ to supply uncertainty in a new coefficient whose row of $A$ is zero. A zero row and zero added variance would fix it deterministically.

The caller supplies the unit conversion and justification. Reordering columns without changing their labels, changing predictor centering without adjusting the intercept, or dropping a correlated predictor can invalidate a map. Selecting a subset preserves the marginal law of those coefficients. Refitting on fewer predictors generally estimates different coefficients. A rectangular projection can discard contrasts irreversibly.

The result keeps the original fit and map alongside a law-only target prior. Source observations cannot be replayed as observations in the new design. Only the known-variance Gaussian law currently has a regression exchange representation.

## Fusing fits about one parameter

`fusion::fuse` accepts scalar Normal or vector Gaussian fits with the same baseline and ordered coordinates. It requires [replayable histories](EXCHANGE.md), unique partition IDs across fits, and a reason for conditional independence and disjointness. Filenames and wrappers provide no evidence of independence.

First, replay all rows against one baseline. Then, for each posterior and the baseline, form precision $J=P^{-1}$ and information $h=Jm$ by triangular solves. Combine each likelihood contribution once.

$$
J_* = J_0 + \sum_i (J_i-J_0),\qquad
h_* = h_0 + \sum_i (h_i-h_0).
$$

The result keeps the replayable fit and the reconstructed Gaussian. Information form needs positive definite covariances. For singular inputs, use `exchange::pool` to replay the rows. If any absolute mean or covariance discrepancy divided by one plus the absolute replay value exceeds $10^{-9}$, fusion returns `Error::Numerical`. This comparison can flag numerical cancellation. It cannot detect unreported evidence overlap. Fusion permits at most 4,096 sources and 64 million units of source count times dimension cubed, in addition to exchange limits.

### Reproduce the external-fit calculation

`python3 tests/fixtures/independent.py` generates two Gaussian records under an identity baseline. Each measures a different coordinate with design coefficient 4 and noise variance 9. Responses 5 and −5 give posterior means 0.8 and −0.8 and marginal variances 0.36. The contrast has mean 1.6 and variance 0.72. Independent drift adds 0.28. One target response of 2 with variance 1 then gives posterior mean 1.8 and variance 0.5. A new response with unit noise has variance 1.5.

Run `cargo run --locked --example fusion`. It rejects a duplicate, removes one source to check the surviving fit, and compares the prediction at 1.5 with a target-only model updated on the same prefix. The difference in log loss is −0.117096 nats for this single outcome.

## Dependence between different quantities

`fusion::joint` builds a Gaussian block law from two marginals and a supplied cross-covariance $C$. The joint covariance must be positive semidefinite. `sensitivity_grid` checks each proposed $C$ and applies the same affine map to each joint law. The output retains each cross block. One invalid block rejects the grid.

If dependence is unknown, `sum_sd_bounds` gives the sharp standard deviation range for $a^\top X+b^\top Y$. Let $u$ and $v$ be the marginal projection standard deviations. The range is $[|u-v|,u+v]$ because the covariance ranges from $-uv$ to $uv$. Both endpoints can be attained by sharing a standardized Gaussian factor with opposite or equal signs in the two projections. This result assumes no other constraints on the coupling.

For marginal standard deviations 2 and 3, the range is 1 to 5. Independence gives $\sqrt{13}$. If both quantities are copies of the same latent variable, the cross-covariance must reflect that identity. Two independent draws from its marginal law would understate the variance of the sum by half.

Joint and output dimensions are each capped at 512. A grid allows up to 4,096 cases and limits the case count times the cube of the larger dimension to 256 million. See [numerical conventions](NUMERICS.md) for near-singular inputs.
