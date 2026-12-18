# Learning a scalar affine transfer

Run `cargo run --locked --example learned`. The [example](../examples/learned.rs) fits three noisy calibration pairs, freezes the map and scores two alternative outcomes for an independent new source. The method covers one source coordinate and one target coordinate.

## Information required

For each distinct task provide measured source and target estimates $x_i,y_i$, their sampling variances $r_i,t_i$, and sampling covariance $c_i$. These must describe the joint measurement experiment. If two estimates use the same data, setting $c_i=0$ may distort the learned slope. A posterior variance from another system does not automatically identify a sampling variance. Raw pairs carry no evidence IDs. Use distinct calibration tasks with a consistent measurement convention.

Specify the latent source population $S_i\sim N(\mu,P)$ independently of the new task. Give slope $a$ and offset $b$ independent proper Normal priors. Supply a finite set of intrinsic variances $q$ and positive prior weights. A singleton fixes the intrinsic variance. This model assumes independent task pairs and measurement errors independent of the latent sources and intrinsic scatter. For background on correlated measurement errors and intrinsic scatter see [Kelly's regression analysis](https://arxiv.org/abs/0705.2774).

$$
x_i=S_i+e_{xi},\qquad
y_i=a S_i+b+\epsilon_i+e_{yi},\qquad
\epsilon_i\sim N(0,q).
$$

The covariance of the two measurement errors is the matrix with diagonal $(r_i,t_i)$ and off-diagonal $c_i$. It must be positive semidefinite. A source observed exactly has $r_i=c_i=0$.

## Fitting and uncertainty

Conditioning on the measured source integrates out the latent task. With $D_i=P+r_i$, the conditional target has mean and variance

$$
b+a\left(\mu+\frac{P}{D_i}(x_i-\mu)\right)
  +\frac{c_i}{D_i}(x_i-\mu),\qquad
q+t_i+a^2P-\frac{(aP+c_i)^2}{D_i}.
$$

The implementation evaluates the variance using the measurement covariance factor and a sum of squares. For each slope and variance the remaining inference is a conjugate Gaussian offset update. Its sequential predictive densities integrate out the common offset. [Adaptive quadrature](ADAPTIVE.md#read-the-integration-diagnostics) integrates the slope over the real line via the standardized coordinate $z=1/(1-u)-1/u$ for $0<u<1$. The slope prior and change-of-variable Jacobian enter the weights. Model probabilities for $q$ use its prior weight times the integrated likelihood. Log evidence is conditional on the observed sources.

`LearnedAffine::nodes` retains the slope, conditional offset law and variance of each component. `mean` and `covariance` summarize the two parameters in slope-then-offset order. For a new independent latent source posterior $N(m,V)$, a node with offset law $N(b_j,B_j)$ transfers to

$$
N(a_jm+b_j,\ a_j^2 V+B_j+q_j).
$$

`transfer` returns the complete numerical mixture with `approximate=true`. A future measurement adds its own known variance during scoring. Reusing the same learned map across multiple predictions induces shared uncertainty. Independent calls return marginals only.

## When to abstain

If all conditional source means coincide at $x_*$, the mean design loses direction $(1,-x_*)$. Variance information may still constrain slope magnitude. The implementation conservatively returns that direction from `null_direction` and declines direct transfer with `Error::Undefined`. `transfer_or_target` uses a declared target-only prior in this case. The decision supports scoring and subsequent target updates. The numerical rank check uses 64 machine epsilons times the larger of one and the maximum absolute conditional source mean. A resolved spread alone says little about predictive value. Compare plausible population and map priors on held-out tasks.

## Independent checks and counterexample

The [test suite](../tests/learned.rs) compares exact source measurements with conjugate linear regression. For the noisy example, a separate 40-digit integration on the slope interval [−20,20] used spacings 1/16 and 1/32. It integrated the offset with the determinant lemma and gave log evidence −5.096035128933, slope mean −0.969951972974 and offset mean 0.131587058335. The larger residual variance received probability 0.262198776488.

The two alternative responses below use the same source posterior $N(1.5,0.4)$, target measurement variance 0.3 and frozen forecasts. Smaller negative log scores are better.

| Outcome | Target only | Identity | Fixed negative slope | Learned |
|---:|---:|---:|---:|---:|
| −1.0 | 1.7645 | 5.2049 | 1.0249 | 1.2194 |
| 2.5 | 2.3750 | 1.4549 | 9.3143 | 5.2162 |

The learned relationship helps on the first outcome and hurts on the second. These synthetic scores describe individual predictions.

## Numerical limits

The fit accepts at most 4,096 pairs, 16 distinct variance values and 8,192 pair–variance combinations. The sum of intrinsic and independent target measurement variance must be strictly positive for every combination. Quadrature runs separately for each variance and reports evaluation counts and estimated discrepancies for mass, absolute slope and squared slope. Sharp peaks may be missed. These diagnostics do not bound errors in future scores. The finite grid is the specified prior support and omits all other residual variances.
