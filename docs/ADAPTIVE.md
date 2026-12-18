# Adaptive borrowing and Gaussian conditioning

Choose the model by identifying the quantity shared by the data.

| Scientific assumption | Entry point | Prediction |
| --- | --- | --- |
| Historical and target likelihoods refer to the same parameter. Historical relevance is uncertain. | `normalized_power_prior` or `Fit::learn_discount` | Mixture over one shared historical discount |
| Independent task means vary around a population mean. | `random_effects` | Meta-analytic predictive prior for a new latent mean |
| A joint Gaussian law and a measurement relationship are known. | `Gaussian::condition_on` or `Gaussian::condition_linear` | Conditional Gaussian law |

## Normalized power priors

Start with a proper baseline $p_0$, historical likelihood $L_S$, independent target likelihood $L_T$ and discount $a$ with a Beta prior. For each fixed discount, the weighted conjugate update produces

$$
p_a(\theta) = \frac{p_0(\theta)L_S(\theta)^a}{\int p_0(v)L_S(v)^a\,dv}.
$$

At each integration node, update this normalized law with the target prefix and accumulate its ordinary log predictive probabilities. The posterior density of the discount is proportional to

$$
p(a)\int p_a(\theta)L_T(\theta)\,d\theta.
$$

The denominator is implicit in the normalized distribution returned by each weighted update. Adding historical log scores to the node weights would change the model. An empty target prefix must recover the specified Beta prior on the power. A useful independent test uses a uniform parameter prior and a uniform discount. A historical success followed by a target failure gives likelihood $1/(2+a)$ and integrated evidence $\log(3/2)$.

The raw API accepts the seven original conjugate models and both [regression models](REGRESSION.md) with independent, unweighted rows. Each call uses one common power for the entire historical slice. To learn a discount from external data, call `source.learn_discount(&target, relationship, prior, policy)`. Both fits must have replayable unit-weight histories, compatible coordinates, the same baseline, disjoint IDs and a declared independence relationship. The result keeps both input fits, which include observations. The binary exchange format has no tag for the derived mixture. Recompute it from the inputs and settings.

Two views of the same observation, even with different filenames, violate this model. A historical count and the waits that generated it are an example. Reusing a target prefix after fitting would also duplicate evidence.

## Random effects

Each task contributes an independent estimate $y_i$ and its known sampling variance $s_i^2$. Use a proper normal prior on the population mean $\mu$. For fixed heterogeneity $\tau$ the model reduces to

$$
y_i\mid\mu,\tau\sim N(\mu,s_i^2+\tau^2).
$$

`random_effects_at` updates the population mean analytically. With conditional posterior $N(m,V)$ the next latent task has law $N(m,V+\tau^2)$. Setting $\tau=0$ gives complete pooling. `random_effects_plugin` evaluates this model at the DerSimonian–Laird moment estimate and flags the zero boundary. Its conditional uncertainty omits estimation error in $\tau$.

`random_effects` integrates over a half-normal or half-Student prior using the marginal likelihood of all study estimates. Score the returned mixture against a `Normal` containing the new estimate and its measurement variance. To estimate a particular task, hold it out of population fitting, then call `mixture.update(&estimate)`. If several measurements belong to that task, update its posterior in sequence. Treating each replicate as a fresh task changes the likelihood.

The independent numerical fixture uses observations $(2,0,5)$, variances $(1,2,3)$, population prior $N(0,4)$ and half-normal scale 2. Integrating the joint Gaussian density with covariance $\mathrm{diag}(s_i^2+\tau^2)+4\mathbf1\mathbf1^\top$ at 45 decimal digits gives log evidence −7.502348065473772 and mean heterogeneity 1.5145259121560274. See the [tests](../tests/adaptive.rs) for predictive moments and a future density.

## Read the integration diagnostics

The internal adaptive Gauss–Kronrod rule uses 7 and 15 points on each panel. It maps $u$ in the open unit interval to $\tau=s u/(1-u)$ or $a=u^4/(u^4+(1-u)^4)$ and includes the change of variables in the log density. Both transformations cover the full support in real arithmetic. No fixed tail cutoff is applied.

- `values` aligns with `mixture.weights()`. Use the full mixture for prediction. `mean` and `variance` summarize the hyperparameter.
- `estimated_relative_error` takes the maximum over mass and two raw hyperparameter moments. For each integral it sums absolute panel discrepancies and divides by the fine estimate. This empirical check can miss narrow peaks and does not bound errors in predictive tails or posterior variance.
- `interval_95` uses weighted node quantiles. Panels containing the endpoints are refined to at most 0.0001 estimated probability mass. This is a probability resolution target. The interval endpoints can have larger errors in parameter units.
- The initial fit controls the grid. After strongly conflicting new data, refit on the enlarged prefix and check sensitivity to tolerance and prior scale. Updating a saved mixture only reweights existing nodes.
- The default tolerance is 1e−9 with 96 panels. The supported ranges are 1e−12 to 1e−3 and 4 to 128 panels. Exhausting the panel budget returns `Error::Limit`. Each retained panel carries 15 conditional models. There are at most 3,780 integrand evaluations.
- Beta shapes lie in [0.25, 1000]. Half-Student degrees of freedom lie in [3, 1000]. Each integral allows at most 4,096 rows. Power-prior replay also caps rows times work per row at 65,536. Scalars cost one unit, a histogram costs its length, and vector-scale and regression updates cost the cube of their dimension.

## A held-out comparison

Run `cargo run --locked --example borrowing`. Four task estimates inform the historical models. Every method sees the same target prefix and predicts the next measurement. The scores below are excess negative log predictive density in nats relative to a target-only fit. Positive values indicate harm.

| Shift | Prefix | Mean power | Full pooling | Fixed 25% | Robust | Learned power | Plug-in | Integrated hierarchy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 4 | 0.5502 | −0.088 | −0.054 | −0.084 | −0.070 | −0.075 | −0.059 |
| 2 | 4 | 0.1280 | +1.112 | +0.364 | +0.013 | +0.120 | +0.773 | +0.072 |
| 6 | 4 | 0.0051 | +10.830 | +3.874 | 0.000 | +0.003 | +7.700 | +0.025 |

The moderate shift illustrates how a low discount can still overstate the relevance of historical data. Each cell scores a single synthetic outcome. These rows cannot establish average predictive benefit.

## Gaussian conditioning

Run `cargo run --locked --example conditioning`. The first example measures a sum with independent noise. The second observes one coordinate exactly. Both use the same joint prior.

For $Y=HX+e$, use row-major $H$ and an independent centered Gaussian error with covariance $R$. Write $P=FF^\top$ and $R=GG^\top$. The joint square root for observations followed by state coordinates is

$$
\begin{pmatrix}G&HF\\0&F\end{pmatrix}.
$$

Orthogonal column rotations transform its top row block to $[L,0]$ and its lower block to $[B,C]$. For observed $y$, solve $Lz=y-Hm$. The conditional mean is $m+Bz$ and covariance is $CC^\top$. This preserves small variances that can disappear in direct covariance subtraction. If measurement noise shares a latent source with the state, include the source in a larger joint law before conditioning.

`condition_linear` retains all state coordinates. `condition_on` returns the unobserved complement in source order. `marginal` selects distinct coordinates in the requested order. State and observation dimensions are capped at 512. Singular state and noise covariances are permitted subject to the [factorization policy](NUMERICS.md). An innovation pivot at most $32(n+m)\epsilon$ times its row norm fails with `Error::Covariance`. Redundant noiseless observations can trigger this check. The implementation adds no jitter.
