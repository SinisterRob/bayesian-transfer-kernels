# Transfer as an operation on probability laws

Let $D_S$ denote historical evidence and $D_T$ new observations. Given a conditional probability kernel $K$, assume $\theta_T$ is independent of $D_S$ given $\theta_S$ and the target likelihood depends on the source only through $\theta_T$. Then

$$
\pi_T(B)=\int K(B\mid s)\,\pi_S(ds),\qquad
\pi_T(dt\mid D_T)=
\frac{L_T(t)\pi_T(dt)}{\int L_T(u)\pi_T(du)}.
$$

This formulation permits deterministic projections and distributions on spaces of different dimensions. The operator is a modeling assumption. A joint analysis is needed if source and target observations overlap or share unmodeled noise.

## Gaussian transfer

With $t=As+b+\epsilon$ and independent $\epsilon\sim N(0,Q)$, iterated expectation and total covariance give

$$
E[t]=A\mu+b,\qquad \mathrm{Var}(t)=A\Sigma A^\top+Q.
$$

For a scalar source variance $v$ and domain variance $q$, set $u=v+q$. A target measurement $y$ of variance $r$ gets weight $u/(u+r)$. The updated variance is $ur/(u+r)$. In the worked example $u=125$ and $r=400$, so the posterior SD is 9.7590. A future observation of the same precision has variance $ur/(u+r)+r$. As $q$ increases without bound, the estimate converges to $y$.

## Power priors and independent sources

$$
\pi(t\mid D_1,\ldots,D_J)\propto\pi_0(t)\prod_j L_j(t)^{a_j},\qquad 0\le a_j\le1.
$$

Use independent records with a common baseline. For example, each count contributes $a_j k$ to Gamma shape and $a_j e$ to rate. Multiplying separately fitted posteriors would count the baseline repeatedly. A fitted posterior alone generally cannot identify historical likelihood contributions. Powers here are fixed. Estimating a random power would require its normalization term.

## Exact cross-family maps

* Counts and waiting times contribute factors proportional to $\lambda^k e^{-e\lambda}$ and $\lambda^n e^{-\lambda\sum t_i}$. The rate and time unit must agree. Do not reuse arrivals observed in both representations.
* Normalizing independent Gamma variables with common rate produces a Dirichlet vector. Summing disjoint groups before normalization gives a Beta distribution with the corresponding sums of concentrations. A binary event loses within-group proportions. A reverse allocation requires independent conditional Dirichlet splits whose concentrations add up to the Beta parameters in each block.
* A scalar Gaussian projection uses one row of $A$. Integrating variance out of a normal-inverse-gamma law yields a Student t for the mean with $2a$ degrees of freedom and scale $\sqrt{b/(a\kappa)}$. Observation prediction instead uses $\sqrt{b(1+1/\kappa)/a}$.

## Robust borrowing and model averaging

Let $w_j$ represent prior probabilities of alternative transfer assumptions. The predictive density is $\sum_j w_j p_j(y)$. Updating gives

$$
w'_j=\frac{w_jp_j(y)}{\sum_i w_ip_i(y)}.
$$

Each component receives the same new observation. We preserve all updated distributions and normalized log weights. Matching a Gaussian to the mixture is an explicit approximation that discards multimodality. Components in the built-in mixture share a model type and observation design.

## Population estimation and evaluation

For independent estimates $x_i$ with known variances $v_i$, fit the population mean by the unweighted mean and the between-task variance by $s_x^2-\bar v$. For counts use $x_i=k_i/e_i$ and estimate noise by $k_i/e_i^2$, then match Gamma shape and rate to the adjusted moments. These plug-in estimates omit hyperparameter uncertainty. Nonpositive adjusted variance returns an undefined fit.

Measure negative transfer by paired loss differences on identical held-out observations. Positive values mean transfer hurt. Split by task before fitting population parameters and by time before scoring the next outcome. Report per-task losses alongside averages to expose heterogeneous effects. The Gaussian conflict statistic is a two-sided predictive tail probability. It is distinct from the posterior probability of a mixture component.
