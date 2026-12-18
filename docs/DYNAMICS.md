# Dynamic linear models

Run `cargo run --locked --example dynamics` to follow a level and slope through a gap in a series. Use the filtered state to forecast future measurements. Use smoothing to reconstruct earlier states after later data arrive.

## Timing and measurement design

Initialize the state law at time zero. Every step advances the state once, then incorporates the measurement for the new time.

$$
x_t=F_t x_{t-1}+b_t+w_t,\qquad y_t=H_t x_t+c_t+v_t.
$$

Process errors and observation errors are centered Gaussian with covariances $Q_t$ and $R_t$. They are mutually independent across steps and independent of the initial state. Within-step correlations among measurement coordinates belong in $R_t$. If a shock drives both the state and the sensor error, augment the state to represent that shared source before using these equations.

| API | Use |
| --- | --- |
| `KalmanFilter::predict` | Forecast a new state without admitting data or advancing the filter |
| `KalmanFilter::step` | Stream a transition and an optional vector measurement |
| `FilterTrace::push` | Record a forward pass with time-varying affine maps |
| `DynamicLinearModel::filter` | Run a fixed evolution with one optional regression row per time |
| `FilterTrace::smooth` | Reconstruct all marginals and adjacent cross-covariances |

`Affine` stores the matrix, offset and noise covariance for each map. A time-varying transition can change state dimension. To observe the initial state directly, use an identity transition with zero offset and process noise. Missing measurements use `None`. They advance the clock without a score or update. A rejected step leaves the state and cumulative log evidence unchanged.

## Forecasts and innovations

For a previous state $N(m,P)$, predict $N(Fm+b,FPF^\top+Q)$. Project this through the measurement model to obtain forecast mean $\hat y$ and covariance $S$. The innovation is $r=y-\hat y$. The filter records $r^\top S^{-1}r$ and the Gaussian log predictive density, then computes the conditional state using the [square-root update](ADAPTIVE.md#gaussian-conditioning). Summed observation scores give the joint log evidence under fixed model settings. Selecting noise parameters on future responses would invalidate a held-out comparison.

A random walk uses identity evolution. Setting its process covariance to zero recovers static Gaussian regression. The local trend model uses a two-dimensional state with level and slope. Over a unit step the prior level advances by the previous slope, then independent errors enter both coordinates. The row `[1, 0]` measures the level. For unequal intervals define the time-specific transition and process covariance explicitly.

## Backward pass

The [Kalman filter](https://doi.org/10.1115/1.3662552) stores a filtered law at each observed time. The [Rauch–Tung–Striebel smoother](https://doi.org/10.2514/3.3166) revisits that history. Let $m_t,P_t$ denote the filtered state moments and $m^-_{t+1},P^-_{t+1}$ the next prediction. From the joint square root of the next prediction and current state, the implementation solves for the backward gain $G_t$ and conditional covariance $C_t$. It then integrates the backward law over the smoothed next state.

$$
m_t^s=m_t+G_t(m_{t+1}^s-m^-_{t+1}),\qquad
P_t^s=C_t+G_t P_{t+1}^s G_t^\top.
$$

The adjacent covariance is $G_t P_{t+1}^s$. `states[0]` is the smoothed initial state. `steps()[0]` is the first forward step. `adjacent[t]` has rows at time t and columns at t+1. The last smoothed marginal equals the last filtered marginal. Earlier smoothed values use future evidence and must stay out of prospective scores.

In the [example](../examples/dynamics.rs), the filtered level at the missing third reading is 1.0789. Later measurements revise that estimate to 1.2931. The next held-out response has forecast mean 2.608338 and variance 0.580922.

## Limits and independent checks

The online filter retains one state. Stored traces allow up to 65,536 steps, each dimension up to 512, and cumulative work of at most 512 million units. A step charges `(output_dimension + max(input_dimension, measurement_dimension))³` units. Innovation covariances must have resolved positive pivots. Smoothing additionally requires nonsingular predictive state covariances. A deterministic transition that drops rank without replacing lost variation can allow a forward pass but prevent smoothing. No jitter is added.

The [tests](../tests/dynamics.rs) compare a rectangular transition, correlated observation noise, offsets and adjacent covariances with a separate 55-digit dense calculation. Other checks vary future measurements while freezing earlier data, compare zero drift with static regression, and verify rejection of redundant exact observations.
