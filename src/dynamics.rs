//! Linear Gaussian state evolution. Each step transitions first, then observes
//! the new state. All process and observation errors are mutually independent.
use crate::{gaussian::MAX_DIM, regression::RegressionRow, *};

/// A vector measurement with its design, offset and error covariance.
#[derive(Clone, Copy, Debug)]
pub struct Measurement<'a> {
    /// y = H x + c + e, with row-major H and covariance R.
    pub model: &'a Affine,
    /// Observed response in the declared row order.
    pub values: &'a [f64],
}

/// One-step observation diagnostics before incorporating the response.
#[derive(Clone, Debug)]
pub struct Innovation {
    /// Predictive observation law, including measurement noise.
    pub forecast: Gaussian,
    /// Measurement minus forecast mean.
    pub residual: Vec<f64>,
    /// Squared Mahalanobis distance from the forecast.
    pub square: f64,
    /// Joint log predictive density of this measurement.
    pub log_evidence: f64,
}

/// Forecast and posterior for one state at time t.
#[derive(Clone, Debug)]
pub struct FilteredStep {
    /// State conditional on observations through t-1.
    pub predicted: Gaussian,
    /// State conditional on observations through t.
    pub filtered: Gaussian,
    /// Absent when the measurement was missing.
    pub innovation: Option<Innovation>,
}

fn project(state: &Gaussian, model: &Affine) -> Result<Gaussian> {
    if state.mean.len() > MAX_DIM || model.b.len() > MAX_DIM {
        return Err(Error::Limit);
    }
    Ok(model.transfer(state)?.prior)
}

/// Online Kalman filter. Retains only the latest state and cumulative evidence.
#[derive(Clone, Debug)]
pub struct KalmanFilter {
    state: Gaussian,
    log_evidence: f64,
}
impl KalmanFilter {
    /// Initialize at time zero, before any transitions.
    pub fn new(initial: Gaussian) -> Result<Self> {
        if initial.mean.len() > MAX_DIM {
            return Err(Error::Limit);
        }
        Ok(Self {
            state: initial,
            log_evidence: 0.,
        })
    }
    /// Latest filtered state.
    pub fn state(&self) -> &Gaussian {
        &self.state
    }
    /// Sum of the predictive log densities of the observed responses.
    pub fn log_evidence(&self) -> f64 {
        self.log_evidence
    }
    /// Predict the next state without mutating the filter.
    pub fn predict(&self, transition: &Affine) -> Result<Gaussian> {
        project(&self.state, transition)
    }
    /// Advance once. A missing measurement still advances the clock. Failure
    /// leaves the state and evidence unchanged. State dimensions may change.
    pub fn step(
        &mut self,
        transition: &Affine,
        measurement: Option<Measurement<'_>>,
    ) -> Result<FilteredStep> {
        let predicted = self.predict(transition)?;
        let (filtered, innovation) = if let Some(Measurement { model, values }) = measurement {
            if model.b.len() != values.len() {
                return Err(Error::Shape);
            }
            let forecast = project(&predicted, model)?;
            let centered: Vec<_> = values.iter().zip(&model.b).map(|(y, b)| y - b).collect();
            let result = predicted.innovation(&model.a, &model.q, &centered)?;
            let residual = values
                .iter()
                .zip(&forecast.mean)
                .map(|(y, m)| finite(y - m))
                .collect::<Result<_>>()?;
            let diagnostics = Innovation {
                forecast,
                residual,
                square: result.square,
                log_evidence: result.fit.log_evidence,
            };
            self.log_evidence = finite(self.log_evidence + diagnostics.log_evidence)?;
            (result.fit.posterior, Some(diagnostics))
        } else {
            (predicted.clone(), None)
        };
        self.state = filtered.clone();
        Ok(FilteredStep {
            predicted,
            filtered,
            innovation,
        })
    }
}

/// Stored forward pass for time-varying models and fixed-interval smoothing.
#[derive(Debug, Clone)]
pub struct FilterTrace {
    initial: Gaussian,
    filter: KalmanFilter,
    transitions: Vec<Affine>,
    steps: Vec<FilteredStep>,
    work: u64,
}
/// Smoothed marginals and adjacent cross covariances given all responses.
#[derive(Debug, Clone)]
pub struct Smoothed {
    /// States from time zero through T inclusive.
    pub states: Vec<Gaussian>,
    /// Entry t is Cov(x_t, x_{t+1} | all observations), row-major.
    pub adjacent: Vec<Vec<f64>>,
}
impl FilterTrace {
    /// Start an empty forward pass.
    pub fn new(initial: Gaussian) -> Result<Self> {
        let filter = KalmanFilter::new(initial)?;
        Ok(Self {
            initial: filter.state.clone(),
            filter,
            transitions: vec![],
            steps: vec![],
            work: 0,
        })
    }
    /// Recorded predictions and filtered states, starting at time one.
    pub fn steps(&self) -> &[FilteredStep] {
        &self.steps
    }
    /// Streaming state for forecasting or continuing without recording history.
    pub fn filter(&self) -> &KalmanFilter {
        &self.filter
    }
    /// Append a checked transition and optional vector observation.
    pub fn push(
        &mut self,
        transition: &Affine,
        measurement: Option<Measurement<'_>>,
    ) -> Result<()> {
        let n = self.filter.state.mean.len();
        let d = transition.b.len();
        let m = measurement.map_or(0, |y| y.values.len());
        if d.max(m) > MAX_DIM || self.steps.len() >= 65_536 {
            return Err(Error::Limit);
        }
        let work = self.work + ((d + n.max(m)) as u64).pow(3);
        if work > 512_000_000 {
            return Err(Error::Limit);
        }
        let step = self.filter.step(transition, measurement)?;
        self.transitions.push(transition.clone());
        self.steps.push(step);
        self.work = work;
        Ok(())
    }
    /// Rauch–Tung–Striebel backward pass. Requires nonsingular predicted
    /// state covariances. The filtered history is left intact.
    pub fn smooth(&self) -> Result<Smoothed> {
        let mut next = self.filter.state.clone();
        let mut states = Vec::with_capacity(self.steps.len() + 1);
        let mut adjacent = Vec::with_capacity(self.steps.len());
        for i in (0..self.steps.len()).rev() {
            let prev = if i == 0 {
                &self.initial
            } else {
                &self.steps[i - 1].filtered
            };
            let conditional = prev.backward(&self.transitions[i])?;
            let d = next.mean.len();
            let mut cross = Vec::with_capacity(prev.mean.len() * d);
            for row in conditional.a.chunks_exact(d) {
                for col in next.cov.chunks_exact(d) {
                    cross.push(finite(dot(row, col))?);
                }
            }
            // Condition on the next state, then integrate over its smoothed law.
            // This additive covariance form avoids subtracting two large matrices.
            let delta = Gaussian::new(
                next.mean
                    .iter()
                    .zip(&self.steps[i].predicted.mean)
                    .map(|(a, b)| a - b)
                    .collect(),
                next.cov.clone(),
            )?;
            states.push(next);
            adjacent.push(cross);
            next = project(&delta, &conditional)?;
        }
        states.push(next);
        states.reverse();
        adjacent.reverse();
        Ok(Smoothed { states, adjacent })
    }
}

/// Dynamic regression with a fixed affine evolution and time-varying scalar rows.
#[derive(Debug, Clone)]
pub struct DynamicLinearModel {
    initial: Gaussian,
    transition: Affine,
}
impl DynamicLinearModel {
    /// Specify a state prior and a square transition. Each step uses fresh noise.
    pub fn new(initial: Gaussian, transition: Affine) -> Result<Self> {
        if initial.mean.len() != transition.b.len() {
            return Err(Error::Shape);
        }
        project(&initial, &transition)?;
        Ok(Self {
            initial,
            transition,
        })
    }
    /// Independent-in-time coefficient increments with full covariance Q.
    pub fn random_walk(initial: Gaussian, q: Vec<f64>) -> Result<Self> {
        let d = initial.mean.len();
        if d > MAX_DIM {
            return Err(Error::Limit);
        }
        let mut a = vec![0.; d * d];
        for i in 0..d {
            a[i * d + i] = 1.;
        }
        Self::new(
            initial,
            Affine {
                a,
                b: vec![0.; d],
                q,
            },
        )
    }
    /// Local level with a Gaussian random walk. Use feature vector `[1]`.
    pub fn local_level(initial: Normal, process_variance: f64) -> Result<Self> {
        Self::random_walk(
            Gaussian::new(vec![initial.mean], vec![initial.variance])?,
            vec![process_variance],
        )
    }
    /// Unit-time level and slope with independent process errors. Observe the level with `[1,0]`.
    pub fn local_trend(
        initial: Gaussian,
        level_variance: f64,
        slope_variance: f64,
    ) -> Result<Self> {
        Self::new(
            initial,
            Affine {
                a: vec![1., 1., 0., 1.],
                b: vec![0., 0.],
                q: vec![level_variance, 0., 0., slope_variance],
            },
        )
    }
    /// Fixed evolution for forecasting beyond the final row.
    pub fn transition(&self) -> &Affine {
        &self.transition
    }
    /// One row per time, with explicit gaps. Use [FilterTrace] for vector observations.
    pub fn filter(&self, rows: &[Option<RegressionRow>]) -> Result<FilterTrace> {
        let mut trace = FilterTrace::new(self.initial.clone())?;
        for row in rows {
            if let Some(row) = row {
                let model = Affine {
                    a: row.features().to_vec(),
                    b: vec![0.],
                    q: vec![row.variance()],
                };
                trace.push(
                    &self.transition,
                    Some(Measurement {
                        model: &model,
                        values: &[row.response()],
                    }),
                )?;
            } else {
                trace.push(&self.transition, None)?;
            }
        }
        Ok(trace)
    }
}
