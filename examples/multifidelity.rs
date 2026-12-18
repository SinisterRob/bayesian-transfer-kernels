//! Solve y' = -x y, y(0)=1, to time 1 for x uniform on [0,2].
//! A step is one cost unit. The reference is the 128-step Euler simulator.
use bayesian_transfer_kernels::{multifidelity::*, prelude::Result};

fn euler(x: f64, steps: u32) -> f64 {
    let mut y = 1.;
    for _ in 0..steps {
        y -= x * y / f64::from(steps);
    }
    y
}
fn exact_simulator_mean(steps: u32) -> f64 {
    let n = f64::from(steps);
    n / (2. * (n + 1.)) * (1. - (1. - 2. / n).powf(n + 1.))
}

// Local SplitMix64 sequence for a reproducible numerical experiment only.
struct Inputs(u64);
impl Inputs {
    fn draw(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64
    }
    fn pair(&mut self, coarse: u32, fine: u32) -> Pair {
        let x = self.draw();
        Pair {
            low: euler(x, coarse),
            high: euler(x, fine),
        }
    }
}

fn main() -> Result<()> {
    let mut inputs = Inputs(20261218);
    let truth = exact_simulator_mean(128);
    println!(
        "Mean at 4 steps = {:.7}, at 128 steps = {truth:.7}, continuum = {:.7}",
        exact_simulator_mean(4),
        (1. - (-2_f64).exp()) / 2.
    );
    // Compare against a reference-only design with the entire budget.
    const BUDGET: u64 = 128_000;
    const REPEATS: u32 = 200;
    let mut control_mse = 0.;
    let mut direct_mse = 0.;
    let mut reported = 0.;
    let mut reference_runs = 0;
    for _ in 0..REPEATS {
        let pilot_data: Vec<_> = (0..32).map(|_| inputs.pair(4, 128)).collect();
        let pilot = Pilot::fit(&pilot_data)?;
        let design = pilot.plan(BUDGET - 32 * (128 + 4), 128, 4)?;
        reference_runs += design.high_runs;
        let estimate = if design.low_runs == 0 {
            let high: Vec<_> = (0..design.high_runs)
                .map(|_| euler(inputs.draw(), 128))
                .collect();
            Estimate::direct(&high)?
        } else {
            let paired: Vec<_> = (0..design.high_runs).map(|_| inputs.pair(4, 128)).collect();
            let extra: Vec<_> = (design.high_runs..design.low_runs)
                .map(|_| euler(inputs.draw(), 4))
                .collect();
            pilot.estimate(&paired, &extra)?
        };
        let baseline: Vec<_> = (0..BUDGET / 128)
            .map(|_| euler(inputs.draw(), 128))
            .collect();
        control_mse += (estimate.mean - truth).powi(2);
        reported += estimate.sampling_variance;
        direct_mse += (Estimate::direct(&baseline)?.mean - truth).powi(2);
    }
    let reps = f64::from(REPEATS);
    println!("{REPEATS} repeats at {BUDGET} steps including 32 pilot pairs each");
    println!(
        "Mean production reference runs = {:.1}",
        reference_runs as f64 / reps
    );
    println!(
        "Reference RMSE = {:.7}, controlled RMSE = {:.7}, root mean reported variance = {:.7}",
        (direct_mse / reps).sqrt(),
        (control_mse / reps).sqrt(),
        (reported / reps).sqrt()
    );
    // A separate three-resolution experiment. Each correction is paired internally.
    let base: Vec<_> = (0..8000).map(|_| euler(inputs.draw(), 4)).collect();
    let first: Vec<_> = (0..1500).map(|_| inputs.pair(4, 16)).collect();
    let last: Vec<_> = (0..400).map(|_| inputs.pair(16, 128)).collect();
    let levels = multilevel(&base, &[&first, &last])?;
    println!(
        "Multilevel mean = {:.7}, estimated SE = {:.7}",
        levels.total.mean,
        levels.total.standard_error()
    );
    // Regression bounds for this deterministic synthetic corpus only.
    assert!(((control_mse / reps).sqrt() - 0.0015741).abs() < 1e-6);
    assert!(((direct_mse / reps).sqrt() - 0.0086226).abs() < 1e-6);
    assert!((levels.total.mean - 0.4291899).abs() < 1e-6);
    Ok(())
}
