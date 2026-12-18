//! Learn a detailed response from non-nested simulation sites.
//! Compare with using only the reference runs on a fixed held-out grid.
use bayesian_transfer_kernels::{multifidelity::*, prelude::Result};

fn low(x: f64) -> f64 {
    (6. * x).sin()
}
fn high(x: f64) -> f64 {
    1.2 * low(x) + 0.3 * (2. * x).cos()
}

fn main() -> Result<()> {
    let low_sites = [[0.], [0.2], [0.4], [0.6], [0.8], [1.]];
    let high_sites = [[0.1], [0.55], [0.95]];
    let mut runs: Vec<_> = high_sites
        .iter()
        .map(|x| Run {
            site: Site {
                x,
                fidelity: Fidelity::High,
            },
            value: high(x[0]),
            noise: 0.,
        })
        .collect();
    let model = Autoregressive {
        low: Rbf::new(1., 0.25)?,
        discrepancy: Rbf::new(0.1, 0.6)?,
        rho: 1.2,
        offset: 0.,
    };
    let direct = model.condition(&runs)?;
    runs.extend(low_sites.iter().map(|x| Run {
        site: Site {
            x,
            fidelity: Fidelity::Low,
        },
        value: low(x[0]),
        noise: 0.,
    }));
    let combined = model.condition(&runs)?;
    let wrong = Autoregressive { rho: -1.2, ..model }.condition(&runs)?;
    for (name, fit, expected) in [
        ("reference only", &direct, 0.470849),
        ("joint", &combined, 0.015683),
        ("wrong sign", &wrong, 1.089450),
    ] {
        let mut mse = 0.;
        for i in 0..100 {
            let x = (f64::from(i) + 0.5) / 100.;
            let prediction = fit.predict(Site {
                x: &[x],
                fidelity: Fidelity::High,
            })?;
            mse += (prediction.mean - high(x)).powi(2);
        }
        assert!(((mse / 100.).sqrt() - expected).abs() < 1e-6);
        println!("{name} held-out RMSE = {:.6}", (mse / 100.).sqrt());
    }
    let target = Site {
        x: &[0.3],
        fidelity: Fidelity::High,
    };
    for (fidelity, cost) in [(Fidelity::Low, 1.), (Fidelity::High, 25.)] {
        let gain = combined.gain(
            target,
            Site {
                x: target.x,
                fidelity,
            },
            0.,
            cost,
        )?;
        println!(
            "{fidelity:?} variance reduction per cost unit at x=0.3 = {:.7}",
            gain.per_cost
        );
    }
    Ok(())
}
