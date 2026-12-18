use bayesian_transfer_kernels::prelude::*;
fn main() -> Result<()> {
    let source = Normal::new(100., 25.)?;
    let measurement = Normal::new(140., 400.)?;
    println!("shift_sd  source  target     mean      sd");
    for sd in [0., 5., 10., 20., 50.] {
        let prior = Commensurate(sd * sd).transfer(&source)?.prior;
        let result = blend(prior, measurement)?;
        println!(
            "{sd:8.1}  {:6.3}  {:6.3}  {:7.2}  {:6.2}",
            result.weights[0],
            result.weights[1],
            result.prior.mean(),
            result.prior.variance().sqrt()
        );
    }
    Ok(())
}
