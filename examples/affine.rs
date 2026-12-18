use bayesian_transfer_kernels::prelude::*;
fn main() -> Result<()> {
    let source = Gaussian::new(vec![2., 3.], vec![4., 1., 1., 9.])?;
    let map = Affine {
        a: vec![1., 2., 0., 1., 1., 0.],
        b: vec![1., 0., 0.],
        q: vec![1., 0., 0., 0., 1., 0., 0., 0., 1.],
    };
    let prior = map.transfer(&source)?.prior;
    println!("Location = {:?}", prior.mean());
    for row in prior.covariance().chunks(3) {
        println!("{row:?}");
    }
    Ok(())
}
