//! Reproducible sampling without loading a checkpoint.
use rci_runtime::sampling::{Sampler, SamplingConfig};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sampler = Sampler::new(
        SamplingConfig {
            temperature: 0.8,
            top_k: 3,
            top_p: 0.9,
            ..Default::default()
        },
        42,
    )?;
    for _ in 0..8 {
        println!("{}", sampler.sample(&[1.0, 1.5, 0.5, -1.0])?);
    }
    Ok(())
}
