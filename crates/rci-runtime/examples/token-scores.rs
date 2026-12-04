#[path = "support/token_scores.rs"]
mod token_scores;
use rci_kernels::registry::KernelRegistry;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = token_scores::fixture(3, vec![4, 0, 4])?;
    let result = fixture.plan.execute_with_tokens(
        &fixture.inputs,
        &fixture.tokens,
        &KernelRegistry::new(),
    )?;
    println!(
        "Synthetic token scoring probabilities: {:?}",
        result.output(3).unwrap().as_slice()
    );
    println!(
        "Retained tensor/token payload: {} bytes",
        result.retained_payload_bytes()
    );
    for report in result.reports() {
        println!("{}", report.selected.id);
    }
    Ok(())
}
