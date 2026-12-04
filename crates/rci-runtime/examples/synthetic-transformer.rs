#[path = "support/transformer.rs"]
mod transformer;
use rci_kernels::registry::KernelRegistry;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = transformer::fixture(2, 1, 2, 6, 2, vec![1, 4, 2])?;
    let registry = KernelRegistry::new();
    let mut session = fixture.plan.create_session(&registry);
    session.run_with_tokens(fixture.inputs, fixture.tokens)?;
    let logits = session.output(1).unwrap();
    println!(
        "Synthetic transformer logits {:?}: {:?}",
        logits.metadata().shape().dimensions(),
        logits.as_slice()
    );
    println!(
        "Nodes: {}; logical tensor bytes: {}; planned/retained bytes: {}/{}; scratch: {}",
        session.reports().len(),
        fixture.plan.logical_payload_bytes(),
        fixture.plan.memory_plan().planned_payload_bytes(),
        session.retained_payload_bytes(),
        fixture.plan.memory_plan().workspace_bytes()
    );
    println!(
        "Kernels: {:?}",
        session
            .reports()
            .iter()
            .map(|r| r.selected.id)
            .collect::<std::collections::BTreeSet<_>>()
    );
    session.reset();
    assert_eq!(session.retained_payload_bytes(), 0);
    Ok(())
}
