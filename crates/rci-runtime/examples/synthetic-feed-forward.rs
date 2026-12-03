#[path = "support/feed_forward.rs"]
mod feed_forward;

use rci_kernels::registry::KernelRegistry;
use rci_runtime::WorkerConfig;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let fixture = feed_forward::fixture(4, 6, 3)?;
    let registry = KernelRegistry::new();
    let mut session = fixture
        .plan
        .create_session_with_config(&registry, WorkerConfig::new(1)?);
    println!(
        "logical payload bytes: {}",
        fixture.plan.logical_payload_bytes()
    );
    println!(
        "planned payload bytes: {}",
        fixture.plan.memory_plan().planned_payload_bytes()
    );
    println!(
        "intermediate slots: {}",
        fixture.plan.memory_plan().slot_count()
    );
    session.run(fixture.inputs)?;
    println!("workers: {}", session.worker_config().workers());
    println!("residual: {:?}", session.output(1).unwrap().as_slice());
    println!("squared norm: {:?}", session.output(2).unwrap().as_slice());
    for (node, report) in session.reports().iter().enumerate() {
        println!("node {node}: {}", report.selected.id);
    }
    session.reset();
    println!(
        "after reset: {:?}, payload bytes: {}",
        session.state(),
        session.retained_payload_bytes()
    );
    Ok(())
}
