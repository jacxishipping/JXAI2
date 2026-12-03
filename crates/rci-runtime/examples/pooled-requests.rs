#[path = "support/feed_forward.rs"]
mod feed_forward;
use rci_kernels::registry::KernelRegistry;
use rci_runtime::{PoolConfig, WorkerPool};
use std::sync::Arc;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let pool = WorkerPool::new(PoolConfig {
        workers: 2,
        queue_capacity: 4,
        max_payload_bytes: 512 * 1024 * 1024,
    })?;
    let registry = Arc::new(KernelRegistry::new());
    let mut jobs = Vec::new();
    for _ in 0..4 {
        let fixture = feed_forward::fixture(4, 6, 3)?;
        jobs.push(pool.try_submit(
            Arc::new(fixture.plan),
            Arc::clone(&registry),
            fixture.inputs,
        )?);
    }
    // Pool shutdown drains work. Results may be observed after workers join.
    drop(pool);
    for (index, job) in jobs.into_iter().enumerate() {
        let result = job.wait()?;
        println!(
            "request {index}: norm {:?}, {} scalar nodes, {} retained bytes",
            result.output(2).unwrap().as_slice(),
            result.reports().len(),
            result.retained_payload_bytes()
        );
    }
    Ok(())
}
