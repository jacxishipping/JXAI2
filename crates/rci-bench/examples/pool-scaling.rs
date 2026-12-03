//! Diagnostic request-level scaling, with input setup outside timed batches.
#[path = "../../rci-runtime/examples/support/feed_forward.rs"]
mod feed_forward;
use rci_bench::{BuildInfo, Environment};
use rci_kernels::registry::KernelRegistry;
use rci_runtime::{PoolConfig, WorkerPool};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{sync::Arc, time::Instant};

#[derive(Serialize)]
struct Measurement {
    workers: usize,
    batch_ns: Vec<u64>,
    median_requests_per_second: f64,
}
#[derive(Serialize)]
struct Report {
    schema_version: u32,
    workload: &'static str,
    width: usize,
    hidden: usize,
    layers: usize,
    requests_per_batch: usize,
    warmup_batches: usize,
    measured_batches: usize,
    queue_capacity: usize,
    pool_payload_budget: u64,
    input_sha256: String,
    verified_output: Vec<f32>,
    verified_energy: f32,
    selected_kernel_ids: Vec<&'static str>,
    build: BuildInfo,
    environment: Environment,
    hardware: rci_hardware::HardwareInfo,
    timing_scope: &'static str,
    measurements: Vec<Measurement>,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if cfg!(debug_assertions) {
        return Err("use --release for pool scaling measurements".into());
    }
    let (width, hidden, layers, requests) = (32, 64, 3, 16);
    let fixture = feed_forward::fixture(width, hidden, layers)?;
    let plan = Arc::new(fixture.plan);
    let registry = Arc::new(KernelRegistry::new());
    let direct = plan.execute(&fixture.inputs, &registry)?;
    let expected = direct.output(1).unwrap().as_slice().to_vec();
    let energy = direct.output(2).unwrap().as_slice()[0];
    let ids = direct.reports().iter().map(|r| r.selected.id).collect();
    let mut digest = Sha256::new();
    for tensor in &fixture.inputs {
        digest.update((tensor.as_slice().len() as u64).to_le_bytes());
        for n in tensor.as_slice() {
            digest.update(n.to_le_bytes());
        }
    }
    let mut measurements = Vec::new();
    for workers in [1, 2, 4] {
        let config = PoolConfig {
            workers,
            queue_capacity: requests,
            max_payload_bytes: 2 * 1024 * 1024 * 1024,
        };
        let pool = WorkerPool::new(config)?;
        let mut batch_ns = Vec::new();
        for batch in 0..7 {
            let inputs = (0..requests)
                .map(|_| {
                    fixture
                        .inputs
                        .iter()
                        .map(|t| {
                            rci_tensor::OwnedTensor::from_vec(
                                t.metadata().shape().clone(),
                                t.as_slice().to_vec(),
                                1024 * 1024,
                            )
                        })
                        .collect::<Result<Vec<_>, _>>()
                })
                .collect::<Result<Vec<_>, _>>()?;
            let mut jobs = Vec::with_capacity(requests);
            let mut results = Vec::with_capacity(requests);
            let start = Instant::now();
            for input in inputs {
                jobs.push(pool.try_submit(Arc::clone(&plan), Arc::clone(&registry), input)?);
            }
            for job in jobs {
                results.push(job.wait()?);
            }
            let elapsed = u64::try_from(start.elapsed().as_nanos())?;
            for result in &results {
                assert_eq!(result.output(1).unwrap().as_slice(), expected);
                assert_eq!(result.output(2).unwrap().as_slice()[0], energy);
                assert_eq!(
                    result
                        .reports()
                        .iter()
                        .map(|r| r.selected.id)
                        .collect::<Vec<_>>(),
                    ids
                );
            }
            drop(results);
            assert_eq!(pool.reserved_payload_bytes(), 0);
            if batch >= 2 {
                batch_ns.push(elapsed);
            }
        }
        let mut sorted = batch_ns.clone();
        sorted.sort_unstable();
        let median = sorted[sorted.len() / 2];
        if median == 0 {
            return Err("timer resolution insufficient".into());
        }
        measurements.push(Measurement {
            workers,
            batch_ns,
            median_requests_per_second: requests as f64 * 1e9 / median as f64,
        });
    }
    let report = Report {
        schema_version: 1,
        workload: "synthetic_multiplicative_feed_forward",
        width,
        hidden,
        layers,
        requests_per_batch: requests,
        warmup_batches: 2,
        measured_batches: 5,
        queue_capacity: requests,
        pool_payload_budget: 2 * 1024 * 1024 * 1024,
        input_sha256: format!("{:x}", digest.finalize()),
        verified_output: expected,
        verified_energy: energy,
        selected_kernel_ids: ids,
        build: BuildInfo::capture(),
        environment: Environment::capture(),
        hardware: registry.hardware_info().clone(),
        timing_scope: "batch submit + queue wait + allocation + execution + result collection; excludes input setup, pool creation, verification and result drop",
        measurements,
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
