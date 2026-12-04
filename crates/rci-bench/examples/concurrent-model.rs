//! Shared-weight request scaling. Explicit clocks separate queue and decoder work.
use rci_bench::{BuildInfo, Environment};
use rci_hardware::HardwareInfo;
use rci_runtime::{
    DecoderRequest, PoolConfig, WorkerPool,
    decoder::{AttentionBackend, IncrementalDecoder},
    llama::{LlamaLoadOptions, load_llama},
    placement::WorkerPlacement,
};
use sha2::{Digest, Sha256};
use std::{io::Read, sync::Arc, time::Instant};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if cfg!(debug_assertions) {
        return Err("use --release for concurrency measurements".into());
    }
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: concurrent-model MODEL.gguf [--placement]")?;
    let compare_placement = match std::env::args_os().nth(2) {
        None => false,
        Some(value) if value == "--placement" => true,
        _ => return Err("usage: concurrent-model MODEL.gguf [--placement]".into()),
    };
    if std::env::args_os().len() > 3 {
        return Err("usage: concurrent-model MODEL.gguf [--placement]".into());
    }
    if compare_placement {
        WorkerPlacement::Compact.plan(4)?;
    }
    let mut file = std::fs::File::open(&path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 4096];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    let model_sha256 = format!("{:x}", hash.finalize());
    let loaded = load_llama(
        &mut std::io::BufReader::new(std::fs::File::open(&path)?),
        &LlamaLoadOptions {
            context_limit: Some(256),
            ..Default::default()
        },
    )?;
    let weights = Arc::new(loaded.weights);
    let budget = 32 * 1024 * 1024;
    let prompt: Vec<u32> = [1, 2, 3, 4].into_iter().cycle().take(64).collect();
    let mut expected = None;
    let mut cases = Vec::new();
    let mut modes = vec![(0, false), (1, false), (2, false), (4, false)];
    if compare_placement {
        modes.extend([(1, true), (2, true), (4, true)]);
    }
    for (workers, pinned) in modes {
        let pool = if workers == 0 {
            None
        } else {
            Some(WorkerPool::new_with_placement(
                PoolConfig {
                    workers,
                    queue_capacity: 8,
                    max_payload_bytes: 512 * 1024 * 1024,
                },
                if pinned {
                    WorkerPlacement::Compact
                } else {
                    WorkerPlacement::Inherit
                },
            )?)
        };
        let mut requests = Vec::new();
        for _ in 0..8 {
            requests.push(DecoderRequest::new(
                IncrementalDecoder::new_shared_with_attention(
                    weights.clone(),
                    budget,
                    AttentionBackend::Online,
                )?,
                prompt.clone(),
            ));
        }
        let mut rounds = Vec::new();
        let mut waits = Vec::new();
        let mut executions = Vec::new();
        let mut latencies = Vec::new();
        for round in 0..23 {
            for request in &mut requests {
                request.decoder.reset()?;
            }
            let mut outputs = Vec::with_capacity(8);
            let mut jobs = Vec::with_capacity(8);
            let mut direct_outputs = Vec::with_capacity(8);
            let mut times = Vec::with_capacity(8);
            let start = Instant::now();
            if let Some(pool) = &pool {
                for request in requests.drain(..) {
                    jobs.push(pool.try_submit_decoder(request)?);
                }
                for job in jobs {
                    outputs.push(job.wait()?);
                }
                let elapsed = start.elapsed().as_nanos();
                if round >= 3 {
                    rounds.push(elapsed);
                }
                for output in outputs {
                    let timing = output.timing();
                    if round >= 3 {
                        waits.push(timing.queue_wait.as_nanos());
                        executions.push(timing.execution.as_nanos());
                        latencies.push((timing.queue_wait + timing.execution).as_nanos());
                    }
                    let (request, output) = output.into_parts();
                    let output = output?;
                    if let Some(expected) = &expected {
                        assert_eq!(output.logits.as_slice(), expected);
                    } else {
                        expected = Some(output.logits.as_slice().to_vec());
                    }
                    requests.push(request);
                }
                assert_eq!(pool.reserved_payload_bytes(), 0);
            } else {
                // Keep outputs until the round ends, matching hosted ownership.
                for request in &mut requests {
                    let start = Instant::now();
                    direct_outputs.push(request.decoder.step(&request.tokens)?);
                    times.push(start.elapsed().as_nanos());
                }
                let elapsed = start.elapsed().as_nanos();
                if round >= 3 {
                    rounds.push(elapsed);
                }
                for (output, elapsed) in direct_outputs.into_iter().zip(times) {
                    if round >= 3 {
                        waits.push(0);
                        executions.push(elapsed);
                        latencies.push(elapsed);
                    }
                    if let Some(expected) = &expected {
                        assert_eq!(output.logits.as_slice(), expected);
                    } else {
                        expected = Some(output.logits.as_slice().to_vec());
                    }
                }
            }
        }
        let percentile = |samples: &[u128], percent: usize| {
            let mut samples = samples.to_vec();
            samples.sort_unstable();
            samples[(samples.len() * percent).div_ceil(100).saturating_sub(1)]
        };
        let total_ns: u128 = rounds.iter().sum();
        let bindings = pool.as_ref().map(|pool| pool.worker_bindings().iter().map(|b| serde_json::json!({"worker_index":b.worker_index,"requested_cpu":b.requested_cpu,"observed_cpu_ids":b.observed_cpu_ids,"startup_cpu_id":b.startup_cpu_id})).collect::<Vec<_>>());
        let allowed = pool
            .as_ref()
            .and_then(|pool| pool.placement_plan().allowed_cpu_ids.as_ref());
        cases.push(serde_json::json!({"workers":workers,"mode":if workers==0 {"direct_serial"}else{"bounded_pool"},"concurrency":8,
            "placement_policy":if workers==0 {"none"}else if pinned {"compact"}else {"inherit"},"worker_bindings":bindings,"caller_allowed_cpu_ids":allowed,
            "round_wall_ns":rounds,"queue_wait_ns":waits,"execution_ns":executions,"submission_to_step_completion_ns":latencies,
            "round_p50_ns":percentile(&rounds,50),"request_p50_ns":percentile(&latencies,50),"request_p95_ns":percentile(&latencies,95),"request_p99_ns":percentile(&latencies,99),
            "prompt_tokens_per_second":20. * 8. * prompt.len() as f64 * 1e9 / total_ns as f64}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"schema_version":2,"build":BuildInfo::capture(),"hardware":HardwareInfo::detect(),"environment":Environment::capture(),
        "model_sha256":model_sha256,"prompt":prompt,"warmup_rounds":3,"measured_rounds":20,"context_limit":256,"per_decoder_payload_limit":budget,
        "scope":"Eight independent shared-weight online-attention prefills per round. Reset, model loading, verification and JSON are outside timing. Direct round includes checked serial steps; pool round includes submission, scheduling, checked steps and result receive. Per-request pool latency ends at worker step completion, excluding lease shrink/transport/observer delay; direct latency excludes serial waiting before each call, so those latency scopes differ. All logits exactly verified. Caller-side input/request/result-handle vectors are preallocated outside timing; worker handoff/report allocations remain included. Sequential mode order, affinity recorded per mode, no frequency or NUMA memory-placement control, one shared host; not production tail-latency qualification.","cases":cases})
        )?
    );
    Ok(())
}
