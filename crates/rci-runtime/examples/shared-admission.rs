//! Exact-cap admission proof using a registered immutable trained checkpoint.
use rci_attention::blocks::{KvBlockConfig, KvBlockPool};
use rci_runtime::{
    DecoderRequest, PayloadAdmission, PoolConfig, PoolError, WorkerPool,
    decoder::IncrementalDecoder, llama::LlamaLoadOptions, placement::WorkerOptions,
    registry::load_checkpoint,
};
use std::sync::Arc;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("usage: shared-admission CHECKPOINT_ID FILE.gguf".into());
    }
    let mut file = std::io::BufReader::new(std::fs::File::open(&args[2])?);
    let loaded = load_checkpoint(
        &mut file,
        &args[1],
        &LlamaLoadOptions {
            context_limit: Some(128),
            ..Default::default()
        },
    )?;
    let (checkpoint, model) = loaded.into_parts();
    let weights = Arc::new(model.weights);
    let cfg = weights.config();
    // This example intentionally qualifies the tiny registered Llama artifacts.
    // Larger/family-specific workloads have separate checkpoint regressions.
    const STEP: u64 = 32 * 1024 * 1024;
    let prompt = checkpoint.smoke_prompt().to_vec();
    let mut direct = IncrementalDecoder::new_shared(weights.clone(), STEP)?;
    let expected = direct.step(&prompt)?;
    let mut cases = Vec::new();
    for blocked in [false, true] {
        for count in [1usize, 2, 4] {
            let config = KvBlockConfig::new(
                count * cfg.layers * (cfg.context as usize).div_ceil(16),
                16,
                cfg.kv_heads,
                cfg.head_width,
                cfg.head_width,
            )?;
            let slab = KvBlockPool::new(config, STEP)?;
            let shared = weights.retained_payload_bytes()
                + if blocked {
                    slab.stats()?.retained_payload_bytes
                } else {
                    0
                };
            let make = || -> Result<DecoderRequest, Box<dyn std::error::Error>> {
                Ok(DecoderRequest::new(
                    if blocked {
                        IncrementalDecoder::new_shared_with_block_pool(
                            weights.clone(),
                            STEP,
                            slab.clone(),
                        )?
                    } else {
                        IncrementalDecoder::new_shared(weights.clone(), STEP)?
                    },
                    prompt.clone(),
                ))
            };
            let probe = make()?;
            let token_bytes = probe.tokens.capacity() as u64 * 4;
            let retained_private = probe.decoder.retained_payload_bytes() - shared
                + token_bytes
                + expected.logits.allocation_bytes();
            let cap = STEP + token_bytes + (count as u64 - 1) * retained_private;
            for pools in [1, 2].into_iter().filter(|&p| p <= count) {
                for short in [false, true] {
                    let domain = PayloadAdmission::new(cap - u64::from(short));
                    let mut hosts = Vec::new();
                    for _ in 0..pools {
                        hosts.push(WorkerPool::new_with_admission(
                            PoolConfig {
                                workers: 1,
                                queue_capacity: count,
                                max_payload_bytes: domain.limit_bytes(),
                            },
                            WorkerOptions::default(),
                            domain.clone(),
                        )?);
                    }
                    let mut results = Vec::new();
                    for i in 0..count {
                        let job = hosts[i % pools].try_submit_decoder(make()?);
                        if short && i == count - 1 {
                            let rejected = job
                                .err()
                                .ok_or("one-byte-short admission unexpectedly succeeded")?;
                            assert!(matches!(rejected.error, PoolError::PayloadBudgetExceeded));
                            assert!(rejected.request.decoder.is_empty());
                        } else {
                            let result = job?.wait()?;
                            assert_eq!(
                                result
                                    .output()
                                    .map_err(|e| e.to_string())?
                                    .logits
                                    .as_slice(),
                                expected.logits.as_slice()
                            );
                            assert_eq!(result.private_payload_bytes(), retained_private);
                            results.push(result);
                        }
                    }
                    let stats = domain.payload_stats();
                    let n = results.len() as u64;
                    assert_eq!(
                        stats.reserved_payload_bytes,
                        n * retained_private + if n > 0 { shared } else { 0 }
                    );
                    let logical_sum: u64 = results.iter().map(|r| r.retained_payload_bytes()).sum();
                    drop(hosts);
                    assert_eq!(domain.payload_stats(), stats);
                    drop(results);
                    assert_eq!(domain.payload_stats().reserved_payload_bytes, 0);
                    assert_eq!(domain.payload_stats().shared_allocations, 0);
                    cases.push(serde_json::json!({
                        "requests":count,"pools":pools,"shared_slab":blocked,
                        "one_byte_short":short,"limit_bytes":domain.limit_bytes(),
                        "accepted":n,"retained_union_bytes":stats.reserved_payload_bytes,
                        "private_bytes":stats.private_payload_bytes,"shared_bytes":stats.shared_payload_bytes,
                        "shared_allocations":stats.shared_allocations,"sum_logical_result_bytes":logical_sum,
                        "deduplicated_bytes":logical_sum-stats.reserved_payload_bytes,
                        "exact_direct_logits":true,"released_after_results_drop":true,
                    }));
                }
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version":1,"checkpoint_id":checkpoint.id(),"hardware":rci_hardware::HardwareInfo::detect(),
            "per_decoder_payload_limit":STEP,"context_limit":128,"prompt":prompt,
            "scope":"Registered file identity verified by loader. Exact final-step cap and one-byte-short rejection with earlier completed results held; 1/2/4 sequences, 1/2 independent pools sharing one domain, contiguous and shared block-slab KV. All logits equal direct execution. Payload accounting only, not a latency, RSS or caller-owned memory limit. Domain remains valid after all pools drop; final results release every admission entry.",
            "cases":cases,
        }))?
    );
    Ok(())
}
