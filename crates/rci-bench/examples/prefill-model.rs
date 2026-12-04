//! Local supported-model prefill; loading/reset/reference checks outside timing.
use rci_bench::{BuildInfo, Environment};
use rci_hardware::HardwareInfo;
use rci_runtime::{
    decoder::{AttentionBackend, IncrementalDecoder},
    llama::{LlamaLoadOptions, load_llama},
};
use sha2::{Digest, Sha256};
use std::{
    hint::black_box,
    io::Read,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: prefill-model MODEL.gguf")?;
    if std::env::args_os().len() != 2 {
        return Err("usage: prefill-model MODEL.gguf".into());
    }
    let mut stream = std::fs::File::open(&path)?;
    let mut hash = Sha256::new();
    let mut buffer = [0; 4096];
    loop {
        let n = stream.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    let model_sha256 = format!("{:x}", hash.finalize());
    let pattern = [
        403, 407, 261, 378, 432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426, 338,
    ];
    let mut cases = Vec::new();
    for tokens in [16, 64, 128] {
        let prompt: Vec<u32> = std::iter::once(1)
            .chain(pattern.into_iter().cycle())
            .take(tokens)
            .collect();
        let mut reference = None::<Vec<f32>>;
        for (backend, name, block_tokens) in [
            (AttentionBackend::Reference, "reference", None),
            (AttentionBackend::Online, "online", None),
            (AttentionBackend::Online, "online-blocks16", Some(16)),
        ] {
            for chunk in [tokens, 16] {
                // Avoid duplicate full/chunk cases at 16 tokens.
                if tokens == 16
                    && chunk == 16
                    && cases
                        .iter()
                        .any(|c: &serde_json::Value| c["tokens"] == 16 && c["attention"] == name)
                {
                    continue;
                }
                let mut reader = std::io::BufReader::new(std::fs::File::open(&path)?);
                let loaded = load_llama(
                    &mut reader,
                    &LlamaLoadOptions {
                        context_limit: Some(256),
                        max_weight_bytes: 256 * 1024 * 1024,
                        ..Default::default()
                    },
                )?;
                let vocabulary = loaded.weights.config().vocabulary;
                let weight_payload = loaded.weights.retained_payload_bytes();
                let mut decoder = if let Some(block_tokens) = block_tokens {
                    IncrementalDecoder::new_with_blocks(
                        loaded.weights,
                        256 * 1024 * 1024,
                        block_tokens,
                    )?
                } else {
                    IncrementalDecoder::new_with_attention(
                        loaded.weights,
                        256 * 1024 * 1024,
                        backend,
                    )?
                };
                let persistent = decoder.retained_payload_bytes();
                let preflight = decoder.prefill_chunked(&prompt, chunk)?;
                let logits = preflight.last.logits.as_slice();
                let row = logits[logits.len() - vocabulary..].to_vec();
                let expected = reference.get_or_insert_with(|| row.clone());
                let mut max_error = 0f32;
                for (&a, &b) in row.iter().zip(expected.iter()) {
                    if !a.is_finite() || !b.is_finite() || (a - b).abs() > 3e-5 * (1. + b.abs()) {
                        return Err("prefill reference mismatch".into());
                    }
                    max_error = max_error.max((a - b).abs());
                }
                let peak = preflight.max_step_payload_bytes;
                let chunks = preflight.chunks;
                let selected_kernel_ids: Vec<_> = preflight
                    .last
                    .reports
                    .iter()
                    .map(|r| r.selected.id)
                    .collect();
                let max_kernel_stack_payload_bytes = preflight
                    .last
                    .reports
                    .iter()
                    .map(|r| r.selected.stack_payload_bytes)
                    .max()
                    .unwrap_or(0);
                drop(preflight);
                let mut samples = Vec::new();
                let mut checksum = 0.;
                for iteration in 0..12 {
                    decoder.reset()?;
                    let begin = Instant::now();
                    let output = decoder.prefill_chunked(black_box(&prompt), chunk)?;
                    let elapsed = u64::try_from(begin.elapsed().as_nanos())?;
                    let logits = black_box(output.last.logits.as_slice());
                    checksum = logits[logits.len() - vocabulary..]
                        .iter()
                        .map(|&x| f64::from(x))
                        .sum::<f64>();
                    if iteration >= 2 {
                        samples.push(elapsed);
                    }
                }
                let mut sorted = samples.clone();
                sorted.sort_unstable();
                let median = (sorted[4] as f64 + sorted[5] as f64) / 2.;
                cases.push(serde_json::json!({"tokens":tokens,"prompt":prompt,"attention":name,"block_tokens":block_tokens,"chunk_tokens":chunk,"chunks":chunks,
                    "last_chunk_selected_kernel_ids":selected_kernel_ids,"last_chunk_max_kernel_stack_payload_bytes":max_kernel_stack_payload_bytes,
                    "weight_payload_bytes":weight_payload,"persistent_payload_bytes":persistent,"max_step_payload_bytes":peak,
                    "measured_ns":samples,"median_ns":median,"tokens_per_second":tokens as f64*1e9/median,
                    "last_logits":row,"last_logits_checksum":checksum,"max_last_logits_error_to_full_reference":max_error}));
            }
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({"schema_version":1,
        "unix_timestamp_seconds":SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        "model_sha256":model_sha256,"build":BuildInfo::capture(),"environment":Environment::capture(),"hardware":HardwareInfo::detect(),
        "warmup_runs_per_case":2,"measured_runs_per_case":10,
        "timing_scope":"Single-thread decoder prefill including input validation, temporary/lease metadata allocation, prefix copies for contiguous backends, kernels, all-layer cache commit and final output construction. Block-backed online attention reads committed blocks and staged K/V directly. Excludes model loading, decoder construction, cache reset, preflight/reference verification, checksum and output drop. Returns only final-chunk logits; full prefill computes all prompt logits. Fixed case order, no affinity.",
        "payload_scope":"Owned weight/cache capacities plus maximum conservative cumulative per-step temporary payload; excludes metadata, allocator overhead, internal kernel stack and OS RSS. Explicit maximum kernel stack payload for the final chunk is reported separately; compiler frame/spill overhead is excluded.",
        "prompt_scope":"Synthetic repeated token-ID workload, BOS 1 then a repeated 16-ID sequence; no tokenizer or language-quality measurement.","cases":cases}))?
    );
    Ok(())
}
