//! Compare unique retained FP32/compressed weight and private KV payloads.
use rci_bench::{BuildInfo, Environment};
use rci_hardware::HardwareInfo;
use rci_runtime::{
    decoder::IncrementalDecoder,
    llama::{LlamaLoadOptions, load_llama},
};
use sha2::{Digest, Sha256};
use std::{io::Read, sync::Arc};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("usage: shared-model MODEL.gguf")?;
    if std::env::args_os().len() != 2 {
        return Err("usage: shared-model MODEL.gguf".into());
    }
    let mut hash = Sha256::new();
    let mut file = std::fs::File::open(&path)?;
    let mut buffer = [0u8; 4096];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hash.update(&buffer[..n]);
    }
    let model_sha256 = format!("{:x}", hash.finalize());
    let load = || {
        let mut file = std::io::BufReader::new(std::fs::File::open(&path)?);
        load_llama(
            &mut file,
            &LlamaLoadOptions {
                context_limit: Some(256),
                max_weight_bytes: 256 * 1024 * 1024,
                ..Default::default()
            },
        )
        .map_err(Box::<dyn std::error::Error>::from)
    };
    let mut cases = Vec::new();
    let mut expected = None;
    for sessions in [1, 2, 4] {
        for shared in [false, true] {
            let weights = if shared {
                Some(Arc::new(load()?.weights))
            } else {
                None
            };
            let mut decoders = Vec::new();
            for _ in 0..sessions {
                decoders.push(if let Some(weights) = &weights {
                    IncrementalDecoder::new_shared(weights.clone(), 256 * 1024 * 1024)?
                } else {
                    IncrementalDecoder::new(load()?.weights, 256 * 1024 * 1024)?
                });
            }
            // The seed owner is not part of either retained session group.
            drop(weights);
            let mut unique = Vec::new();
            let mut cache_bytes = 0;
            let mut charged_bytes = 0;
            for decoder in &mut decoders {
                let weights = decoder.shared_weights();
                cache_bytes += decoder.retained_payload_bytes() - weights.retained_payload_bytes();
                charged_bytes += decoder.retained_payload_bytes();
                if !unique.iter().any(|w| Arc::ptr_eq(w, &weights)) {
                    unique.push(weights);
                }
                let output = decoder.step(&[1, 2, 3])?;
                if let Some(expected) = &expected {
                    assert_eq!(output.logits.as_slice(), expected);
                } else {
                    expected = Some(output.logits.as_slice().to_vec());
                }
                assert_eq!(decoder.len(), 3);
            }
            assert_eq!(unique.len(), if shared { 1 } else { sessions });
            let weight_bytes: u64 = unique.iter().map(|w| w.retained_payload_bytes()).sum();
            cases.push(serde_json::json!({"sessions":sessions,"shared_weights":shared,
                "unique_weight_owners":unique.len(),"unique_weight_payload_bytes":weight_bytes,
                "private_kv_payload_bytes":cache_bytes,"unique_retained_payload_bytes":weight_bytes+cache_bytes,
                "sum_conservative_decoder_charges":charged_bytes,"verified_logits_checksum":expected.as_ref().unwrap().iter().map(|&x|f64::from(x)).sum::<f64>()}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({"schema_version":1,
        "build":BuildInfo::capture(),"environment":Environment::capture(),"hardware":HardwareInfo::detect(),
        "model_sha256":model_sha256,"prompt":[1,2,3],"context_limit":256,
        "scope":"Retained validated weight and full-capacity contiguous KV allocation payloads, deduplicated by actual Arc identity. No timing or RSS claim; excludes metadata, allocator/Arc overhead, transient loading/step buffers, outputs and unrelated process state. Each decoder still conservatively charges all shared weights. All session logits compared exactly against independently loaded weights.","cases":cases}))?
    );
    Ok(())
}
