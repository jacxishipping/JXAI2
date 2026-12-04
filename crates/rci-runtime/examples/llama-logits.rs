//! Teacher-forced token-ID logits for numerical and corpus evaluation.
use rci_runtime::{
    decoder::IncrementalDecoder,
    llama::{LlamaLoadOptions, load_llama},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() != 2 {
        return Err("usage: llama-logits MODEL.gguf TOKEN_IDS_CSV (1..=256 tokens)".into());
    }
    let ids: Vec<u32> = args[1]
        .to_str()
        .ok_or("token IDs must be UTF-8")?
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    if ids.is_empty() || ids.len() > 256 {
        return Err("expected 1..=256 tokens".into());
    }
    let mut reader = std::io::BufReader::new(std::fs::File::open(&args[0])?);
    let loaded = load_llama(
        &mut reader,
        &LlamaLoadOptions {
            context_limit: Some(256),
            max_weight_bytes: 256 * 1024 * 1024,
            ..Default::default()
        },
    )?;
    let weights = loaded.weights.retained_payload_bytes();
    let mut decoder = IncrementalDecoder::new(loaded.weights, 256 * 1024 * 1024)?;
    let output = decoder.step(&ids)?;
    println!(
        "{{\"weight_payload_bytes\":{weights},\"shape\":{:?},\"logits\":{:?}}}",
        output.logits.metadata().shape().dimensions(),
        output.logits.as_slice()
    );
    Ok(())
}
