//! Token-ID-only local GGUF demonstration; no tokenizer compatibility claim.
use rci_runtime::{
    decoder::{AttentionBackend, IncrementalDecoder},
    generation::{GenerationConfig, GreedyGenerator},
    llama::{LlamaLoadOptions, load_llama},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !(2..=7).contains(&args.len()) {
        return Err("usage: llama-generate MODEL.gguf TOKEN_IDS_CSV [MAX_NEW=16] [CONTEXT=128] [BUDGET_MIB=256] [ATTENTION=reference|online|blocks16] [CHUNK_TOKENS=prompt_length]".into());
    }
    let prompt: Vec<u32> = args[1]
        .to_str()
        .ok_or("token IDs must be UTF-8")?
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let parse = |index: usize, default: usize| -> Result<usize, Box<dyn std::error::Error>> {
        args.get(index).map_or(Ok(default), |s| {
            Ok(s.to_str()
                .ok_or("numeric arguments must be UTF-8")?
                .parse()?)
        })
    };
    let max_new_tokens = parse(2, 16)?;
    let context = u32::try_from(parse(3, 128)?)?;
    let budget = u64::try_from(parse(4, 256)?)?
        .checked_mul(1024 * 1024)
        .ok_or("budget overflow")?;
    let mut input = std::io::BufReader::new(std::fs::File::open(&args[0])?);
    let loaded = load_llama(
        &mut input,
        &LlamaLoadOptions {
            max_weight_bytes: budget,
            context_limit: Some(context),
            ..Default::default()
        },
    )?;
    let vocabulary = loaded.weights.config().vocabulary;
    let stop_token = loaded.eos_token;
    let attention_name = args
        .get(5)
        .map(|s| s.to_str().ok_or("attention must be UTF-8"))
        .transpose()?
        .unwrap_or("reference");
    let attention = match attention_name {
        "reference" => AttentionBackend::Reference,
        "online" => AttentionBackend::Online,
        "blocks16" => AttentionBackend::Online,
        _ => return Err("attention must be reference, online or blocks16".into()),
    };
    let mut decoder = if attention_name == "blocks16" {
        IncrementalDecoder::new_with_blocks(loaded.weights, budget, 16)?
    } else {
        IncrementalDecoder::new_with_attention(loaded.weights, budget, attention)?
    };
    let chunk_tokens = parse(6, prompt.len())?;
    let prefill = decoder.prefill_chunked(&prompt, chunk_tokens)?;
    println!(
        "block_attention_operations_in_last_chunk: {}",
        prefill.last.block_attention_reports.len()
    );
    println!(
        "prefill_last_logits: {:?}",
        &prefill.last.logits.as_slice()[prefill.last.logits.as_slice().len() - vocabulary..]
    );
    drop(prefill);
    decoder.reset()?;
    let mut generator = GreedyGenerator::new_chunked(
        &mut decoder,
        &prompt,
        GenerationConfig {
            max_new_tokens,
            stop_token,
        },
        chunk_tokens,
    )?;
    let mut ids = Vec::new();
    while let Some(id) = generator.next_token()? {
        ids.push(id);
    }
    println!("generated_ids: {ids:?}");
    println!(
        "stop: {:?}; cached_tokens: {}; persistent_bytes: {}",
        generator.stop_reason(),
        generator.cached_tokens(),
        {
            drop(generator);
            decoder.retained_payload_bytes()
        }
    );
    Ok(())
}
