//! Bounded token-ID Qwen2 generation and full prefill-logit qualification output.
use rci_runtime::{
    decoder::IncrementalDecoder,
    generation::{GenerationConfig, GreedyGenerator},
    qwen2::{Qwen2LoadOptions, load_qwen2},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !(2..=7).contains(&args.len()) {
        return Err("usage: qwen2-generate MODEL.gguf TOKEN_IDS_CSV [NEW=8] [CONTEXT=128] [BUDGET_MIB=2048] [CHUNK=prompt_length] [BLOCK_TOKENS=0]".into());
    }
    let prompt: Vec<u32> = args[1]
        .to_str()
        .ok_or("token IDs must be UTF-8")?
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let number = |index: usize, default: usize| -> Result<usize, Box<dyn std::error::Error>> {
        match args.get(index) {
            None => Ok(default),
            Some(value) => Ok(value
                .to_str()
                .ok_or("numeric arguments must be UTF-8")?
                .parse()?),
        }
    };
    let max_new_tokens = number(2, 8)?;
    let context = u32::try_from(number(3, 128)?)?;
    let budget = u64::try_from(number(4, 2048)?)?
        .checked_mul(1024 * 1024)
        .ok_or("budget overflow")?;
    let chunk = number(5, prompt.len())?;
    let block = number(6, 0)?;
    let mut reader = std::io::BufReader::new(std::fs::File::open(&args[0])?);
    let loaded = load_qwen2(
        &mut reader,
        &Qwen2LoadOptions {
            max_weight_bytes: budget,
            context_limit: Some(context),
            ..Default::default()
        },
    )?;
    let payload = loaded.weights.retained_payload_bytes();
    let vocabulary = loaded.weights.config().vocabulary;
    let mut decoder = if block == 0 {
        IncrementalDecoder::new(loaded.weights, budget)
    } else {
        IncrementalDecoder::new_with_blocks(loaded.weights, budget, block)
    }?;
    let prefill = decoder.prefill_chunked(&prompt, chunk)?;
    println!("weight_payload_bytes: {payload}");
    println!(
        "bias_operations_in_last_chunk: {}",
        prefill.last.bias_reports.len()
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
            stop_token: loaded.eos_token,
        },
        chunk,
    )?;
    let mut ids = Vec::new();
    while let Some(id) = generator.next_token()? {
        ids.push(id);
    }
    println!("generated_ids: {ids:?}");
    Ok(())
}
