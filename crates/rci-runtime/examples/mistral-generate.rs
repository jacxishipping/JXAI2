//! Bounded token-ID Mistral sliding-window generation and full prefill-logit qualification output.
use rci_runtime::{
    decoder::IncrementalDecoder,
    generation::{GenerationConfig, GreedyGenerator},
    llama::LlamaLoadOptions,
    mistral::{MistralLoadOptions, load_mistral_swa},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !(3..=8).contains(&args.len()) {
        return Err("usage: mistral-generate MODEL.gguf WINDOW TOKEN_IDS_CSV [NEW=8] [CONTEXT=128] [BUDGET_MIB=2048] [CHUNK=prompt_length] [BLOCK_TOKENS=0]".into());
    }
    let window: u32 = args[1].to_str().ok_or("WINDOW must be UTF-8")?.parse()?;
    let prompt: Vec<u32> = args[2]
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
    let max_new_tokens = number(3, 8)?;
    let context = u32::try_from(number(4, 128)?)?;
    let budget = u64::try_from(number(5, 2048)?)?
        .checked_mul(1024 * 1024)
        .ok_or("budget overflow")?;
    let chunk = number(6, prompt.len())?;
    let block = number(7, 0)?;
    let mut reader = std::io::BufReader::new(std::fs::File::open(&args[0])?);
    let loaded = load_mistral_swa(
        &mut reader,
        &MistralLoadOptions {
            sliding_window: window,
            dense: LlamaLoadOptions {
                max_weight_bytes: budget,
                context_limit: Some(context),
                ..Default::default()
            },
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
    println!("sliding_window: {window}");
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
