//! Exact checkpoint SHA-256 verification, strict dispatch and bounded generation.
use rci_runtime::{
    decoder::IncrementalDecoder,
    generation::{GenerationConfig, GreedyGenerator},
    llama::LlamaLoadOptions,
    registry::{checkpoints, load_checkpoint},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--list" {
        println!(
            "{}",
            serde_json::to_string_pretty(
                &checkpoints().iter().map(|e| e.id()).collect::<Vec<_>>()
            )?
        );
        return Ok(());
    }
    if !(3..=7).contains(&args.len()) {
        return Err("usage: registered-generate CHECKPOINT_ID MODEL.gguf TOKEN_IDS_CSV [NEW=8] [CONTEXT=128] [BUDGET_MIB=2048] [CHUNK=16]; --list lists exact IDs".into());
    }
    let id = args[0].to_str().ok_or("checkpoint ID must be UTF-8")?;
    let prompt: Vec<u32> = args[2]
        .to_str()
        .ok_or("token IDs must be UTF-8")?
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let number = |index: usize, default: usize| -> Result<usize, Box<dyn std::error::Error>> {
        args.get(index).map_or(Ok(default), |s| {
            Ok(s.to_str()
                .ok_or("numeric argument must be UTF-8")?
                .parse()?)
        })
    };
    let new = number(3, 8)?;
    let context = u32::try_from(number(4, 128)?)?;
    let budget = u64::try_from(number(5, 2048)?)?
        .checked_mul(1 << 20)
        .ok_or("budget overflow")?;
    let chunk = number(6, 16)?;
    let mut reader = std::io::BufReader::new(std::fs::File::open(&args[1])?);
    let loaded = load_checkpoint(
        &mut reader,
        id,
        &LlamaLoadOptions {
            context_limit: Some(context),
            max_weight_bytes: budget,
            ..Default::default()
        },
    )?;
    let (checkpoint, model) = loaded.into_parts();
    let payload = model.weights.retained_payload_bytes();
    let eos = model.eos_token;
    let mut decoder = IncrementalDecoder::new(model.weights, budget)?;
    let mut generator = GreedyGenerator::new_chunked(
        &mut decoder,
        &prompt,
        GenerationConfig {
            max_new_tokens: new,
            stop_token: eos,
        },
        chunk,
    )?;
    let mut generated = Vec::new();
    while let Some(id) = generator.next_token()? {
        generated.push(id);
    }
    println!(
        "{}",
        serde_json::to_string(
            &serde_json::json!({"checkpoint_id":checkpoint.id(),"verified_sha256":checkpoint.sha256(),"verified_file_len":checkpoint.file_len(),"architecture":checkpoint.architecture().as_str(),"weight_payload_bytes":payload,"generated_ids":generated,"cached_tokens":generator.cached_tokens()})
        )?
    );
    Ok(())
}
