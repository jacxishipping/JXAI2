//! Local Gemma 3 token-ID inference. Optional absolute prefix probes allow
//! window-boundary qualification in one prompt pass, without repeated prefill.
use rci_runtime::{
    decoder::{AttentionBackend, IncrementalDecoder},
    gemma3::{Gemma3LoadOptions, load_gemma3},
    generation::greedy_token,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !(2..=8).contains(&args.len()) {
        return Err("usage: gemma3-generate MODEL.gguf TOKEN_IDS_CSV [NEW=8] [CONTEXT=1024] [BUDGET_MIB=2048] [ATTENTION=reference|online|blocks16] [CHUNK=32] [PROBE_PREFIX_LENGTHS_CSV]".into());
    }
    let csv = |index: usize| -> Result<Vec<usize>, Box<dyn std::error::Error>> {
        args[index]
            .to_str()
            .ok_or("IDs/probes must be UTF-8")?
            .split(',')
            .map(|v| Ok(v.parse()?))
            .collect()
    };
    let prompt = csv(1)?
        .into_iter()
        .map(u32::try_from)
        .collect::<Result<Vec<_>, _>>()?;
    let parse = |index: usize, default: usize| -> Result<usize, Box<dyn std::error::Error>> {
        args.get(index).map_or(Ok(default), |s| {
            Ok(s.to_str()
                .ok_or("numeric argument must be UTF-8")?
                .parse()?)
        })
    };
    let max_new = parse(2, 8)?;
    let context = u32::try_from(parse(3, 1024)?)?;
    let budget = u64::try_from(parse(4, 2048)?)?
        .checked_mul(1 << 20)
        .ok_or("budget overflow")?;
    let attention = args
        .get(5)
        .map(|s| s.to_str().ok_or("attention must be UTF-8"))
        .transpose()?
        .unwrap_or("reference");
    let chunk = parse(6, 32)?;
    let probes = if args.len() == 8 { csv(7)? } else { Vec::new() };
    if chunk == 0
        || prompt.is_empty()
        || prompt.len() > context as usize
        || probes.iter().any(|&n| n == 0 || n > prompt.len())
    {
        return Err("nonempty prompt, positive chunk and in-prompt prefix probes required".into());
    }
    let mut reader = std::io::BufReader::new(std::fs::File::open(&args[0])?);
    let loaded = load_gemma3(
        &mut reader,
        &Gemma3LoadOptions {
            max_weight_bytes: budget,
            context_limit: Some(context),
            ..Default::default()
        },
    )?;
    let vocab = loaded.weights.config().vocabulary;
    let eos = loaded.eos_token;
    println!(
        "weight_payload_bytes: {}",
        loaded.weights.retained_payload_bytes()
    );
    println!("embedding_width: {}", loaded.weights.embedding_width());
    let mut decoder = match attention {
        "reference" => IncrementalDecoder::new(loaded.weights, budget),
        "online" => {
            IncrementalDecoder::new_with_attention(loaded.weights, budget, AttentionBackend::Online)
        }
        "blocks16" => IncrementalDecoder::new_with_blocks(loaded.weights, budget, 16),
        _ => return Err("attention must be reference, online or blocks16".into()),
    }?;
    let mut logits = None;
    for (index, part) in prompt.chunks(chunk).enumerate() {
        let out = decoder.step(part)?;
        let start = index * chunk;
        for &prefix in &probes {
            if prefix > start && prefix <= start + part.len() {
                println!(
                    "probe_logits_{prefix}: {:?}",
                    &out.logits.as_slice()[(prefix - start - 1) * vocab..(prefix - start) * vocab]
                );
            }
        }
        logits = Some(out.logits);
    }
    let mut logits = logits.unwrap();
    println!(
        "prefill_last_logits: {:?}",
        &logits.as_slice()[logits.as_slice().len() - vocab..]
    );
    let mut ids = Vec::new();
    for _ in 0..max_new {
        if decoder.len() == context as usize {
            break;
        }
        let id = greedy_token(&logits.as_slice()[logits.as_slice().len() - vocab..])?;
        // Commit the selected token before reporting it, including EOS.
        logits = decoder.step(&[id])?.logits;
        ids.push(id);
        if Some(id) == eos {
            break;
        }
    }
    println!("generated_ids: {ids:?}");
    println!("cached_tokens: {}", decoder.len());
    Ok(())
}
