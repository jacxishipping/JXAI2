//! Bounded local text-to-token-to-generation demonstration for Qwen2 byte BPE.
use rci_runtime::{
    decoder::IncrementalDecoder,
    generation::{GenerationConfig, GreedyGenerator},
    qwen2::{Qwen2LoadOptions, load_qwen2},
    qwen2_tokenizer::{QwenTokenizerLoadOptions, load_qwen2_bpe},
};
use rci_tokenizer::{DecodeOptions, TokenId, Tokenizer};
use std::io::{BufReader, Seek};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !(2..=3).contains(&args.len()) {
        return Err("usage: qwen2-text MODEL.gguf PROMPT [MAX_NEW=16] (context 256, decoder payload budget 2048 MiB)".into());
    }
    let max_new_tokens = match args.get(2) {
        None => 16usize,
        Some(value) => value.to_str().ok_or("MAX_NEW must be UTF-8")?.parse()?,
    };
    if max_new_tokens > 256 {
        return Err("MAX_NEW must be at most 256".into());
    }
    let mut input = BufReader::new(std::fs::File::open(&args[0])?);
    let tokenizer = load_qwen2_bpe(&mut input, &QwenTokenizerLoadOptions::default())?;
    let ids = tokenizer.tokenizer.encode(
        args[1].to_str().ok_or("PROMPT must be UTF-8")?,
        tokenizer.encode_options(256),
    )?;
    let prompt: Vec<u32> = ids.iter().map(|id| id.0).collect();
    if prompt
        .len()
        .checked_add(max_new_tokens)
        .filter(|&n| n <= 256)
        .is_none()
    {
        return Err("prompt plus requested generation exceeds context 256".into());
    }
    input.rewind()?;
    let loaded = load_qwen2(
        &mut input,
        &Qwen2LoadOptions {
            max_weight_bytes: 2048 * 1024 * 1024,
            context_limit: Some(256),
            ..Default::default()
        },
    )?;
    if loaded.token_pieces.len() != tokenizer.tokenizer.vocabulary().size() as usize {
        return Err("weight/tokenizer vocabulary mismatch".into());
    }
    for (index, piece) in loaded.token_pieces.iter().enumerate() {
        if tokenizer
            .tokenizer
            .token(TokenId(u32::try_from(index)?))?
            .piece
            != *piece
        {
            return Err("weight/tokenizer piece mapping mismatch".into());
        }
    }
    let mut decoder = IncrementalDecoder::new(loaded.weights, 2048 * 1024 * 1024)?;
    let mut generator = GreedyGenerator::new_chunked(
        &mut decoder,
        &prompt,
        GenerationConfig {
            max_new_tokens,
            stop_token: tokenizer
                .tokenizer
                .vocabulary()
                .specials()
                .eos
                .map(|id| id.0),
        },
        16,
    )?;
    let mut generated = Vec::new();
    while let Some(token) = generator.next_token()? {
        generated.push(TokenId(token));
    }
    let bytes = tokenizer.tokenizer.decode_bytes(
        &generated,
        DecodeOptions {
            skip_special_tokens: true,
            ..Default::default()
        },
    )?;
    println!("prompt_ids: {:?}", prompt);
    println!(
        "generated_ids: {:?}",
        generated.iter().map(|id| id.0).collect::<Vec<_>>()
    );
    // Preserve incomplete UTF-8 explicitly in the byte record; no lossy repair.
    println!("generated_bytes: {:?}", bytes);
    println!("generated_utf8: {:?}", std::str::from_utf8(&bytes).ok());
    Ok(())
}
