//! Qwen2 / Llama 3 GGUF tokenizer inspection without reading weight payloads.
//!
//! The byte-BPE profile is selected from `tokenizer.ggml.model` and
//! `tokenizer.ggml.pre` by `tokenizer_registry::load_tokenizer`; this example
//! fixes no profile, and an unrecognised `pre` fails instead of falling back.
//! stdout keeps the `key: value` contract parsed by the qualification scripts.
use rci_runtime::qwen2_tokenizer::QwenTokenizerLoadOptions;
use rci_runtime::tokenizer_registry::load_tokenizer;
use rci_tokenizer::DecodeOptions;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args_os().skip(1).collect();
    if !(2..=6).contains(&a.len()) {
        return Err("usage: qwen2-tokenize MODEL.gguf TEXT [BOS=metadata] [EOS=metadata] [SKIP_SPECIAL=0] [PARSE_SPECIAL=0]".into());
    }
    let mut input = std::io::BufReader::new(std::fs::File::open(&a[0])?);
    let loaded = load_tokenizer(&mut input, &QwenTokenizerLoadOptions::default())?;
    let flag = |i: usize, default: bool| -> Result<bool, Box<dyn std::error::Error>> {
        match a.get(i).map(|a| a.to_str()) {
            None => Ok(default),
            Some(Some("0")) => Ok(false),
            Some(Some("1")) => Ok(true),
            _ => Err("flags must be 0 or 1".into()),
        }
    };
    let mut opts = loaded.encode_options(65538);
    opts.add_bos = flag(2, loaded.add_bos)?;
    opts.add_eos = flag(3, loaded.add_eos)?;
    let ids = loaded.tokenizer.encode_with_specials(
        a[1].to_str().ok_or("TEXT must be UTF-8")?,
        opts,
        flag(5, false)?,
    )?;
    println!("tokens: {:?}", ids.iter().map(|i| i.0).collect::<Vec<_>>());
    println!(
        "decoded_bytes: {:?}",
        loaded.tokenizer.decode_bytes(
            &ids,
            DecodeOptions {
                skip_special_tokens: flag(4, false)?,
                max_tokens: 65538,
                ..Default::default()
            }
        )?
    );
    println!(
        "retained_tokenizer_bytes: {}",
        loaded.tokenizer.retained_payload_bytes()
    );
    Ok(())
}
