//! Original Llama GGUF SPM tokenizer inspection, without reading weight payloads.
use rci_runtime::llama_tokenizer::{SpmLoadOptions, load_llama_spm};
use rci_tokenizer::{DecodeOptions, Tokenizer};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !(2..=5).contains(&args.len()) {
        return Err(
            "usage: llama-tokenize MODEL.gguf TEXT [BOS=metadata] [EOS=metadata] [SKIP_SPECIAL=0]"
                .into(),
        );
    }
    let mut input = std::io::BufReader::new(std::fs::File::open(&args[0])?);
    let loaded = load_llama_spm(&mut input, &SpmLoadOptions::default())?;
    let flag = |i: usize, default: bool| -> Result<bool, Box<dyn std::error::Error>> {
        let Some(value) = args.get(i) else {
            return Ok(default);
        };
        match value.to_str() {
            Some("0") => Ok(false),
            Some("1") => Ok(true),
            _ => Err("flags must be 0 or 1".into()),
        }
    };
    let mut options = loaded.encode_options(65536);
    options.add_bos = flag(2, loaded.add_bos)?;
    options.add_eos = flag(3, loaded.add_eos)?;
    let ids = loaded
        .tokenizer
        .encode(args[1].to_str().ok_or("TEXT must be UTF-8")?, options)?;
    let options = DecodeOptions {
        skip_special_tokens: flag(4, false)?,
        max_tokens: 65536,
        ..Default::default()
    };
    println!(
        "tokens: {:?}",
        ids.iter().map(|id| id.0).collect::<Vec<_>>()
    );
    println!(
        "decoded_bytes: {:?}",
        loaded
            .tokenizer
            .decode_bytes(&ids, options, loaded.tokenizer.add_space_prefix())?
    );
    println!(
        "rendered_bytes: {:?}",
        loaded.tokenizer.decode_bytes(&ids, options, false)?
    );
    Ok(())
}
