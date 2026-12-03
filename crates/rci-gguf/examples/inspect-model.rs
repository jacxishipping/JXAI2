//! Inspect a GGUF directory without loading tensor data.
use rci_gguf::{GgufInfo, ParseLimits};
use std::io::{BufReader, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let path = args.next().ok_or("usage: inspect-model <model.gguf>")?;
    if args.next().is_some() {
        return Err("usage: inspect-model <model.gguf>".into());
    }
    let mut input = BufReader::new(std::fs::File::open(path)?);
    let info = GgufInfo::read(&mut input, &ParseLimits::default())?;
    let mut out = std::io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, &info)?;
    writeln!(out)?;
    Ok(())
}
