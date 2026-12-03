//! Emit a best-effort hardware snapshot as JSON.
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let info = rci_hardware::HardwareInfo::detect();
    let mut out = std::io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, &info)?;
    writeln!(out)?;
    Ok(())
}
