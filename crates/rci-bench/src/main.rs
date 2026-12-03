use rci_bench::{BenchOperation, BenchmarkConfig};
use std::io::Write;

const USAGE: &str = "usage: rci-bench <gemm|gemv> [--m N] [--k N] [--n N] [--warmup N] [--runs N] [--max-bytes N]\nJSON goes to stdout. Use cargo run --release -p rci-bench -- <arguments>.";
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let operation = args.next().ok_or(USAGE)?;
    if operation == "--help" || operation == "-h" {
        println!("{USAGE}");
        return Ok(());
    }
    let operation = match operation.as_str() {
        "gemm" => BenchOperation::Gemm,
        "gemv" => BenchOperation::Gemv,
        _ => return Err(USAGE.into()),
    };
    let mut config = BenchmarkConfig {
        operation,
        n: if operation == BenchOperation::Gemv {
            1
        } else {
            32
        },
        ..BenchmarkConfig::default()
    };
    let mut seen = std::collections::BTreeSet::new();
    while let Some(flag) = args.next() {
        if !seen.insert(flag.clone()) {
            return Err(format!("duplicate option {flag}").into());
        }
        let value = args.next().ok_or("option requires a value")?;
        match flag.as_str() {
            "--m" => config.m = value.parse()?,
            "--k" => config.k = value.parse()?,
            "--n" => config.n = value.parse()?,
            "--warmup" => config.warmup_runs = value.parse()?,
            "--runs" => config.measured_runs = value.parse()?,
            "--max-bytes" => config.max_buffer_bytes = value.parse()?,
            _ => return Err(format!("unknown option {flag}\n{USAGE}").into()),
        }
    }
    if cfg!(debug_assertions) {
        eprintln!("debug build: timings are diagnostic; use --release for baseline measurements");
    }
    let report = rci_bench::run(config)?;
    let mut out = std::io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    Ok(())
}
