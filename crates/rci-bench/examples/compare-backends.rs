//! Equivalent checked registry scopes, with scalar and automatic dispatch.
use rci_bench::{BenchOperation, BenchmarkConfig, run_with_registry};
use rci_kernels::registry::KernelRegistry;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let scalar = KernelRegistry::scalar();
    let automatic = KernelRegistry::new();
    let mut comparisons = Vec::new();
    for (operation, m, k, n) in [
        (BenchOperation::Gemm, 8, 16, 8),
        (BenchOperation::Gemm, 32, 64, 32),
        (BenchOperation::Gemm, 64, 128, 64),
        (BenchOperation::Gemm, 31, 65, 33),
        (BenchOperation::Gemv, 32, 64, 1),
        (BenchOperation::Gemv, 128, 256, 1),
        (BenchOperation::Gemv, 512, 512, 1),
        (BenchOperation::Gemv, 31, 65, 1),
    ] {
        let config = BenchmarkConfig {
            operation,
            m,
            k,
            n,
            warmup_runs: 10,
            measured_runs: 100,
            ..Default::default()
        };
        let baseline = run_with_registry(config.clone(), &scalar)?;
        let optimized = run_with_registry(config, &automatic)?;
        assert_eq!(baseline.input_sha256, optimized.input_sha256);
        comparisons.push(serde_json::json!({"scalar":baseline,"automatic":optimized}));
    }
    println!("{}", serde_json::to_string_pretty(&comparisons)?);
    Ok(())
}
