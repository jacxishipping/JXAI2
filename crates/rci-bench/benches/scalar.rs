use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use rci_bench::{BenchOperation, BenchmarkConfig, BenchmarkWorkload, BuildInfo, Environment};
use rci_kernels::registry::KernelRegistry;
use std::time::Duration;

fn scalar(criterion: &mut Criterion) {
    let registry = KernelRegistry::scalar();
    eprintln!(
        "rci benchmark environment: {}",
        serde_json::json!({"build":BuildInfo::capture(),"hardware":registry.hardware_info(),"environment":Environment::capture(),"timing_scope":"direct scalar call with view construction and output black_box"})
    );
    for operation in [BenchOperation::Gemm, BenchOperation::Gemv] {
        let mut group = criterion.benchmark_group(match operation {
            BenchOperation::Gemm => "scalar_f32_gemm",
            BenchOperation::Gemv => "scalar_f32_gemv",
        });
        group
            .sample_size(10)
            .warm_up_time(Duration::from_millis(500))
            .measurement_time(Duration::from_secs(1));
        let shapes = match operation {
            BenchOperation::Gemm => vec![(8, 16, 8), (32, 64, 32), (64, 128, 64)],
            BenchOperation::Gemv => vec![(32, 64, 1), (128, 256, 1), (512, 512, 1)],
        };
        for (m, k, n) in shapes {
            let config = BenchmarkConfig {
                operation,
                m,
                k,
                n,
                ..BenchmarkConfig::default()
            };
            group.throughput(Throughput::Elements(config.flops().unwrap()));
            let mut workload = BenchmarkWorkload::new(config).unwrap();
            let dispatch = workload.run(&registry).unwrap();
            workload.verify().unwrap();
            eprintln!("verified registry path: {}", dispatch.selected.id);
            let id = BenchmarkId::from_parameter(format!("{m}x{k}x{n}"));
            group.bench_function(id, |b| b.iter(|| workload.run_direct().unwrap()));
            workload.verify().unwrap();
        }
        group.finish();
    }
}
criterion_group!(benches, scalar);
criterion_main!(benches);
