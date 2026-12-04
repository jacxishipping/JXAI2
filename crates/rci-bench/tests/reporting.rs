use rci_bench::{
    BenchError, BenchOperation, BenchmarkConfig, BenchmarkWorkload, BuildInfo, Statistics,
};
use std::process::Command;

#[test]
fn statistics_preserve_outliers_and_use_even_median_and_population_dispersion() {
    let stats = Statistics::from_samples(&[4, 1, 3, 2], 20).unwrap();
    assert_eq!(stats.min_ns, 1.);
    assert_eq!(stats.max_ns, 4.);
    assert_eq!(stats.median_ns, 2.5);
    assert_eq!(stats.mean_ns, 2.5);
    assert_eq!(stats.population_stddev_ns, 1.25f64.sqrt());
    assert_eq!(stats.median_gflops, 8.);
    let odd = Statistics::from_samples(&[10, 1, 100], 200).unwrap();
    assert_eq!(odd.median_ns, 10.);
    assert_eq!(odd.max_ns, 100.);
    assert!(Statistics::from_samples(&[], 0).is_err());
    assert!(matches!(
        Statistics::from_samples(&[0, 1], 0),
        Err(BenchError::TimerResolution)
    ));
}

#[test]
fn invalid_dimensions_counts_and_budgets_fail_before_allocation() {
    let base = BenchmarkConfig::default();
    for config in [
        BenchmarkConfig {
            m: 0,
            ..base.clone()
        },
        BenchmarkConfig {
            k: 0,
            ..base.clone()
        },
        BenchmarkConfig {
            n: 0,
            ..base.clone()
        },
        BenchmarkConfig {
            measured_runs: 0,
            ..base.clone()
        },
        BenchmarkConfig {
            measured_runs: 10001,
            ..base.clone()
        },
        BenchmarkConfig {
            warmup_runs: 10001,
            ..base.clone()
        },
        BenchmarkConfig {
            max_buffer_bytes: 1,
            ..base.clone()
        },
        BenchmarkConfig {
            m: usize::MAX,
            k: 2,
            n: 2,
            max_buffer_bytes: u64::MAX,
            ..base.clone()
        },
        BenchmarkConfig {
            m: usize::MAX,
            k: 1,
            n: 1,
            max_buffer_bytes: u64::MAX,
            ..base.clone()
        },
        BenchmarkConfig {
            operation: BenchOperation::Gemv,
            n: 2,
            ..base.clone()
        },
        BenchmarkConfig {
            k: usize::MAX,
            ..base
        },
    ] {
        assert!(BenchmarkWorkload::new(config).is_err());
    }
}

#[test]
fn deterministic_payload_hash_and_flop_counts_match_known_fixture() {
    let config = BenchmarkConfig {
        m: 1,
        k: 1,
        n: 1,
        ..BenchmarkConfig::default()
    };
    assert_eq!(config.buffer_bytes().unwrap(), 12);
    assert_eq!(config.flops().unwrap(), 2);
    let first = BenchmarkWorkload::new(config.clone()).unwrap();
    let second = BenchmarkWorkload::new(config).unwrap();
    assert_eq!(first.input_sha256(), second.input_sha256());
    // a=-1 and b=11/48-1, as little-endian f32, including labels and counts.
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(b"a");
    hash.update(1u64.to_le_bytes());
    hash.update((-1f32).to_le_bytes());
    hash.update(b"b");
    hash.update(1u64.to_le_bytes());
    hash.update((11f32 / 48.0 - 1.0).to_le_bytes());
    assert_eq!(first.input_sha256(), format!("{:x}", hash.finalize()));
}

#[test]
fn direct_workloads_match_independent_reference_for_both_operations() {
    for operation in [BenchOperation::Gemm, BenchOperation::Gemv] {
        let mut workload = BenchmarkWorkload::new(BenchmarkConfig {
            operation,
            m: 3,
            k: 7,
            n: if operation == BenchOperation::Gemv {
                1
            } else {
                5
            },
            ..BenchmarkConfig::default()
        })
        .unwrap();
        assert!(workload.verify().is_err()); // output initially poisoned
        workload.run_direct().unwrap();
        assert!(workload.verify().is_ok());
    }
}

#[test]
fn json_report_has_complete_workload_build_selection_samples_and_correctness() {
    let config = BenchmarkConfig {
        m: 2,
        k: 3,
        n: 2,
        warmup_runs: 1,
        measured_runs: 3,
        ..BenchmarkConfig::default()
    };
    let report = rci_bench::run(config).unwrap();
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(json["schema_version"], 1);
    assert_eq!(json["flops_per_run"], 24);
    assert_eq!(json["preflight_kernel_runs"], 1);
    assert_eq!(report.measured_ns.len(), 3);
    assert!(report.measured_ns.iter().all(|&n| n > 0));
    assert_eq!(json["selection"]["selected"]["id"], expected_kernel("gemm"));
    assert_eq!(json["threads"], 1);
    assert!(
        json["model"].is_null() && json["tokens"].is_null() && json["reference_engine"].is_null()
    );
    assert_eq!(json["input_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(BuildInfo::capture().source_sha256.len(), 64);
    assert!(!BuildInfo::capture().rustc_verbose.is_empty());
    assert!(report.verification.max_absolute_error <= report.verification.max_allowed_error);
}

#[test]
fn cli_emits_json_for_gemv_and_rejects_invalid_options() {
    let binary = env!("CARGO_BIN_EXE_rci-bench");
    let output = Command::new(binary)
        .args([
            "gemv", "--m", "2", "--k", "3", "--runs", "2", "--warmup", "0",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json["selection"]["selected"]["id"], expected_kernel("gemv"));
    assert_eq!(json["config"]["n"], 1);
    assert_eq!(json["measured_ns"].as_array().unwrap().len(), 2);
    for args in [
        vec!["gemv", "--n", "2"],
        vec!["gemm", "--runs", "0"],
        vec!["gemm", "--m", "1", "--m", "2"],
        vec!["gemm", "--unknown", "1"],
    ] {
        let result = Command::new(binary).args(args).output().unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
    }
}

fn expected_kernel(operation: &str) -> String {
    let prefix = if rci_kernels::simd::available() {
        if cfg!(target_arch = "x86_64") {
            "avx2"
        } else {
            "neon"
        }
    } else {
        "scalar"
    };
    format!("{prefix}.f32.{operation}")
}
