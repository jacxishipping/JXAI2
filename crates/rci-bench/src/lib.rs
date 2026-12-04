//! Reproducible FP32 microbenchmarks. No model, prefill or generation is measured.
//! JSON timings include dispatch and output-observation overhead, and exclude
//! allocation, initialization, warmup, reference verification and report writing.
//!
//! ```
//! use rci_bench::{BenchmarkConfig, BenchmarkWorkload};
//! let mut workload = BenchmarkWorkload::new(BenchmarkConfig {
//!     m: 2, k: 3, n: 2, ..BenchmarkConfig::default()
//! })?;
//! workload.run_direct()?;
//! workload.verify()?;
//! # Ok::<(), rci_bench::BenchError>(())
//! ```

#![deny(unsafe_code)]

mod environment;
pub use environment::{BuildInfo, Environment};

use rci_hardware::HardwareInfo;
use rci_kernels::{
    KernelError,
    registry::{KernelRegistry, Request, SelectionReport},
};
use rci_memory::MemoryMetrics;
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    hint::black_box,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

#[derive(Debug)]
pub enum BenchError {
    InvalidConfig(&'static str),
    AllocationFailed,
    Tensor(rci_tensor::TensorError),
    Kernel(KernelError),
    VerificationFailed {
        index: usize,
        actual: f32,
        expected: f64,
    },
    TimerResolution,
}
impl std::fmt::Display for BenchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig(s) => write!(f, "invalid benchmark configuration: {s}"),
            Self::AllocationFailed => write!(f, "benchmark buffer allocation failed"),
            Self::Tensor(e) => write!(f, "benchmark tensor: {e}"),
            Self::Kernel(e) => write!(f, "benchmark kernel: {e}"),
            Self::VerificationFailed {
                index,
                actual,
                expected,
            } => write!(f, "verification failed at {index}: {actual} != {expected}"),
            Self::TimerResolution => {
                write!(f, "measured duration is zero; choose a larger workload")
            }
        }
    }
}
impl std::error::Error for BenchError {}
impl From<rci_tensor::TensorError> for BenchError {
    fn from(e: rci_tensor::TensorError) -> Self {
        Self::Tensor(e)
    }
}
impl From<KernelError> for BenchError {
    fn from(e: KernelError) -> Self {
        Self::Kernel(e)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchOperation {
    Gemm,
    Gemv,
}
#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkConfig {
    pub operation: BenchOperation,
    pub m: usize,
    pub k: usize,
    /// Must be one for GEMV.
    pub n: usize,
    pub warmup_runs: u32,
    pub measured_runs: u32,
    pub max_buffer_bytes: u64,
}
impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            operation: BenchOperation::Gemm,
            m: 32,
            k: 64,
            n: 32,
            warmup_runs: 5,
            measured_runs: 10,
            max_buffer_bytes: 128 * 1024 * 1024,
        }
    }
}
impl BenchmarkConfig {
    pub fn validate(&self) -> Result<(), BenchError> {
        if self.m == 0 || self.k == 0 || self.n == 0 {
            return Err(BenchError::InvalidConfig("dimensions must be positive"));
        }
        if self.operation == BenchOperation::Gemv && self.n != 1 {
            return Err(BenchError::InvalidConfig("GEMV requires n=1"));
        }
        if self.measured_runs == 0 || self.measured_runs > 10_000 || self.warmup_runs > 10_000 {
            return Err(BenchError::InvalidConfig(
                "runs must be 1..=10000 and warmup 0..=10000",
            ));
        }
        if 2.0 * self.k as f64 * f64::from(f32::EPSILON) >= 1.0 {
            return Err(BenchError::InvalidConfig(
                "reduction too large for FP32 verification bound",
            ));
        }
        self.flops()?;
        let bytes = self.buffer_bytes()?;
        if bytes > self.max_buffer_bytes {
            return Err(BenchError::InvalidConfig(
                "input/output buffers exceed byte budget",
            ));
        }
        Ok(())
    }
    pub fn flops(&self) -> Result<u64, BenchError> {
        (self.m as u64)
            .checked_mul(self.k as u64)
            .and_then(|v| v.checked_mul(self.n as u64))
            .and_then(|v| v.checked_mul(2))
            .ok_or(BenchError::InvalidConfig("FLOP count overflow"))
    }
    pub fn buffer_bytes(&self) -> Result<u64, BenchError> {
        let a = self.m.checked_mul(self.k);
        let b = self.k.checked_mul(self.n);
        let c = self.m.checked_mul(self.n);
        a.and_then(|a| b.and_then(|b| a.checked_add(b)))
            .and_then(|ab| c.and_then(|c| ab.checked_add(c)))
            .and_then(|v| v.checked_mul(4))
            .and_then(|v| u64::try_from(v).ok())
            .ok_or(BenchError::InvalidConfig("buffer size overflow"))
    }
}

fn buffer(len: usize, offset: usize) -> Result<Vec<f32>, BenchError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(len)
        .map_err(|_| BenchError::AllocationFailed)?;
    // Small bounded deterministic values, independent of RNG/platform.
    values.extend((0..len).map(|i| (((i % 97) * 17 + offset) % 97) as f32 / 48.0 - 1.0));
    Ok(values)
}
fn metadata(shape: &[usize]) -> Result<TensorMetadata, BenchError> {
    Ok(TensorMetadata::contiguous(
        DType::F32,
        TensorShape::new(shape)?,
    )?)
}
/// Prepared deterministic inputs; useful for direct scalar Criterion measurements.
pub struct BenchmarkWorkload {
    config: BenchmarkConfig,
    a: Vec<f32>,
    b: Vec<f32>,
    out: Vec<f32>,
    a_meta: TensorMetadata,
    b_meta: TensorMetadata,
    out_meta: TensorMetadata,
}
impl BenchmarkWorkload {
    pub fn new(config: BenchmarkConfig) -> Result<Self, BenchError> {
        config.validate()?;
        let a = buffer(config.m * config.k, 0)?;
        let b = buffer(config.k * config.n, 11)?;
        let mut out = buffer(config.m * config.n, 0)?;
        out.fill(f32::NAN);
        let a_meta = metadata(&[config.m, config.k])?;
        let (b_meta, out_meta) = match config.operation {
            BenchOperation::Gemm => (
                metadata(&[config.k, config.n])?,
                metadata(&[config.m, config.n])?,
            ),
            BenchOperation::Gemv => (metadata(&[config.k])?, metadata(&[config.m])?),
        };
        Ok(Self {
            config,
            a,
            b,
            out,
            a_meta,
            b_meta,
            out_meta,
        })
    }
    /// Dispatch one operation, including selection/report overhead.
    pub fn run(&mut self, registry: &KernelRegistry) -> Result<SelectionReport, BenchError> {
        let a = TensorView::new(black_box(&self.a), self.a_meta.clone())?;
        let b = TensorView::new(black_box(&self.b), self.b_meta.clone())?;
        let mut out = TensorViewMut::new(&mut self.out, self.out_meta.clone())?;
        let request = match self.config.operation {
            BenchOperation::Gemm => Request::Gemm {
                a: &a,
                b: &b,
                out: &mut out,
            },
            BenchOperation::Gemv => Request::Gemv {
                a: &a,
                x: &b,
                out: &mut out,
            },
        };
        let result = registry.run(request)?;
        black_box(&self.out);
        Ok(result.report)
    }
    /// Direct scalar reference call; views are constructed here and their cost is included.
    pub fn run_direct(&mut self) -> Result<(), BenchError> {
        let a = TensorView::new(black_box(&self.a), self.a_meta.clone())?;
        let b = TensorView::new(black_box(&self.b), self.b_meta.clone())?;
        let mut out = TensorViewMut::new(&mut self.out, self.out_meta.clone())?;
        match self.config.operation {
            BenchOperation::Gemm => rci_kernels::scalar::gemm(&a, &b, &mut out)?,
            BenchOperation::Gemv => rci_kernels::scalar::gemv(&a, &b, &mut out)?,
        }
        black_box(&self.out);
        Ok(())
    }
    /// Independent f64 sums with a conservative FP32 forward-error bound.
    pub fn verify(&self) -> Result<Verification, BenchError> {
        let mut max_absolute_error = 0f64;
        let mut max_allowed_error = 0f64;
        let roundoff = 2.0 * self.config.k as f64 * f64::from(f32::EPSILON);
        for i in 0..self.config.m {
            for j in 0..self.config.n {
                let mut expected = 0f64;
                let mut sum_abs = 0f64;
                for p in 0..self.config.k {
                    let product = f64::from(self.a[i * self.config.k + p])
                        * f64::from(self.b[p * self.config.n + j]);
                    expected += product;
                    sum_abs += product.abs();
                }
                let index = i * self.config.n + j;
                let actual = self.out[index];
                let error = (f64::from(actual) - expected).abs();
                let allowed = 2e-6 + roundoff / (1.0 - roundoff) * sum_abs;
                if !actual.is_finite() || error > allowed {
                    return Err(BenchError::VerificationFailed {
                        index,
                        actual,
                        expected,
                    });
                }
                max_absolute_error = max_absolute_error.max(error);
                max_allowed_error = max_allowed_error.max(allowed);
            }
        }
        Ok(Verification {
            status: "passed",
            reference: "independent_f64_sums",
            absolute_floor: 2e-6,
            max_absolute_error,
            max_allowed_error,
        })
    }
    pub fn input_sha256(&self) -> String {
        let mut hash = Sha256::new();
        for (label, values) in [(b'a', &self.a), (b'b', &self.b)] {
            hash.update([label]);
            hash.update((values.len() as u64).to_le_bytes());
            for value in values {
                hash.update(value.to_le_bytes());
            }
        }
        format!("{:x}", hash.finalize())
    }
    pub fn output_checksum(&self) -> f64 {
        self.out.iter().map(|&v| f64::from(v)).sum()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Verification {
    pub status: &'static str,
    pub reference: &'static str,
    pub absolute_floor: f64,
    pub max_absolute_error: f64,
    pub max_allowed_error: f64,
}
#[derive(Debug, Clone, Serialize)]
pub struct Statistics {
    pub min_ns: f64,
    pub median_ns: f64,
    pub max_ns: f64,
    pub mean_ns: f64,
    pub population_stddev_ns: f64,
    pub median_gflops: f64,
}
impl Statistics {
    pub fn from_samples(samples: &[u64], flops: u64) -> Result<Self, BenchError> {
        if samples.is_empty() {
            return Err(BenchError::InvalidConfig("no timing samples"));
        }
        if samples.contains(&0) {
            return Err(BenchError::TimerResolution);
        }
        let mut sorted = samples.to_vec();
        sorted.sort_unstable();
        let len = sorted.len();
        let median_ns = if len % 2 == 0 {
            (sorted[len / 2 - 1] as f64 + sorted[len / 2] as f64) / 2.0
        } else {
            sorted[len / 2] as f64
        };
        let mean_ns = samples.iter().map(|&n| n as f64).sum::<f64>() / len as f64;
        let population_stddev_ns = (samples
            .iter()
            .map(|&n| (n as f64 - mean_ns).powi(2))
            .sum::<f64>()
            / len as f64)
            .sqrt();
        Ok(Self {
            min_ns: sorted[0] as f64,
            median_ns,
            max_ns: sorted[len - 1] as f64,
            mean_ns,
            population_stddev_ns,
            median_gflops: flops as f64 / median_ns,
        })
    }
}
#[derive(Debug, Clone, Serialize)]
pub struct MetricsReport {
    pub resident_bytes: Option<u64>,
    pub peak_resident_bytes: Option<u64>,
    pub minor_page_faults: Option<u64>,
    pub major_page_faults: Option<u64>,
}
impl From<MemoryMetrics> for MetricsReport {
    fn from(v: MemoryMetrics) -> Self {
        Self {
            resident_bytes: v.resident_bytes,
            peak_resident_bytes: v.peak_resident_bytes,
            minor_page_faults: v.minor_page_faults,
            major_page_faults: v.major_page_faults,
        }
    }
}
#[derive(Debug, Serialize)]
pub struct BenchmarkReport {
    pub schema_version: u32,
    pub engine: &'static str,
    pub engine_version: &'static str,
    pub category: &'static str,
    pub unix_timestamp_seconds: Option<u64>,
    pub config: BenchmarkConfig,
    pub buffer_bytes: u64,
    pub flops_per_run: u64,
    pub input_generator: &'static str,
    pub input_sha256: String,
    pub output_checksum: f64,
    pub build: BuildInfo,
    pub environment: Environment,
    pub hardware: HardwareInfo,
    pub selection: SelectionReport,
    pub verification: Verification,
    pub timing_scope: &'static str,
    pub preflight_kernel_runs: u32,
    pub measured_ns: Vec<u64>,
    pub statistics: Statistics,
    pub metrics_before: MetricsReport,
    pub metrics_after: MetricsReport,
    pub threads: u32,
    pub model: Option<String>,
    pub tokens: Option<u64>,
    pub reference_engine: Option<String>,
}

pub fn run(config: BenchmarkConfig) -> Result<BenchmarkReport, BenchError> {
    run_with_registry(config, &KernelRegistry::new())
}
/// Same benchmark scope and verification with explicit scalar/automatic registry.
pub fn run_with_registry(
    config: BenchmarkConfig,
    registry: &KernelRegistry,
) -> Result<BenchmarkReport, BenchError> {
    let mut workload = BenchmarkWorkload::new(config.clone())?;
    workload.run(registry)?;
    workload.verify()?;
    let input_sha256 = workload.input_sha256();
    let environment = Environment::capture();
    for _ in 0..config.warmup_runs {
        workload.run(registry)?;
    }
    let metrics_before = MemoryMetrics::capture().into();
    let mut measured_ns = Vec::with_capacity(config.measured_runs as usize);
    let mut selection = None;
    for _ in 0..config.measured_runs {
        let start = Instant::now();
        let report = workload.run(registry)?;
        let ns = u64::try_from(start.elapsed().as_nanos())
            .map_err(|_| BenchError::InvalidConfig("duration overflow"))?;
        measured_ns.push(ns);
        selection = Some(report);
    }
    let metrics_after = MemoryMetrics::capture().into();
    let verification = workload.verify()?;
    let flops_per_run = config.flops()?;
    let statistics = Statistics::from_samples(&measured_ns, flops_per_run)?;
    Ok(BenchmarkReport {
        schema_version: 1,
        engine: "rci",
        engine_version: env!("CARGO_PKG_VERSION"),
        category: "fp32_microkernel",
        unix_timestamp_seconds: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .ok()
            .map(|d| d.as_secs()),
        buffer_bytes: config.buffer_bytes()?,
        config,
        flops_per_run,
        input_generator: "rci_mod97_v1",
        input_sha256,
        output_checksum: workload.output_checksum(),
        build: BuildInfo::capture(),
        environment,
        hardware: registry.hardware_info().clone(),
        selection: selection.expect("validated nonzero measured runs"),
        verification,
        timing_scope: "view construction + dispatch + kernel + report construction + output black_box",
        preflight_kernel_runs: 1,
        measured_ns,
        statistics,
        metrics_before,
        metrics_after,
        threads: 1,
        model: None,
        tokens: None,
        reference_engine: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn verification_rejects_wrong_finite_results() {
        let mut workload = BenchmarkWorkload::new(BenchmarkConfig {
            m: 1,
            k: 1,
            n: 1,
            ..BenchmarkConfig::default()
        })
        .unwrap();
        workload.run_direct().unwrap();
        workload.out[0] += 1.0;
        assert!(matches!(
            workload.verify(),
            Err(BenchError::VerificationFailed { .. })
        ));
    }
}
