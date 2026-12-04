//! Compare original SIMD, per-call packing and automatic registry scopes.
use rci_bench::{BuildInfo, Environment};
use rci_hardware::HardwareInfo;
use rci_kernels::{
    registry::{KernelRegistry, Request},
    simd,
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
use sha2::{Digest, Sha256};
use std::{
    hint::black_box,
    time::{Instant, SystemTime, UNIX_EPOCH},
};
fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if cfg!(debug_assertions) {
        return Err("use --release for GEMM measurements".into());
    }
    if !simd::available() {
        return Err("native AVX2/NEON unavailable; packed GEMM benchmark not measured".into());
    }
    let registry = KernelRegistry::new();
    let mut cases = Vec::new();
    for (m, k, n) in [
        (1, 64, 64),
        (3, 64, 16),
        (4, 64, 16),
        (4, 64, 64),
        (7, 64, 64),
        (8, 63, 64),
        (8, 64, 16),
        (8, 64, 64),
        (16, 64, 64),
        (32, 64, 172),
        (64, 172, 64),
        (128, 64, 512),
        (31, 65, 33),
        (64, 128, 64),
        (64, 512, 512),
    ] {
        let make = |count: usize, seed: usize| {
            (0..count)
                .map(|i| ((i * 13 + seed * 7) % 97) as f32 / 37. - 1.)
                .collect::<Vec<_>>()
        };
        let a = make(m * k, 1);
        let b = make(k * n, 2);
        let mut hash = Sha256::new();
        for x in a.iter().chain(&b) {
            hash.update(x.to_le_bytes());
        }
        let input_sha256 = format!("{:x}", hash.finalize());
        let a = TensorView::new(&a, meta(&[m, k]))?;
        let b = TensorView::new(&b, meta(&[k, n]))?;
        let mut outputs = [vec![0.; m * n], vec![0.; m * n], vec![0.; m * n]];
        let mut samples = [Vec::new(), Vec::new(), Vec::new()];
        let mut selection = None;
        for iteration in 0..60 {
            for mode in if iteration % 2 == 0 {
                [0, 1, 2]
            } else {
                [2, 1, 0]
            } {
                let start = Instant::now();
                let mut out = TensorViewMut::new(&mut outputs[mode], meta(&[m, n]))?;
                let request = Request::Gemm {
                    a: &a,
                    b: &b,
                    out: &mut out,
                };
                match mode {
                    0 => {
                        black_box(simd::run(request)?);
                    }
                    1 => {
                        black_box(simd::run_packed(request)?);
                    }
                    _ => {
                        selection = Some(black_box(registry.run(request)?).report);
                    }
                }
                black_box(&outputs[mode]);
                let elapsed = u64::try_from(start.elapsed().as_nanos())?;
                if iteration >= 10 {
                    samples[mode].push(elapsed);
                }
            }
        }
        for output in &outputs[1..] {
            assert!(
                output
                    .iter()
                    .zip(&outputs[0])
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
        // Run phase instrumentation separately from ordinary latency samples.
        let profile = simd::profile_packed(Request::Gemm {
            a: &a,
            b: &b,
            out: &mut TensorViewMut::new(&mut outputs[1], meta(&[m, n]))?,
        })?;
        assert!(
            outputs[1]
                .iter()
                .zip(&outputs[0])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        let medians: Vec<f64> = samples
            .iter()
            .map(|s| {
                let mut s = s.clone();
                s.sort_unstable();
                (s[24] as f64 + s[25] as f64) / 2.
            })
            .collect();
        cases.push(serde_json::json!({"dimensions":[m,k,n],"input_sha256":input_sha256,
            "baseline_simd_ns":samples[0],"packed_simd_ns":samples[1],"automatic_registry_ns":samples[2],
            "median_ns":medians,"baseline_over_packed":medians[0]/medians[1],
            "selection":selection,"verified_output_checksum":outputs[0].iter().map(|&x|f64::from(x)).sum::<f64>()}));
        cases.last_mut().unwrap()["separate_instrumented_profile"] = serde_json::json!({"packing_ns":profile.packing_ns,"compute_with_tile_copies_ns":profile.compute_ns,"packed_panels":profile.panels,
            "scope":"One extra instrumented invocation outside normal samples; per-panel clocks perturb timings. Packing excludes entry validation/stack initialization; compute includes sum staging, native microkernels and result copies. Not an additive decomposition of uninstrumented latency."});
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({"schema_version":1,
        "unix_timestamp_seconds":SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        "build":BuildInfo::capture(),"environment":Environment::capture(),"hardware":HardwareInfo::detect(),
        "warmup_runs_per_mode":10,"measured_runs_per_mode":50,
        "mode_order":["original_simd","packed_simd","automatic_registry"],
        "scope":"Single-thread checked entry point including output view construction and per-call stack packing. Automatic mode also includes registry validation, selection and report allocation. Excludes payload allocation/initialization, verification, checksum and serialization. Alternating order, shared host, no fixed frequency or affinity. Original SIMD function remains an explicit baseline even when automatic dispatch selects packing.",
        "stack_payload_scope":"Packed explicit FP32 arrays only; excludes compiler frame/spill overhead. No heap packing allocation or caller workspace.","cases":cases}))?
    );
    Ok(())
}
