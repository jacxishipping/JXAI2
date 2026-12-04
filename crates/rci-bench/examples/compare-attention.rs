//! Checked registry attention comparison; allocation and verification excluded.
use rci_bench::{BuildInfo, Environment};
use rci_hardware::HardwareInfo;
use rci_kernels::{
    CausalConfig,
    registry::{KernelRegistry, Request},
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
    let registry = KernelRegistry::scalar();
    let mut cases = Vec::new();
    for (tokens, keys, heads, groups, d, e) in [
        (32, 32, 8, 4, 8, 8),
        (128, 128, 8, 4, 8, 8),
        (64, 512, 8, 2, 32, 32),
        (1, 2048, 8, 1, 32, 32),
        (1, 16, 8, 4, 8, 8),
    ] {
        let make = |n, seed| {
            (0..n)
                .map(|i| ((i * 7 + seed) % 29) as f32 / 8. - 1.)
                .collect::<Vec<_>>()
        };
        let q = make(tokens * heads * d, 1);
        let k = make(keys * groups * d, 3);
        let v = make(keys * groups * e, 7);
        let mut hash = Sha256::new();
        for x in q.iter().chain(&k).chain(&v) {
            hash.update(x.to_le_bytes());
        }
        let hash = format!("{:x}", hash.finalize());
        let q = TensorView::new(&q, meta(&[tokens, heads, d]))?;
        let k = TensorView::new(&k, meta(&[keys, groups, d]))?;
        let v = TensorView::new(&v, meta(&[keys, groups, e]))?;
        let cfg = CausalConfig::new(
            1. / (d as f32).sqrt(),
            (keys - tokens) as u32,
            0,
            keys as u32,
        )?;
        let mut reference = vec![0.; tokens * heads * e];
        let mut online = reference.clone();
        let mut rs = vec![0.; keys];
        let mut os = vec![0.; e + keys.min(32)];
        let mut run = |optimized: bool| {
            let (scratch, data) = if optimized {
                (&mut os, &mut online)
            } else {
                (&mut rs, &mut reference)
            };
            let mut out = TensorViewMut::new(data, meta(&[tokens, heads, e])).unwrap();
            if optimized {
                registry.run(Request::OnlineAttention {
                    q: &q,
                    k: &k,
                    v: &v,
                    config: cfg,
                    workspace: scratch,
                    out: &mut out,
                })
            } else {
                registry.run(Request::CausalAttention {
                    q: &q,
                    k: &k,
                    v: &v,
                    config: cfg,
                    workspace: scratch,
                    out: &mut out,
                })
            }
        };
        let rreport = run(false)?.report;
        let oreport = run(true)?.report;
        for _ in 0..3 {
            run(false)?;
            run(true)?;
        }
        let mut samples = [Vec::new(), Vec::new()];
        for i in 0..20 {
            for optimized in if i % 2 == 0 {
                [false, true]
            } else {
                [true, false]
            } {
                let begin = Instant::now();
                let result = run(optimized)?;
                black_box(result);
                samples[usize::from(optimized)].push(u64::try_from(begin.elapsed().as_nanos())?);
            }
        }
        let mut max_error = 0f32;
        for (&a, &b) in reference.iter().zip(&online) {
            assert!(a.is_finite() && b.is_finite() && (a - b).abs() <= 2e-6 * (1. + a.abs()));
            max_error = max_error.max((a - b).abs());
        }
        let median = |s: &[u64]| {
            let mut s = s.to_vec();
            s.sort_unstable();
            (s[9] as f64 + s[10] as f64) / 2.
        };
        let rm = median(&samples[0]);
        let om = median(&samples[1]);
        cases.push(
            serde_json::json!({"dimensions":[tokens,keys,heads,groups,d,e],"input_sha256":hash,
            "reference_selection":rreport,"online_selection":oreport,
            "reference_measured_ns":samples[0],"online_measured_ns":samples[1],
            "reference_median_ns":rm,"online_median_ns":om,"reference_over_online_ratio":rm/om,
            "maximum_output_absolute_error":max_error,
            "reference_scratch_bytes":rs.len()*8,"online_scratch_bytes":os.len()*8,
            "reference_checksum":reference.iter().map(|&x|f64::from(x)).sum::<f64>(),
            "online_checksum":online.iter().map(|&x|f64::from(x)).sum::<f64>()}),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({"schema_version":1,
        "unix_timestamp_seconds":SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        "build":BuildInfo::capture(),"environment":Environment::capture(),"hardware":HardwareInfo::detect(),
        "scope":"Single-thread checked scalar registry attention including output-view construction, validation, report allocation, dispatch and result observation; excludes payload allocation, initialization, verification, warmup and JSON serialization. Alternating order; no model or llama.cpp timing.",
        "generator":"((index*7+seed)%29)/8-1; Q seed1,K seed3,V seed7",
        "warmup_runs_per_backend":3,"measured_runs_per_backend":20,"cases":cases}))?
    );
    Ok(())
}
