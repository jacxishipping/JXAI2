use crate::CpuFeature;

type Discovery = (Option<String>, Option<String>, Vec<CpuFeature>);

#[cfg(target_arch = "x86_64")]
pub(crate) fn detect() -> Discovery {
    let cpuid = raw_cpuid::CpuId::new();
    let base = cpuid.get_feature_info();
    let extended = cpuid.get_extended_feature_info();
    macro_rules! feature {
        ($name:tt, $advertised:expr) => {
            CpuFeature {
                name: $name,
                hardware_advertised: $advertised,
                process_usable: Some(std::arch::is_x86_feature_detected!($name)),
                enabled_at_compile_time: cfg!(target_feature = $name),
            }
        };
    }
    (
        cpuid.get_vendor_info().map(|v| v.as_str().to_owned()),
        cpuid
            .get_processor_brand_string()
            .map(|v| v.as_str().trim().to_owned())
            .filter(|s| !s.is_empty()),
        vec![
            feature!("sse2", base.as_ref().map(|f| f.has_sse2())),
            feature!("avx", base.as_ref().map(|f| f.has_avx())),
            feature!("avx2", extended.as_ref().map(|f| f.has_avx2())),
            feature!("fma", base.as_ref().map(|f| f.has_fma())),
            feature!("avx512f", extended.as_ref().map(|f| f.has_avx512f())),
        ],
    )
}

#[cfg(target_arch = "aarch64")]
pub(crate) fn detect() -> Discovery {
    macro_rules! feature {
        ($name:tt) => {
            CpuFeature {
                name: $name,
                hardware_advertised: None,
                process_usable: Some(std::arch::is_aarch64_feature_detected!($name)),
                enabled_at_compile_time: cfg!(target_feature = $name),
            }
        };
    }
    (
        None,
        None,
        vec![feature!("neon"), feature!("sve"), feature!("sve2")],
    )
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
pub(crate) fn detect() -> Discovery {
    (None, None, Vec::new())
}
