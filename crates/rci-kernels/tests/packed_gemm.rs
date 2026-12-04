use rci_kernels::{
    KernelError,
    registry::{KernelRegistry, Rejection, Request},
    simd,
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}
fn view<'a>(x: &'a [f32], d: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(x, meta(d)).unwrap()
}
fn output<'a>(x: &'a mut [f32], d: &[usize]) -> TensorViewMut<'a, f32> {
    TensorViewMut::new(x, meta(d)).unwrap()
}
fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 13 + seed * 7) % 97) as f32 / 37. - 1.)
        .collect()
}
#[test]
fn packed_tiles_match_original_simd_bitwise_across_rows_columns_depths_and_offsets() {
    for m in [0, 1, 3, 4, 5, 8, 9] {
        for k in [0, 1, 31, 63, 64, 65, 127, 128, 129] {
            for n in [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 65] {
                let a = data(m * k + 3, 1);
                let b = data(k * n + 5, 2);
                let av = view(&a[1..1 + m * k], &[m, k]);
                let bv = view(&b[3..3 + k * n], &[k, n]);
                let mut actual = vec![12345.; m * n + 5];
                let mut expected = vec![0.; m * n];
                let result = simd::run_packed(Request::Gemm {
                    a: &av,
                    b: &bv,
                    out: &mut output(&mut actual[2..2 + m * n], &[m, n]),
                });
                if !simd::available() {
                    assert!(matches!(result, Err(KernelError::KernelUnavailable)));
                    assert!(actual.iter().all(|&x| x == 12345.));
                    continue;
                }
                result.unwrap();
                simd::run(Request::Gemm {
                    a: &av,
                    b: &bv,
                    out: &mut output(&mut expected, &[m, n]),
                })
                .unwrap();
                assert_eq!(actual[..2], [12345.; 2]);
                assert_eq!(actual[2 + m * n..], [12345.; 3]);
                for (i, (a, b)) in actual[2..2 + m * n].iter().zip(&expected).enumerate() {
                    assert_eq!(a.to_bits(), b.to_bits(), "shape {m},{k},{n}, cell {i}");
                }
            }
        }
    }
}
#[test]
fn ieee_values_and_padded_tails_do_not_contaminate_other_output_cells() {
    if !simd::available() {
        return;
    }
    let (m, k, n) = (5, 65, 17);
    let values = [
        0.,
        -0.,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        f32::MIN_POSITIVE,
        f32::from_bits(1),
        -2.,
        3.,
    ];
    let a = (0..m * k)
        .map(|i| values[i % values.len()])
        .collect::<Vec<_>>();
    let b = data(k * n, 3);
    let av = view(&a, &[m, k]);
    let bv = view(&b, &[k, n]);
    let mut actual = vec![0.; m * n];
    let mut expected = actual.clone();
    simd::run_packed(Request::Gemm {
        a: &av,
        b: &bv,
        out: &mut output(&mut actual, &[m, n]),
    })
    .unwrap();
    simd::run(Request::Gemm {
        a: &av,
        b: &bv,
        out: &mut output(&mut expected, &[m, n]),
    })
    .unwrap();
    for (a, b) in actual.iter().zip(&expected) {
        assert!((a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits());
    }
}
#[test]
fn invalid_shapes_layouts_and_unsupported_operations_preserve_outputs() {
    let a = view(&[1.; 4], &[2, 2]);
    let b = view(&[2.; 6], &[3, 2]);
    let mut out = [91.; 4];
    assert!(
        simd::run_packed(Request::Gemm {
            a: &a,
            b: &b,
            out: &mut output(&mut out, &[2, 2])
        })
        .is_err()
    );
    assert_eq!(out, [91.; 4]);
    let strided = TensorView::new(
        &[1.; 7],
        TensorMetadata::strided(DType::F32, TensorShape::new(&[2, 2]).unwrap(), &[4, 2]).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        simd::run_packed(Request::Gemm {
            a: &strided,
            b: &a,
            out: &mut output(&mut out, &[2, 2])
        }),
        Err(KernelError::InvalidLayout { .. })
    ));
    assert_eq!(out, [91.; 4]);
    assert!(
        simd::run_packed(Request::Scale {
            input: &a,
            factor: 2.,
            out: &mut output(&mut out, &[2, 2])
        })
        .is_err()
    );
    assert_eq!(out, [91.; 4]);
}
#[test]
fn dispatch_reports_shape_gates_stack_payload_and_fallback() {
    let registry = KernelRegistry::new();
    for (m, k, n, packed) in [
        (1, 64, 16, false),
        (3, 64, 16, false),
        (4, 63, 16, false),
        (4, 64, 15, false),
        (4, 64, 16, false),
        (7, 64, 16, false),
        (8, 64, 16, true),
        (9, 65, 17, true),
    ] {
        let a = data(m * k, 1);
        let b = data(k * n, 2);
        let mut out = vec![0.; m * n];
        let report = registry
            .run(Request::Gemm {
                a: &view(&a, &[m, k]),
                b: &view(&b, &[k, n]),
                out: &mut output(&mut out, &[m, n]),
            })
            .unwrap()
            .report;
        assert_eq!(
            report.selected.id.ends_with("gemm_packed"),
            packed && simd::available()
        );
        if packed && simd::available() {
            assert_eq!(report.selected.minimum_dimensions, &[8, 64, 16]);
            assert_eq!(
                report.selected.stack_payload_bytes,
                simd::PACKED_STACK_BYTES
            );
            assert_eq!(report.workspace_bytes, 0);
        } else if let Some(candidate) = report
            .candidates
            .iter()
            .find(|c| c.id.ends_with("gemm_packed"))
        {
            assert!(!candidate.eligible);
            if !packed {
                assert!(candidate.rejections.contains(&Rejection::Shape));
            }
        }
    }
}

#[test]
fn packed_output_matches_scalar_oracle_and_profile_uses_the_same_computation() {
    if !simd::available() {
        return;
    }
    for (m, k, n) in [(4, 64, 16), (7, 129, 33), (16, 172, 64)] {
        let a = data(m * k, 1);
        let b = data(k * n, 2);
        let av = view(&a, &[m, k]);
        let bv = view(&b, &[k, n]);
        let mut actual = vec![0.; m * n];
        let mut expected = actual.clone();
        let profile = simd::profile_packed(Request::Gemm {
            a: &av,
            b: &bv,
            out: &mut output(&mut actual, &[m, n]),
        })
        .unwrap();
        rci_kernels::scalar::gemm(&av, &bv, &mut output(&mut expected, &[m, n])).unwrap();
        for (a, b) in actual.iter().zip(&expected) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        let nr = if cfg!(target_arch = "x86_64") { 16 } else { 8 };
        assert_eq!(profile.panels, k.div_ceil(64) * n.div_ceil(nr));
    }
}
