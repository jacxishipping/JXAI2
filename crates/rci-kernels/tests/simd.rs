use rci_kernels::{
    KernelError,
    registry::{Backend, KernelRegistry, Rejection, Request},
    scalar, simd,
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
fn meta(dims: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(dims).unwrap()).unwrap()
}
fn view<'a>(data: &'a [f32], dims: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(data, meta(dims)).unwrap()
}
fn out<'a>(data: &'a mut [f32], dims: &[usize]) -> TensorViewMut<'a, f32> {
    TensorViewMut::new(data, meta(dims)).unwrap()
}
fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 13 + seed * 7) % 97) as f32 - 48.) / 37.)
        .collect()
}
fn reduction_close(actual: f32, reference: f32, sum_abs: f64, k: usize) {
    let allowance = 4. * k as f64 * f64::from(f32::EPSILON) * sum_abs + 1e-6;
    assert!(
        (f64::from(actual) - f64::from(reference)).abs() <= allowance,
        "{actual} != {reference}, allowance {allowance}"
    );
}
#[test]
fn vectors_cover_every_tail_and_unaligned_start_without_touching_guards() {
    for n in (0..66).chain([127, 128, 129, 513]) {
        for offset in 1..9 {
            let a = data(n + offset + 1, 1);
            let b = data(n + offset + 1, 2);
            let av = view(&a[offset..offset + n], &[n]);
            let bv = view(&b[offset..offset + n], &[n]);
            for operation in 0..4 {
                let mut actual = vec![12345.; n + offset + 1];
                let mut expected = vec![0.; n];
                let request = |output| match operation {
                    0 => Request::Add {
                        a: &av,
                        b: &bv,
                        out: output,
                    },
                    1 => Request::Multiply {
                        a: &av,
                        b: &bv,
                        out: output,
                    },
                    _ => Request::Scale {
                        input: &av,
                        factor: -1.25,
                        out: output,
                    },
                };
                if operation == 3 {
                    let a2 = view(&a[offset..offset + n], &[1, n]);
                    let b2 = view(&b[offset..offset + n], &[1, n]);
                    let mut ov = out(&mut actual[offset..offset + n], &[1, n]);
                    let result = simd::run(Request::AddRows {
                        a: &a2,
                        b: &b2,
                        out: &mut ov,
                    });
                    if !simd::available() {
                        assert!(matches!(result, Err(KernelError::KernelUnavailable)));
                        continue;
                    }
                    result.unwrap();
                    for i in 0..n {
                        expected[i] = a[offset + i] + b[offset + i];
                    }
                } else {
                    let mut ov = out(&mut actual[offset..offset + n], &[n]);
                    let result = simd::run(request(&mut ov));
                    if !simd::available() {
                        assert!(matches!(result, Err(KernelError::KernelUnavailable)));
                        continue;
                    }
                    result.unwrap();
                    let mut ev = out(&mut expected, &[n]);
                    match operation {
                        0 => scalar::elementwise(scalar::BinaryOp::Add, &av, &bv, &mut ev),
                        1 => scalar::elementwise(scalar::BinaryOp::Multiply, &av, &bv, &mut ev),
                        _ => scalar::scale(&av, -1.25, &mut ev),
                    }
                    .unwrap();
                }
                assert_eq!(&actual[offset..offset + n], expected);
                assert!(
                    actual[..offset]
                        .iter()
                        .chain(&actual[offset + n..])
                        .all(|&x| x == 12345.)
                );
            }
            let actual = simd::run(Request::Dot { a: &av, b: &bv });
            if simd::available() {
                let expected = scalar::dot(&av, &bv).unwrap();
                let sum_abs = (0..n)
                    .map(|i| f64::from(a[offset + i]) * f64::from(b[offset + i]))
                    .map(f64::abs)
                    .sum();
                reduction_close(actual.unwrap().unwrap(), expected, sum_abs, n);
            } else {
                assert!(matches!(actual, Err(KernelError::KernelUnavailable)));
            }
        }
    }
}
#[test]
fn matrix_products_cover_empty_reductions_odd_dimensions_and_all_vector_tails() {
    if !simd::available() {
        return;
    }
    for m in [0, 1, 2, 5] {
        for k in [0, 1, 3, 7, 8, 9, 15, 16, 17, 65] {
            let a = data(m * k + 1, 1);
            let x = data(k + 1, 3);
            let av = view(&a[1..], &[m, k]);
            let xv = view(&x[1..], &[k]);
            let mut actual = vec![12345.; m + 2];
            let mut expected = vec![0.; m];
            simd::run(Request::Gemv {
                a: &av,
                x: &xv,
                out: &mut out(&mut actual[1..m + 1], &[m]),
            })
            .unwrap();
            scalar::gemv(&av, &xv, &mut out(&mut expected, &[m])).unwrap();
            assert_eq!(actual[0], 12345.);
            assert_eq!(actual[m + 1], 12345.);
            for i in 0..m {
                let sum_abs = (0..k)
                    .map(|p| (f64::from(a[1 + i * k + p]) * f64::from(x[1 + p])).abs())
                    .sum();
                reduction_close(actual[1 + i], expected[i], sum_abs, k);
            }
            for n in [0, 1, 3, 7, 8, 9, 15, 16, 17] {
                let b = data(k * n + 1, 2);
                let bv = view(&b[1..], &[k, n]);
                let mut actual = vec![12345.; m * n + 2];
                let mut expected = vec![0.; m * n];
                simd::run(Request::Gemm {
                    a: &av,
                    b: &bv,
                    out: &mut out(&mut actual[1..m * n + 1], &[m, n]),
                })
                .unwrap();
                scalar::gemm(&av, &bv, &mut out(&mut expected, &[m, n])).unwrap();
                assert_eq!(&actual[1..m * n + 1], expected);
                assert_eq!(actual[0], 12345.);
                assert_eq!(actual[m * n + 1], 12345.);
            }
        }
    }
}
#[test]
fn automatic_dispatch_selects_only_usable_compiled_backends_and_scalar_can_be_forced() {
    let registry = KernelRegistry::new();
    let scalar = KernelRegistry::scalar();
    let data = data(33, 1);
    let v = view(&data, &[33]);
    let result = registry.run(Request::Dot { a: &v, b: &v }).unwrap();
    let expected = scalar.run(Request::Dot { a: &v, b: &v }).unwrap();
    assert_eq!(expected.report.selected.id, "scalar.f32.dot");
    let backend = if simd::available() {
        Backend::Simd
    } else {
        Backend::Scalar
    };
    assert_eq!(result.report.selected.backend, backend);
    assert!(
        result
            .report
            .candidates
            .iter()
            .any(|c| c.id == result.report.selected.id && c.eligible)
    );
    for &feature in result.report.selected.required_features {
        assert!(
            registry
                .hardware_info()
                .features
                .iter()
                .any(|f| f.name == feature && f.process_usable == Some(true))
        );
    }
    assert_eq!(
        registry.descriptors().count(),
        if cfg!(any(target_arch = "x86_64", target_arch = "aarch64")) {
            26
        } else {
            18
        }
    );
    reduction_close(
        result.scalar_value.unwrap(),
        expected.scalar_value.unwrap(),
        data.iter().map(|&v| f64::from(v) * f64::from(v)).sum(),
        33,
    );
}
#[test]
fn strided_requests_fall_back_and_direct_simd_rejects_without_writes() {
    let data = data(34, 1);
    let strided = TensorView::new(
        &data,
        TensorMetadata::strided(DType::F32, TensorShape::new(&[17]).unwrap(), &[2]).unwrap(),
    )
    .unwrap();
    let mut actual = [99.; 17];
    let result = simd::run(Request::Scale {
        input: &strided,
        factor: 2.,
        out: &mut out(&mut actual, &[17]),
    });
    assert!(matches!(result, Err(KernelError::InvalidLayout { .. })));
    assert_eq!(actual, [99.; 17]);
    let result = KernelRegistry::new()
        .run(Request::Scale {
            input: &strided,
            factor: 2.,
            out: &mut out(&mut actual, &[17]),
        })
        .unwrap();
    assert_eq!(result.report.selected.backend, Backend::Scalar);
    for candidate in result
        .report
        .candidates
        .iter()
        .filter(|c| c.id != "scalar.f32.scale")
    {
        assert!(candidate.rejections.contains(&Rejection::Layout));
    }
    for i in 0..17 {
        assert_eq!(actual[i], data[2 * i] * 2.);
    }
}
#[test]
fn invalid_shapes_and_unsupported_operations_preserve_output() {
    let data = [1.; 17];
    let input = view(&data, &[17]);
    let short = view(&data[..16], &[16]);
    let mut actual = [99.; 17];
    assert!(matches!(
        simd::run(Request::Add {
            a: &input,
            b: &short,
            out: &mut out(&mut actual, &[17])
        }),
        Err(KernelError::ShapeMismatch { .. })
    ));
    assert_eq!(actual, [99.; 17]);
    assert!(matches!(
        simd::run(Request::RmsNorm {
            input: &input,
            weight: &input,
            epsilon: 1e-5,
            out: &mut out(&mut actual, &[17])
        }),
        Err(KernelError::KernelUnavailable)
    ));
    assert_eq!(actual, [99.; 17]);
}
#[test]
fn ieee_special_values_and_signed_zero_are_not_replaced_by_finite_approximations() {
    if !simd::available() {
        return;
    }
    let mut a = [1.; 17];
    a[0] = f32::NAN;
    a[7] = f32::INFINITY;
    a[8] = f32::NEG_INFINITY;
    a[15] = -0.;
    a[16] = 0.;
    let b = [2.; 17];
    let mut expected = [0.; 17];
    let mut actual = [0.; 17];
    scalar::elementwise(
        scalar::BinaryOp::Multiply,
        &view(&a, &[17]),
        &view(&b, &[17]),
        &mut out(&mut expected, &[17]),
    )
    .unwrap();
    simd::run(Request::Multiply {
        a: &view(&a, &[17]),
        b: &view(&b, &[17]),
        out: &mut out(&mut actual, &[17]),
    })
    .unwrap();
    for (a, b) in actual.into_iter().zip(expected) {
        assert!(a.is_nan() && b.is_nan() || a.to_bits() == b.to_bits());
    }
}
