use rci_kernels::{
    KernelError,
    scalar::{self, BinaryOp},
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};

fn metadata(shape: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(shape).unwrap()).unwrap()
}
fn view<'a>(data: &'a [f32], shape: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(data, metadata(shape)).unwrap()
}
fn output<'a>(data: &'a mut [f32], shape: &[usize]) -> TensorViewMut<'a, f32> {
    TensorViewMut::new(data, metadata(shape)).unwrap()
}
fn close(actual: f32, expected: f64) {
    let tolerance = 2e-6 + 2e-5 * expected.abs();
    assert!(
        (actual as f64 - expected).abs() <= tolerance,
        "{actual} != {expected}"
    );
}

#[test]
fn vector_operations_match_exact_fixtures() {
    let a = view(&[1., -2., 3.], &[3]);
    let b = view(&[4., 5., -6.], &[3]);
    let mut data = [99.; 3];
    scalar::elementwise(BinaryOp::Add, &a, &b, &mut output(&mut data, &[3])).unwrap();
    assert_eq!(data, [5., 3., -3.]);
    scalar::elementwise(BinaryOp::Multiply, &a, &b, &mut output(&mut data, &[3])).unwrap();
    assert_eq!(data, [4., -10., -18.]);
    scalar::scale(&a, -2., &mut output(&mut data, &[3])).unwrap();
    assert_eq!(data, [-2., 4., -6.]);
    assert_eq!(scalar::dot(&a, &b).unwrap(), -24.);
}

#[test]
fn matrix_products_match_hand_computed_rectangular_fixtures() {
    let a = view(&[1., 2., 3., 4., 5., 6.], &[2, 3]);
    let b = view(&[7., 8., 9., 10., 11., 12.], &[3, 2]);
    let mut c = [f32::NAN; 4];
    scalar::gemm(&a, &b, &mut output(&mut c, &[2, 2])).unwrap();
    assert_eq!(c, [58., 64., 139., 154.]);
    let mut y = [f32::NAN; 2];
    scalar::gemv(&a, &view(&[2., -1., 3.], &[3]), &mut output(&mut y, &[2])).unwrap();
    assert_eq!(y, [9., 21.]);
}

#[test]
fn gemm_supports_transposed_inputs_and_padded_output() {
    let a_meta =
        TensorMetadata::strided(DType::F32, TensorShape::new(&[2, 3]).unwrap(), &[1, 2]).unwrap();
    let a = TensorView::new(&[1., 4., 2., 5., 3., 6.], a_meta).unwrap();
    let b = view(&[7., 8., 9., 10., 11., 12.], &[3, 2]);
    let c_meta =
        TensorMetadata::strided(DType::F32, TensorShape::new(&[2, 2]).unwrap(), &[3, 1]).unwrap();
    let mut c = [-99.; 7];
    scalar::gemm(&a, &b, &mut TensorViewMut::new(&mut c, c_meta).unwrap()).unwrap();
    assert_eq!(c, [58., 64., -99., 139., 154., -99., -99.]);
}

#[test]
fn strided_vectors_and_broadcast_inputs_are_supported() {
    let meta = TensorMetadata::strided(DType::F32, TensorShape::new(&[3]).unwrap(), &[2]).unwrap();
    let broadcast_meta =
        TensorMetadata::strided(DType::F32, TensorShape::new(&[3]).unwrap(), &[0]).unwrap();
    let a = TensorView::new(&[1., 99., 2., 99., 3.], meta.clone()).unwrap();
    let b = TensorView::new(&[2.], broadcast_meta).unwrap();
    let mut c = [99.; 6];
    scalar::elementwise(
        BinaryOp::Multiply,
        &a,
        &b,
        &mut TensorViewMut::new(&mut c, meta.clone()).unwrap(),
    )
    .unwrap();
    assert_eq!(c, [2., 99., 4., 99., 6., 99.]);
    assert_eq!(scalar::dot(&a, &b).unwrap(), 12.);
    scalar::gemv(
        &view(&[1., 2., 3., 4., 5., 6., 7., 8., 9.], &[3, 3]),
        &b,
        &mut TensorViewMut::new(&mut c, meta).unwrap(),
    )
    .unwrap();
    assert_eq!(c, [12., 99., 30., 99., 48., 99.]);
}

#[test]
fn rms_norm_matches_f64_formula_and_zero_fixture() {
    let x = [1f32, -2., 3., -4.];
    let weights = [1f32, 0.5, -1., 2.];
    let epsilon = 1e-5f32;
    let mut y = [99.; 4];
    scalar::rms_norm(
        &view(&x, &[4]),
        &view(&weights, &[4]),
        epsilon,
        &mut output(&mut y, &[4]),
    )
    .unwrap();
    let rms = (7.5 + epsilon as f64).sqrt();
    for i in 0..4 {
        close(y[i], x[i] as f64 / rms * weights[i] as f64);
    }
    scalar::rms_norm(
        &view(&[0.; 4], &[4]),
        &view(&weights, &[4]),
        epsilon,
        &mut output(&mut y, &[4]),
    )
    .unwrap();
    assert!(y.iter().all(|&n| n == 0.));
}

#[test]
fn empty_dimensions_and_zero_reductions_are_defined() {
    let empty = view(&[], &[0]);
    assert_eq!(scalar::dot(&empty, &empty).unwrap(), 0.);
    scalar::elementwise(BinaryOp::Add, &empty, &empty, &mut output(&mut [], &[0])).unwrap();
    scalar::scale(&empty, 2., &mut output(&mut [], &[0])).unwrap();
    scalar::rms_norm(&empty, &empty, 1e-5, &mut output(&mut [], &[0])).unwrap();
    let mut c = [f32::NAN; 6];
    scalar::gemm(
        &view(&[], &[2, 0]),
        &view(&[], &[0, 3]),
        &mut output(&mut c, &[2, 3]),
    )
    .unwrap();
    assert_eq!(c, [0.; 6]);
    let mut y = [f32::NAN; 2];
    scalar::gemv(&view(&[], &[2, 0]), &empty, &mut output(&mut y, &[2])).unwrap();
    assert_eq!(y, [0.; 2]);
    // These must return immediately despite a huge unused dimension.
    scalar::gemm(
        &view(&[], &[usize::MAX, 0]),
        &view(&[], &[0, 0]),
        &mut output(&mut [], &[usize::MAX, 0]),
    )
    .unwrap();
    scalar::gemm(
        &view(&[], &[0, 0]),
        &view(&[], &[0, usize::MAX]),
        &mut output(&mut [], &[0, usize::MAX]),
    )
    .unwrap();
    scalar::gemv(&view(&[], &[0, 0]), &empty, &mut output(&mut [], &[0])).unwrap();
}

#[test]
fn invalid_dimensions_leave_outputs_untouched() {
    let a = view(&[1., 2.], &[2]);
    let b = view(&[3.], &[1]);
    let mut data = [42.; 2];
    assert!(scalar::elementwise(BinaryOp::Add, &a, &b, &mut output(&mut data, &[2])).is_err());
    assert!(scalar::scale(&b, 2., &mut output(&mut data, &[2])).is_err());
    assert!(scalar::dot(&a, &b).is_err());
    assert!(
        scalar::gemm(
            &view(&[1., 2.], &[1, 2]),
            &view(&[1.], &[1, 1]),
            &mut output(&mut data, &[1, 2])
        )
        .is_err()
    );
    assert!(
        scalar::gemm(
            &view(&[1.], &[1, 1]),
            &view(&[1.], &[1, 1]),
            &mut output(&mut data, &[1, 2])
        )
        .is_err()
    );
    assert!(scalar::gemv(&view(&[1., 2.], &[1, 2]), &b, &mut output(&mut data, &[2])).is_err());
    assert!(scalar::gemv(&view(&[1., 2.], &[1, 2]), &a, &mut output(&mut data, &[2])).is_err());
    assert!(scalar::rms_norm(&a, &b, 1e-5, &mut output(&mut data, &[2])).is_err());
    for epsilon in [0., -1., f32::NAN, f32::INFINITY] {
        assert_eq!(
            scalar::rms_norm(&a, &a, epsilon, &mut output(&mut data, &[2])),
            Err(KernelError::InvalidEpsilon)
        );
    }
    assert_eq!(data, [42.; 2]);
}

#[test]
fn ranks_are_not_silently_reinterpreted() {
    let scalar_value = view(&[1.], &[]);
    let vector = view(&[1.], &[1]);
    let mut data = [42.];
    assert!(matches!(
        scalar::dot(&scalar_value, &vector),
        Err(KernelError::InvalidRank { .. })
    ));
    assert!(
        scalar::elementwise(BinaryOp::Add, &vector, &vector, &mut output(&mut data, &[])).is_err()
    );
    assert!(scalar::scale(&scalar_value, 2., &mut output(&mut data, &[1])).is_err());
    assert!(scalar::gemm(&vector, &vector, &mut output(&mut data, &[1, 1])).is_err());
    assert!(scalar::gemv(&vector, &vector, &mut output(&mut data, &[1])).is_err());
    assert!(scalar::rms_norm(&scalar_value, &vector, 1e-5, &mut output(&mut data, &[1])).is_err());
    assert_eq!(data, [42.]);
}

#[test]
fn matrix_shape_sweep_matches_independent_f64_reference() {
    for m in 0..5 {
        for k in 0..6 {
            for n in 0..5 {
                let a: Vec<f32> = (0..m * k)
                    .map(|i| ((i * 7 % 19) as f32 - 9.) / 7.)
                    .collect();
                let b: Vec<f32> = (0..k * n)
                    .map(|i| ((i * 11 % 23) as f32 - 11.) / 9.)
                    .collect();
                let mut c = vec![f32::NAN; m * n];
                scalar::gemm(
                    &view(&a, &[m, k]),
                    &view(&b, &[k, n]),
                    &mut output(&mut c, &[m, n]),
                )
                .unwrap();
                for i in 0..m {
                    for j in 0..n {
                        let expected: f64 = (0..k)
                            .map(|p| a[i * k + p] as f64 * b[p * n + j] as f64)
                            .sum();
                        close(c[i * n + j], expected);
                    }
                }
                for j in 0..n {
                    let column: Vec<f32> = (0..k).map(|p| b[p * n + j]).collect();
                    let mut y = vec![f32::NAN; m];
                    scalar::gemv(
                        &view(&a, &[m, k]),
                        &view(&column, &[k]),
                        &mut output(&mut y, &[m]),
                    )
                    .unwrap();
                    for i in 0..m {
                        close(y[i], c[i * n + j] as f64);
                    }
                }
            }
        }
    }
}

#[test]
fn nonfinite_data_follows_ieee_arithmetic() {
    assert!(
        scalar::dot(&view(&[f32::NAN], &[1]), &view(&[1.], &[1]))
            .unwrap()
            .is_nan()
    );
    assert!(
        scalar::dot(&view(&[f32::INFINITY], &[1]), &view(&[0.], &[1]))
            .unwrap()
            .is_nan()
    );
}
