use rci_kernels::{
    KernelError,
    registry::{KernelRegistry, Request},
    rows,
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}
fn view<'a>(x: &'a [f32], d: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(x, meta(d)).unwrap()
}
fn out<'a>(x: &'a mut [f32], d: &[usize]) -> TensorViewMut<'a, f32> {
    TensorViewMut::new(x, meta(d)).unwrap()
}
fn close(a: f32, b: f64) {
    assert!(
        (f64::from(a) - b).abs() < 2e-6 * (1. + b.abs()),
        "{a} != {b}"
    );
}
#[test]
fn row_kernels_match_independent_f64_math_and_dispatch_actual_implementations() {
    for r in [1, 3, 7] {
        for w in [1, 4, 17] {
            let a: Vec<_> = (0..r * w).map(|i| i as f32 / 8. - 2.).collect();
            let b: Vec<_> = (0..r * w).map(|i| (i % 7) as f32 / 3. - 1.).collect();
            let weights: Vec<_> = (0..w).map(|i| 1. + i as f32 / 32.).collect();
            let mut data = vec![99.; r * w];
            let registry = KernelRegistry::scalar();
            let report = registry
                .run(Request::AddRows {
                    a: &view(&a, &[r, w]),
                    b: &view(&b, &[r, w]),
                    out: &mut out(&mut data, &[r, w]),
                })
                .unwrap()
                .report;
            assert_eq!(report.selected.id, "scalar.f32.add_rows");
            for i in 0..r * w {
                close(data[i], f64::from(a[i]) + f64::from(b[i]));
            }
            let report = registry
                .run(Request::SwiGluRows {
                    gate: &view(&a, &[r, w]),
                    up: &view(&b, &[r, w]),
                    out: &mut out(&mut data, &[r, w]),
                })
                .unwrap()
                .report;
            assert_eq!(report.selected.id, "scalar.f32.swiglu_rows");
            for i in 0..r * w {
                let x = f64::from(a[i]);
                close(data[i], x / (1. + (-x).exp()) * f64::from(b[i]));
            }
            let report = registry
                .run(Request::RmsNormRows {
                    input: &view(&a, &[r, w]),
                    weight: &view(&weights, &[w]),
                    epsilon: 1e-5,
                    out: &mut out(&mut data, &[r, w]),
                })
                .unwrap()
                .report;
            assert_eq!(report.selected.id, "scalar.f32.rms_norm_rows");
            for row in 0..r {
                let mean = a[row * w..(row + 1) * w]
                    .iter()
                    .map(|&x| f64::from(x).powi(2))
                    .sum::<f64>()
                    / w as f64;
                for j in 0..w {
                    close(
                        data[row * w + j],
                        f64::from(a[row * w + j]) / (mean + 1e-5).sqrt() * f64::from(weights[j]),
                    );
                }
            }
        }
    }
}
#[test]
fn strided_rows_broadcast_weights_and_padding_are_supported() {
    let m =
        TensorMetadata::strided(DType::F32, TensorShape::new(&[2, 2]).unwrap(), &[3, 1]).unwrap();
    let input = TensorView::new(&[1., 2., 99., 3., 4.], m.clone()).unwrap();
    let weight = TensorView::new(
        &[2.],
        TensorMetadata::strided(DType::F32, TensorShape::new(&[2]).unwrap(), &[0]).unwrap(),
    )
    .unwrap();
    let mut data = [99.; 6];
    rows::add(
        &input,
        &input,
        &mut TensorViewMut::new(&mut data, m.clone()).unwrap(),
    )
    .unwrap();
    assert_eq!(data, [2., 4., 99., 6., 8., 99.]);
    rows::swiglu(
        &input,
        &input,
        &mut TensorViewMut::new(&mut data, m.clone()).unwrap(),
    )
    .unwrap();
    for (i, x) in [(0, 1f64), (1, 2.), (3, 3.), (4, 4.)] {
        close(data[i], x * x / (1. + (-x).exp()));
    }
    rows::rms_norm(
        &input,
        &weight,
        1e-5,
        &mut TensorViewMut::new(&mut data, m).unwrap(),
    )
    .unwrap();
    close(data[0], 2. / (2.5f64 + 1e-5).sqrt());
    close(data[3], 6. / (12.5f64 + 1e-5).sqrt());
    assert_eq!(data[2], 99.);
    assert_eq!(data[5], 99.);
}
#[test]
fn reshape_copies_equal_element_counts_and_preserves_input_bits() {
    let input = [-0., f32::NAN, f32::INFINITY, 3., 4., 5.];
    let mut data = [99.; 8];
    let report = KernelRegistry::scalar()
        .run(Request::Reshape {
            input: &view(&input, &[2, 3]),
            out: &mut out(&mut data, &[1, 2, 3]),
        })
        .unwrap()
        .report;
    assert_eq!(report.selected.id, "scalar.f32.reshape");
    for i in 0..6 {
        assert_eq!(data[i].to_bits(), input[i].to_bits());
    }
    assert_eq!(data[6..], [99.; 2]);
    rows::reshape(&view(&[3.], &[]), &mut out(&mut data, &[1, 1])).unwrap();
    assert_eq!(data[0], 3.);
}
#[test]
fn invalid_rows_reshape_and_epsilon_preserve_output_and_empty_axes_are_noops() {
    let input = view(&[1.; 4], &[2, 2]);
    let mut data = [99.; 4];
    assert!(rows::add(&input, &view(&[1.; 4], &[4]), &mut out(&mut data, &[2, 2])).is_err());
    assert!(
        rows::swiglu(
            &input,
            &view(&[1.; 4], &[1, 4]),
            &mut out(&mut data, &[2, 2])
        )
        .is_err()
    );
    assert!(
        rows::rms_norm(
            &input,
            &view(&[1.], &[1]),
            1e-5,
            &mut out(&mut data, &[2, 2])
        )
        .is_err()
    );
    assert_eq!(
        rows::rms_norm(
            &input,
            &view(&[1.; 2], &[2]),
            0.,
            &mut out(&mut data, &[2, 2])
        )
        .unwrap_err(),
        KernelError::InvalidEpsilon
    );
    assert!(rows::reshape(&input, &mut out(&mut data, &[3])).is_err());
    let strided = TensorView::new(
        &[1.; 8],
        TensorMetadata::strided(DType::F32, TensorShape::new(&[2, 2]).unwrap(), &[4, 2]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        rows::reshape(&strided, &mut out(&mut data, &[4])).unwrap_err(),
        KernelError::InvalidLayout {
            operation: "reshape"
        }
    );
    assert_eq!(data, [99.; 4]);
    for dims in [[0, usize::MAX], [usize::MAX, 0]] {
        let empty = view(&[], &dims);
        rows::add(&empty, &empty, &mut out(&mut [], &dims)).unwrap();
        rows::swiglu(&empty, &empty, &mut out(&mut [], &dims)).unwrap();
    }
    rows::rms_norm(
        &view(&[], &[usize::MAX, 0]),
        &view(&[], &[0]),
        1e-5,
        &mut out(&mut [], &[usize::MAX, 0]),
    )
    .unwrap();
}
