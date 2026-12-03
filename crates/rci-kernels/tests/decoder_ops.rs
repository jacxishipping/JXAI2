use rci_kernels::{
    KernelError,
    registry::{KernelRegistry, Request},
    scalar,
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};

fn meta(shape: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(shape).unwrap()).unwrap()
}
fn view<'a>(data: &'a [f32], shape: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(data, meta(shape)).unwrap()
}
fn out<'a>(data: &'a mut [f32], shape: &[usize]) -> TensorViewMut<'a, f32> {
    TensorViewMut::new(data, meta(shape)).unwrap()
}
fn strided(shape: &[usize], strides: &[usize]) -> TensorMetadata {
    TensorMetadata::strided(DType::F32, TensorShape::new(shape).unwrap(), strides).unwrap()
}
fn close(actual: f32, expected: f64) {
    assert!(
        (f64::from(actual) - expected).abs() <= 2e-7 + 2e-6 * expected.abs(),
        "{actual} != {expected}"
    );
}

#[test]
fn embedding_preserves_order_duplicates_and_padding_with_transposed_table() {
    let table = TensorView::new(&[1., 3., 5., 2., 4., 6.], strided(&[3, 2], &[1, 3])).unwrap();
    let mut data = [-99.; 9];
    let result = KernelRegistry::new()
        .run(Request::Embedding {
            table: &table,
            ids: &[2, 0, 2],
            out: &mut TensorViewMut::new(&mut data, strided(&[3, 2], &[3, 1])).unwrap(),
        })
        .unwrap();
    assert_eq!(data, [5., 6., -99., 1., 2., -99., 5., 6., -99.]);
    assert_eq!(result.report.selected.id, "scalar.f32.embedding");
    assert_eq!(result.report.workload.dimensions, [3, 3, 2]);
    assert_eq!(result.scalar_value, None);
}

#[test]
fn embedding_validates_late_ids_and_zero_width_ids_before_writes() {
    let table = view(&[1., 2., 3., 4.], &[2, 2]);
    for id in [2, u32::MAX] {
        let mut data = [99.; 4];
        let error = scalar::embedding(&table, &[0, id], &mut out(&mut data, &[2, 2])).unwrap_err();
        assert_eq!(
            error,
            KernelError::InvalidEmbeddingId {
                index: 1,
                id,
                vocabulary: 2
            }
        );
        assert_eq!(data, [99.; 4]);
        let registry = KernelRegistry::new();
        assert_eq!(
            registry
                .select(&Request::Embedding {
                    table: &table,
                    ids: &[0, id],
                    out: &mut out(&mut data, &[2, 2])
                })
                .unwrap_err(),
            error
        );
        assert_eq!(data, [99.; 4]);
    }
    assert!(matches!(
        scalar::embedding(&view(&[], &[2, 0]), &[2], &mut out(&mut [], &[1, 0])),
        Err(KernelError::InvalidEmbeddingId { .. })
    ));
    scalar::embedding(&view(&[], &[2, 0]), &[1], &mut out(&mut [], &[1, 0])).unwrap();
    scalar::embedding(&view(&[], &[0, 4]), &[], &mut out(&mut [], &[0, 4])).unwrap();
    assert!(matches!(
        scalar::embedding(&view(&[], &[0, 0]), &[0], &mut out(&mut [], &[1, 0])),
        Err(KernelError::InvalidEmbeddingId { .. })
    ));
}

#[test]
fn activations_match_independent_f64_oracles_including_extreme_finite_values() {
    let values: Vec<f32> = (-160..=160)
        .map(|i| i as f32 * 0.75)
        .chain([-f32::MAX, f32::MAX, -0.0])
        .collect();
    let up: Vec<f32> = (0..values.len()).map(|i| (i % 19) as f32 - 9.).collect();
    let n = values.len();
    let mut activated = vec![99.; n];
    let mut gated = vec![99.; n];
    let registry = KernelRegistry::new();
    let result = registry
        .run(Request::Silu {
            input: &view(&values, &[n]),
            out: &mut out(&mut activated, &[n]),
        })
        .unwrap();
    assert_eq!(result.report.selected.id, "scalar.f32.silu");
    let result = registry
        .run(Request::SwiGlu {
            gate: &view(&values, &[n]),
            up: &view(&up, &[n]),
            out: &mut out(&mut gated, &[n]),
        })
        .unwrap();
    assert_eq!(result.report.selected.id, "scalar.f32.swiglu");
    for i in 0..n {
        let x = f64::from(values[i]);
        let expected = x / (1.0 + (-x).exp());
        close(activated[i], expected);
        let expected_gated = expected * f64::from(up[i]);
        if expected_gated.abs() > f64::from(f32::MAX) {
            assert!(gated[i].is_infinite());
            assert_eq!(
                gated[i].is_sign_negative(),
                expected_gated.is_sign_negative()
            );
        } else {
            close(gated[i], expected_gated);
        }
    }
}

#[test]
fn activation_nonfinite_limits_and_ieee_product_are_explicit() {
    let input = view(&[f32::NEG_INFINITY, f32::INFINITY, f32::NAN, -0.0], &[4]);
    let mut data = [99.; 4];
    scalar::silu(&input, &mut out(&mut data, &[4])).unwrap();
    assert_eq!(data[0].to_bits(), (-0.0f32).to_bits());
    assert_eq!(data[1], f32::INFINITY);
    assert!(data[2].is_nan());
    assert_eq!(data[3].to_bits(), (-0.0f32).to_bits());
    scalar::swiglu(
        &input,
        &view(&[f32::INFINITY, 0., 1., 2.], &[4]),
        &mut out(&mut data, &[4]),
    )
    .unwrap();
    assert!(data[..3].iter().all(|x| x.is_nan()));
}

#[test]
fn softmax_matches_f64_oracle_for_masks_shifts_and_extreme_ranges() {
    let registry = KernelRegistry::new();
    for n in [1, 2, 3, 17, 257] {
        for shift in [-10_000., 0., 10_000.] {
            let values: Vec<f32> = (0..n)
                .map(|i| {
                    if i % 5 == 1 {
                        f32::NEG_INFINITY
                    } else {
                        (i % 23) as f32 * 0.25 + shift
                    }
                })
                .collect();
            let maximum = values.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum: f64 = values.iter().map(|&x| (f64::from(x) - maximum).exp()).sum();
            let mut data = vec![99.; n];
            let report = registry
                .run(Request::Softmax {
                    input: &view(&values, &[n]),
                    out: &mut out(&mut data, &[n]),
                })
                .unwrap()
                .report;
            assert_eq!(report.selected.id, "scalar.f32.softmax");
            for (&actual, &x) in data.iter().zip(&values) {
                close(actual, (f64::from(x) - maximum).exp() / sum);
            }
            close(data.iter().map(|&x| f64::from(x)).sum::<f64>() as f32, 1.0);
        }
    }
    let mut data = [99.; 4];
    scalar::softmax(
        &view(&[-f32::MAX, f32::MAX, f32::NEG_INFINITY, f32::MAX], &[4]),
        &mut out(&mut data, &[4]),
    )
    .unwrap();
    assert_eq!(data, [0., 0.5, 0., 0.5]);
}

#[test]
fn softmax_invalid_values_and_fully_masked_inputs_preserve_output() {
    let registry = KernelRegistry::new();
    for (values, expected) in [
        (
            [1., 2., f32::NAN],
            KernelError::InvalidSoftmaxValue { index: 2 },
        ),
        (
            [1., 2., f32::INFINITY],
            KernelError::InvalidSoftmaxValue { index: 2 },
        ),
        ([f32::NEG_INFINITY; 3], KernelError::AllMaskedSoftmax),
    ] {
        let mut data = [99.; 3];
        let input = view(&values, &[3]);
        assert_eq!(
            scalar::softmax(&input, &mut out(&mut data, &[3])).unwrap_err(),
            expected
        );
        assert_eq!(
            registry
                .select(&Request::Softmax {
                    input: &input,
                    out: &mut out(&mut data, &[3])
                })
                .unwrap_err(),
            expected
        );
        assert_eq!(
            registry
                .run(Request::Softmax {
                    input: &input,
                    out: &mut out(&mut data, &[3])
                })
                .unwrap_err(),
            expected
        );
        assert_eq!(data, [99.; 3]);
    }
}

#[test]
fn vector_decoder_operations_support_broadcast_inputs_and_strided_outputs() {
    let input = TensorView::new(&[2.], strided(&[3], &[0])).unwrap();
    let up = TensorView::new(&[1., 99., 2., 99., 3.], strided(&[3], &[2])).unwrap();
    let mut data = [99.; 6];
    scalar::silu(
        &input,
        &mut TensorViewMut::new(&mut data, strided(&[3], &[2])).unwrap(),
    )
    .unwrap();
    let activation = 2.0 / (1.0 + (-2.0f64).exp());
    for i in 0..3 {
        close(data[2 * i], activation);
        assert_eq!(data[2 * i + 1], 99.);
    }
    scalar::swiglu(
        &input,
        &up,
        &mut TensorViewMut::new(&mut data, strided(&[3], &[2])).unwrap(),
    )
    .unwrap();
    for i in 0..3 {
        close(data[2 * i], activation * (i + 1) as f64);
        assert_eq!(data[2 * i + 1], 99.);
    }
    scalar::softmax(
        &input,
        &mut TensorViewMut::new(&mut data, strided(&[3], &[2])).unwrap(),
    )
    .unwrap();
    for i in 0..3 {
        close(data[2 * i], 1.0 / 3.0);
        assert_eq!(data[2 * i + 1], 99.);
    }
}

#[test]
fn empty_vectors_are_noops_and_bad_shapes_preserve_output() {
    let registry = KernelRegistry::new();
    let empty = view(&[], &[0]);
    let mut data = [99.; 3];
    registry
        .run(Request::Silu {
            input: &empty,
            out: &mut out(&mut data, &[0]),
        })
        .unwrap();
    registry
        .run(Request::SwiGlu {
            gate: &empty,
            up: &empty,
            out: &mut out(&mut data, &[0]),
        })
        .unwrap();
    registry
        .run(Request::Softmax {
            input: &empty,
            out: &mut out(&mut data, &[0]),
        })
        .unwrap();
    assert!(matches!(
        scalar::silu(&view(&[1.], &[1]), &mut out(&mut data, &[3])),
        Err(KernelError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        scalar::swiglu(
            &view(&[1., 2., 3.], &[3]),
            &view(&[1.], &[1]),
            &mut out(&mut data, &[3])
        ),
        Err(KernelError::ShapeMismatch { .. })
    ));
    assert!(matches!(
        scalar::softmax(&view(&[1., 2., 3.], &[1, 3]), &mut out(&mut data, &[3])),
        Err(KernelError::InvalidRank { .. })
    ));
    assert!(matches!(
        scalar::embedding(
            &view(&[1., 2., 3.], &[3]),
            &[0],
            &mut out(&mut data, &[1, 3])
        ),
        Err(KernelError::InvalidRank { .. })
    ));
    assert!(matches!(
        scalar::embedding(
            &view(&[1., 2., 3.], &[1, 3]),
            &[0],
            &mut out(&mut data, &[3, 1])
        ),
        Err(KernelError::ShapeMismatch { .. })
    ));
    assert_eq!(data, [99.; 3]);
}
