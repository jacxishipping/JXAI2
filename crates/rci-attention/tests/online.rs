use rci_attention::{AttentionError, CausalConfig, causal, online};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}
fn view<'a>(data: &'a [f32], d: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(data, meta(d)).unwrap()
}
fn output<'a>(data: &'a mut [f32], d: &[usize]) -> TensorViewMut<'a, f32> {
    TensorViewMut::new(data, meta(d)).unwrap()
}
fn config(qs: u32, ks: u32) -> CausalConfig {
    CausalConfig::new(0.5, qs, ks, 4096).unwrap()
}
#[test]
fn tiles_tails_heads_offsets_and_unequal_value_widths_match_reference() {
    for (heads, groups) in [(1, 1), (4, 4), (4, 2), (4, 1)] {
        for keys in [1, 2, 31, 32, 33, 63, 64, 65, 127] {
            for (queries, start) in [(1, keys - 1), (keys, 0), (3, keys)] {
                for (d, e) in [(1, 1), (3, 7), (8, 4)] {
                    let make = |n, seed| {
                        (0..n)
                            .map(|i| ((i * 7 + seed) % 29) as f32 / 8. - 1.)
                            .collect::<Vec<_>>()
                    };
                    let q = make(queries * heads * d, 1);
                    let k = make(keys * groups * d, 3);
                    let v = make(keys * groups * e, 7);
                    let (q, k, v) = (
                        view(&q, &[queries, heads, d]),
                        view(&k, &[keys, groups, d]),
                        view(&v, &[keys, groups, e]),
                    );
                    let cfg = config(start as u32 + 7, 7);
                    let mut expected = vec![99.; queries * heads * e];
                    let mut actual = expected.clone();
                    causal(
                        &q,
                        &k,
                        &v,
                        cfg,
                        &mut vec![0.; keys],
                        &mut output(&mut expected, &[queries, heads, e]),
                    )
                    .unwrap();
                    let required = online::workspace_elements(
                        cfg,
                        q.metadata().shape(),
                        k.metadata().shape(),
                        v.metadata().shape(),
                        &TensorShape::new(&[queries, heads, e]).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(required, e + keys.min(32));
                    let mut scratch = vec![777.; required + 2];
                    online::causal(
                        &q,
                        &k,
                        &v,
                        cfg,
                        &mut scratch,
                        &mut output(&mut actual, &[queries, heads, e]),
                    )
                    .unwrap();
                    for (a, b) in actual.iter().zip(expected) {
                        assert!((a - b).abs() <= 2e-6 * (1. + b.abs()), "{a} != {b}");
                    }
                    assert_eq!(&scratch[required..], &[777.; 2]);
                }
            }
        }
    }
}
#[test]
fn late_tile_maxima_extreme_scores_and_cancellation_remain_finite() {
    for scale in [0.5, f32::MAX] {
        let q = [f32::MAX];
        let k: Vec<_> = (0..97)
            .map(|i| {
                if i < 32 {
                    -f32::MAX
                } else if i < 64 {
                    0.
                } else {
                    f32::MAX
                }
            })
            .collect();
        let v: Vec<_> = (0..97)
            .map(|i| if i % 2 == 0 { f32::MAX } else { -f32::MAX })
            .collect();
        let mut a = [0.];
        let mut b = [0.];
        let cfg = CausalConfig::new(scale, 96, 0, 97).unwrap();
        causal(
            &view(&q, &[1, 1, 1]),
            &view(&k, &[97, 1, 1]),
            &view(&v, &[97, 1, 1]),
            cfg,
            &mut [0.; 97],
            &mut output(&mut a, &[1, 1, 1]),
        )
        .unwrap();
        online::causal(
            &view(&q, &[1, 1, 1]),
            &view(&k, &[97, 1, 1]),
            &view(&v, &[97, 1, 1]),
            cfg,
            &mut [0.; 33],
            &mut output(&mut b, &[1, 1, 1]),
        )
        .unwrap();
        assert_eq!(a, b);
        assert!(b[0].is_finite());
    }
}
#[test]
fn strided_broadcast_views_and_output_padding_preserve_sentinels() {
    let q = TensorView::new(
        &[0.],
        TensorMetadata::strided(
            DType::F32,
            TensorShape::new(&[2, 2, 1]).unwrap(),
            &[0, 0, 0],
        )
        .unwrap(),
    )
    .unwrap();
    let k = TensorView::new(
        &[0.],
        TensorMetadata::strided(
            DType::F32,
            TensorShape::new(&[2, 1, 1]).unwrap(),
            &[0, 0, 0],
        )
        .unwrap(),
    )
    .unwrap();
    let v = TensorView::new(
        &[2., 99., 4.],
        TensorMetadata::strided(
            DType::F32,
            TensorShape::new(&[2, 1, 1]).unwrap(),
            &[2, 1, 1],
        )
        .unwrap(),
    )
    .unwrap();
    let mut actual = [99.; 8];
    let mut scratch = [777.; 5];
    online::causal(
        &q,
        &k,
        &v,
        config(0, 0),
        &mut scratch,
        &mut TensorViewMut::new(
            &mut actual,
            TensorMetadata::strided(
                DType::F32,
                TensorShape::new(&[2, 2, 1]).unwrap(),
                &[4, 2, 1],
            )
            .unwrap(),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(actual, [2., 99., 2., 99., 3., 99., 3., 99.]);
    assert_eq!(scratch[3..], [777.; 2]);
}
#[test]
fn all_nonfinite_inputs_bad_scratch_and_positions_preserve_outputs_and_scratch() {
    for operand in 0..3 {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut arrays = [[1.; 65]; 3];
            arrays[operand][if operand == 0 { 0 } else { 64 }] = bad;
            let mut actual = [99.];
            let mut scratch = [777.; 33];
            assert!(matches!(
                online::causal(
                    &view(&arrays[0][..1], &[1, 1, 1]),
                    &view(&arrays[1], &[65, 1, 1]),
                    &view(&arrays[2], &[65, 1, 1]),
                    config(0, 0),
                    &mut scratch,
                    &mut output(&mut actual, &[1, 1, 1])
                ),
                Err(AttentionError::NonFiniteInput { .. })
            ));
            assert_eq!(actual, [99.]);
            assert_eq!(scratch, [777.; 33]);
        }
    }
    for (cfg, n) in [(config(0, 0), 2), (config(0, 1), 3), (config(4095, 0), 3)] {
        let mut actual = [99.; 2];
        let mut scratch = vec![777.; n];
        assert!(
            online::causal(
                &view(&[1.; 2], &[2, 1, 1]),
                &view(&[1.; 2], &[2, 1, 1]),
                &view(&[1.; 2], &[2, 1, 1]),
                cfg,
                &mut scratch,
                &mut output(&mut actual, &[2, 1, 1])
            )
            .is_err()
        );
        assert_eq!(actual, [99.; 2]);
        assert_eq!(scratch, vec![777.; n]);
    }
}
#[test]
fn empty_queries_require_no_scratch_but_still_validate_inputs_and_positions() {
    let mut scratch = [777.; 2];
    online::causal(
        &view(&[], &[0, 4, 2]),
        &view(&[], &[0, 2, 2]),
        &view(&[], &[0, 2, 3]),
        config(0, 0),
        &mut scratch,
        &mut output(&mut [], &[0, 4, 3]),
    )
    .unwrap();
    assert_eq!(scratch, [777.; 2]);
    assert!(
        online::causal(
            &view(&[], &[0, 1, 1]),
            &view(&[f32::NAN], &[1, 1, 1]),
            &view(&[0.], &[1, 1, 1]),
            config(0, 0),
            &mut [],
            &mut output(&mut [], &[0, 1, 1])
        )
        .is_err()
    );
}
