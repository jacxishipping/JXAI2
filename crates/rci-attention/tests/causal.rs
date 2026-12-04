use rci_attention::{AttentionError, CausalConfig, causal};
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
fn cfg(q: u32, k: u32) -> CausalConfig {
    CausalConfig::new(0.5, q, k, 1024).unwrap()
}
fn close(a: f32, b: f64) {
    assert!(
        (f64::from(a) - b).abs() < 2e-6 * (1. + b.abs()),
        "{a} != {b}"
    );
}

#[test]
fn shape_sweep_matches_materialized_f64_reference_for_mha_gqa_and_mqa() {
    for (heads, kvheads) in [(1, 1), (4, 4), (4, 2), (4, 1)] {
        for (queries, keys, qs, ks) in [(1, 1, 0, 0), (4, 4, 0, 0), (2, 5, 3, 0), (3, 4, 8, 7)] {
            for (d, e) in [(1, 1), (3, 2), (7, 5)] {
                let make = |n: usize, seed: usize| {
                    (0..n)
                        .map(|i| ((i * 7 + seed) % 23) as f32 / 8. - 1.)
                        .collect::<Vec<_>>()
                };
                let q = make(queries * heads * d, 1);
                let k = make(keys * kvheads * d, 3);
                let v = make(keys * kvheads * e, 7);
                let mut actual = vec![99.; queries * heads * e];
                let mut scratch = vec![999.; keys + 2];
                causal(
                    &view(&q, &[queries, heads, d]),
                    &view(&k, &[keys, kvheads, d]),
                    &view(&v, &[keys, kvheads, e]),
                    cfg(qs, ks),
                    &mut scratch,
                    &mut output(&mut actual, &[queries, heads, e]),
                )
                .unwrap();
                for t in 0..queries {
                    for h in 0..heads {
                        let g = h / (heads / kvheads);
                        let scores: Vec<_> = (0..keys)
                            .map(|s| {
                                if ks + s as u32 > qs + t as u32 {
                                    f64::NEG_INFINITY
                                } else {
                                    (0..d)
                                        .map(|c| {
                                            f64::from(q[(t * heads + h) * d + c])
                                                * f64::from(k[(s * kvheads + g) * d + c])
                                        })
                                        .sum::<f64>()
                                        * 0.5
                                }
                            })
                            .collect();
                        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights: Vec<_> = scores.iter().map(|x| (x - maximum).exp()).collect();
                        let sum: f64 = weights.iter().sum();
                        for c in 0..e {
                            let expected = (0..keys)
                                .map(|s| weights[s] / sum * f64::from(v[(s * kvheads + g) * e + c]))
                                .sum::<f64>();
                            close(actual[(t * heads + h) * e + c], expected);
                        }
                    }
                }
                assert_eq!(&scratch[keys..], &[999.; 2]);
            }
        }
    }
}

#[test]
fn uniform_scores_have_known_causal_means_and_future_changes_cannot_leak() {
    let q = view(&[0.; 3], &[3, 1, 1]);
    let k = view(&[0.; 3], &[3, 1, 1]);
    let mut actual = [99.; 3];
    causal(
        &q,
        &k,
        &view(&[2., 4., 9.], &[3, 1, 1]),
        cfg(0, 0),
        &mut [0.; 3],
        &mut output(&mut actual, &[3, 1, 1]),
    )
    .unwrap();
    assert_eq!(actual, [2., 3., 5.]);
    causal(
        &q,
        &view(&[0., f32::MAX, f32::MAX], &[3, 1, 1]),
        &view(&[2., 100., -300.], &[3, 1, 1]),
        cfg(0, 0),
        &mut [0.; 3],
        &mut output(&mut actual, &[3, 1, 1]),
    )
    .unwrap();
    assert_eq!(actual[0], 2.);
}

#[test]
fn gqa_maps_contiguous_query_groups_to_their_kv_head() {
    let mut actual = [99.; 8];
    causal(
        &view(&[1.; 8], &[1, 4, 2]),
        &view(&[1.; 4], &[1, 2, 2]),
        &view(&[10., 11., 20., 21.], &[1, 2, 2]),
        cfg(0, 0),
        &mut [0.],
        &mut output(&mut actual, &[1, 4, 2]),
    )
    .unwrap();
    assert_eq!(actual, [10., 11., 10., 11., 20., 21., 20., 21.]);
}

#[test]
fn full_prefill_and_incremental_prefix_queries_match() {
    let q: Vec<_> = (0..24).map(|i| i as f32 / 10. - 1.).collect();
    let k: Vec<_> = (0..12).map(|i| i as f32 / 7. - 1.).collect();
    let v: Vec<_> = (0..8).map(|i| i as f32 / 3. - 1.).collect();
    let mut full = [99.; 16];
    causal(
        &view(&q, &[4, 2, 3]),
        &view(&k, &[4, 1, 3]),
        &view(&v, &[4, 1, 2]),
        cfg(0, 0),
        &mut [0.; 4],
        &mut output(&mut full, &[4, 2, 2]),
    )
    .unwrap();
    for t in 0..4 {
        let mut step = [99.; 4];
        causal(
            &view(&q[t * 6..t * 6 + 6], &[1, 2, 3]),
            &view(&k[..(t + 1) * 3], &[t + 1, 1, 3]),
            &view(&v[..(t + 1) * 2], &[t + 1, 1, 2]),
            cfg(t as u32, 0),
            &mut [0.; 4],
            &mut output(&mut step, &[1, 2, 2]),
        )
        .unwrap();
        assert_eq!(&full[t * 4..t * 4 + 4], &step);
    }
}

#[test]
fn extreme_finite_scores_use_stable_f64_math() {
    let mut actual = [0.; 2];
    causal(
        &view(&[f32::MAX, f32::MAX], &[1, 1, 2]),
        &view(&[f32::MAX, f32::MAX, -f32::MAX, -f32::MAX], &[2, 1, 2]),
        &view(&[f32::MAX, -f32::MAX, 1., 2.], &[2, 1, 2]),
        CausalConfig::new(f32::MAX, 1, 0, 2).unwrap(),
        &mut [0.; 2],
        &mut output(&mut actual, &[1, 1, 2]),
    )
    .unwrap();
    assert_eq!(actual, [f32::MAX, -f32::MAX]);
}

#[test]
fn strided_inputs_broadcasts_and_padded_outputs_preserve_unused_storage() {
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
    let mut scratch = [777.; 4];
    causal(
        &q,
        &k,
        &v,
        cfg(0, 0),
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
    assert_eq!(scratch[2..], [777.; 2]);
}

#[test]
fn all_nonfinite_operands_including_future_keys_fail_before_any_writes() {
    for operand in ["q", "k", "v"] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut q = [1.; 2];
            let mut k = [1.; 2];
            let mut v = [1.; 2];
            match operand {
                "q" => q[1] = bad,
                "k" => k[1] = bad,
                _ => v[1] = bad,
            }
            let mut actual = [99.; 2];
            let mut scratch = [777.; 2];
            let error = causal(
                &view(&q, &[2, 1, 1]),
                &view(&k, &[2, 1, 1]),
                &view(&v, &[2, 1, 1]),
                cfg(0, 0),
                &mut scratch,
                &mut output(&mut actual, &[2, 1, 1]),
            )
            .unwrap_err();
            assert_eq!(
                error,
                AttentionError::NonFiniteInput {
                    operand,
                    index: [1, 0, 0]
                }
            );
            assert_eq!(actual, [99.; 2]);
            assert_eq!(scratch, [777.; 2]);
        }
    }
}

#[test]
fn malformed_shapes_heads_positions_and_scratch_are_rejected_without_writes() {
    for scale in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(CausalConfig::new(scale, 0, 0, 4).is_err());
    }
    assert!(CausalConfig::new(1., 0, 0, 0).is_err());
    let q = view(&[1.; 4], &[2, 1, 2]);
    let k = view(&[1.; 4], &[2, 1, 2]);
    let v = view(&[1.; 4], &[2, 1, 2]);
    for config in [cfg(0, 1), cfg(1023, 0), cfg(1, 1023), cfg(u32::MAX, 0)] {
        let mut actual = [99.; 4];
        let mut scratch = [777.; 2];
        assert!(
            causal(
                &q,
                &k,
                &v,
                config,
                &mut scratch,
                &mut output(&mut actual, &[2, 1, 2])
            )
            .is_err()
        );
        assert_eq!(actual, [99.; 4]);
        assert_eq!(scratch, [777.; 2]);
    }
    let mut actual = [99.; 4];
    let mut scratch = [777.];
    assert_eq!(
        causal(
            &q,
            &k,
            &v,
            cfg(0, 0),
            &mut scratch,
            &mut output(&mut actual, &[2, 1, 2])
        )
        .unwrap_err(),
        AttentionError::WorkspaceTooSmall {
            required: 2,
            actual: 1
        }
    );
    assert_eq!(actual, [99.; 4]);
    assert_eq!(scratch, [777.]);
    for (q, k, v, o) in [
        (vec![2, 2], vec![2, 1, 2], vec![2, 1, 2], vec![2, 1, 2]),
        (vec![2, 1, 0], vec![2, 1, 0], vec![2, 1, 2], vec![2, 1, 2]),
        (vec![2, 1, 2], vec![2, 1, 3], vec![2, 1, 2], vec![2, 1, 2]),
        (vec![2, 1, 2], vec![3, 1, 2], vec![2, 1, 2], vec![2, 1, 2]),
        (vec![2, 1, 2], vec![2, 1, 2], vec![2, 2, 2], vec![2, 1, 2]),
        (vec![2, 1, 2], vec![2, 1, 2], vec![2, 1, 0], vec![2, 1, 0]),
        (vec![2, 1, 2], vec![2, 1, 2], vec![2, 1, 2], vec![1, 2, 2]),
        (vec![2, 0, 2], vec![2, 1, 2], vec![2, 1, 2], vec![2, 0, 2]),
        (vec![2, 3, 2], vec![2, 2, 2], vec![2, 2, 2], vec![2, 3, 2]),
    ] {
        let shape = |d: &[usize]| TensorShape::new(d).unwrap();
        assert!(
            cfg(0, 0)
                .workspace_elements(&shape(&q), &shape(&k), &shape(&v), &shape(&o))
                .is_err()
        );
    }
}

#[test]
fn empty_query_and_empty_kv_boundaries_have_explicit_contracts() {
    let mut scratch = [777.; 2];
    causal(
        &view(&[], &[0, 4, 2]),
        &view(&[], &[0, 2, 2]),
        &view(&[], &[0, 2, 3]),
        cfg(0, 0),
        &mut scratch,
        &mut output(&mut [], &[0, 4, 3]),
    )
    .unwrap();
    assert_eq!(scratch, [777.; 2]);
    let mut actual = [99.; 3];
    assert_eq!(
        causal(
            &view(&[1.; 2], &[1, 1, 2]),
            &view(&[], &[0, 1, 2]),
            &view(&[], &[0, 1, 3]),
            cfg(0, 0),
            &mut scratch,
            &mut output(&mut actual, &[1, 1, 3])
        )
        .unwrap_err(),
        AttentionError::NoVisibleKey { query: 0 }
    );
    assert_eq!(actual, [99.; 3]);
    let shape = |d: &[usize]| TensorShape::new(d).unwrap();
    assert_eq!(
        CausalConfig::new(1., u32::MAX - 1, 0, u32::MAX)
            .unwrap()
            .workspace_elements(
                &shape(&[3, 1, 1]),
                &shape(&[1, 1, 1]),
                &shape(&[1, 1, 1]),
                &shape(&[3, 1, 1])
            )
            .unwrap_err(),
        AttentionError::PositionOverflow
    );
}
