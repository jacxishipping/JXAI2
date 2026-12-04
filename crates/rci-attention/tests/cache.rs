use rci_attention::{
    CausalConfig,
    cache::{CacheError, KvCache, KvCacheConfig},
    causal,
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}
fn view<'a>(x: &'a [f32], d: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(x, meta(d)).unwrap()
}
#[test]
fn chunked_cached_queries_match_full_causal_prefill_for_mha_gqa_mqa() {
    for (heads, kvheads) in [(1, 1), (4, 4), (4, 2), (4, 1)] {
        for chunks in [vec![1, 1, 1, 1, 1], vec![2, 3], vec![5]] {
            let d = 3;
            let e = 2;
            let n = 5;
            let make = |count, seed| {
                (0..count)
                    .map(|i| ((i * 7 + seed) % 23) as f32 / 8. - 1.)
                    .collect::<Vec<_>>()
            };
            let q = make(n * heads * d, 1);
            let k = make(n * kvheads * d, 3);
            let v = make(n * kvheads * e, 7);
            let mut expected = vec![0.; n * heads * e];
            causal(
                &view(&q, &[n, heads, d]),
                &view(&k, &[n, kvheads, d]),
                &view(&v, &[n, kvheads, e]),
                CausalConfig::new(0.5, 7, 7, 32).unwrap(),
                &mut vec![0.; n],
                &mut TensorViewMut::new(&mut expected, meta(&[n, heads, e])).unwrap(),
            )
            .unwrap();
            let cfg = KvCacheConfig::new(n, kvheads, d, e, 7, 32).unwrap();
            let mut cache = KvCache::new(cfg, cfg.logical_bytes()).unwrap();
            let retained = cache.retained_payload_bytes();
            let mut offset = 0;
            for count in chunks {
                cache
                    .append(
                        7 + offset as u32,
                        &view(
                            &k[offset * kvheads * d..(offset + count) * kvheads * d],
                            &[count, kvheads, d],
                        ),
                        &view(
                            &v[offset * kvheads * e..(offset + count) * kvheads * e],
                            &[count, kvheads, e],
                        ),
                    )
                    .unwrap();
                let mut actual = vec![99.; count * heads * e];
                cache
                    .attend(
                        &view(
                            &q[offset * heads * d..(offset + count) * heads * d],
                            &[count, heads, d],
                        ),
                        7 + offset as u32,
                        0.5,
                        &mut vec![0.; n],
                        &mut TensorViewMut::new(&mut actual, meta(&[count, heads, e])).unwrap(),
                    )
                    .unwrap();
                assert_eq!(
                    actual,
                    expected[offset * heads * e..(offset + count) * heads * e]
                );
                offset += count;
                assert_eq!(cache.retained_payload_bytes(), retained);
            }
            assert_eq!(cache.len(), n);
            assert_eq!(cache.remaining(), 0);
            assert_eq!(cache.next_position(), 12);
            assert_eq!(cache.keys().as_contiguous_slice().unwrap(), k);
            assert_eq!(cache.values().as_contiguous_slice().unwrap(), v);
            cache.reset();
            assert!(cache.is_empty());
            assert_eq!(cache.next_position(), 7);
            assert_eq!(cache.retained_payload_bytes(), retained);
            cache
                .append(7, &view(&k, &[n, kvheads, d]), &view(&v, &[n, kvheads, e]))
                .unwrap();
            assert_eq!(cache.keys().as_contiguous_slice().unwrap(), k);
        }
    }
}
#[test]
fn invalid_appends_are_atomic_and_reset_allows_reuse() {
    let cfg = KvCacheConfig::new(2, 1, 2, 1, 0, 2).unwrap();
    let mut cache = KvCache::new(cfg, 24).unwrap();
    cache
        .append(0, &view(&[1., 2.], &[1, 1, 2]), &view(&[3.], &[1, 1, 1]))
        .unwrap();
    for (position, k, v) in [
        (0, vec![4., 5.], vec![6.]),
        (1, vec![4., f32::NAN], vec![6.]),
        (1, vec![4., 5.], vec![f32::INFINITY]),
    ] {
        assert!(
            cache
                .append(position, &view(&k, &[1, 1, 2]), &view(&v, &[1, 1, 1]))
                .is_err()
        );
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.keys().as_contiguous_slice().unwrap(), [1., 2.]);
        assert_eq!(cache.values().as_contiguous_slice().unwrap(), [3.]);
    }
    assert!(matches!(
        cache.append(1, &view(&[4.; 4], &[2, 1, 2]), &view(&[6.; 2], &[2, 1, 1])),
        Err(CacheError::CapacityExceeded)
    ));
    assert!(
        cache
            .append(1, &view(&[4., 5.], &[1, 2, 1]), &view(&[6.], &[1, 1, 1]))
            .is_err()
    );
    assert_eq!(cache.len(), 1);
    cache.reset();
    assert_eq!(cache.keys().metadata().shape().dimensions(), [0, 1, 2]);
    cache
        .append(0, &view(&[8., 9.], &[1, 1, 2]), &view(&[10.], &[1, 1, 1]))
        .unwrap();
    assert_eq!(cache.keys().as_contiguous_slice().unwrap(), [8., 9.]);
}
#[test]
fn configuration_and_allocation_budgets_are_checked() {
    for args in [
        (0, 1, 2, 2, 0, 8),
        (2, 0, 2, 2, 0, 8),
        (2, 1, 0, 2, 0, 8),
        (2, 1, 2, 0, 0, 8),
        (2, 1, 2, 2, 7, 8),
        (2, 1, 2, 2, u32::MAX - 1, u32::MAX),
        (usize::MAX, 1, 2, 2, 0, 8),
    ] {
        assert!(KvCacheConfig::new(args.0, args.1, args.2, args.3, args.4, args.5).is_err());
    }
    let cfg = KvCacheConfig::new(3, 2, 4, 5, 0, 8).unwrap();
    assert_eq!(cfg.logical_bytes(), 216);
    assert_eq!(cfg.capacity(), 3);
    assert!(KvCache::new(cfg, 215).is_err());
    assert_eq!(
        KvCache::new(cfg, 216).unwrap().retained_payload_bytes(),
        216
    );
}
#[test]
fn strided_chunks_copy_logical_values_and_failed_attention_preserves_cache() {
    let cfg = KvCacheConfig::new(2, 1, 2, 1, 0, 4).unwrap();
    let mut cache = KvCache::new(cfg, 24).unwrap();
    let k = TensorView::new(
        &[1., 99., 2., 99., 3., 99., 4.],
        TensorMetadata::strided(
            DType::F32,
            TensorShape::new(&[2, 1, 2]).unwrap(),
            &[4, 4, 2],
        )
        .unwrap(),
    )
    .unwrap();
    let v = TensorView::new(
        &[5.],
        TensorMetadata::strided(
            DType::F32,
            TensorShape::new(&[2, 1, 1]).unwrap(),
            &[0, 0, 0],
        )
        .unwrap(),
    )
    .unwrap();
    cache.append(0, &k, &v).unwrap();
    assert_eq!(
        cache.keys().as_contiguous_slice().unwrap(),
        [1., 2., 3., 4.]
    );
    let mut out = [99.];
    let mut scratch = [777.];
    assert!(
        cache
            .attend(
                &view(&[1., 2.], &[1, 1, 2]),
                1,
                1.,
                &mut scratch,
                &mut TensorViewMut::new(&mut out, meta(&[1, 1, 1])).unwrap()
            )
            .is_err()
    );
    assert_eq!(out, [99.]);
    assert_eq!(scratch, [777.]);
    assert_eq!(cache.len(), 2);
}
