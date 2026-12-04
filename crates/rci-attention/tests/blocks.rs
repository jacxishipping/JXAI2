use rci_attention::{
    CausalConfig,
    blocks::{BlockAppend, BlockCacheError, BlockKvCache, KvBlockConfig, KvBlockPool},
    cache::CacheError,
    causal, online,
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
use std::sync::{Arc, Barrier};

#[test]
fn pool_identity_tracks_the_live_allocation_not_identical_configuration() {
    let config = KvBlockConfig::new(4, 2, 1, 2, 2).unwrap();
    let a = KvBlockPool::new(config, config.logical_bytes()).unwrap();
    let b = KvBlockPool::new(config, config.logical_bytes()).unwrap();
    let clone = a.clone();
    let id = a.allocation_id();
    assert_eq!(id, clone.allocation_id());
    assert_ne!(id, b.allocation_id());
    drop(a);
    assert_eq!(id, clone.allocation_id());
    assert_ne!(id, b.allocation_id());
}

fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}
fn view<'a>(data: &'a [f32], d: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(data, meta(d)).unwrap()
}
fn output<'a>(data: &'a mut [f32], d: &[usize]) -> TensorViewMut<'a, f32> {
    TensorViewMut::new(data, meta(d)).unwrap()
}
fn snapshot(cache: &BlockKvCache, h: usize, d: usize, e: usize) -> (Vec<f32>, Vec<f32>) {
    let n = cache.len();
    let mut k = vec![0.; n * h * d];
    let mut v = vec![0.; n * h * e];
    cache
        .copy_committed(
            &mut output(&mut k, &[n, h, d]),
            &mut output(&mut v, &[n, h, e]),
        )
        .unwrap();
    (k, v)
}

#[test]
fn scattered_block_attention_matches_contiguous_online_and_causal_oracles() {
    for (h, g) in [(1, 1), (4, 4), (4, 2), (4, 1)] {
        for n in [1usize, 2, 31, 32, 33, 65] {
            for block_tokens in [1, 3, 16, 32] {
                let (d, e) = (3, 5);
                let config =
                    KvBlockConfig::new(n.div_ceil(block_tokens) + 1, block_tokens, g, d, e)
                        .unwrap();
                let pool = KvBlockPool::new(config, config.logical_bytes()).unwrap();
                let retained = pool.stats().unwrap().retained_payload_bytes;
                let mut cache = pool.new_cache(n, 7, 128).unwrap();
                let mut blocker = pool.new_cache(block_tokens, 0, 128).unwrap();
                let make = |size, seed| {
                    (0..size)
                        .map(|i| ((i * 7 + seed) % 29) as f32 / 8. - 1.)
                        .collect::<Vec<_>>()
                };
                let q = make(n * h * d, 1);
                let k = make(n * g * d, 3);
                let v = make(n * g * e, 7);
                let mut offset = 0;
                for count in [1, n - 1] {
                    cache
                        .append(
                            7 + offset as u32,
                            &view(&k[offset * g * d..(offset + count) * g * d], &[count, g, d]),
                            &view(&v[offset * g * e..(offset + count) * g * e], &[count, g, e]),
                        )
                        .unwrap();
                    offset += count;
                    // This cache takes the next physical block between chunks;
                    // the target's logical prefix must cross a physical gap.
                    if offset == 1 && count == 1 {
                        blocker
                            .append(
                                0,
                                &view(&vec![19.; block_tokens * g * d], &[block_tokens, g, d]),
                                &view(&vec![23.; block_tokens * g * e], &[block_tokens, g, e]),
                            )
                            .unwrap();
                    }
                    let qv = view(&q[..offset * h * d], &[offset, h, d]);
                    let kv = view(&k[..offset * g * d], &[offset, g, d]);
                    let vv = view(&v[..offset * g * e], &[offset, g, e]);
                    let mut expected = vec![0.; offset * h * e];
                    let mut reference = expected.clone();
                    let mut actual = expected.clone();
                    let cfg = CausalConfig::new(0.5, 7, 7, 128).unwrap();
                    online::causal(
                        &qv,
                        &kv,
                        &vv,
                        cfg,
                        &mut vec![0.; e + offset.min(32)],
                        &mut output(&mut expected, &[offset, h, e]),
                    )
                    .unwrap();
                    causal(
                        &qv,
                        &kv,
                        &vv,
                        cfg,
                        &mut vec![0.; offset],
                        &mut output(&mut reference, &[offset, h, e]),
                    )
                    .unwrap();
                    let needed = e + offset.min(32);
                    let mut scratch = vec![77.; needed + 3];
                    cache
                        .attend(
                            &qv,
                            7,
                            0.5,
                            &mut scratch,
                            &mut output(&mut actual, &[offset, h, e]),
                        )
                        .unwrap();
                    assert_eq!(actual, expected);
                    assert_eq!(&scratch[needed..], &[77.; 3]);
                    for (&a, &b) in actual.iter().zip(&reference) {
                        assert!((a - b).abs() <= 2e-6 * (1. + b.abs()));
                    }
                    assert_eq!(pool.stats().unwrap().retained_payload_bytes, retained);
                }
                assert_eq!(snapshot(&cache, g, d, e), (k, v));
                assert_eq!(cache.allocated_blocks(), n.div_ceil(block_tokens));
                drop(blocker);
                drop(cache);
                assert_eq!(pool.stats().unwrap().free_blocks, config.blocks());
            }
        }
    }
}

#[test]
fn exhaustion_and_invalid_input_preserve_partial_tail_and_free_list_then_retry() {
    let cfg = KvBlockConfig::new(3, 2, 1, 1, 1).unwrap();
    let pool = KvBlockPool::new(cfg, cfg.logical_bytes()).unwrap();
    let mut a = pool.new_cache(6, 0, 6).unwrap();
    let mut b = pool.new_cache(6, 0, 6).unwrap();
    a.append(
        0,
        &view(&[1., 2., 3.], &[3, 1, 1]),
        &view(&[4., 5., 6.], &[3, 1, 1]),
    )
    .unwrap();
    b.append(0, &view(&[9.], &[1, 1, 1]), &view(&[8.], &[1, 1, 1]))
        .unwrap();
    let old = snapshot(&a, 1, 1, 1);
    let stats = pool.stats().unwrap();
    let before = a.reserved_payload_bytes();
    assert!(matches!(
        a.append(
            3,
            &view(&[7., 8.], &[2, 1, 1]),
            &view(&[9., 10.], &[2, 1, 1])
        ),
        Err(BlockCacheError::Exhausted {
            needed: 1,
            available: 0
        })
    ));
    for (position, k, v) in [
        (2, vec![7.], vec![8.]),
        (3, vec![7., f32::NAN], vec![8., 9.]),
        (3, vec![7., 8.], vec![9., f32::INFINITY]),
        (3, vec![1.; 4], vec![2.; 4]),
    ] {
        assert!(
            a.append(
                position,
                &view(&k, &[k.len(), 1, 1]),
                &view(&v, &[v.len(), 1, 1])
            )
            .is_err()
        );
        assert_eq!(snapshot(&a, 1, 1, 1), old);
        assert_eq!(pool.stats().unwrap(), stats);
        assert_eq!(a.reserved_payload_bytes(), before);
        assert_eq!(a.next_position(), 3);
    }
    b.reset().unwrap();
    assert_eq!(b.next_position(), 0);
    assert_eq!(b.allocated_blocks(), 0);
    a.append(
        3,
        &view(&[7., 8.], &[2, 1, 1]),
        &view(&[9., 10.], &[2, 1, 1]),
    )
    .unwrap();
    assert_eq!(
        snapshot(&a, 1, 1, 1),
        (vec![1., 2., 3., 7., 8.], vec![4., 5., 6., 9., 10.])
    );
    assert_eq!(a.allocated_blocks(), 3);
    assert_eq!(a.reserved_payload_bytes(), cfg.logical_bytes());
    // Appending within the existing tail needs no free block.
    a.append(5, &view(&[11.], &[1, 1, 1]), &view(&[12.], &[1, 1, 1]))
        .unwrap();
    assert_eq!(pool.stats().unwrap().free_blocks, 0);
    a.append(6, &view(&[], &[0, 1, 1]), &view(&[], &[0, 1, 1]))
        .unwrap();
    assert_eq!(a.len(), 6);
    drop(a);
    b.append(0, &view(&[1.; 6], &[6, 1, 1]), &view(&[2.; 6], &[6, 1, 1]))
        .unwrap();
    assert_eq!(snapshot(&b, 1, 1, 1), (vec![1.; 6], vec![2.; 6]));
}

#[test]
fn configuration_budgets_positions_and_failed_reads_do_not_write() {
    for dims in [
        (0, 2, 1, 1, 1),
        (2, 0, 1, 1, 1),
        (2, 2, 0, 1, 1),
        (2, 2, 1, 0, 1),
        (2, 2, 1, 1, 0),
        (usize::MAX, 2, 1, 1, 1),
    ] {
        assert!(KvBlockConfig::new(dims.0, dims.1, dims.2, dims.3, dims.4).is_err());
    }
    let cfg = KvBlockConfig::new(2, 2, 1, 1, 1).unwrap();
    assert!(KvBlockPool::new(cfg, cfg.logical_bytes() - 1).is_err());
    let pool = KvBlockPool::new(cfg, cfg.logical_bytes()).unwrap();
    for (capacity, start, context) in [(0, 0, 4), (5, 0, 10), (3, 2, 4), (1, u32::MAX, u32::MAX)] {
        assert!(pool.new_cache(capacity, start, context).is_err());
    }
    let mut cache = pool.new_cache(2, u32::MAX - 2, u32::MAX).unwrap();
    cache
        .append(
            u32::MAX - 2,
            &view(&[1., 2.], &[2, 1, 1]),
            &view(&[3., 4.], &[2, 1, 1]),
        )
        .unwrap();
    assert_eq!(cache.next_position(), u64::from(u32::MAX));
    let old = snapshot(&cache, 1, 1, 1);
    for (query, start, scratch_size) in [
        (vec![f32::NAN], u32::MAX - 1, 3),
        (vec![1.], u32::MAX, 3),
        (vec![1.], u32::MAX - 1, 2),
    ] {
        let mut out = [91.];
        let mut scratch = vec![92.; scratch_size];
        assert!(
            cache
                .attend(
                    &view(&query, &[1, 1, 1]),
                    start,
                    1.,
                    &mut scratch,
                    &mut output(&mut out, &[1, 1, 1])
                )
                .is_err()
        );
        assert_eq!(out, [91.]);
        assert_eq!(scratch, vec![92.; scratch_size]);
        assert_eq!(snapshot(&cache, 1, 1, 1), old);
    }
    let mut k = [91.; 2];
    let mut v = [92.; 1];
    assert!(
        cache
            .copy_committed(
                &mut output(&mut k, &[2, 1, 1]),
                &mut output(&mut v, &[1, 1, 1])
            )
            .is_err()
    );
    assert_eq!(k, [91.; 2]);
    assert_eq!(v, [92.; 1]);
    assert!(matches!(
        cache.append(0, &view(&[], &[0, 1, 1]), &view(&[], &[0, 1, 1])),
        Err(BlockCacheError::Cache(CacheError::PositionMismatch { .. }))
    ));
}

#[test]
fn strided_broadcast_chunks_queries_and_padded_outputs_preserve_unused_storage() {
    let cfg = KvBlockConfig::new(2, 2, 1, 2, 1).unwrap();
    let pool = KvBlockPool::new(cfg, cfg.logical_bytes()).unwrap();
    let mut cache = pool.new_cache(3, 0, 4).unwrap();
    let k = TensorView::new(
        &[1., 2., 99., 3., 4., 99., 5., 6.],
        TensorMetadata::strided(
            DType::F32,
            TensorShape::new(&[3, 1, 2]).unwrap(),
            &[3, 2, 1],
        )
        .unwrap(),
    )
    .unwrap();
    let v = TensorView::new(
        &[7.],
        TensorMetadata::strided(
            DType::F32,
            TensorShape::new(&[3, 1, 1]).unwrap(),
            &[0, 0, 0],
        )
        .unwrap(),
    )
    .unwrap();
    cache.append(0, &k, &v).unwrap();
    assert_eq!(
        snapshot(&cache, 1, 2, 1),
        (vec![1., 2., 3., 4., 5., 6.], vec![7.; 3])
    );
    let q = TensorView::new(
        &[1., 2.],
        TensorMetadata::strided(
            DType::F32,
            TensorShape::new(&[3, 2, 2]).unwrap(),
            &[0, 0, 1],
        )
        .unwrap(),
    )
    .unwrap();
    let mut data = [99.; 12];
    let md = TensorMetadata::strided(
        DType::F32,
        TensorShape::new(&[3, 2, 1]).unwrap(),
        &[4, 2, 1],
    )
    .unwrap();
    cache
        .attend(
            &q,
            0,
            1.,
            &mut [0.; 4],
            &mut TensorViewMut::new(&mut data, md).unwrap(),
        )
        .unwrap();
    assert_eq!(data, [7., 99., 7., 99., 7., 99., 7., 99., 7., 99., 7., 99.]);
    let empty = pool.new_cache(1, 0, 1).unwrap();
    empty
        .attend(
            &view(&[], &[0, 1, 2]),
            0,
            1.,
            &mut [],
            &mut output(&mut [], &[0, 1, 1]),
        )
        .unwrap();
    assert_eq!(empty.allocated_blocks(), 0);
}

#[test]
fn concurrent_sequences_keep_independent_data_and_recycle_every_block() {
    let cfg = KvBlockConfig::new(8, 3, 1, 2, 1).unwrap();
    let pool = KvBlockPool::new(cfg, cfg.logical_bytes()).unwrap();
    let barrier = Arc::new(Barrier::new(4));
    let threads = (0..4)
        .map(|id| {
            let pool = pool.clone();
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let mut cache = pool.new_cache(6, 0, 6).unwrap();
                barrier.wait();
                for _ in 0..20 {
                    for position in 0..6 {
                        cache
                            .append(
                                position,
                                &view(&[id as f32, position as f32], &[1, 1, 2]),
                                &view(&[id as f32], &[1, 1, 1]),
                            )
                            .unwrap();
                    }
                    let (_, values) = snapshot(&cache, 1, 2, 1);
                    assert_eq!(values, vec![id as f32; 6]);
                    let mut out = [0.; 2];
                    cache
                        .attend(
                            &view(&[1.; 4], &[1, 2, 2]),
                            5,
                            1.,
                            &mut [0.; 7],
                            &mut output(&mut out, &[1, 2, 1]),
                        )
                        .unwrap();
                    assert_eq!(out, [id as f32; 2]);
                    barrier.wait();
                    cache.reset().unwrap();
                    barrier.wait();
                }
            })
        })
        .collect::<Vec<_>>();
    for thread in threads {
        thread.join().unwrap();
    }
    assert_eq!(pool.stats().unwrap().free_blocks, 8);
    let mut cache = pool.new_cache(1, 0, 1).unwrap();
    drop(pool); // A cache keeps its pool allocation alive independently.
    cache
        .append(0, &view(&[1., 2.], &[1, 1, 2]), &view(&[3.], &[1, 1, 1]))
        .unwrap();
    assert_eq!(snapshot(&cache, 1, 2, 1), (vec![1., 2.], vec![3.]));
}

#[test]
fn layer_leases_exclude_competitors_and_roll_back_on_drop_or_late_invalid_commit() {
    let cfg = KvBlockConfig::new(4, 2, 1, 1, 1).unwrap();
    let pool = KvBlockPool::new(cfg, cfg.logical_bytes()).unwrap();
    let mut caches = (0..2)
        .map(|_| pool.new_cache(4, 0, 4).unwrap())
        .collect::<Vec<_>>();
    for (i, c) in caches.iter_mut().enumerate() {
        c.append(
            0,
            &view(&[i as f32], &[1, 1, 1]),
            &view(&[10. + i as f32], &[1, 1, 1]),
        )
        .unwrap();
    }
    let before = caches
        .iter()
        .map(|c| snapshot(c, 1, 1, 1))
        .collect::<Vec<_>>();
    let stats = pool.stats().unwrap();
    let mut competitor = pool.new_cache(4, 0, 4).unwrap();
    {
        let lease = pool.reserve_layers(&mut caches, 2).unwrap();
        assert_eq!(lease.reserved_blocks(), 2);
        assert_eq!(pool.stats().unwrap().reserved_blocks, 2);
        assert_eq!(pool.stats().unwrap().free_blocks, 0);
        assert_eq!(
            lease
                .caches()
                .iter()
                .map(|c| snapshot(c, 1, 1, 1))
                .collect::<Vec<_>>(),
            before
        );
        assert!(matches!(
            competitor.append(0, &view(&[1.], &[1, 1, 1]), &view(&[2.], &[1, 1, 1])),
            Err(BlockCacheError::Exhausted { .. })
        ));
    }
    assert_eq!(pool.stats().unwrap(), stats);
    let lease = pool.reserve_layers(&mut caches, 2).unwrap();
    let good = [3., 4.];
    let bad = [3., f32::NAN];
    assert!(
        lease
            .commit(&[
                BlockAppend {
                    position: 1,
                    keys: view(&good, &[2, 1, 1]),
                    values: view(&good, &[2, 1, 1])
                },
                BlockAppend {
                    position: 1,
                    keys: view(&bad, &[2, 1, 1]),
                    values: view(&good, &[2, 1, 1])
                },
            ])
            .is_err()
    );
    assert_eq!(pool.stats().unwrap(), stats);
    assert_eq!(
        caches
            .iter()
            .map(|c| snapshot(c, 1, 1, 1))
            .collect::<Vec<_>>(),
        before
    );
    let lease = pool.reserve_layers(&mut caches, 2).unwrap();
    lease
        .commit(&[
            BlockAppend {
                position: 1,
                keys: view(&good, &[2, 1, 1]),
                values: view(&good, &[2, 1, 1]),
            },
            BlockAppend {
                position: 1,
                keys: view(&good, &[2, 1, 1]),
                values: view(&good, &[2, 1, 1]),
            },
        ])
        .unwrap();
    assert_eq!(pool.stats().unwrap().reserved_blocks, 0);
    assert_eq!(pool.stats().unwrap().used_blocks, 4);
    for (i, c) in caches.iter().enumerate() {
        assert_eq!(
            snapshot(c, 1, 1, 1),
            (vec![i as f32, 3., 4.], vec![10. + i as f32, 3., 4.])
        );
    }
    pool.reset_layers(&mut caches).unwrap();
    assert_eq!(pool.stats().unwrap().free_blocks, 4);
    assert!(caches.iter().all(BlockKvCache::is_empty));
}

#[test]
fn invalid_transactions_and_staged_attention_preserve_cache_and_lease_counts() {
    let cfg = KvBlockConfig::new(4, 2, 1, 1, 1).unwrap();
    let pool = KvBlockPool::new(cfg, cfg.logical_bytes()).unwrap();
    let other = KvBlockPool::new(cfg, cfg.logical_bytes()).unwrap();
    let mut foreign = [other.new_cache(4, 0, 4).unwrap()];
    assert!(matches!(
        pool.reserve_layers(&mut foreign, 1),
        Err(BlockCacheError::InvalidTransaction)
    ));
    assert!(matches!(
        pool.reset_layers(&mut foreign),
        Err(BlockCacheError::InvalidTransaction)
    ));
    assert!(matches!(
        pool.reserve_layers(&mut [], 1),
        Err(BlockCacheError::InvalidTransaction)
    ));
    let mut caches = [
        pool.new_cache(4, 0, 4).unwrap(),
        pool.new_cache(4, 0, 4).unwrap(),
    ];
    let stats = pool.stats().unwrap();
    assert!(matches!(
        pool.reserve_layers(&mut caches, 5),
        Err(BlockCacheError::Cache(CacheError::CapacityExceeded))
    ));
    let lease = pool.reserve_layers(&mut caches, 1).unwrap();
    assert!(matches!(
        lease.commit(&[]),
        Err(BlockCacheError::InvalidTransaction)
    ));
    assert_eq!(pool.stats().unwrap(), stats);
    let lease = pool.reserve_layers(&mut caches, 1).unwrap();
    let chunk = || BlockAppend {
        position: 0,
        keys: view(&[1., 2.], &[2, 1, 1]),
        values: view(&[3., 4.], &[2, 1, 1]),
    };
    assert!(matches!(
        lease.commit(&[chunk(), chunk()]),
        Err(BlockCacheError::InvalidTransaction)
    ));
    assert_eq!(pool.stats().unwrap(), stats);
    caches[0]
        .append(0, &view(&[1.], &[1, 1, 1]), &view(&[2.], &[1, 1, 1]))
        .unwrap();
    assert!(matches!(
        pool.reserve_layers(&mut caches, 1),
        Err(BlockCacheError::InvalidTransaction)
    ));
    let before = snapshot(&caches[0], 1, 1, 1);
    let stage = BlockAppend {
        position: 1,
        keys: view(&[3., 4.], &[2, 1, 1]),
        values: view(&[5., 6.], &[2, 1, 1]),
    };
    let q = view(&[1., 2.], &[2, 1, 1]);
    let mut actual = [0.; 2];
    caches[0]
        .attend_staged(
            &q,
            1,
            0.5,
            &stage,
            &mut [0.; 4],
            &mut output(&mut actual, &[2, 1, 1]),
        )
        .unwrap();
    let mut expected = [0.; 2];
    online::causal(
        &q,
        &view(&[1., 3., 4.], &[3, 1, 1]),
        &view(&[2., 5., 6.], &[3, 1, 1]),
        CausalConfig::new(0.5, 1, 0, 4).unwrap(),
        &mut [0.; 4],
        &mut output(&mut expected, &[2, 1, 1]),
    )
    .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(snapshot(&caches[0], 1, 1, 1), before);
    assert_eq!(caches[0].len(), 1);
}

#[test]
fn concurrent_layer_leases_hold_disjoint_blocks_and_drop_releases_every_lease() {
    let cfg = KvBlockConfig::new(4, 2, 1, 1, 1).unwrap();
    let pool = KvBlockPool::new(cfg, cfg.logical_bytes()).unwrap();
    let barrier = Arc::new(Barrier::new(3));
    let threads = (0..2)
        .map(|_| {
            let pool = pool.clone();
            let barrier = Arc::clone(&barrier);
            std::thread::spawn(move || {
                let mut layers = [
                    pool.new_cache(4, 0, 4).unwrap(),
                    pool.new_cache(4, 0, 4).unwrap(),
                ];
                let lease = pool.reserve_layers(&mut layers, 1).unwrap();
                barrier.wait();
                barrier.wait();
                drop(lease);
                assert!(layers.iter().all(BlockKvCache::is_empty));
            })
        })
        .collect::<Vec<_>>();
    barrier.wait();
    assert_eq!(pool.stats().unwrap().reserved_blocks, 4);
    assert_eq!(pool.stats().unwrap().free_blocks, 0);
    barrier.wait();
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(pool.stats().unwrap().reserved_blocks, 0);
    assert_eq!(pool.stats().unwrap().free_blocks, 4);
}
