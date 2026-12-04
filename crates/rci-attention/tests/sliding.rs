use rci_attention::{
    AttentionError, CausalConfig,
    blocks::{BlockAppend, KvBlockConfig, KvBlockPool},
    causal, online,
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
#[test]
fn window_edges_offsets_heads_and_tiles_match_independent_materialized_mask() {
    for (h, g) in [(1, 1), (4, 4), (4, 2), (4, 1)] {
        for keys in [1usize, 2, 7, 31, 32, 33, 65] {
            for window in [1u32, 2, 3, 31, 32, 33, 128] {
                for (queries, start) in [(keys, 0), (3, keys.saturating_sub(2))] {
                    let (d, e) = (3, 5);
                    let make = |n, seed| {
                        (0..n)
                            .map(|i| ((i * 7 + seed) % 29) as f32 / 8. - 1.)
                            .collect::<Vec<_>>()
                    };
                    let q = make(queries * h * d, 1);
                    let k = make(keys * g * d, 3);
                    let v = make(keys * g * e, 7);
                    let qs = 7 + start as u32;
                    let ks = 7;
                    let cfg = CausalConfig::new(0.5, qs, ks, 256)
                        .unwrap()
                        .with_sliding_window(window)
                        .unwrap();
                    assert_eq!(cfg.sliding_window(), Some(window));
                    let mut expected = vec![0f64; queries * h * e];
                    let mut first_missing = None;
                    for t in 0..queries {
                        let pos = qs as u64 + t as u64;
                        let active: Vec<_> = (0..keys)
                            .filter(|&s| {
                                ks as u64 + s as u64 <= pos
                                    && pos - (ks as u64 + s as u64) < window as u64
                            })
                            .collect();
                        if active.is_empty() {
                            first_missing.get_or_insert(t);
                            continue;
                        }
                        for head in 0..h {
                            let gh = head / (h / g);
                            let scores: Vec<_> = active
                                .iter()
                                .map(|&s| {
                                    (0..d)
                                        .map(|c| {
                                            f64::from(q[(t * h + head) * d + c])
                                                * f64::from(k[(s * g + gh) * d + c])
                                        })
                                        .sum::<f64>()
                                        * 0.5
                                })
                                .collect();
                            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let weights: Vec<_> = scores.iter().map(|x| (x - max).exp()).collect();
                            let total = weights.iter().sum::<f64>();
                            for c in 0..e {
                                expected[(t * h + head) * e + c] = active
                                    .iter()
                                    .zip(&weights)
                                    .map(|(&s, &p)| p / total * f64::from(v[(s * g + gh) * e + c]))
                                    .sum();
                            }
                        }
                    }
                    for tiled in [false, true] {
                        let mut output = vec![99.; queries * h * e];
                        let mut scratch = vec![777.; keys + e + 2];
                        let result = if tiled {
                            online::causal(
                                &view(&q, &[queries, h, d]),
                                &view(&k, &[keys, g, d]),
                                &view(&v, &[keys, g, e]),
                                cfg,
                                &mut scratch,
                                &mut out(&mut output, &[queries, h, e]),
                            )
                        } else {
                            causal(
                                &view(&q, &[queries, h, d]),
                                &view(&k, &[keys, g, d]),
                                &view(&v, &[keys, g, e]),
                                cfg,
                                &mut scratch,
                                &mut out(&mut output, &[queries, h, e]),
                            )
                        };
                        if let Some(query) = first_missing {
                            assert_eq!(result, Err(AttentionError::NoVisibleKey { query }));
                            assert!(output.iter().all(|&x| x == 99.));
                            assert!(scratch.iter().all(|&x| x == 777.));
                        } else {
                            result.unwrap();
                            for (&a, &b) in output.iter().zip(&expected) {
                                assert!(
                                    (f64::from(a) - b).abs() < 2e-6 * (1. + b.abs()),
                                    "{a} != {b}"
                                );
                            }
                            let required = if tiled { e + keys.min(32) } else { keys };
                            assert!(scratch[required..].iter().all(|&x| x == 777.));
                        }
                    }
                }
            }
        }
    }
}
#[test]
fn sliding_mask_never_leaks_old_or_future_values_and_still_validates_all_inputs() {
    assert_eq!(
        CausalConfig::new(1., 0, 0, 32).unwrap().sliding_window(),
        None
    );
    assert!(
        CausalConfig::new(1., 0, 0, 32)
            .unwrap()
            .with_sliding_window(0)
            .is_err()
    );
    let cfg = CausalConfig::new(1., 3, 0, 32)
        .unwrap()
        .with_sliding_window(2)
        .unwrap();
    for tiled in [false, true] {
        for old in [-1e30, 1e30] {
            let mut result = [99.];
            let mut scratch = [777.; 8];
            let k = [0.; 6];
            let v = [old, old, 4., 8., old, old];
            if tiled {
                online::causal(
                    &view(&[0.], &[1, 1, 1]),
                    &view(&k, &[6, 1, 1]),
                    &view(&v, &[6, 1, 1]),
                    cfg,
                    &mut scratch,
                    &mut out(&mut result, &[1, 1, 1]),
                )
                .unwrap();
            } else {
                causal(
                    &view(&[0.], &[1, 1, 1]),
                    &view(&k, &[6, 1, 1]),
                    &view(&v, &[6, 1, 1]),
                    cfg,
                    &mut scratch,
                    &mut out(&mut result, &[1, 1, 1]),
                )
                .unwrap();
            }
            assert_eq!(result, [6.]);
        }
        for operand in [0, 1, 2] {
            let mut q = [0.];
            let mut k = [0.; 6];
            let mut v = [0.; 6];
            match operand {
                0 => q[0] = f32::NAN,
                1 => k[0] = f32::INFINITY,
                _ => v[5] = f32::NAN,
            }
            let mut result = [99.];
            let mut scratch = [777.; 8];
            let r = if tiled {
                online::causal(
                    &view(&q, &[1, 1, 1]),
                    &view(&k, &[6, 1, 1]),
                    &view(&v, &[6, 1, 1]),
                    cfg,
                    &mut scratch,
                    &mut out(&mut result, &[1, 1, 1]),
                )
            } else {
                causal(
                    &view(&q, &[1, 1, 1]),
                    &view(&k, &[6, 1, 1]),
                    &view(&v, &[6, 1, 1]),
                    cfg,
                    &mut scratch,
                    &mut out(&mut result, &[1, 1, 1]),
                )
            };
            assert!(matches!(r, Err(AttentionError::NonFiniteInput { .. })));
            assert_eq!(result, [99.]);
            assert_eq!(scratch, [777.; 8]);
        }
    }
}
#[test]
fn scattered_blocks_and_staged_chunks_apply_the_same_absolute_window_without_eviction() {
    for block in [1usize, 3, 16] {
        for window in [1u32, 2, 7, 32] {
            let (n, h, g, d, e) = (35usize, 4, 2, 3, 5);
            let config = KvBlockConfig::new(n.div_ceil(block) + 2, block, g, d, e).unwrap();
            let pool = KvBlockPool::new(config, config.logical_bytes()).unwrap();
            let mut cache = pool.new_cache(n, 7, 128).unwrap();
            let mut blocker = pool.new_cache(block, 0, 128).unwrap();
            let make = |n, seed| {
                (0..n)
                    .map(|i| ((i * 7 + seed) % 23) as f32 / 8. - 1.)
                    .collect::<Vec<_>>()
            };
            let q = make(n * h * d, 1);
            let k = make(n * g * d, 3);
            let v = make(n * g * e, 7);
            cache
                .append(
                    7,
                    &view(&k[..g * d], &[1, g, d]),
                    &view(&v[..g * e], &[1, g, e]),
                )
                .unwrap();
            blocker
                .append(
                    0,
                    &view(&vec![99.; block * g * d], &[block, g, d]),
                    &view(&vec![99.; block * g * e], &[block, g, e]),
                )
                .unwrap();
            let cfg = CausalConfig::new(0.5, 8, 7, 128)
                .unwrap()
                .with_sliding_window(window)
                .unwrap();
            let mut expected = vec![0.; (n - 1) * h * e];
            causal(
                &view(&q[h * d..], &[n - 1, h, d]),
                &view(&k, &[n, g, d]),
                &view(&v, &[n, g, e]),
                cfg,
                &mut vec![0.; n],
                &mut out(&mut expected, &[n - 1, h, e]),
            )
            .unwrap();
            let stats = pool.stats().unwrap();
            let mut actual = vec![99.; expected.len()];
            let mut scratch = vec![777.; e + n.min(32) + 2];
            let append = BlockAppend {
                position: 8,
                keys: view(&k[g * d..], &[n - 1, g, d]),
                values: view(&v[g * e..], &[n - 1, g, e]),
            };
            cache
                .attend_staged_with_config(
                    &view(&q[h * d..], &[n - 1, h, d]),
                    cfg,
                    &append,
                    &mut scratch,
                    &mut out(&mut actual, &[n - 1, h, e]),
                )
                .unwrap();
            assert_eq!(cache.len(), 1);
            assert_eq!(pool.stats().unwrap(), stats);
            for (&a, &b) in actual.iter().zip(&expected) {
                assert!((a - b).abs() < 2e-6 * (1. + b.abs()));
            }
            cache.append(8, &append.keys, &append.values).unwrap();
            assert_eq!(cache.len(), n);
            actual.fill(99.);
            cache
                .attend_with_config(
                    &view(&q[h * d..], &[n - 1, h, d]),
                    cfg,
                    &mut scratch,
                    &mut out(&mut actual, &[n - 1, h, e]),
                )
                .unwrap();
            for (&a, &b) in actual.iter().zip(&expected) {
                assert!((a - b).abs() < 2e-6 * (1. + b.abs()));
            }
            for bad in [
                CausalConfig::new(0.5, 8, 0, 128).unwrap(),
                CausalConfig::new(0.5, 8, 7, 129).unwrap(),
            ] {
                actual.fill(99.);
                scratch.fill(777.);
                assert!(
                    cache
                        .attend_with_config(
                            &view(&q[h * d..], &[n - 1, h, d]),
                            bad,
                            &mut scratch,
                            &mut out(&mut actual, &[n - 1, h, e])
                        )
                        .is_err()
                );
                assert!(actual.iter().all(|&x| x == 99.));
                assert!(scratch.iter().all(|&x| x == 777.));
            }
        }
    }
}
#[test]
fn configured_contiguous_cache_strides_empty_queries_and_maximum_positions_preserve_contracts() {
    use rci_attention::cache::{KvCache, KvCacheConfig};
    let q = TensorView::new(
        &[0.],
        TensorMetadata::strided(
            DType::F32,
            TensorShape::new(&[2, 4, 2]).unwrap(),
            &[0, 0, 0],
        )
        .unwrap(),
    )
    .unwrap();
    let k = TensorView::new(
        &[0.],
        TensorMetadata::strided(
            DType::F32,
            TensorShape::new(&[4, 2, 2]).unwrap(),
            &[0, 0, 0],
        )
        .unwrap(),
    )
    .unwrap();
    let mut values = vec![777.; 48];
    for t in 0..4 {
        for h in 0..2 {
            for c in 0..3 {
                values[t * 12 + h * 6 + c * 2] = (t * 10 + h * 3 + c) as f32;
            }
        }
    }
    let v = TensorView::new(
        &values,
        TensorMetadata::strided(
            DType::F32,
            TensorShape::new(&[4, 2, 3]).unwrap(),
            &[12, 6, 2],
        )
        .unwrap(),
    )
    .unwrap();
    let cfg = CausalConfig::new(0.5, 10, 7, 128)
        .unwrap()
        .with_sliding_window(2)
        .unwrap();
    let cache_cfg = KvCacheConfig::new(4, 2, 2, 3, 7, 128).unwrap();
    let mut cache = KvCache::new(cache_cfg, cache_cfg.logical_bytes()).unwrap();
    cache.append(7, &k, &v).unwrap();
    for backend in 0..3 {
        let mut data = vec![99.; 80];
        let mut scratch = vec![777.; 10];
        {
            let mut target = TensorViewMut::new(
                &mut data,
                TensorMetadata::strided(
                    DType::F32,
                    TensorShape::new(&[2, 4, 3]).unwrap(),
                    &[40, 8, 2],
                )
                .unwrap(),
            )
            .unwrap();
            match backend {
                0 => causal(&q, &k, &v, cfg, &mut scratch, &mut target).unwrap(),
                1 => online::causal(&q, &k, &v, cfg, &mut scratch, &mut target).unwrap(),
                _ => cache
                    .attend_with_config(&q, cfg, &mut scratch, &mut target)
                    .unwrap(),
            }
        }
        let mut used = [false; 80];
        for t in 0..2 {
            for h in 0..4 {
                for c in 0..3 {
                    let i = t * 40 + h * 8 + c * 2;
                    used[i] = true;
                    assert_eq!(
                        data[i],
                        (if t == 0 { 25 } else { 30 }) as f32 + (h / 2 * 3 + c) as f32
                    );
                }
            }
        }
        for (i, &x) in data.iter().enumerate() {
            if !used[i] {
                assert_eq!(x, 99.);
            }
        }
        assert_eq!(&scratch[7..], &[777.; 3]);
    }
    assert_eq!(cache.len(), 4);
    for bad in [
        CausalConfig::new(0.5, 10, 0, 128).unwrap(),
        CausalConfig::new(0.5, 10, 7, 129).unwrap(),
    ] {
        let mut data = [99.; 24];
        let mut scratch = [777.; 8];
        assert!(
            cache
                .attend_with_config(&q, bad, &mut scratch, &mut out(&mut data, &[2, 4, 3]))
                .is_err()
        );
        assert_eq!(data, [99.; 24]);
        assert_eq!(scratch, [777.; 8]);
    }
    let edge = CausalConfig::new(1., u32::MAX - 2, u32::MAX - 5, u32::MAX)
        .unwrap()
        .with_sliding_window(2)
        .unwrap();
    for tiled in [false, true] {
        let mut data = [99.; 2];
        let mut scratch = [777.; 8];
        if tiled {
            online::causal(
                &view(&[0.; 2], &[2, 1, 1]),
                &view(&[0.; 4], &[4, 1, 1]),
                &view(&[0., 1., 2., 3.], &[4, 1, 1]),
                edge,
                &mut scratch,
                &mut out(&mut data, &[2, 1, 1]),
            )
            .unwrap();
        } else {
            causal(
                &view(&[0.; 2], &[2, 1, 1]),
                &view(&[0.; 4], &[4, 1, 1]),
                &view(&[0., 1., 2., 3.], &[4, 1, 1]),
                edge,
                &mut scratch,
                &mut out(&mut data, &[2, 1, 1]),
            )
            .unwrap();
        }
        assert_eq!(data, [2.5, 3.]);
        let empty = CausalConfig::new(1., 0, 0, 1)
            .unwrap()
            .with_sliding_window(1)
            .unwrap();
        scratch.fill(777.);
        if tiled {
            online::causal(
                &view(&[], &[0, 4, 2]),
                &view(&[], &[0, 2, 2]),
                &view(&[], &[0, 2, 3]),
                empty,
                &mut scratch,
                &mut out(&mut [], &[0, 4, 3]),
            )
            .unwrap();
        } else {
            causal(
                &view(&[], &[0, 4, 2]),
                &view(&[], &[0, 2, 2]),
                &view(&[], &[0, 2, 3]),
                empty,
                &mut scratch,
                &mut out(&mut [], &[0, 4, 3]),
            )
            .unwrap();
        }
        assert_eq!(scratch, [777.; 8]);
    }
}
