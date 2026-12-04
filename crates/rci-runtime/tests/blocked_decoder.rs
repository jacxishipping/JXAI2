#[path = "../examples/support/transformer.rs"]
#[allow(dead_code)]
mod transformer;
use rci_attention::blocks::{BlockCacheError, KvBlockConfig, KvBlockPool};
use rci_runtime::{
    RopeConfig, RopeLayout,
    cancellation::CancellationToken,
    decoder::{AttentionBackend, DecoderConfig, DecoderError, DecoderWeights, IncrementalDecoder},
    generation::{GenerationConfig, GreedyGenerator},
};
const BUDGET: u64 = 8 * 1024 * 1024;
fn config(heads: usize, kv_heads: usize, layers: usize, context: u32) -> DecoderConfig {
    DecoderConfig {
        vocabulary: 7,
        heads,
        kv_heads,
        head_width: 2,
        hidden_width: heads * 2 + 3,
        layers,
        context,
        epsilon: 1e-5,
        rope: RopeConfig::new(2, 10000., 1., context, RopeLayout::SplitHalf).unwrap(),
    }
}
fn weights(cfg: DecoderConfig) -> DecoderWeights {
    let f = transformer::fixture(
        cfg.heads,
        cfg.kv_heads,
        cfg.head_width,
        cfg.hidden_width,
        cfg.layers,
        vec![1],
    )
    .unwrap();
    DecoderWeights::new(cfg, f.inputs, BUDGET).unwrap()
}
fn online(cfg: DecoderConfig) -> IncrementalDecoder {
    IncrementalDecoder::new_with_attention(weights(cfg), BUDGET, AttentionBackend::Online).unwrap()
}

#[test]
fn block_decoder_matches_contiguous_logits_reports_and_reduces_prefix_payload() {
    for (heads, kv_heads) in [(1, 1), (4, 4), (4, 2), (4, 1)] {
        for layers in [1, 3] {
            let cfg = config(heads, kv_heads, layers, 32);
            for block_tokens in [1, 3, 16] {
                for chunks in [vec![5], vec![1; 5], vec![2, 3]] {
                    let mut a =
                        IncrementalDecoder::new_with_blocks(weights(cfg), BUDGET, block_tokens)
                            .unwrap();
                    let mut b = online(cfg);
                    let ids = [1, 4, 2, 6, 0];
                    let mut offset = 0;
                    for count in chunks {
                        let out = a.step(&ids[offset..offset + count]).unwrap();
                        let expected = b.step(&ids[offset..offset + count]).unwrap();
                        assert_eq!(out.logits.as_slice(), expected.logits.as_slice());
                        assert_eq!(out.block_attention_reports.len(), layers);
                        assert_eq!(
                            out.reports.len() + out.block_attention_reports.len(),
                            expected.reports.len()
                        );
                        offset += count;
                        for report in out.block_attention_reports {
                            assert_eq!(
                                (
                                    report.query_tokens,
                                    report.key_tokens,
                                    report.query_heads,
                                    report.kv_heads,
                                    report.head_width
                                ),
                                (count, offset, heads, kv_heads, 2)
                            );
                        }
                        let actual_temp =
                            out.conservative_payload_bytes - a.retained_payload_bytes();
                        let expected_temp =
                            expected.conservative_payload_bytes - b.retained_payload_bytes();
                        assert_eq!(
                            expected_temp - actual_temp,
                            (2 * offset * kv_heads * 2 * 4 * layers) as u64
                        );
                        let stats = a.block_cache_stats().unwrap().unwrap();
                        assert_eq!(stats.used_blocks, offset.div_ceil(block_tokens) * layers);
                        assert_eq!(stats.reserved_blocks, 0);
                        assert_eq!(a.layer_cache_len(layers), None);
                    }
                    let persistent = a.retained_payload_bytes();
                    a.reset().unwrap();
                    b.reset().unwrap();
                    assert_eq!(a.block_cache_stats().unwrap().unwrap().used_blocks, 0);
                    assert_eq!(a.retained_payload_bytes(), persistent);
                    assert_eq!(
                        a.step(&ids).unwrap().logits.as_slice(),
                        b.step(&ids).unwrap().logits.as_slice()
                    );
                }
            }
        }
    }
}

#[test]
fn shared_pool_exhaustion_preserves_both_decoders_and_other_reset_enables_retry() {
    let cfg = config(2, 1, 2, 32);
    let pc = KvBlockConfig::new(16, 2, 1, 2, 2).unwrap();
    let pool = KvBlockPool::new(pc, pc.logical_bytes()).unwrap();
    let mut a =
        IncrementalDecoder::new_with_block_pool(weights(cfg), BUDGET, pool.clone()).unwrap();
    let mut b =
        IncrementalDecoder::new_with_block_pool(weights(cfg), BUDGET, pool.clone()).unwrap();
    let mut expected = online(cfg);
    let prompt = [1, 4, 2, 6, 0, 1, 4, 2];
    assert_eq!(
        a.step(&prompt).unwrap().logits.as_slice(),
        expected.step(&prompt).unwrap().logits.as_slice()
    );
    b.step(&[6; 8]).unwrap();
    let before = pool.stats().unwrap();
    assert_eq!(before.free_blocks, 0);
    assert!(matches!(
        a.step(&[1]),
        Err(DecoderError::BlockCache(BlockCacheError::Exhausted {
            needed: 2,
            available: 0
        }))
    ));
    assert_eq!(pool.stats().unwrap(), before);
    assert_eq!((a.len(), b.len()), (8, 8));
    for layer in 0..2 {
        assert_eq!(a.layer_cache_len(layer), Some(8));
        assert_eq!(b.layer_cache_len(layer), Some(8));
    }
    let token = CancellationToken::new();
    token.cancel();
    assert!(matches!(
        a.step_cancellable(&[1], &token),
        Err(DecoderError::Cancelled)
    ));
    assert_eq!(pool.stats().unwrap(), before);
    b.reset().unwrap();
    assert_eq!(
        a.step(&[1]).unwrap().logits.as_slice(),
        expected.step(&[1]).unwrap().logits.as_slice()
    );
    assert_eq!(pool.stats().unwrap().reserved_blocks, 0);
    drop(a);
    assert_eq!(pool.stats().unwrap().free_blocks, 16);
    b.step(&prompt).unwrap();
}

#[test]
fn long_chunked_prefill_generation_and_constructor_admission_are_explicit() {
    let cfg = config(4, 1, 2, 128);
    assert!(IncrementalDecoder::new_with_blocks(weights(cfg), BUDGET, 0).is_err());
    assert!(IncrementalDecoder::new_with_blocks(weights(cfg), 1, 16).is_err());
    let pc = KvBlockConfig::new(16, 16, 2, 2, 2).unwrap();
    let pool = KvBlockPool::new(pc, pc.logical_bytes()).unwrap();
    assert!(matches!(
        IncrementalDecoder::new_with_block_pool(weights(cfg), BUDGET, pool),
        Err(DecoderError::InvalidConfig)
    ));
    let mut a = IncrementalDecoder::new_with_blocks(weights(cfg), BUDGET, 3).unwrap();
    let mut b = online(cfg);
    let ids = (0..97).map(|i| (i % 7) as u32).collect::<Vec<_>>();
    let actual = a.prefill_chunked(&ids, 17).unwrap();
    let expected = b.prefill_chunked(&ids, 17).unwrap();
    assert_eq!(
        actual.last.logits.as_slice(),
        expected.last.logits.as_slice()
    );
    assert_eq!(actual.chunks, 6);
    assert_eq!(a.len(), 97);
    let before = a.block_cache_stats().unwrap();
    assert!(a.prefill_chunked(&[1, 7], 1).is_err());
    assert_eq!(a.block_cache_stats().unwrap(), before);
    a.reset().unwrap();
    b.reset().unwrap();
    let gc = GenerationConfig {
        max_new_tokens: 12,
        stop_token: None,
    };
    let mut ga = GreedyGenerator::new_chunked(&mut a, &ids, gc, 17).unwrap();
    let mut gb = GreedyGenerator::new_chunked(&mut b, &ids, gc, 17).unwrap();
    let token = CancellationToken::new();
    token.cancel();
    assert!(ga.next_token_cancellable(&token).is_err());
    for _ in 0..13 {
        assert_eq!(ga.next_token().unwrap(), gb.next_token().unwrap());
    }
    assert_eq!(ga.cached_tokens(), 109);
    assert_eq!(ga.stop_reason(), gb.stop_reason());
}
