#[path = "../examples/support/transformer.rs"]
#[allow(dead_code)]
mod transformer;
use rci_attention::{
    blocks::{BlockCacheError, KvBlockConfig, KvBlockPool},
    cache::CacheError,
};
use rci_runtime::{
    RopeConfig, RopeLayout,
    cancellation::CancellationToken,
    decoder::{AttentionBackend, DecoderConfig, DecoderError, DecoderWeights, IncrementalDecoder},
};
use rci_tensor::TensorError;
use std::sync::{Arc, Barrier};
const BUDGET: u64 = 8 * 1024 * 1024;
fn weights() -> DecoderWeights {
    let config = DecoderConfig {
        vocabulary: 7,
        heads: 4,
        kv_heads: 2,
        head_width: 2,
        hidden_width: 11,
        layers: 3,
        context: 16,
        epsilon: 1e-5,
        rope: RopeConfig::new(2, 10000., 1., 16, RopeLayout::SplitHalf).unwrap(),
    };
    let fixture = transformer::fixture(4, 2, 2, 11, 3, vec![1]).unwrap();
    DecoderWeights::new(config, fixture.inputs, BUDGET).unwrap()
}
fn pool() -> KvBlockPool {
    let config = KvBlockConfig::new(48, 2, 2, 2, 2).unwrap();
    KvBlockPool::new(config, config.logical_bytes()).unwrap()
}
fn decoder(
    weights: Arc<DecoderWeights>,
    pool: KvBlockPool,
    mode: usize,
    budget: u64,
) -> Result<IncrementalDecoder, DecoderError> {
    match mode {
        0 => IncrementalDecoder::new_shared(weights, budget),
        1 => {
            IncrementalDecoder::new_shared_with_attention(weights, budget, AttentionBackend::Online)
        }
        2 => IncrementalDecoder::new_shared_with_blocks(weights, budget, 2),
        _ => IncrementalDecoder::new_shared_with_block_pool(weights, budget, pool),
    }
}
#[test]
fn concurrent_sequences_share_payload_and_preserve_independent_state_and_lifetimes() {
    for mode in 0..4 {
        let weights = Arc::new(weights());
        let pool = pool();
        let ready = Arc::new(Barrier::new(3));
        let mut workers = Vec::new();
        for ids in [[1, 4, 2, 6], [3, 0, 5, 1]] {
            let weights = weights.clone();
            let pool = pool.clone();
            let ready = ready.clone();
            workers.push(std::thread::spawn(move || {
                let mut decoder = decoder(weights.clone(), pool, mode, BUDGET).unwrap();
                assert!(Arc::ptr_eq(&weights, &decoder.shared_weights()));
                drop(weights);
                ready.wait();
                ready.wait();
                let mut expected = IncrementalDecoder::new_with_attention(
                    self::weights(),
                    BUDGET,
                    if mode == 0 {
                        AttentionBackend::Reference
                    } else {
                        AttentionBackend::Online
                    },
                )
                .unwrap();
                for chunk in [&ids[..1], &ids[1..3], &ids[3..]] {
                    let actual = decoder.step(chunk).unwrap();
                    let expected = expected.step(chunk).unwrap();
                    assert_eq!(actual.logits.as_slice(), expected.logits.as_slice());
                }
                assert!(decoder.step(&[7]).is_err());
                let cancelled = CancellationToken::new();
                cancelled.cancel();
                assert!(matches!(
                    decoder.step_cancellable(&[1], &cancelled),
                    Err(DecoderError::Cancelled)
                ));
                assert_eq!(decoder.len(), 4);
                for layer in 0..3 {
                    assert_eq!(decoder.layer_cache_len(layer), Some(4));
                }
                decoder.reset().unwrap();
                assert!(decoder.is_empty());
                let result = decoder.step(&ids).unwrap();
                drop(decoder);
                result
            }));
        }
        ready.wait();
        // One parent handle and one decoder handle per worker: no tensor clone.
        assert_eq!(Arc::strong_count(&weights), 3);
        ready.wait();
        for worker in workers {
            assert_eq!(worker.join().unwrap().logits.as_slice().len(), 28);
        }
        assert_eq!(Arc::strong_count(&weights), 1);
        assert_eq!(pool.stats().unwrap().used_blocks, 0);
        assert_eq!(pool.stats().unwrap().reserved_blocks, 0);
    }
}
#[test]
fn shared_constructors_retain_conservative_admission_and_release_failed_ownership() {
    let weights = Arc::new(weights());
    let pool = pool();
    for mode in 0..4 {
        let admitted = decoder(weights.clone(), pool.clone(), mode, BUDGET).unwrap();
        let bytes = admitted.retained_payload_bytes();
        assert!(bytes > weights.retained_payload_bytes());
        drop(admitted);
        let exact = decoder(weights.clone(), pool.clone(), mode, bytes).unwrap();
        assert_eq!(exact.retained_payload_bytes(), bytes);
        drop(exact);
        assert!(matches!(
            decoder(weights.clone(), pool.clone(), mode, bytes - 1),
            Err(DecoderError::BudgetExceeded)
                | Err(DecoderError::BlockCache(BlockCacheError::Cache(
                    CacheError::Tensor(TensorError::AllocationLimit { .. })
                )))
        ));
        assert_eq!(Arc::strong_count(&weights), 1);
        assert_eq!(pool.stats().unwrap().used_blocks, 0);
    }
    assert!(matches!(
        IncrementalDecoder::new_shared_with_blocks(weights.clone(), BUDGET, 0),
        Err(DecoderError::InvalidConfig)
    ));
    let wrong = KvBlockConfig::new(4, 2, 1, 2, 2).unwrap();
    let wrong = KvBlockPool::new(wrong, wrong.logical_bytes()).unwrap();
    assert!(matches!(
        IncrementalDecoder::new_shared_with_block_pool(weights.clone(), BUDGET, wrong),
        Err(DecoderError::InvalidConfig)
    ));
    assert_eq!(Arc::strong_count(&weights), 1);
}
#[test]
fn owned_constructors_can_export_weights_and_shared_decoders_outlive_originals() {
    let original = IncrementalDecoder::new(weights(), BUDGET).unwrap();
    let weights = original.shared_weights();
    assert_eq!(Arc::strong_count(&weights), 2);
    let mut shared = IncrementalDecoder::new_shared(weights.clone(), BUDGET).unwrap();
    drop(original);
    drop(weights);
    assert!(
        shared
            .step(&[1, 2, 3])
            .unwrap()
            .logits
            .as_slice()
            .iter()
            .all(|x| x.is_finite())
    );
}
