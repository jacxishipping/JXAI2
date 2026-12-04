#[path = "../examples/support/transformer.rs"]
#[allow(dead_code)]
mod transformer;
use rci_runtime::{
    DecoderRequest, PayloadAdmission, PoolConfig, PoolError, RopeConfig, RopeLayout, WorkerPool,
    cancellation::CancellationToken,
    decoder::{DecoderConfig, DecoderError, DecoderWeights, IncrementalDecoder},
};
use std::sync::Arc;
const BUDGET: u64 = 1024 * 1024;
fn weights() -> Arc<DecoderWeights> {
    let config = DecoderConfig {
        vocabulary: 7,
        heads: 2,
        kv_heads: 1,
        head_width: 2,
        hidden_width: 7,
        layers: 2,
        context: 16,
        epsilon: 1e-5,
        rope: RopeConfig::new(2, 10000., 1., 16, RopeLayout::SplitHalf).unwrap(),
    };
    let f = transformer::fixture(2, 1, 2, 7, 2, vec![1]).unwrap();
    Arc::new(DecoderWeights::new(config, f.inputs, BUDGET).unwrap())
}
#[test]
fn explicit_domain_deduplicates_across_pools_and_outlives_their_workers() {
    use rci_attention::blocks::{KvBlockConfig, KvBlockPool};
    use rci_runtime::placement::WorkerOptions;
    for blocked in [false, true] {
        let weights = weights();
        let cfg = KvBlockConfig::new(64, 2, 1, 2, 2).unwrap();
        let slab = KvBlockPool::new(cfg, BUDGET).unwrap();
        let make = || {
            DecoderRequest::new(
                if blocked {
                    IncrementalDecoder::new_shared_with_block_pool(
                        weights.clone(),
                        BUDGET,
                        slab.clone(),
                    )
                } else {
                    IncrementalDecoder::new_shared(weights.clone(), BUDGET)
                }
                .unwrap(),
                vec![1],
            )
        };
        // Compute retained private capacity with an independent direct step.
        let mut probe = make();
        let logits = probe.decoder.step(&probe.tokens).unwrap();
        let shared = weights.retained_payload_bytes()
            + if blocked {
                slab.stats().unwrap().retained_payload_bytes
            } else {
                0
            };
        let first_private = probe.decoder.retained_payload_bytes() - shared
            + probe.tokens.capacity() as u64 * 4
            + logits.logits.allocation_bytes();
        let cap = BUDGET + 4 + first_private;
        let admission = PayloadAdmission::new(cap);
        let config = PoolConfig {
            workers: 1,
            queue_capacity: 1,
            max_payload_bytes: cap,
        };
        let a = WorkerPool::new_with_admission(config, WorkerOptions::default(), admission.clone())
            .unwrap();
        let b = WorkerPool::new_with_admission(config, WorkerOptions::default(), a.admission())
            .unwrap();
        let first = a.try_submit_decoder(make()).unwrap().wait().unwrap();
        assert_eq!(first.private_payload_bytes(), first_private);
        // One byte less cannot admit B while A's completed result stays held.
        let low = PayloadAdmission::new(cap - 1);
        let low_pool = WorkerPool::new_with_admission(
            PoolConfig {
                max_payload_bytes: cap - 1,
                ..config
            },
            WorkerOptions::default(),
            low.clone(),
        )
        .unwrap();
        let held = low_pool.try_submit_decoder(make()).unwrap().wait().unwrap();
        let rejected = low_pool.try_submit_decoder(make()).err().unwrap();
        assert!(matches!(rejected.error, PoolError::PayloadBudgetExceeded));
        assert_eq!(
            low.payload_stats().reserved_payload_bytes,
            held.retained_payload_bytes()
        );
        drop(held);
        assert_eq!(low.payload_stats().reserved_payload_bytes, 0);
        let second = b.try_submit_decoder(make()).unwrap().wait().unwrap();
        assert_eq!(
            first.output().unwrap().logits.as_slice(),
            logits.logits.as_slice()
        );
        assert_eq!(
            second.output().unwrap().logits.as_slice(),
            logits.logits.as_slice()
        );
        assert_eq!(
            admission.payload_stats().reserved_payload_bytes,
            first_private * 2 + shared
        );
        assert_eq!(
            admission.payload_stats().shared_allocations,
            if blocked { 2 } else { 1 }
        );
        drop(a);
        drop(b);
        drop(first);
        assert_eq!(
            admission.payload_stats().reserved_payload_bytes,
            second.retained_payload_bytes()
        );
        drop(second);
        assert_eq!(admission.payload_stats().reserved_payload_bytes, 0);
        assert_eq!(admission.payload_stats().shared_allocations, 0);
    }
}
#[test]
fn independent_domains_remain_separate_and_mismatched_limits_fail_explicitly() {
    use rci_runtime::placement::WorkerOptions;
    let config = PoolConfig {
        workers: 1,
        queue_capacity: 1,
        max_payload_bytes: BUDGET + 4,
    };
    let domain = PayloadAdmission::new(BUDGET);
    assert!(
        matches!(WorkerPool::new_with_admission(config, WorkerOptions::default(), domain.clone()), Err(PoolError::AdmissionLimitMismatch { expected: BUDGET, actual }) if actual == BUDGET + 4)
    );
    assert_eq!(domain.payload_stats().reserved_payload_bytes, 0);
    let weights = weights();
    let a = WorkerPool::new(config).unwrap();
    let b = WorkerPool::new(config).unwrap();
    let request = || {
        DecoderRequest::new(
            IncrementalDecoder::new_shared(weights.clone(), BUDGET).unwrap(),
            vec![1],
        )
    };
    let result = a.try_submit_decoder(request()).unwrap().wait().unwrap();
    assert_eq!(b.payload_stats().reserved_payload_bytes, 0);
    let other = b.try_submit_decoder(request()).unwrap().wait().unwrap();
    assert_eq!(
        a.payload_stats().reserved_payload_bytes,
        result.retained_payload_bytes()
    );
    assert_eq!(
        b.payload_stats().reserved_payload_bytes,
        other.retained_payload_bytes()
    );
}
#[test]
fn hosted_sequences_match_direct_execution_and_resume_without_state_copy() {
    for workers in [1, 2, 4] {
        for blocks in [false, true] {
            let weights = weights();
            let pool = WorkerPool::new(PoolConfig {
                workers,
                queue_capacity: 16,
                max_payload_bytes: 16 * BUDGET,
            })
            .unwrap();
            let mut jobs = Vec::new();
            for i in 0..8 {
                let decoder = if blocks {
                    IncrementalDecoder::new_shared_with_blocks(weights.clone(), BUDGET, 3)
                } else {
                    IncrementalDecoder::new_shared(weights.clone(), BUDGET)
                }
                .unwrap();
                let ids = vec![1, i % 7];
                jobs.push(
                    pool.try_submit_decoder(DecoderRequest::new(decoder, ids))
                        .unwrap(),
                );
            }
            for job in jobs.into_iter().rev() {
                let first = job.wait().unwrap();
                assert_eq!(first.request().decoder.len(), 2);
                let original_weights = first.request().decoder.shared_weights();
                assert!(Arc::ptr_eq(&weights, &original_weights));
                let mut direct = if blocks {
                    IncrementalDecoder::new_shared_with_blocks(weights.clone(), BUDGET, 3)
                } else {
                    IncrementalDecoder::new_shared(weights.clone(), BUDGET)
                }
                .unwrap();
                let expected = direct.step(&first.request().tokens).unwrap();
                assert_eq!(
                    first.output().unwrap().logits.as_slice(),
                    expected.logits.as_slice()
                );
                let retained = first.retained_payload_bytes();
                assert_eq!(
                    retained,
                    first.request().decoder.retained_payload_bytes()
                        + first.request().tokens.capacity() as u64 * 4
                        + first.output().unwrap().logits.allocation_bytes()
                );
                let (mut request, output) = first.into_parts();
                drop(output);
                request.tokens = vec![4, 2];
                let next = pool.try_submit_decoder(request).unwrap().wait().unwrap();
                assert_eq!(next.request().decoder.len(), 4);
                assert!(Arc::ptr_eq(
                    &original_weights,
                    &next.request().decoder.shared_weights()
                ));
                assert_eq!(
                    next.output().unwrap().logits.as_slice(),
                    direct.step(&[4, 2]).unwrap().logits.as_slice()
                );
            }
            assert_eq!(pool.reserved_payload_bytes(), 0);
        }
    }
}
#[test]
fn rejected_and_failed_requests_retain_state_and_budget_is_released_on_transfer() {
    let weights = weights();
    let decoder = IncrementalDecoder::new_shared(weights.clone(), BUDGET).unwrap();
    let mut ids = Vec::with_capacity(19);
    ids.extend([1, 2]);
    let needed = BUDGET + ids.capacity() as u64 * 4;
    let low = WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 1,
        max_payload_bytes: needed - 1,
    })
    .unwrap();
    let rejection = low
        .try_submit_decoder(DecoderRequest::new(decoder, ids))
        .err()
        .unwrap();
    assert!(matches!(rejection.error, PoolError::PayloadBudgetExceeded));
    assert_eq!(rejection.request.tokens.capacity(), 19);
    assert!(rejection.request.decoder.is_empty());
    assert!(Arc::ptr_eq(
        &weights,
        &rejection.request.decoder.shared_weights()
    ));
    assert_eq!(low.reserved_payload_bytes(), 0);
    let pool = WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 2,
        max_payload_bytes: needed,
    })
    .unwrap();
    let success = pool
        .try_submit_decoder(rejection.request)
        .unwrap()
        .wait()
        .unwrap();
    assert_eq!(
        pool.reserved_payload_bytes(),
        success.retained_payload_bytes()
    );
    let (mut request, _) = success.into_parts();
    assert_eq!(pool.reserved_payload_bytes(), 0);
    request.tokens = vec![7];
    let failed = pool.try_submit_decoder(request).unwrap().wait().unwrap();
    assert!(failed.output().is_err());
    assert_eq!(failed.request().decoder.len(), 2);
    assert_eq!(
        pool.reserved_payload_bytes(),
        failed.retained_payload_bytes()
    );
    let (mut request, _) = failed.into_parts();
    request.tokens = vec![3];
    request.cancellation.cancel();
    let rejection = pool.try_submit_decoder(request).err().unwrap();
    assert_eq!(rejection.request.decoder.len(), 2);
    assert_eq!(pool.reserved_payload_bytes(), 0);
    let mut request = rejection.request;
    request.cancellation = CancellationToken::new();
    let result = pool.try_submit_decoder(request).unwrap().wait().unwrap();
    assert_eq!(result.request().decoder.len(), 3);
    drop(pool); // Result and its admitted payload may outlive the worker threads.
    assert!(result.output().is_ok());
    assert!(result.retained_payload_bytes() > 0);
}
#[test]
fn empty_or_context_exceeding_chunks_return_decoder_errors_with_ownership() {
    let pool = WorkerPool::new(PoolConfig {
        workers: 1,
        queue_capacity: 1,
        max_payload_bytes: 2 * BUDGET,
    })
    .unwrap();
    let decoder = IncrementalDecoder::new_shared(weights(), BUDGET).unwrap();
    let result = pool
        .try_submit_decoder(DecoderRequest::new(decoder, Vec::new()))
        .unwrap()
        .wait()
        .unwrap();
    assert!(matches!(result.output(), Err(DecoderError::EmptyChunk)));
    let (mut request, _) = result.into_parts();
    request.tokens = vec![1; 17];
    let result = pool.try_submit_decoder(request).unwrap().wait().unwrap();
    assert!(matches!(
        result.output(),
        Err(DecoderError::ContextExceeded)
    ));
    assert!(result.request().decoder.is_empty());
    drop(result);
    assert_eq!(pool.reserved_payload_bytes(), 0);
}
