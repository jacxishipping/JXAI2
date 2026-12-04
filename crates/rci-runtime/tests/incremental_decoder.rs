#[path = "../examples/support/transformer.rs"]
mod transformer;
use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    RopeConfig, RopeLayout,
    decoder::{DecoderConfig, DecoderError, DecoderWeights, IncrementalDecoder},
};
const BUDGET: u64 = 8 * 1024 * 1024;
fn config(heads: usize, kv_heads: usize, d: usize, layers: usize) -> DecoderConfig {
    DecoderConfig {
        vocabulary: 7,
        heads,
        kv_heads,
        head_width: d,
        hidden_width: heads * d + 3,
        layers,
        context: 32,
        epsilon: 1e-5,
        rope: RopeConfig::new(d, 10000., 1., 32, RopeLayout::SplitHalf).unwrap(),
    }
}
fn fixture(cfg: DecoderConfig, ids: Vec<u32>) -> transformer::Fixture {
    transformer::fixture(
        cfg.heads,
        cfg.kv_heads,
        cfg.head_width,
        cfg.hidden_width,
        cfg.layers,
        ids,
    )
    .unwrap()
}
fn decoder(cfg: DecoderConfig, budget: u64) -> IncrementalDecoder {
    let f = fixture(cfg, vec![1]);
    IncrementalDecoder::new(DecoderWeights::new(cfg, f.inputs, BUDGET).unwrap(), budget).unwrap()
}
#[test]
fn chunked_logits_match_full_sequence_across_heads_depths_and_partitions() {
    for (heads, kv_heads) in [(1, 1), (2, 2), (4, 2), (4, 1)] {
        for d in [2, 4] {
            for layers in [1, 3] {
                let cfg = config(heads, kv_heads, d, layers);
                let ids = [1, 4, 2, 6, 0];
                let f = fixture(cfg, ids.to_vec());
                let expected = f
                    .plan
                    .execute_with_tokens(&f.inputs, &f.tokens, &KernelRegistry::new())
                    .unwrap()
                    .output(1)
                    .unwrap()
                    .as_slice()
                    .to_vec();
                for chunks in [vec![5], vec![1; 5], vec![2, 3], vec![1, 3, 1]] {
                    let mut state = decoder(cfg, BUDGET);
                    let retained = state.retained_payload_bytes();
                    let mut offset = 0;
                    for chunk in chunks {
                        let out = state.step(&ids[offset..offset + chunk]).unwrap();
                        assert_eq!(out.start_position, offset);
                        assert_eq!(out.reports.len(), layers * 19 + 3);
                        assert!(out.conservative_payload_bytes <= BUDGET);
                        assert_eq!(out.logits.metadata().shape().dimensions(), [chunk, 7]);
                        for (a, b) in out
                            .logits
                            .as_slice()
                            .iter()
                            .zip(&expected[offset * 7..(offset + chunk) * 7])
                        {
                            assert!((a - b).abs() <= 3e-5 * (1. + b.abs()), "{a} != {b}");
                        }
                        offset += chunk;
                        assert_eq!(state.len(), offset);
                        for layer in 0..layers {
                            assert_eq!(state.layer_cache_len(layer), Some(offset));
                        }
                        assert_eq!(state.retained_payload_bytes(), retained);
                    }
                    state.reset().unwrap();
                    assert!(state.is_empty());
                    for layer in 0..layers {
                        assert_eq!(state.layer_cache_len(layer), Some(0));
                    }
                    let out = state.step(&ids).unwrap();
                    assert_eq!(out.start_position, 0);
                    assert_eq!(state.retained_payload_bytes(), retained);
                    drop(state);
                    assert_eq!(out.logits.as_slice(), expected);
                }
            }
        }
    }
}
#[test]
fn rejected_input_preserves_all_layers_and_context_can_be_filled() {
    let cfg = config(4, 1, 2, 3);
    let mut state = decoder(cfg, BUDGET);
    state.step(&[1, 4]).unwrap();
    assert!(matches!(state.step(&[]), Err(DecoderError::EmptyChunk)));
    assert!(matches!(state.step(&[2, 7]), Err(DecoderError::Kernel(_))));
    assert!(matches!(
        state.step(&[0; 31]),
        Err(DecoderError::ContextExceeded)
    ));
    assert_eq!(state.len(), 2);
    for layer in 0..3 {
        assert_eq!(state.layer_cache_len(layer), Some(2));
    }
    state.step(&[0; 30]).unwrap();
    assert!(matches!(
        state.step(&[0]),
        Err(DecoderError::ContextExceeded)
    ));
    assert_eq!(state.len(), 32);
}
#[test]
fn budget_failure_after_prior_success_allows_retry() {
    let cfg = config(2, 1, 2, 2);
    let mut probe = decoder(cfg, BUDGET);
    probe.step(&[1]).unwrap();
    let two = probe.step(&[4, 2]).unwrap().conservative_payload_bytes;
    let mut state = decoder(cfg, two - 1);
    state.step(&[1]).unwrap();
    assert!(state.step(&[4, 2]).is_err());
    assert_eq!(state.len(), 1);
    for layer in 0..2 {
        assert_eq!(state.layer_cache_len(layer), Some(1));
    }
    let retried = state.step(&[4]).unwrap();
    let mut reference = decoder(cfg, BUDGET);
    let expected = reference.step(&[1, 4]).unwrap();
    assert_eq!(retried.logits.as_slice(), &expected.logits.as_slice()[7..]);
    let retained = state.retained_payload_bytes();
    assert!(
        IncrementalDecoder::new(
            DecoderWeights::new(cfg, fixture(cfg, vec![1]).inputs, BUDGET).unwrap(),
            retained - 1
        )
        .is_err()
    );
}
#[test]
fn finite_weights_can_overflow_logits_without_committing_any_cache() {
    let cfg = config(2, 1, 2, 3);
    let mut f = fixture(cfg, vec![1]);
    // Force finite normalized values and output weights whose products overflow.
    f.inputs[28].as_mut_slice().fill(f32::MAX);
    f.inputs[29].as_mut_slice().fill(f32::MAX);
    let weights = DecoderWeights::new(cfg, f.inputs, BUDGET).unwrap();
    let mut state = IncrementalDecoder::new(weights, BUDGET).unwrap();
    assert!(matches!(
        state.step(&[1]),
        Err(DecoderError::NonFiniteLogits)
    ));
    assert!(state.is_empty());
    for layer in 0..3 {
        assert_eq!(state.layer_cache_len(layer), Some(0));
    }
}
#[test]
fn weights_and_configuration_are_validated_before_state_creation() {
    let cfg = config(2, 1, 2, 1);
    let mut invalid = cfg;
    invalid.kv_heads = 3;
    assert!(matches!(
        DecoderWeights::new(invalid, fixture(cfg, vec![1]).inputs, BUDGET),
        Err(DecoderError::InvalidConfig)
    ));
    let mut f = fixture(cfg, vec![1]);
    f.inputs[7].as_mut_slice()[0] = f32::NAN;
    assert!(matches!(
        DecoderWeights::new(cfg, f.inputs, BUDGET),
        Err(DecoderError::InvalidWeights { index: 7 })
    ));
    let mut f = fixture(cfg, vec![1]);
    f.inputs.pop();
    assert!(matches!(
        DecoderWeights::new(cfg, f.inputs, BUDGET),
        Err(DecoderError::InvalidWeights { .. })
    ));
    assert!(matches!(
        DecoderWeights::new(cfg, fixture(cfg, vec![1]).inputs, 1),
        Err(DecoderError::BudgetExceeded)
    ));
}
#[test]
fn online_backend_matches_reference_across_long_prefill_chunks_and_reports_smaller_scratch() {
    use rci_runtime::decoder::AttentionBackend;
    for (heads, kvheads) in [(1, 1), (4, 2), (4, 1)] {
        let mut cfg = config(heads, kvheads, 4, 2);
        cfg.context = 128;
        cfg.rope = RopeConfig::new(4, 10000., 1., 128, RopeLayout::SplitHalf).unwrap();
        let make = |backend| {
            let f = fixture(cfg, vec![1]);
            IncrementalDecoder::new_with_attention(
                DecoderWeights::new(cfg, f.inputs, BUDGET).unwrap(),
                BUDGET,
                backend,
            )
            .unwrap()
        };
        let ids: Vec<u32> = (0..97).map(|i| (i % 7) as u32).collect();
        for chunks in [vec![97], vec![31, 1, 33, 32], vec![1; 97]] {
            let mut reference = make(AttentionBackend::Reference);
            let mut online = make(AttentionBackend::Online);
            let mut offset = 0;
            for count in chunks {
                let a = reference.step(&ids[offset..offset + count]).unwrap();
                let b = online.step(&ids[offset..offset + count]).unwrap();
                for (a, b) in a.logits.as_slice().iter().zip(b.logits.as_slice()) {
                    assert!((a - b).abs() <= 3e-5 * (1. + a.abs()), "{a} != {b}");
                }
                let reports: Vec<_> = b
                    .reports
                    .iter()
                    .filter(|r| r.selected.id == "scalar.f32.online_attention")
                    .collect();
                assert_eq!(reports.len(), 2);
                assert!(
                    reports
                        .iter()
                        .all(|r| r.workspace_bytes == (4 + (offset + count).min(32)) * 8)
                );
                if offset + count > 36 {
                    assert!(b.conservative_payload_bytes < a.conservative_payload_bytes);
                }
                offset += count;
            }
            assert!(online.step(&[7]).is_err());
            assert_eq!(online.len(), 97);
            online.reset().unwrap();
            assert!(online.is_empty());
            assert!(online.step(&[1]).is_ok());
        }
    }
}
