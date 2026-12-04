#[path = "../examples/support/transformer.rs"]
mod transformer;
use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    RopeConfig, RopeLayout,
    decoder::{DecoderConfig, DecoderWeights, IncrementalDecoder},
    generation::{GenerationConfig, GenerationError, GreedyGenerator, StopReason, greedy_token},
};
const BUDGET: u64 = 1024 * 1024;
fn decoder(
    heads: usize,
    kv_heads: usize,
    layers: usize,
    context: u32,
    budget: u64,
) -> IncrementalDecoder {
    let cfg = DecoderConfig {
        vocabulary: 7,
        heads,
        kv_heads,
        head_width: 2,
        hidden_width: 6,
        layers,
        context,
        epsilon: 1e-5,
        rope: RopeConfig::new(2, 10000., 1., 32, RopeLayout::SplitHalf).unwrap(),
    };
    let f = transformer::fixture(heads, kv_heads, 2, 6, layers, vec![1]).unwrap();
    IncrementalDecoder::new(DecoderWeights::new(cfg, f.inputs, BUDGET).unwrap(), budget).unwrap()
}
fn options(max_new_tokens: usize, stop_token: Option<u32>) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens,
        stop_token,
    }
}
#[test]
fn selection_checks_all_logits_and_breaks_ties_by_lowest_id() {
    assert_eq!(greedy_token(&[-3., 2., 2., 1.]).unwrap(), 1);
    assert_eq!(greedy_token(&[-0., 0.]).unwrap(), 0);
    assert_eq!(greedy_token(&[-5., -2., -3.]).unwrap(), 1);
    for row in [
        vec![],
        vec![1., f32::NAN],
        vec![f32::INFINITY, 0.],
        vec![0., f32::NEG_INFINITY],
    ] {
        assert!(matches!(
            greedy_token(&row),
            Err(GenerationError::InvalidLogits)
        ));
    }
}
#[test]
fn generated_tokens_match_independent_full_sequence_greedy_loop() {
    for (heads, kv_heads) in [(1, 1), (2, 2), (4, 2), (4, 1)] {
        for layers in [1, 3] {
            let mut state = decoder(heads, kv_heads, layers, 32, BUDGET);
            let prompt = [1, 4, 2];
            let mut sequence = prompt.to_vec();
            let mut generation =
                GreedyGenerator::new(&mut state, &prompt, options(6, None)).unwrap();
            for i in 0..6 {
                let f =
                    transformer::fixture(heads, kv_heads, 2, 6, layers, sequence.clone()).unwrap();
                let result = f
                    .plan
                    .execute_with_tokens(&f.inputs, &f.tokens, &KernelRegistry::new())
                    .unwrap();
                let logits = result.output(1).unwrap().as_slice();
                // Separate argmax oracle, descending score then ascending ID.
                let expected = (0..7)
                    .min_by(|&a, &b| {
                        logits[logits.len() - 7 + b]
                            .partial_cmp(&logits[logits.len() - 7 + a])
                            .unwrap()
                            .then(a.cmp(&b))
                    })
                    .unwrap() as u32;
                assert_eq!(generation.next_token().unwrap(), Some(expected));
                sequence.push(expected);
                assert_eq!(generation.generated_tokens(), i + 1);
                assert_eq!(generation.cached_tokens(), sequence.len());
            }
            assert_eq!(generation.stop_reason(), Some(StopReason::TokenLimit));
            assert_eq!(generation.next_token().unwrap(), None);
            assert_eq!(generation.next_token().unwrap(), None);
            drop(generation);
            assert_eq!(state.len(), 9);
            assert_eq!(state.layer_cache_len(layers - 1), Some(9));
        }
    }
}
#[test]
fn stop_token_is_committed_and_takes_priority_over_other_limits() {
    let mut probe = decoder(2, 1, 2, 4, BUDGET);
    let token = GreedyGenerator::new(&mut probe, &[1, 4, 2], options(1, None))
        .unwrap()
        .next_token()
        .unwrap()
        .unwrap();
    let mut state = decoder(2, 1, 2, 4, BUDGET);
    let mut generation =
        GreedyGenerator::new(&mut state, &[1, 4, 2], options(1, Some(token))).unwrap();
    assert_eq!(generation.next_token().unwrap(), Some(token));
    assert_eq!(generation.stop_reason(), Some(StopReason::StopToken));
    assert_eq!(generation.cached_tokens(), 4);
    assert_eq!(generation.next_token().unwrap(), None);
}
#[test]
fn context_and_zero_token_limits_stop_without_extra_decoder_steps() {
    let mut state = decoder(2, 1, 2, 4, BUDGET);
    state.step(&[1]).unwrap();
    let mut generation = GreedyGenerator::new(&mut state, &[4, 2], options(8, None)).unwrap();
    assert!(generation.next_token().unwrap().is_some());
    assert_eq!(generation.stop_reason(), Some(StopReason::ContextFull));
    assert_eq!(generation.next_token().unwrap(), None);
    drop(generation);
    state.reset().unwrap();
    let mut generation = GreedyGenerator::new(&mut state, &[1], options(0, None)).unwrap();
    assert_eq!(generation.stop_reason(), Some(StopReason::TokenLimit));
    assert_eq!(generation.next_token().unwrap(), None);
    assert_eq!(generation.cached_tokens(), 1);
}
#[test]
fn invalid_setup_and_failed_generation_preserve_prior_progress() {
    let mut probe = decoder(2, 1, 2, 32, BUDGET);
    let limit = probe.step(&[1]).unwrap().conservative_payload_bytes;
    let mut state = decoder(2, 1, 2, 32, limit);
    assert!(matches!(
        GreedyGenerator::new(&mut state, &[1], options(5, Some(7))),
        Err(GenerationError::InvalidStopToken(7))
    ));
    assert!(state.is_empty());
    assert!(GreedyGenerator::new(&mut state, &[], options(5, None)).is_err());
    assert!(state.is_empty());
    let mut generation = GreedyGenerator::new(&mut state, &[1], options(5, None)).unwrap();
    for _ in 0..2 {
        assert!(generation.next_token().is_err());
        assert_eq!(generation.generated_tokens(), 0);
        assert_eq!(generation.cached_tokens(), 1);
        assert_eq!(generation.stop_reason(), None);
    }
    drop(generation);
    assert_eq!(state.layer_cache_len(0), Some(1));
    assert_eq!(state.layer_cache_len(1), Some(1));
}
