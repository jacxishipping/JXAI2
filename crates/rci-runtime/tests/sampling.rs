#[path = "../examples/support/transformer.rs"]
mod transformer;
use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    RopeConfig, RopeLayout,
    decoder::{DecoderConfig, DecoderWeights, IncrementalDecoder},
    generation::{
        GenerationConfig, GreedyGenerator, SamplingGenerationError, SamplingGenerator, StopReason,
    },
    sampling::{Sampler, SamplerConfig},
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
fn sampler_config(seed: u64) -> SamplerConfig {
    SamplerConfig {
        temperature: 0.8,
        top_k: 3,
        top_p: 0.95,
        seed,
        ..SamplerConfig::default()
    }
}
#[test]
fn zero_temperature_reproduces_greedy_sequences_exactly() {
    for (heads, kv_heads) in [(1, 1), (4, 2)] {
        for layers in [1, 2] {
            let prompt = [1, 4, 2];
            let greedy = {
                let mut state = decoder(heads, kv_heads, layers, 32, BUDGET);
                let mut generation =
                    GreedyGenerator::new(&mut state, &prompt, options(8, None)).unwrap();
                (0..8)
                    .map(|_| generation.next_token().unwrap())
                    .collect::<Vec<_>>()
            };
            let sampled = {
                let mut state = decoder(heads, kv_heads, layers, 32, BUDGET);
                let mut sampled = SamplingGenerator::new(
                    &mut state,
                    &prompt,
                    options(8, None),
                    SamplerConfig {
                        temperature: 0.0,
                        seed: 99,
                        ..SamplerConfig::default()
                    },
                )
                .unwrap();
                (0..8)
                    .map(|_| sampled.next_token().unwrap())
                    .collect::<Vec<_>>()
            };
            assert_eq!(greedy, sampled);
        }
    }
}
#[test]
fn identical_seeds_reproduce_identical_token_sequences() {
    let run = |seed| {
        let mut state = decoder(2, 1, 2, 32, BUDGET);
        let mut generation = SamplingGenerator::new(
            &mut state,
            &[1, 4, 2],
            options(12, None),
            sampler_config(seed),
        )
        .unwrap();
        let tokens = (0..12)
            .map(|_| generation.next_token().unwrap().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(generation.generated_tokens(), 12);
        assert_eq!(generation.cached_tokens(), 15);
        assert_eq!(generation.stop_reason(), Some(StopReason::TokenLimit));
        tokens
    };
    let first = run(2026);
    assert_eq!(first, run(2026));
    assert!(first.iter().all(|&token| token < 7));
    // Every returned token is committed exactly once and appears in the bounded
    // penalty history after the three prompt tokens.
    let mut state = decoder(2, 1, 2, 32, BUDGET);
    let mut generation =
        SamplingGenerator::new(&mut state, &[1, 4, 2], options(4, None), sampler_config(7))
            .unwrap();
    let mut expected: Vec<u32> = vec![1, 4, 2];
    for _ in 0..4 {
        expected.push(generation.next_token().unwrap().unwrap());
    }
    assert_eq!(generation.sampler().history(), expected.as_slice());
}
#[test]
fn sampling_observes_prompt_tokens_in_the_penalty_window() {
    let mut state = decoder(2, 1, 2, 32, BUDGET);
    let generation = SamplingGenerator::new(
        &mut state,
        &[1, 1, 4, 2],
        options(1, None),
        SamplerConfig {
            penalty_window: 3,
            ..SamplerConfig::default()
        },
    )
    .unwrap();
    // The window keeps the three most recent prompt tokens, not the oldest.
    assert_eq!(generation.sampler().history(), &[1, 4, 2]);
}
#[test]
fn stop_token_is_committed_before_the_stop_reason_is_reported() {
    let mut probe = decoder(2, 1, 2, 4, BUDGET);
    let token = SamplingGenerator::new(&mut probe, &[1, 4, 2], options(1, None), sampler_config(5))
        .unwrap()
        .next_token()
        .unwrap()
        .unwrap();
    let mut state = decoder(2, 1, 2, 4, BUDGET);
    let mut generation = SamplingGenerator::new(
        &mut state,
        &[1, 4, 2],
        options(1, Some(token)),
        sampler_config(5),
    )
    .unwrap();
    assert_eq!(generation.next_token().unwrap(), Some(token));
    assert_eq!(generation.stop_reason(), Some(StopReason::StopToken));
    assert_eq!(generation.cached_tokens(), 4);
    assert_eq!(generation.next_token().unwrap(), None);
}
#[test]
fn rejected_setup_and_failed_steps_preserve_decoder_and_sampler_state() {
    let mut probe = decoder(2, 1, 2, 32, BUDGET);
    let limit = probe.step(&[1]).unwrap().conservative_payload_bytes;
    let mut state = decoder(2, 1, 2, 32, limit);
    assert!(matches!(
        SamplingGenerator::new(&mut state, &[1], options(5, Some(7)), sampler_config(1)),
        Err(SamplingGenerationError::InvalidStopToken(7))
    ));
    assert!(state.is_empty());
    let mut generation =
        SamplingGenerator::new(&mut state, &[1], options(5, None), sampler_config(1)).unwrap();
    for _ in 0..2 {
        assert!(generation.next_token().is_err());
        assert_eq!(generation.generated_tokens(), 0);
        assert_eq!(generation.cached_tokens(), 1);
        assert_eq!(generation.stop_reason(), None);
        assert_eq!(generation.sampler().history(), &[1]);
    }
    drop(generation);
    assert_eq!(state.layer_cache_len(0), Some(1));
    assert_eq!(state.layer_cache_len(1), Some(1));
}
#[test]
fn synthetic_plan_logits_remain_the_generation_reference() {
    // The shared fixture's full-sequence plan is the generator's reference; keep
    // it executing so both generation paths are compared against live logits.
    let f = transformer::fixture(2, 1, 2, 6, 1, vec![1, 4, 2]).unwrap();
    let result = f
        .plan
        .execute_with_tokens(&f.inputs, &f.tokens, &KernelRegistry::new())
        .unwrap();
    assert_eq!(result.output(1).unwrap().as_slice().len(), 3 * 7);
}
#[test]
fn direct_sampler_matches_the_generator_selection_for_the_same_row() {
    // Selection must depend only on the validated logit row and sampler state,
    // so a direct Sampler draws the same first token as the generator.
    let mut probe = decoder(2, 1, 2, 32, BUDGET);
    let logits = {
        let result = probe.step(&[1, 4, 2]).unwrap().logits;
        let row = &result.as_slice()[result.as_slice().len() - 7..];
        row.to_vec()
    };
    let mut direct = Sampler::new(sampler_config(31)).unwrap();
    for &token in &[1, 4, 2] {
        direct.observe(token);
    }
    let expected = direct.sample(&logits).unwrap();
    let mut state = decoder(2, 1, 2, 32, BUDGET);
    let mut generation =
        SamplingGenerator::new(&mut state, &[1, 4, 2], options(1, None), sampler_config(31))
            .unwrap();
    assert_eq!(generation.next_token().unwrap(), Some(expected));
}
