#[path = "../examples/support/transformer.rs"]
#[allow(dead_code)]
mod transformer;
use rci_runtime::{
    RopeConfig, RopeLayout,
    decoder::{AttentionBackend, DecoderConfig, DecoderError, DecoderWeights, IncrementalDecoder},
    generation::{GenerationConfig, GreedyGenerator},
};
const BUDGET: u64 = 8 * 1024 * 1024;
fn decoder(backend: AttentionBackend, budget: u64) -> IncrementalDecoder {
    let cfg = DecoderConfig {
        vocabulary: 7,
        heads: 4,
        kv_heads: 2,
        head_width: 4,
        hidden_width: 19,
        layers: 2,
        context: 128,
        epsilon: 1e-5,
        rope: RopeConfig::new(4, 10000., 1., 128, RopeLayout::SplitHalf).unwrap(),
    };
    let f = transformer::fixture(4, 2, 4, 19, 2, vec![1]).unwrap();
    IncrementalDecoder::new_with_attention(
        DecoderWeights::new(cfg, f.inputs, BUDGET).unwrap(),
        budget,
        backend,
    )
    .unwrap()
}
#[test]
fn chunk_sizes_and_existing_prefix_match_full_last_logits_and_generation() {
    for backend in [AttentionBackend::Reference, AttentionBackend::Online] {
        let prompt: Vec<_> = (0..65).map(|i| (i % 7) as u32).collect();
        let mut reference = decoder(backend, BUDGET);
        reference.step(&[1, 2]).unwrap();
        let expected = reference.step(&prompt).unwrap();
        let expected_row = &expected.logits.as_slice()[64 * 7..];
        for chunk in [1, 2, 7, 31, 32, 33, 65, 66, usize::MAX] {
            let mut state = decoder(backend, BUDGET);
            state.step(&[1, 2]).unwrap();
            let output = state.prefill_chunked(&prompt, chunk).unwrap();
            assert_eq!(output.processed_tokens, 65);
            assert_eq!(output.start_position, 2);
            assert_eq!(output.chunks, 65usize.div_ceil(chunk));
            assert!(output.max_step_payload_bytes >= output.last.conservative_payload_bytes);
            assert!(output.max_step_payload_bytes <= BUDGET);
            let last_tokens = if chunk >= 65 {
                65
            } else {
                1 + (65 - 1) % chunk
            };
            assert_eq!(
                output.last.logits.metadata().shape().dimensions(),
                [last_tokens, 7]
            );
            assert_eq!(output.last.start_position, 67 - last_tokens);
            for (a, b) in output.last.logits.as_slice()[(last_tokens - 1) * 7..]
                .iter()
                .zip(expected_row)
            {
                assert!((a - b).abs() <= 3e-5 * (1. + b.abs()));
            }
            assert_eq!(state.len(), 67);
            assert_eq!(state.layer_cache_len(1), Some(67));
            drop(output);
            state.reset().unwrap();
            let options = GenerationConfig {
                max_new_tokens: 4,
                stop_token: None,
            };
            let mut actual =
                GreedyGenerator::new_chunked(&mut state, &prompt, options, chunk).unwrap();
            let mut actual_ids = Vec::new();
            while let Some(id) = actual.next_token().unwrap() {
                actual_ids.push(id);
            }
            let mut full = decoder(backend, BUDGET);
            let mut expected = GreedyGenerator::new(&mut full, &prompt, options).unwrap();
            let mut expected_ids = Vec::new();
            while let Some(id) = expected.next_token().unwrap() {
                expected_ids.push(id);
            }
            assert_eq!(actual_ids, expected_ids);
        }
    }
}
#[test]
fn full_prompt_preflight_rejects_late_bad_ids_context_empty_and_zero_chunks_before_commit() {
    let mut state = decoder(AttentionBackend::Online, BUDGET);
    state.step(&[1, 2]).unwrap();
    for (prompt, chunk) in [
        (vec![1, 2, 3, 7], 1),
        (vec![1; 127], 16),
        (vec![], 1),
        (vec![1], 0),
    ] {
        let error = state.prefill_chunked(&prompt, chunk).unwrap_err();
        assert_eq!(error.committed_tokens, 0);
        assert_eq!(state.len(), 2);
        assert_eq!(state.layer_cache_len(0), Some(2));
    }
    let error = GreedyGenerator::new_chunked(
        &mut state,
        &[1, 2],
        GenerationConfig {
            max_new_tokens: 1,
            stop_token: Some(7),
        },
        1,
    )
    .err()
    .unwrap();
    assert!(matches!(
        error,
        rci_runtime::generation::GenerationError::InvalidStopToken(7)
    ));
    assert_eq!(state.len(), 2);
    state.prefill_chunked(&[1, 2], 1).unwrap();
    assert_eq!(state.len(), 4);
}
#[test]
fn late_budget_failure_reports_exact_progress_and_smaller_chunks_resume_suffix() {
    let backend = AttentionBackend::Reference;
    let mut probe = decoder(backend, BUDGET);
    let limit = probe.step(&[1, 2]).unwrap().conservative_payload_bytes;
    let mut state = decoder(backend, limit);
    let prompt = [1, 2, 3, 4, 5, 6];
    let error = state.prefill_chunked(&prompt, 2).unwrap_err();
    assert_eq!(error.committed_tokens, 2);
    assert_eq!(state.len(), 2);
    assert!(matches!(
        error.source,
        DecoderError::BudgetExceeded | DecoderError::Tensor(_)
    ));
    assert_eq!(state.layer_cache_len(0), Some(2));
    assert_eq!(state.layer_cache_len(1), Some(2));
    let resumed = state
        .prefill_chunked(&prompt[error.committed_tokens..], 1)
        .unwrap();
    assert_eq!(resumed.start_position, 2);
    assert_eq!(state.len(), 6);
    let mut full = decoder(backend, BUDGET);
    let expected = full.step(&prompt).unwrap();
    for (a, b) in resumed
        .last
        .logits
        .as_slice()
        .iter()
        .zip(&expected.logits.as_slice()[5 * 7..])
    {
        assert!((a - b).abs() <= 3e-5 * (1. + b.abs()));
    }
}
#[test]
fn smaller_chunks_reduce_the_conservative_peak_step_budget() {
    for backend in [AttentionBackend::Reference, AttentionBackend::Online] {
        let ids = vec![1; 97];
        let full = decoder(backend, BUDGET).prefill_chunked(&ids, 97).unwrap();
        let split = decoder(backend, BUDGET).prefill_chunked(&ids, 16).unwrap();
        assert!(split.max_step_payload_bytes < full.max_step_payload_bytes);
    }
}
