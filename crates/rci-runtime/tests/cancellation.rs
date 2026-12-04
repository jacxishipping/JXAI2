#[path = "../examples/support/transformer.rs"]
#[allow(dead_code)]
mod transformer;
use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    ExecutionPlan, PlanLimits, RopeConfig, RopeLayout, RuntimeError, SessionState, TensorId,
    cancellation::CancellationToken,
    decoder::{AttentionBackend, DecoderConfig, DecoderError, DecoderWeights, IncrementalDecoder},
    generation::{GenerationConfig, GenerationError, GreedyGenerator},
};
use rci_tensor::{OwnedTensor, TensorShape};
fn decoder() -> IncrementalDecoder {
    let cfg = DecoderConfig {
        vocabulary: 7,
        heads: 4,
        kv_heads: 2,
        head_width: 4,
        hidden_width: 19,
        layers: 2,
        context: 32,
        epsilon: 1e-5,
        rope: RopeConfig::new(4, 10000., 1., 32, RopeLayout::SplitHalf).unwrap(),
    };
    let f = transformer::fixture(4, 2, 4, 19, 2, vec![1]).unwrap();
    IncrementalDecoder::new_with_attention(
        DecoderWeights::new(cfg, f.inputs, 1 << 20).unwrap(),
        1 << 20,
        AttentionBackend::Online,
    )
    .unwrap()
}
#[test]
fn cancelled_public_decoder_and_prefill_calls_preserve_prefix_and_allow_new_request() {
    let token = CancellationToken::new();
    let shared = token.clone();
    std::thread::spawn(move || shared.cancel()).join().unwrap();
    let mut state = decoder();
    state.step(&[1, 2]).unwrap();
    let retained = state.retained_payload_bytes();
    assert!(matches!(
        state.step_cancellable(&[3], &token),
        Err(DecoderError::Cancelled)
    ));
    let error = state
        .prefill_chunked_cancellable(&[3, 4, 5], 1, &token)
        .unwrap_err();
    assert_eq!(error.committed_tokens, 0);
    assert!(matches!(error.source, DecoderError::Cancelled));
    assert_eq!(state.len(), 2);
    assert_eq!(state.layer_cache_len(1), Some(2));
    assert_eq!(state.retained_payload_bytes(), retained);
    state
        .prefill_chunked_cancellable(&[3, 4, 5], 1, &CancellationToken::new())
        .unwrap();
    assert_eq!(state.len(), 5);
}
#[test]
fn cancelled_generation_preserves_pending_token_counts_and_stop_state_then_resumes() {
    let mut state = decoder();
    let options = GenerationConfig {
        max_new_tokens: 2,
        stop_token: None,
    };
    let token = CancellationToken::new();
    token.cancel();
    assert!(matches!(
        GreedyGenerator::new_cancellable(&mut state, &[1, 2], options, &token),
        Err(GenerationError::Decoder(DecoderError::Cancelled))
    ));
    assert!(
        GreedyGenerator::new_chunked_cancellable(&mut state, &[1, 2], options, 1, &token).is_err()
    );
    assert_eq!(state.len(), 0);
    let mut generator = GreedyGenerator::new_chunked_cancellable(
        &mut state,
        &[1, 2],
        options,
        1,
        &CancellationToken::new(),
    )
    .unwrap();
    for _ in 0..2 {
        assert!(matches!(
            generator.next_token_cancellable(&token),
            Err(GenerationError::Decoder(DecoderError::Cancelled))
        ));
    }
    assert_eq!(generator.cached_tokens(), 2);
    assert_eq!(generator.generated_tokens(), 0);
    assert_eq!(generator.stop_reason(), None);
    let actual = generator
        .next_token_cancellable(&CancellationToken::new())
        .unwrap();
    let mut oracle = decoder();
    let mut expected = GreedyGenerator::new(&mut oracle, &[1, 2], options).unwrap();
    assert_eq!(actual, expected.next_token().unwrap());
    generator.next_token().unwrap();
    assert_eq!(generator.generated_tokens(), 2);
    // Already stopped generators return None even with a cancelled token.
    assert_eq!(generator.next_token_cancellable(&token).unwrap(), None);
}
#[test]
fn cancelled_session_drops_prior_outputs_and_is_reusable_and_borrowed_execution_keeps_inputs() {
    let shape = TensorShape::new(&[2]).unwrap();
    let plan = ExecutionPlan::new(
        &[shape.clone()],
        vec![],
        vec![TensorId(0)],
        PlanLimits::default(),
    )
    .unwrap();
    let registry = KernelRegistry::new();
    let mut session = plan.create_session(&registry);
    let input = || vec![OwnedTensor::from_vec(shape.clone(), vec![1., 2.], 8).unwrap()];
    session.run(input()).unwrap();
    let token = CancellationToken::new();
    token.cancel();
    assert!(matches!(
        session.run_cancellable(input(), vec![], &token),
        Err(RuntimeError::Cancelled)
    ));
    assert_eq!(session.state(), SessionState::Failed);
    assert_eq!(session.retained_payload_bytes(), 0);
    assert!(session.reports().is_empty());
    assert!(session.output(0).is_none());
    session
        .run_cancellable(input(), vec![], &CancellationToken::new())
        .unwrap();
    assert_eq!(session.state(), SessionState::Completed);
    let inputs = input();
    assert!(matches!(
        plan.execute_cancellable(&inputs, &[], &registry, &token),
        Err(RuntimeError::Cancelled)
    ));
    assert_eq!(inputs[0].as_slice(), [1., 2.]);
}
