use rci_runtime::sampling::{Sampler, SamplingConfig, SamplingError};

#[test]
fn reproducible_stream_and_transactional_errors() {
    let mut a = Sampler::new(SamplingConfig::default(), 42).unwrap();
    let mut b = a.clone();
    assert!(matches!(
        a.sample(&[0., f32::NAN]),
        Err(SamplingError::InvalidLogits)
    ));
    let actual: Vec<_> = (0..64).map(|_| a.sample(&[0.; 5]).unwrap()).collect();
    let expected: Vec<_> = (0..64).map(|_| b.sample(&[0.; 5]).unwrap()).collect();
    assert_eq!(actual, expected);
    assert!(actual.iter().any(|&x| x != actual[0]));
}
#[test]
fn filtering_and_ties() {
    for config in [
        SamplingConfig {
            temperature: 0.,
            ..Default::default()
        },
        SamplingConfig {
            top_k: 1,
            ..Default::default()
        },
        SamplingConfig {
            top_p: 0.01,
            ..Default::default()
        },
    ] {
        let mut sampler = Sampler::new(config, 0).unwrap();
        for _ in 0..32 {
            assert_eq!(sampler.sample(&[-2., 3., 3.]).unwrap(), 1);
        }
    }
    let mut sampler = Sampler::new(
        SamplingConfig {
            temperature: f64::MIN_POSITIVE,
            ..Default::default()
        },
        7,
    )
    .unwrap();
    assert_eq!(sampler.sample(&[-f32::MAX, f32::MAX]).unwrap(), 1);
}
#[test]
fn invalid_config_and_budgets() {
    for config in [
        SamplingConfig {
            temperature: -1.,
            ..Default::default()
        },
        SamplingConfig {
            temperature: f64::NAN,
            ..Default::default()
        },
        SamplingConfig {
            top_p: 0.,
            ..Default::default()
        },
        SamplingConfig {
            top_p: 1.01,
            ..Default::default()
        },
        SamplingConfig {
            max_vocabulary: 0,
            ..Default::default()
        },
    ] {
        assert!(matches!(
            Sampler::new(config, 0),
            Err(SamplingError::InvalidConfig)
        ));
    }
    let mut sampler = Sampler::new(
        SamplingConfig {
            max_vocabulary: 1,
            ..Default::default()
        },
        0,
    )
    .unwrap();
    assert!(matches!(
        sampler.sample(&[0., 1.]),
        Err(SamplingError::VocabularyLimit)
    ));
    assert!(matches!(
        sampler.sample(&[]),
        Err(SamplingError::InvalidLogits)
    ));
    assert!(matches!(
        sampler.sample(&[f32::INFINITY]),
        Err(SamplingError::InvalidLogits)
    ));
}

#[path = "../examples/support/transformer.rs"]
#[allow(dead_code)]
mod transformer;
use rci_runtime::{
    RopeConfig, RopeLayout,
    cancellation::CancellationToken,
    decoder::{AttentionBackend, DecoderConfig, DecoderWeights, IncrementalDecoder},
    generation::GenerationConfig,
    sampling::SamplingGenerator,
};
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
fn cancelled_steps_preserve_random_stream_and_cache() {
    let mut a = decoder();
    let mut b = decoder();
    let config = GenerationConfig {
        max_new_tokens: 8,
        stop_token: None,
    };
    let sampler = Sampler::new(SamplingConfig::default(), 123).unwrap();
    let mut actual = SamplingGenerator::new(&mut a, &[1, 2], config, sampler.clone()).unwrap();
    let mut expected = SamplingGenerator::new(&mut b, &[1, 2], config, sampler).unwrap();
    let cancellation = CancellationToken::new();
    cancellation.cancel();
    for _ in 0..8 {
        assert!(actual.next_token_cancellable(&cancellation).is_err());
        assert_eq!(actual.generated_tokens(), expected.generated_tokens());
        assert_eq!(actual.cached_tokens(), expected.cached_tokens());
        assert_eq!(actual.next_token().unwrap(), expected.next_token().unwrap());
    }
    assert_eq!(actual.next_token().unwrap(), None);
}
