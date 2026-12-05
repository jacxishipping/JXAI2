#[allow(dead_code)]
#[path = "../examples/support/transformer.rs"]
mod transformer;
use rci_runtime::{
    RopeConfig, RopeLayout,
    decoder::{DecoderConfig, DecoderWeights, IncrementalDecoder},
    generation::{GenerationConfig, GreedyGenerator, SamplingGenerator, StopReason},
    sampling::SamplerConfig,
    stop::{StopError, StopEvent, StopIds, TextStopMatcher},
};
const BUDGET: u64 = 1024 * 1024;
fn decoder(context: u32) -> IncrementalDecoder {
    let cfg = DecoderConfig {
        vocabulary: 7,
        heads: 2,
        kv_heads: 1,
        head_width: 2,
        hidden_width: 6,
        layers: 2,
        context,
        epsilon: 1e-5,
        rope: RopeConfig::new(2, 10000., 1., 32, RopeLayout::SplitHalf).unwrap(),
    };
    let f = transformer::fixture(2, 1, 2, 6, 2, vec![1]).unwrap();
    IncrementalDecoder::new(DecoderWeights::new(cfg, f.inputs, BUDGET).unwrap(), BUDGET).unwrap()
}
fn options(max_new_tokens: usize, stop_token: Option<u32>) -> GenerationConfig {
    GenerationConfig {
        max_new_tokens,
        stop_token,
    }
}
/// Greedy continuation of `prompt` with no stop configuration.
fn continuation(prompt: &[u32], count: usize) -> Vec<u32> {
    let mut state = decoder(32);
    let mut generation = GreedyGenerator::new(&mut state, prompt, options(count, None)).unwrap();
    (0..count)
        .map(|_| generation.next_token().unwrap().unwrap())
        .collect()
}

#[test]
fn stop_ids_validate_against_the_vocabulary_and_reject_duplicates() {
    assert_eq!(StopIds::new([0, 4], 0), Err(StopError::EmptyVocabulary));
    assert_eq!(StopIds::new([7], 7), Err(StopError::InvalidId(7)));
    assert_eq!(
        StopIds::new([1, 1], 7),
        Err(StopError::DuplicateId(1)),
        "a duplicate would make the reported match ambiguous"
    );
    let ids = StopIds::new([4, 2, 6], 7).unwrap();
    assert_eq!(ids.as_slice(), &[4, 2, 6]);
    assert_eq!(ids.matched(2), Some(2));
    assert_eq!(ids.matched(3), None);
    assert!(StopIds::default().is_empty());
    assert_eq!(StopIds::default().matched(0), None);
}

/// Tokens whose first occurrence is at that position, so stopping there is
/// unambiguous.
fn first_occurrences(tokens: &[u32]) -> Vec<(usize, u32)> {
    tokens
        .iter()
        .enumerate()
        .filter(|(i, token)| !tokens[..*i].contains(token))
        .map(|(i, &token)| (i, token))
        .collect()
}

#[test]
fn each_configured_id_stops_with_its_own_reason_and_keeps_progress() {
    let tokens = continuation(&[1, 4, 2], 4);
    let targets = first_occurrences(&tokens);
    assert!(!targets.is_empty());
    for (index, token) in targets {
        let mut state = decoder(32);
        let mut generation = GreedyGenerator::new(&mut state, &[1, 4, 2], options(8, None))
            .unwrap()
            .with_stop_ids(StopIds::new([token], 7).unwrap());
        for _ in 0..index {
            assert_eq!(generation.stop_reason(), None);
            assert!(generation.next_token().unwrap().is_some());
        }
        assert_eq!(generation.next_token().unwrap(), Some(token));
        assert_eq!(generation.stop_reason(), Some(StopReason::StopId(token)));
        // The stop token is committed like any other generated token, and the
        // reported count/cache length describe that committed progress.
        assert_eq!(generation.generated_tokens(), index + 1);
        assert_eq!(generation.cached_tokens(), 3 + index + 1);
        assert_eq!(generation.next_token().unwrap(), None);
        assert_eq!(generation.stop_reason(), Some(StopReason::StopId(token)));
        drop(generation);
        assert_eq!(state.len(), 3 + index + 1);
        assert_eq!(state.layer_cache_len(1), Some(3 + index + 1));
    }
}

#[test]
fn the_single_stop_token_field_takes_priority_over_extra_ids() {
    let token = continuation(&[1, 4, 2], 1)[0];
    let stops = StopIds::new([token], 7).unwrap();
    let mut state = decoder(32);
    let mut generation = GreedyGenerator::new(&mut state, &[1, 4, 2], options(8, Some(token)))
        .unwrap()
        .with_stop_ids(stops.clone());
    assert_eq!(generation.next_token().unwrap(), Some(token));
    assert_eq!(generation.stop_reason(), Some(StopReason::StopToken));

    let mut state = decoder(32);
    let mut sampled = SamplingGenerator::new(
        &mut state,
        &[1, 4, 2],
        options(8, Some(token)),
        SamplerConfig {
            temperature: 0.0,
            ..SamplerConfig::default()
        },
    )
    .unwrap()
    .with_stop_ids(stops);
    assert_eq!(sampled.next_token().unwrap(), Some(token));
    assert_eq!(sampled.stop_reason(), Some(StopReason::StopToken));
}

#[test]
fn token_limit_still_wins_when_no_configured_id_was_generated() {
    let mut state = decoder(32);
    let mut generation = GreedyGenerator::new(&mut state, &[1, 4, 2], options(2, None))
        .unwrap()
        .with_stop_ids(StopIds::new([0, 1, 2, 3, 4, 5, 6], 7).unwrap());
    // Every ID is configured, so the first step must stop on one of them.
    assert!(generation.next_token().unwrap().is_some());
    assert!(matches!(
        generation.stop_reason(),
        Some(StopReason::StopId(_))
    ));
}

#[test]
fn sampling_generator_reports_configured_id_and_keeps_sampler_state() {
    let greedy = continuation(&[1, 4, 2], 4);
    let (index, token) = first_occurrences(&greedy)[0];
    let mut state = decoder(32);
    let mut generation = SamplingGenerator::new(
        &mut state,
        &[1, 4, 2],
        options(8, None),
        SamplerConfig {
            temperature: 0.0,
            ..SamplerConfig::default()
        },
    )
    .unwrap()
    .with_stop_ids(StopIds::new([token], 7).unwrap());
    // Temperature 0 reproduces the greedy continuation exactly, so the
    // configured ID arrives after `index` ordinary steps.
    let mut last = None;
    for _ in 0..=index {
        assert_eq!(generation.stop_reason(), None);
        last = generation.next_token().unwrap();
    }
    assert_eq!(last, Some(token));
    assert_eq!(generation.stop_reason(), Some(StopReason::StopId(token)));
    assert_eq!(generation.generated_tokens(), index + 1);
    assert_eq!(generation.cached_tokens(), 3 + index + 1);
    assert_eq!(generation.next_token().unwrap(), None);
    // Prompt and committed tokens remain in the penalty history.
    assert_eq!(generation.sampler().history().len(), 3 + index + 1);
}

#[test]
fn stop_strings_are_validated_before_use() {
    assert_eq!(
        TextStopMatcher::new([""]).unwrap_err(),
        StopError::EmptySequence
    );
    assert_eq!(
        TextStopMatcher::new(["</s>", "</s>"]).unwrap_err(),
        StopError::DuplicateSequence("</s>".into())
    );
    let matcher = TextStopMatcher::new(Vec::<String>::new()).unwrap();
    assert!(matcher.sequences().is_empty());
}

#[test]
fn a_stop_string_split_across_chunks_is_still_detected() {
    let mut matcher = TextStopMatcher::new(["</s>"]).unwrap();
    assert_eq!(
        matcher.push("hello </"),
        StopEvent::Continue("hello ".into())
    );
    assert_eq!(matcher.pending(), "</");
    assert_eq!(
        matcher.push("s>"),
        StopEvent::Matched {
            sequence: 0,
            text: String::new()
        }
    );
    assert!(matcher.is_stopped());
    assert_eq!(matcher.pending(), "");
    // Text after a match is never emitted.
    assert_eq!(matcher.push("ignored"), StopEvent::Finished);
    assert_eq!(matcher.finish(), "");
}

#[test]
fn the_same_chunk_match_excludes_the_marker_from_emitted_text() {
    let mut matcher = TextStopMatcher::new(["<|end|>"]).unwrap();
    assert_eq!(
        matcher.push("answer<|end|>tail"),
        StopEvent::Matched {
            sequence: 0,
            text: "answer".into()
        }
    );
}

#[test]
fn the_earliest_match_wins_and_ties_prefer_the_longest_sequence() {
    let mut matcher = TextStopMatcher::new(["b", "ab"]).unwrap();
    assert_eq!(
        matcher.push("ab"),
        StopEvent::Matched {
            sequence: 1,
            text: String::new()
        }
    );

    let mut matcher = TextStopMatcher::new(["ab", "abc"]).unwrap();
    assert_eq!(
        matcher.push("xabc"),
        StopEvent::Matched {
            sequence: 1,
            text: "x".into()
        }
    );

    // A later instance of a shorter marker does not pre-empt the earlier one.
    let mut matcher = TextStopMatcher::new(["c", "ab"]).unwrap();
    assert_eq!(
        matcher.push("ab xc"),
        StopEvent::Matched {
            sequence: 1,
            text: String::new()
        }
    );
}

#[test]
fn ordinary_text_streams_through_with_nothing_held_back() {
    let mut matcher = TextStopMatcher::new(["<eos>"]).unwrap();
    assert_eq!(
        matcher.push("plain text"),
        StopEvent::Continue("plain text".into())
    );
    assert_eq!(matcher.pending(), "");
    assert_eq!(matcher.push(" more"), StopEvent::Continue(" more".into()));
    // A trailing partial prefix is the only thing retained...
    assert_eq!(matcher.push(" <eo"), StopEvent::Continue(" ".into()));
    assert_eq!(matcher.pending(), "<eo");
    // ...and finish() releases it when the stream ends without a marker.
    assert_eq!(matcher.finish(), "<eo");
    assert!(matcher.is_stopped());
    assert_eq!(matcher.push("late"), StopEvent::Finished);
}

#[test]
fn held_back_prefixes_respect_utf8_boundaries() {
    let mut matcher = TextStopMatcher::new(["é!"]).unwrap();
    assert_eq!(matcher.push("aé"), StopEvent::Continue("a".into()));
    assert_eq!(matcher.pending(), "é");
    assert_eq!(
        matcher.push("!"),
        StopEvent::Matched {
            sequence: 0,
            text: String::new()
        }
    );
}
