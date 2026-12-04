//! Optional trained checkpoint regression. Use --release for this 0.5B model;
//! qualify_qwen2.py verifies the official/derived artifact hashes separately.
use rci_runtime::{
    decoder::IncrementalDecoder,
    generation::{GenerationConfig, GreedyGenerator},
    qwen2::{Qwen2LoadOptions, load_qwen2},
    qwen2_tokenizer::{QwenTokenizerLoadOptions, load_qwen2_bpe},
};
use rci_tokenizer::{TokenId, Tokenizer};
use std::io::Seek;
#[test]
#[ignore = "requires pinned RCI_QWEN2_MODEL; run --release; see docs/QWEN2_GGUF.md"]
fn trained_qwen2_checkpoint_matches_expanded_reference_with_chunked_and_block_caches() {
    let path = std::env::var_os("RCI_QWEN2_MODEL")
        .expect("set RCI_QWEN2_MODEL to the pinned Qwen2.5-0.5B Q8_0 GGUF");
    let report: serde_json::Value = serde_json::from_str(include_str!(
        "../../../docs/qualification/qwen2.5-0.5b-q8.json"
    ))
    .unwrap();
    let mut input = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let tokenizer = load_qwen2_bpe(&mut input, &QwenTokenizerLoadOptions::default()).unwrap();
    input.rewind().unwrap();
    let loaded = load_qwen2(
        &mut input,
        &Qwen2LoadOptions {
            context_limit: Some(256),
            max_weight_bytes: 2 * 1024 * 1024 * 1024,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(loaded.weights.config().layers, 24);
    assert_eq!(loaded.weights.config().heads, 14);
    assert_eq!(loaded.weights.config().kv_heads, 2);
    assert_eq!(loaded.weights.config().vocabulary, 151936);
    assert_eq!(loaded.weights.retained_payload_bytes(), 669763072);
    for (i, piece) in loaded.token_pieces.iter().enumerate() {
        assert_eq!(
            &tokenizer.tokenizer.token(TokenId(i as u32)).unwrap().piece,
            piece
        );
    }
    let shared = std::sync::Arc::new(loaded.weights);
    for blocked in [false, true] {
        for chunk in [1, 4] {
            let mut decoder = if blocked {
                IncrementalDecoder::new_shared_with_blocks(
                    shared.clone(),
                    2 * 1024 * 1024 * 1024,
                    3,
                )
            } else {
                IncrementalDecoder::new_shared(shared.clone(), 2 * 1024 * 1024 * 1024)
            }
            .unwrap();
            for case in report["results"]["expanded-f32"]["records"]
                .as_array()
                .unwrap()
            {
                let prompt: Vec<u32> = serde_json::from_value(case["prompt"].clone()).unwrap();
                let encoded = tokenizer
                    .tokenizer
                    .encode(
                        case["text"].as_str().unwrap(),
                        tokenizer.encode_options(256),
                    )
                    .unwrap();
                assert_eq!(encoded.iter().map(|id| id.0).collect::<Vec<_>>(), prompt);
                let expected: Vec<u32> =
                    serde_json::from_value(case["reference_ids"].clone()).unwrap();
                decoder.reset().unwrap();
                let prefill = decoder.prefill_chunked(&prompt, chunk).unwrap();
                assert_eq!(prefill.last.bias_reports.len(), 72);
                assert!(prefill.last.logits.as_slice().iter().all(|v| v.is_finite()));
                drop(prefill);
                decoder.reset().unwrap();
                let mut generator = GreedyGenerator::new_chunked(
                    &mut decoder,
                    &prompt,
                    GenerationConfig {
                        max_new_tokens: 8,
                        stop_token: loaded.eos_token,
                    },
                    chunk,
                )
                .unwrap();
                let mut ids = Vec::new();
                while let Some(token) = generator.next_token().unwrap() {
                    ids.push(token);
                }
                assert_eq!(ids, expected);
                assert_eq!(generator.cached_tokens(), prompt.len() + expected.len());
            }
        }
    }
}
