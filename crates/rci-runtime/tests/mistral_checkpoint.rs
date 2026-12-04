//! Optional trained window-crossing checkpoint regression; use release profile.
use rci_runtime::{
    decoder::{AttentionBackend, IncrementalDecoder},
    generation::{GenerationConfig, GreedyGenerator},
    llama::LlamaLoadOptions,
    mistral::{MistralLoadOptions, load_mistral_swa},
};
#[test]
#[ignore = "requires pinned RCI_MISTRAL_MODEL; run --release; see docs/MISTRAL_GGUF.md"]
fn trained_mistral_continuations_cross_window_with_chunks_and_both_cache_layouts() {
    let path = std::env::var_os("RCI_MISTRAL_MODEL")
        .expect("set RCI_MISTRAL_MODEL to pinned TinyMistral Q8_0");
    let report: serde_json::Value = serde_json::from_str(include_str!(
        "../../../docs/qualification/tinymistral-248m-q8.json"
    ))
    .unwrap();
    let loaded = load_mistral_swa(
        &mut std::io::BufReader::new(std::fs::File::open(path).unwrap()),
        &MistralLoadOptions {
            dense: LlamaLoadOptions {
                max_weight_bytes: 2 * 1024 * 1024 * 1024,
                context_limit: Some(128),
                ..Default::default()
            },
            sliding_window: 32,
        },
    )
    .unwrap();
    assert_eq!(loaded.weights.sliding_window(), Some(32));
    assert_eq!(loaded.weights.retained_payload_bytes(), 263600768);
    let shared = std::sync::Arc::new(loaded.weights);
    for (backend, chunk) in [(0, 1), (1, 9), (2, 9)] {
        let mut decoder = match backend {
            0 => IncrementalDecoder::new_shared(shared.clone(), 2 * 1024 * 1024 * 1024),
            1 => IncrementalDecoder::new_shared_with_attention(
                shared.clone(),
                2 * 1024 * 1024 * 1024,
                AttentionBackend::Online,
            ),
            _ => IncrementalDecoder::new_shared_with_blocks(
                shared.clone(),
                2 * 1024 * 1024 * 1024,
                3,
            ),
        }
        .unwrap();
        for case in report["records"].as_array().unwrap() {
            let prompt: Vec<u32> = serde_json::from_value(case["prompt"].clone()).unwrap();
            let expected: Vec<u32> = serde_json::from_value(case["reference_ids"].clone()).unwrap();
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
            while let Some(id) = generator.next_token().unwrap() {
                ids.push(id);
            }
            assert_eq!(
                ids, expected,
                "case {} backend={backend} chunk={chunk}",
                case["name"]
            );
            assert_eq!(generator.cached_tokens(), prompt.len() + ids.len());
        }
    }
}
