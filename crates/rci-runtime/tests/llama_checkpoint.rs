//! Optional checkpoint regression. The qualification script validates artifact hashes.
use rci_runtime::{
    decoder::{AttentionBackend, IncrementalDecoder},
    generation::{GenerationConfig, GreedyGenerator},
    llama::{LlamaLoadOptions, load_llama_f32},
};
#[test]
#[ignore = "requires pinned stories260K GGUF via RCI_STORIES260K; see docs/LLAMA_QUALIFICATION.md"]
fn pinned_stories260k_greedy_regression() {
    let path = std::env::var_os("RCI_STORIES260K")
        .expect("set RCI_STORIES260K to pinned stories260K.gguf");
    let cases: &[(&[u32], &[u32])] = &[
        (
            &[1],
            &[
                403, 407, 261, 378, 432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426, 338,
            ],
        ),
        (
            &[1, 403, 407],
            &[
                261, 378, 432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426, 338, 401, 396,
            ],
        ),
        (
            &[1, 261, 376, 298],
            &[
                315, 421, 395, 317, 263, 377, 267, 265, 282, 295, 433, 335, 311, 357, 426, 338,
            ],
        ),
    ];
    for chunk_tokens in [1, 2, 16] {
        for (backend, blocked) in [
            (AttentionBackend::Reference, false),
            (AttentionBackend::Online, false),
            (AttentionBackend::Online, true),
        ] {
            for &(prompt, expected) in cases {
                let mut reader = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
                let loaded = load_llama_f32(
                    &mut reader,
                    &LlamaLoadOptions {
                        context_limit: Some(256),
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(loaded.weights.config().layers, 5);
                assert_eq!(loaded.weights.config().vocabulary, 512);
                let mut decoder = if blocked {
                    IncrementalDecoder::new_with_blocks(loaded.weights, 256 * 1024 * 1024, 3)
                } else {
                    IncrementalDecoder::new_with_attention(
                        loaded.weights,
                        256 * 1024 * 1024,
                        backend,
                    )
                }
                .unwrap();
                let mut generation = GreedyGenerator::new_chunked(
                    &mut decoder,
                    prompt,
                    GenerationConfig {
                        max_new_tokens: 16,
                        stop_token: loaded.eos_token,
                    },
                    chunk_tokens,
                )
                .unwrap();
                let mut actual = Vec::new();
                while let Some(token) = generation.next_token().unwrap() {
                    actual.push(token);
                }
                assert_eq!(actual, expected);
                assert_eq!(generation.cached_tokens(), prompt.len() + expected.len());
                drop(generation);
                for layer in 0..5 {
                    assert_eq!(
                        decoder.layer_cache_len(layer),
                        Some(prompt.len() + expected.len())
                    );
                }
            }
        }
    }
}
