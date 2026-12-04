//! Optional real-model regression; the qualification script validates artifact hashes.
use rci_runtime::{
    decoder::{AttentionBackend, IncrementalDecoder},
    generation::{GenerationConfig, GreedyGenerator},
    llama::{LlamaLoadOptions, load_llama},
};
#[test]
#[ignore = "requires RCI_QUANT_STORIES_DIR; see docs/QUANTIZED_QUALIFICATION.md"]
fn quantized_stories260k_matches_pinned_reference_ids() {
    let root = std::path::PathBuf::from(
        std::env::var_os("RCI_QUANT_STORIES_DIR").expect("set RCI_QUANT_STORIES_DIR"),
    );
    type Case<'a> = (&'a [u32], &'a [u32]);
    let cases: &[(&str, &[Case<'_>])] = &[
        (
            "Q4_0",
            &[
                (
                    &[1],
                    &[
                        403, 407, 261, 378, 432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426,
                        338,
                    ],
                ),
                (
                    &[1, 403, 407],
                    &[
                        261, 378, 432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426, 338, 401,
                        396,
                    ],
                ),
                (
                    &[1, 261, 376, 298],
                    &[
                        315, 421, 395, 317, 263, 377, 267, 265, 282, 295, 433, 335, 311, 357, 343,
                        426,
                    ],
                ),
            ],
        ),
        (
            "Q8_0",
            &[
                (
                    &[1],
                    &[
                        403, 407, 261, 378, 432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426,
                        338,
                    ],
                ),
                (
                    &[1, 403, 407],
                    &[
                        261, 378, 432, 383, 286, 261, 376, 298, 315, 421, 395, 317, 426, 338, 401,
                        396,
                    ],
                ),
                (
                    &[1, 261, 376, 298],
                    &[
                        315, 421, 395, 317, 263, 377, 267, 265, 282, 295, 433, 335, 311, 357, 426,
                        338,
                    ],
                ),
            ],
        ),
    ];
    for chunk_tokens in [1, 2, 16] {
        for (backend, blocked) in [
            (AttentionBackend::Reference, false),
            (AttentionBackend::Online, false),
            (AttentionBackend::Online, true),
        ] {
            for (format, prompts) in cases {
                let path = root.join(format!("stories260K-{format}-f32down.gguf"));
                let mut reader = std::io::BufReader::new(std::fs::File::open(path).unwrap());
                let loaded = load_llama(
                    &mut reader,
                    &LlamaLoadOptions {
                        context_limit: Some(256),
                        ..Default::default()
                    },
                )
                .unwrap();
                assert_eq!(loaded.weights.config().layers, 5);
                assert_eq!(loaded.weights.config().vocabulary, 512);
                assert_eq!(
                    loaded.weights.retained_payload_bytes(),
                    if *format == "Q4_0" { 356320 } else { 474848 }
                );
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
                for (prompt, expected) in *prompts {
                    decoder.reset().unwrap();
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
                    assert_eq!(actual, *expected);
                    assert_eq!(generation.cached_tokens(), prompt.len() + expected.len());
                }
            }
        }
    }
}
