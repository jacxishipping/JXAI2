//! Optional real checkpoint regression. Artifact provenance is retained in
//! docs/qualification/stories260k-bf16.json; regenerate/verify using its script.
use rci_runtime::{
    decoder::{AttentionBackend, IncrementalDecoder},
    generation::{GenerationConfig, GreedyGenerator},
    llama::{LlamaLoadOptions, load_llama},
};
#[test]
#[ignore = "requires RCI_BF16_STORIES; see docs/BF16_QUALIFICATION.md"]
fn bf16_checkpoint_matches_pinned_reference_across_caches_and_prefill_chunks() {
    let path = std::env::var_os("RCI_BF16_STORIES").expect("set RCI_BF16_STORIES");
    let mut reader = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let loaded = load_llama(
        &mut reader,
        &LlamaLoadOptions {
            context_limit: Some(256),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(loaded.weights.retained_payload_bytes(), 587008);
    let shared = std::sync::Arc::new(loaded.weights);
    type Case<'a> = (&'a [u32], &'a [u32]);
    let cases: &[Case<'_>] = &[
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
    for chunk in [1, 2, 16] {
        for (backend, blocks) in [
            (AttentionBackend::Reference, false),
            (AttentionBackend::Online, false),
            (AttentionBackend::Online, true),
        ] {
            let mut decoder = if blocks {
                IncrementalDecoder::new_shared_with_blocks(shared.clone(), 256 * 1024 * 1024, 3)
            } else {
                IncrementalDecoder::new_shared_with_attention(
                    shared.clone(),
                    256 * 1024 * 1024,
                    backend,
                )
            }
            .unwrap();
            for (prompt, expected) in cases {
                decoder.reset().unwrap();
                let mut generator = GreedyGenerator::new_chunked(
                    &mut decoder,
                    prompt,
                    GenerationConfig {
                        max_new_tokens: 16,
                        stop_token: loaded.eos_token,
                    },
                    chunk,
                )
                .unwrap();
                let mut actual = Vec::new();
                while let Some(token) = generator.next_token().unwrap() {
                    actual.push(token);
                }
                assert_eq!(actual, *expected);
                assert_eq!(generator.cached_tokens(), prompt.len() + expected.len());
            }
        }
    }
}
