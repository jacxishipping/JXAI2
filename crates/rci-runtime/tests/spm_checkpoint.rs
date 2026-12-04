//! Optional real-model text pipeline regression. Run qualify_spm.py first to
//! validate artifact hashes; no model weights are included in the repository.
use rci_runtime::{
    decoder::IncrementalDecoder,
    generation::{GenerationConfig, GreedyGenerator},
    llama::{LlamaLoadOptions, load_llama},
    llama_tokenizer::{SpmLoadOptions, load_llama_spm},
};
use rci_tokenizer::{DecodeOptions, TokenId, Tokenizer};
use std::io::{BufReader, Seek};
#[test]
#[ignore = "requires RCI_STORIES260K, RCI_QUANT_STORIES_DIR and RCI_BF16_STORIES; see docs/SPM_TOKENIZER.md"]
fn text_input_and_generation_match_pinned_records_in_all_retained_formats() {
    let report: serde_json::Value = serde_json::from_str(include_str!(
        "../../../docs/qualification/stories260k-spm.json"
    ))
    .unwrap();
    let quant = std::path::PathBuf::from(
        std::env::var_os("RCI_QUANT_STORIES_DIR").expect("set RCI_QUANT_STORIES_DIR"),
    );
    let paths = [
        (
            "F32",
            std::path::PathBuf::from(
                std::env::var_os("RCI_STORIES260K").expect("set RCI_STORIES260K"),
            ),
        ),
        ("Q4_0", quant.join("stories260K-Q4_0-f32down.gguf")),
        ("Q8_0", quant.join("stories260K-Q8_0-f32down.gguf")),
        (
            "BF16",
            std::path::PathBuf::from(
                std::env::var_os("RCI_BF16_STORIES").expect("set RCI_BF16_STORIES"),
            ),
        ),
    ];
    for (name, path) in paths {
        let mut input = BufReader::new(std::fs::File::open(path).unwrap());
        let tokenizer = load_llama_spm(&mut input, &SpmLoadOptions::default()).unwrap();
        input.rewind().unwrap();
        let loaded = load_llama(
            &mut input,
            &LlamaLoadOptions {
                context_limit: Some(256),
                ..Default::default()
            },
        )
        .unwrap();
        for (index, piece) in loaded.token_pieces.iter().enumerate() {
            assert_eq!(
                tokenizer
                    .tokenizer
                    .token(TokenId(index as u32))
                    .unwrap()
                    .piece,
                *piece
            );
        }
        let weights = std::sync::Arc::new(loaded.weights);
        for chunk in [1, 16] {
            for blocks in [false, true] {
                let mut decoder = if blocks {
                    IncrementalDecoder::new_shared_with_blocks(
                        weights.clone(),
                        256 * 1024 * 1024,
                        3,
                    )
                } else {
                    IncrementalDecoder::new_shared(weights.clone(), 256 * 1024 * 1024)
                }
                .unwrap();
                for case in report["results"][name]["generation_cases"]
                    .as_array()
                    .unwrap()
                {
                    let ids = tokenizer
                        .tokenizer
                        .encode(
                            case["text"].as_str().unwrap(),
                            tokenizer.encode_options(256),
                        )
                        .unwrap();
                    let prompt: Vec<u32> = ids.into_iter().map(|id| id.0).collect();
                    assert_eq!(
                        prompt,
                        serde_json::from_value::<Vec<u32>>(case["prompt_ids"].clone()).unwrap()
                    );
                    decoder.reset().unwrap();
                    let mut generator = GreedyGenerator::new_chunked(
                        &mut decoder,
                        &prompt,
                        GenerationConfig {
                            max_new_tokens: 16,
                            stop_token: loaded.eos_token,
                        },
                        chunk,
                    )
                    .unwrap();
                    let mut generated = Vec::new();
                    while let Some(id) = generator.next_token().unwrap() {
                        generated.push(TokenId(id));
                    }
                    let expected: Vec<u32> =
                        serde_json::from_value(case["generated_ids"].clone()).unwrap();
                    assert_eq!(
                        generated.iter().map(|id| id.0).collect::<Vec<_>>(),
                        expected
                    );
                    let bytes = tokenizer
                        .tokenizer
                        .decode_bytes(
                            &generated,
                            DecodeOptions {
                                skip_special_tokens: true,
                                ..Default::default()
                            },
                            false,
                        )
                        .unwrap();
                    assert_eq!(
                        bytes,
                        serde_json::from_value::<Vec<u8>>(case["generated_bytes"].clone()).unwrap()
                    );
                }
            }
        }
    }
}
