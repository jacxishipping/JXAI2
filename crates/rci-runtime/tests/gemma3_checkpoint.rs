//! Optional trained Gemma 3 regression. Boundary prefixes share one prefill.
use rci_runtime::{
    decoder::{AttentionBackend, IncrementalDecoder},
    gemma3::{Gemma3LoadOptions, load_gemma3},
    generation::{GenerationConfig, GreedyGenerator, greedy_token},
};
#[test]
#[ignore = "requires pinned RCI_GEMMA3_MODEL; run --release; see docs/GEMMA3_GGUF.md"]
fn trained_gemma_hybrid_window_crossing_and_greedy_generation_all_cache_backends() {
    const BUDGET: u64 = 2 << 30;
    let path =
        std::env::var_os("RCI_GEMMA3_MODEL").expect("set RCI_GEMMA3_MODEL to pinned Gemma 3 Q8_0");
    let report: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../docs/qualification/gemma3-270m-q8.json"
        ))
        .unwrap(),
    )
    .unwrap();
    let loaded = load_gemma3(
        &mut std::io::BufReader::new(std::fs::File::open(path).unwrap()),
        &Gemma3LoadOptions {
            max_weight_bytes: BUDGET,
            context_limit: Some(1024),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(loaded.weights.embedding_width(), 640);
    assert_eq!(
        loaded.weights.config().heads * loaded.weights.config().head_width,
        1024
    );
    let profile = loaded.weights.gemma3_config().unwrap();
    assert_eq!(profile.sliding_window, 512);
    assert_eq!(profile.full_attention_interval, 6);
    assert_eq!(loaded.weights.retained_payload_bytes(), 463276544);
    let shared = std::sync::Arc::new(loaded.weights);
    let cases = report["records"].as_array().unwrap();
    for (backend, chunk) in [(0, 1), (1, 17), (2, 17)] {
        let mut decoder = match backend {
            0 => IncrementalDecoder::new_shared(shared.clone(), BUDGET),
            1 => IncrementalDecoder::new_shared_with_attention(
                shared.clone(),
                BUDGET,
                AttentionBackend::Online,
            ),
            _ => IncrementalDecoder::new_shared_with_blocks(shared.clone(), BUDGET, 3),
        }
        .unwrap();
        for case in cases
            .iter()
            .filter(|c| c["prompt_tokens"].as_u64().unwrap() < 10)
        {
            decoder.reset().unwrap();
            let prompt: Vec<u32> = serde_json::from_value(case["prompt"].clone()).unwrap();
            let expected: Vec<u32> = serde_json::from_value(case["reference_ids"].clone()).unwrap();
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
            assert_eq!(ids, expected, "backend={backend}");
            assert_eq!(generator.cached_tokens(), prompt.len() + ids.len());
        }
        decoder.reset().unwrap();
        let long = cases.iter().find(|c| c["prompt_tokens"] == 513).unwrap();
        let prompt: Vec<u32> = serde_json::from_value(long["prompt"].clone()).unwrap();
        let mut last = None;
        for prefix in [511, 512, 513] {
            let start = decoder.len();
            for part in prompt[start..prefix].chunks(chunk) {
                last = Some(decoder.step(part).unwrap().logits);
            }
            let row = last.as_ref().unwrap().as_slice();
            let selected = greedy_token(&row[row.len() - 262144..]).unwrap();
            let case = cases.iter().find(|c| c["prompt_tokens"] == prefix).unwrap();
            assert_eq!(
                selected,
                case["reference_ids"][0].as_u64().unwrap() as u32,
                "prefix={prefix}, backend={backend}"
            );
        }
        let expected: Vec<u32> = serde_json::from_value(long["reference_ids"].clone()).unwrap();
        let mut logits = last.unwrap();
        let mut generated = Vec::new();
        for _ in 0..8 {
            let row = logits.as_slice();
            let id = greedy_token(&row[row.len() - 262144..]).unwrap();
            logits = decoder.step(&[id]).unwrap().logits;
            generated.push(id);
            if Some(id) == loaded.eos_token {
                break;
            }
        }
        assert_eq!(generated, expected, "boundary backend={backend}");
        assert_eq!(decoder.len(), prompt.len() + generated.len());
        decoder.reset().unwrap();
        for layer in 0..18 {
            assert_eq!(decoder.layer_cache_len(layer), Some(0));
        }
        if let Some(stats) = decoder.block_cache_stats().unwrap() {
            assert_eq!(stats.used_blocks, 0);
        }
    }
}
