//! Optional exact-identity and executable routing smoke for every pinned artifact.
use rci_runtime::{
    decoder::IncrementalDecoder,
    generation::greedy_token,
    llama::LlamaLoadOptions,
    registry::{checkpoints, load_checkpoint},
};
#[test]
#[ignore = "requires RCI_CHECKPOINT_FILES JSON mapping all catalogue IDs to local immutable files; see docs/COMPATIBILITY_REGISTRY.md"]
fn every_exact_catalogue_file_verifies_loads_and_predicts_its_pinned_first_id() {
    let manifest = std::env::var_os("RCI_CHECKPOINT_FILES")
        .expect("set RCI_CHECKPOINT_FILES to a JSON map of checkpoint ID to local path");
    let paths: std::collections::BTreeMap<String, std::path::PathBuf> =
        serde_json::from_str(&std::fs::read_to_string(manifest).unwrap()).unwrap();
    assert_eq!(paths.len(), checkpoints().len());
    for e in checkpoints() {
        let path = paths
            .get(e.id())
            .unwrap_or_else(|| panic!("missing catalogue evidence/file: {}", e.id()));
        let mut reader = std::io::BufReader::new(std::fs::File::open(path).unwrap());
        let loaded = load_checkpoint(
            &mut reader,
            e.id(),
            &LlamaLoadOptions {
                max_weight_bytes: 2 << 30,
                context_limit: Some(128),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(std::ptr::eq(loaded.checkpoint(), e));
        assert_eq!(
            loaded.model().weights.retained_payload_bytes(),
            e.measured_retained_payload_bytes()
        );
        let (_, model) = loaded.into_parts();
        let vocab = model.weights.config().vocabulary;
        let mut decoder = IncrementalDecoder::new(model.weights, 2 << 30).unwrap();
        let output = decoder.prefill_chunked(e.smoke_prompt(), 16).unwrap();
        let row = output.last.logits.as_slice();
        assert_eq!(
            greedy_token(&row[row.len() - vocab..]).unwrap(),
            e.smoke_first_id(),
            "{}",
            e.id()
        );
        println!("verified {}", e.id());
    }
}

#[test]
#[ignore = "requires all seven pinned artifacts via RCI_CHECKPOINT_FILES"]
fn exact_checkpoint_quantized_policies_match_scalar_probabilities_and_greedy() {
    use rci_runtime::decoder::QuantizedExecution;
    let manifest = std::env::var_os("RCI_CHECKPOINT_FILES").expect("set RCI_CHECKPOINT_FILES");
    let paths: std::collections::BTreeMap<String, std::path::PathBuf> =
        serde_json::from_str(&std::fs::read_to_string(manifest).unwrap()).unwrap();
    fn probabilities(row: &[f32]) -> Vec<f64> {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut values: Vec<_> = row
            .iter()
            .map(|&v| (f64::from(v) - f64::from(max)).exp())
            .collect();
        let mass: f64 = values.iter().sum();
        for v in &mut values {
            *v /= mass;
        }
        values
    }
    for e in checkpoints() {
        let mut reader = std::io::BufReader::new(std::fs::File::open(&paths[e.id()]).unwrap());
        let loaded = load_checkpoint(
            &mut reader,
            e.id(),
            &LlamaLoadOptions {
                max_weight_bytes: 2 << 30,
                context_limit: Some(128),
                ..Default::default()
            },
        )
        .unwrap();
        let (_, model) = loaded.into_parts();
        let shared = std::sync::Arc::new(model.weights);
        let vocab = shared.config().vocabulary;
        let mut scalar = IncrementalDecoder::new_shared(shared.clone(), 2 << 30).unwrap();
        let mut candidates: Vec<_> = [QuantizedExecution::Simd, QuantizedExecution::TiledSimd]
            .into_iter()
            .map(|policy| {
                (
                    policy,
                    IncrementalDecoder::new_shared(shared.clone(), 2 << 30)
                        .unwrap()
                        .with_quantized_execution(policy)
                        .unwrap(),
                )
            })
            .collect();
        let mut prompt = e.smoke_prompt().to_vec();
        while prompt.len() < 5 {
            prompt.extend_from_slice(e.smoke_prompt());
        }
        let mut ids = prompt;
        let mut worst = 0f64;
        for _ in 0..4 {
            let reference = scalar.step(&ids).unwrap();
            let reference_row =
                &reference.logits.as_slice()[reference.logits.as_slice().len() - vocab..];
            let reference_prob = probabilities(reference_row);
            let expected_id = greedy_token(reference_row).unwrap();
            for (policy, decoder) in &mut candidates {
                let actual = decoder.step(&ids).unwrap();
                let row = &actual.logits.as_slice()[actual.logits.as_slice().len() - vocab..];
                assert_eq!(
                    greedy_token(row).unwrap(),
                    expected_id,
                    "{} {policy:?}",
                    e.id()
                );
                let diff = probabilities(row)
                    .iter()
                    .zip(&reference_prob)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f64, f64::max);
                worst = worst.max(diff);
                assert!(
                    diff <= 2e-5,
                    "{} {policy:?}: max probability error {diff}",
                    e.id()
                );
            }
            ids = vec![expected_id];
        }
        println!(
            "quantized policy parity {} max_probability_error={worst:e}",
            e.id()
        );
    }
}
