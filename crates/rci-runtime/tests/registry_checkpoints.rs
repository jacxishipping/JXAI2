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
