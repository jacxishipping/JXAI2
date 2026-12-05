#[path = "../examples/support/catalogue_json.rs"]
mod catalogue;
use rci_model::{
    ModelMetadata,
    compatibility::{
        ArchitectureId, ArchitectureRegistry, AttentionPolicy, checkpoint, checkpoints,
    },
};
use rci_tokenizer::{SpecialTokens, TokenId, Vocabulary};
use std::{collections::BTreeSet, path::Path};
#[test]
fn immutable_catalogue_is_unique_consistent_and_backed_by_actual_reports() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut ids = BTreeSet::new();
    let mut hashes = BTreeSet::new();
    let mut archs = BTreeSet::new();
    for e in checkpoints() {
        assert!(ids.insert(e.id()));
        assert!(hashes.insert(e.sha256()));
        archs.insert(e.architecture().as_str());
        assert!(e.file_len() > 0);
        assert_eq!(e.sha256().len(), 64);
        assert!(
            e.sha256()
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        );
        assert_eq!(e.revision().len(), 40);
        assert!(!e.matrix_formats().is_empty());
        assert!(std::ptr::eq(checkpoint(e.id()).unwrap(), e));
        let v = Vocabulary::new(
            e.vocabulary(),
            SpecialTokens {
                bos: Some(TokenId(e.bos_token())),
                eos: Some(TokenId(e.eos_token())),
                ..Default::default()
            },
        )
        .unwrap();
        let m = ModelMetadata::new_with_head_dimension(
            e.architecture().as_str(),
            e.dimensions(),
            e.head_dimension(),
            v,
        )
        .unwrap();
        ArchitectureRegistry.require_execution_support(&m).unwrap();
        assert!(e.smoke_prompt().iter().all(|&id| id < e.vocabulary()));
        assert!(e.smoke_first_id() < e.vocabulary());
        match (e.architecture(), e.attention_policy()) {
            (ArchitectureId::MistralSwa, AttentionPolicy::Sliding { window }) => {
                assert!(window > 0)
            }
            (
                ArchitectureId::Gemma3,
                AttentionPolicy::Hybrid {
                    window,
                    full_interval,
                },
            ) => {
                assert!(window > 0);
                assert!(full_interval > 0);
            }
            (ArchitectureId::Llama | ArchitectureId::Qwen2, AttentionPolicy::FullCausal) => {}
            other => panic!("inconsistent policy: {other:?}"),
        }
        let report: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(root.join(e.evidence_report())).unwrap())
                .unwrap();
        assert_eq!(
            report
                .pointer(e.evidence_sha256_pointer())
                .and_then(|v| v.as_str()),
            Some(e.sha256()),
            "{}",
            e.id()
        );
        let rows = report
            .pointer(e.evidence_records_pointer())
            .unwrap_or_else(|| panic!("missing catalogue evidence/file: {}", e.id()));
        let evidence = rows
            .as_array()
            .unwrap()
            .iter()
            .find(|r| {
                r["prompt"].as_array().is_some_and(|p| {
                    p.iter().filter_map(|n| n.as_u64()).collect::<Vec<_>>()
                        == e.smoke_prompt()
                            .iter()
                            .map(|&n| n as u64)
                            .collect::<Vec<_>>()
                })
            })
            .unwrap();
        assert_eq!(
            evidence["reference_ids"][0].as_u64(),
            Some(e.smoke_first_id() as u64)
        );
    }
    assert_eq!(ids.len(), 7);
    assert_eq!(archs.len(), 4);
    for unknown in ["", "stories260K-f32", "../stories260k-f32", "unqualified"] {
        assert!(checkpoint(unknown).is_none());
    }
}
#[test]
fn exported_json_matches_checked_in_machine_readable_matrix() {
    let checked: serde_json::Value =
        serde_json::from_str(include_str!("../../../docs/compatibility.json")).unwrap();
    assert_eq!(catalogue::catalogue_json(), checked);
    assert_eq!(checked["schema_version"], 3);
    for (entry, checkpoint) in checked["checkpoints"]
        .as_array()
        .unwrap()
        .iter()
        .zip(checkpoints())
    {
        assert_eq!(
            entry["dimensions"]["declared_context"],
            checkpoint.dimensions().context_length
        );
        assert!(entry["dimensions"].get("trained_context").is_none());
        // Schema 3 adds the sharding description; every registered artifact is
        // still a single complete file with one aggregate admission budget.
        assert_eq!(checkpoint.shard_count(), 1);
        assert_eq!(entry["sharding"]["part_count"], 1);
        assert_eq!(
            entry["sharding"]["split_metadata_keys"],
            serde_json::json!(["split.no", "split.count", "split.tensors.count"])
        );
        assert_eq!(entry["sharding"]["aggregate_admission_budget"], true);
    }
}
