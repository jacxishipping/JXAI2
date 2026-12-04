//! Qualification-only observations, compiled out of the production library.
//! Values are copied only while this thread explicitly enables capture.
use super::IncrementalDecoder;
use crate::{llama::LlamaLoadOptions, registry};
use rci_tensor::OwnedTensor;
use std::{cell::RefCell, collections::BTreeMap, path::PathBuf};

struct Observation {
    stage: &'static str,
    values: Vec<f32>,
}
thread_local! {
    static OBSERVATIONS: RefCell<Option<Vec<Observation>>> = const { RefCell::new(None) };
}
pub(super) fn observe(stage: &'static str, tensor: &OwnedTensor<f32>) {
    OBSERVATIONS.with(|slot| {
        if let Some(records) = slot.borrow_mut().as_mut() {
            records.push(Observation {
                stage,
                values: tensor.as_slice().to_vec(),
            });
        }
    });
}
struct Reset;
impl Drop for Reset {
    fn drop(&mut self) {
        OBSERVATIONS.with(|slot| *slot.borrow_mut() = None);
    }
}

#[test]
#[ignore = "requires RCI_CHECKPOINT_FILES and RCI_INTERMEDIATE_REFERENCE; see docs/CHECKPOINT_INTERMEDIATES.md"]
fn registered_checkpoint_intermediates_match_pinned_reference() {
    let paths: BTreeMap<String, PathBuf> = serde_json::from_slice(
        &std::fs::read(std::env::var_os("RCI_CHECKPOINT_FILES").expect("set checkpoint file map"))
            .unwrap(),
    )
    .unwrap();
    let reference: serde_json::Value = serde_json::from_slice(
        &std::fs::read(
            std::env::var_os("RCI_INTERMEDIATE_REFERENCE").expect("set reference JSON path"),
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(reference["schema_version"], 1);
    assert_eq!(
        reference["reference_revision"],
        "59b716523f1ba73be12a9f0f51eb4c072b7fa523"
    );
    assert_eq!(reference["absolute_relative_tolerance"], 3e-5);
    let records = reference["records"].as_array().unwrap();
    assert_eq!(records.len(), registry::checkpoints().len());
    let mut seen = std::collections::BTreeSet::new();
    for record in records {
        let id = record["checkpoint_id"].as_str().unwrap();
        assert!(seen.insert(id));
        let entry = registry::checkpoint(id).expect("exact registered checkpoint required");
        assert_eq!(record["model_sha256"], entry.sha256());
        let ids: Vec<u32> = record["prompt"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| u32::try_from(value.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(ids.len(), 3);
        let mut reader = std::io::BufReader::new(std::fs::File::open(&paths[id]).unwrap());
        let (_, model) = registry::load_checkpoint(
            &mut reader,
            id,
            &LlamaLoadOptions {
                max_weight_bytes: 2 << 30,
                context_limit: Some(128),
                ..Default::default()
            },
        )
        .unwrap()
        .into_parts();
        let width = model.weights.embedding_width();
        assert_eq!(record["shape"], serde_json::json!([ids.len(), width]));
        let mut decoder = IncrementalDecoder::new(model.weights, 2 << 30).unwrap();
        let _reset = Reset;
        OBSERVATIONS.with(|slot| {
            assert!(slot.borrow().is_none());
            *slot.borrow_mut() = Some(Vec::new());
        });
        assert!(
            decoder
                .step(&ids)
                .unwrap()
                .logits
                .as_slice()
                .iter()
                .all(|v| v.is_finite())
        );
        let observations = OBSERVATIONS.with(|slot| slot.borrow_mut().take().unwrap());
        assert_eq!(observations.len(), 2);
        for observation in observations {
            let expected = record[observation.stage].as_array().unwrap();
            assert_eq!(expected.len(), ids.len() * width);
            assert_eq!(observation.values.len(), expected.len());
            let mut maximum_error = 0f64;
            for (index, (&actual, expected)) in observation.values.iter().zip(expected).enumerate()
            {
                let expected = expected.as_f64().unwrap();
                let error = (f64::from(actual) - expected).abs();
                assert!(actual.is_finite() && expected.is_finite());
                assert!(
                    error <= 3e-5 * (1. + expected.abs()),
                    "{id}/{}[{index}]: {actual} versus {expected}",
                    observation.stage
                );
                maximum_error = maximum_error.max(error);
            }
            println!(
                "intermediate {id}/{}: {} values, max absolute error {maximum_error:.9e}",
                observation.stage,
                expected.len()
            );
        }
    }
}
