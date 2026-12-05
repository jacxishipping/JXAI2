#[path = "support/gguf.rs"]
#[allow(dead_code)]
mod gguf;
#[path = "../examples/support/transformer.rs"]
#[allow(dead_code)]
mod transformer;
use rci_runtime::{
    decoder::IncrementalDecoder,
    llama::{
        LlamaLoadError, LlamaLoadOptions, LoadedLlama, load_llama_f32, load_llama_f32_shards,
        load_llama_shards,
    },
};
use std::io::Cursor;
const BUDGET: u64 = 8 * 1024 * 1024;
fn fixture() -> gguf::File {
    let f = transformer::fixture(4, 2, 4, 9, 2, vec![1, 4, 2]).unwrap();
    gguf::File::from_weights(4, 2, 4, 9, 2, &f.inputs)
}
fn split_metadata(part: usize, parts: usize) -> Vec<(String, gguf::Meta)> {
    vec![
        ("split.no".into(), gguf::Meta::Number(part as u32)),
        ("split.count".into(), gguf::Meta::Number(parts as u32)),
    ]
}
/// Round-robin the tensors of `file` over `parts`; only part 0 keeps the model
/// metadata, as a real split conversion writes it once.
fn shards(file: &gguf::File, parts: usize) -> Vec<gguf::File> {
    (0..parts)
        .map(|part| {
            let mut metadata = if part == 0 {
                file.metadata.clone()
            } else {
                Vec::new()
            };
            metadata.extend(split_metadata(part, parts));
            gguf::File {
                metadata,
                tensors: file
                    .tensors
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| index % parts == part)
                    .map(|(_, tensor)| tensor.clone())
                    .collect(),
            }
        })
        .collect()
}
fn bytes(files: &[gguf::File]) -> Vec<Vec<u8>> {
    files.iter().map(|file| file.bytes().0).collect()
}
fn load_parts(parts: &[Vec<u8>], options: LlamaLoadOptions) -> Result<LoadedLlama, LlamaLoadError> {
    let mut readers: Vec<Cursor<Vec<u8>>> = parts.iter().cloned().map(Cursor::new).collect();
    load_llama_f32_shards(&mut readers, &options)
}
fn expect_err(result: Result<LoadedLlama, LlamaLoadError>) -> LlamaLoadError {
    match result {
        Ok(_) => panic!("expected a shard validation error"),
        Err(error) => error,
    }
}
fn logits(loaded: LoadedLlama) -> Vec<f32> {
    let mut state = IncrementalDecoder::new(loaded.weights, BUDGET).unwrap();
    let mut out = state.step(&[1, 4]).unwrap().logits.as_slice().to_vec();
    out.extend_from_slice(state.step(&[2, 0, 6]).unwrap().logits.as_slice());
    out
}
#[test]
fn shard_sets_match_the_single_file_model_exactly() {
    let file = fixture();
    let single = load_llama_f32(
        &mut Cursor::new(file.bytes().0),
        &LlamaLoadOptions::default(),
    )
    .unwrap();
    let expected = logits(single);
    for parts in [1, 2, 3] {
        let split = bytes(&shards(&file, parts));
        let loaded = load_parts(&split, LlamaLoadOptions::default()).unwrap();
        assert_eq!(logits(loaded), expected, "{parts} parts");
    }
    // A single shard without split metadata is the ordinary single-file case.
    let loaded = load_llama_shards(
        &mut [Cursor::new(file.bytes().0)],
        &LlamaLoadOptions::default(),
    )
    .unwrap();
    assert_eq!(logits(loaded), expected);
}
#[test]
fn a_missing_shard_is_rejected_by_split_count() {
    let file = fixture();
    let mut split = shards(&file, 3);
    // Two parts each still declare split.count = 3.
    split.truncate(2);
    let err = expect_err(load_parts(&bytes(&split), LlamaLoadOptions::default()));
    assert!(
        matches!(
            err,
            LlamaLoadError::Shard {
                index: 0,
                reason: "split.count does not match the provided number of shards"
            }
        ),
        "{err:?}"
    );
}
#[test]
fn duplicate_and_out_of_range_shard_indices_are_rejected() {
    let file = fixture();
    let mut split = shards(&file, 2);
    split[1].metadata = split_metadata(0, 2);
    let err = expect_err(load_parts(&bytes(&split), LlamaLoadOptions::default()));
    assert!(
        matches!(
            err,
            LlamaLoadError::Shard {
                index: 1,
                reason: "duplicate shard index"
            }
        ),
        "{err:?}"
    );

    let mut split = shards(&file, 2);
    split[1].metadata = split_metadata(2, 2);
    let err = expect_err(load_parts(&bytes(&split), LlamaLoadOptions::default()));
    assert!(
        matches!(
            err,
            LlamaLoadError::Shard {
                index: 1,
                reason: "split.no is outside split.count"
            }
        ),
        "{err:?}"
    );
}
#[test]
fn multi_part_sets_require_split_metadata() {
    let file = fixture();
    let mut split = shards(&file, 2);
    split[0]
        .metadata
        .retain(|(key, _)| !key.starts_with("split."));
    split[1].metadata.clear();
    let err = expect_err(load_parts(&bytes(&split), LlamaLoadOptions::default()));
    assert!(
        matches!(
            err,
            LlamaLoadError::Shard {
                index: 0,
                reason: "multi-part GGUF requires split.count and split.no metadata"
            }
        ),
        "{err:?}"
    );
}
#[test]
fn conflicting_model_metadata_across_parts_is_rejected() {
    let file = fixture();
    let mut split = shards(&file, 2);
    split[1]
        .metadata
        .push(("llama.block_count".into(), gguf::Meta::Number(3)));
    let err = expect_err(load_parts(&bytes(&split), LlamaLoadOptions::default()));
    assert!(
        matches!(
            err,
            LlamaLoadError::Shard {
                index: 1,
                reason: "shards disagree on model metadata"
            }
        ),
        "{err:?}"
    );

    // A repeated but identical key is accepted, and metadata may live in a
    // later part as long as it does not conflict.
    let mut split = shards(&file, 2);
    split[1].metadata.push((
        "general.architecture".into(),
        gguf::Meta::Text("llama".into()),
    ));
    load_parts(&bytes(&split), LlamaLoadOptions::default()).unwrap();
}
#[test]
fn a_tensor_present_in_two_parts_is_rejected_before_payload_reads() {
    let file = fixture();
    let mut split = shards(&file, 2);
    let duplicate = split[0].tensors[0].clone();
    split[1].tensors.push(duplicate);
    let err = expect_err(load_parts(&bytes(&split), LlamaLoadOptions::default()));
    assert!(
        matches!(
            err,
            LlamaLoadError::Shard {
                index: 1,
                reason: "tensor name appears in more than one shard"
            }
        ),
        "{err:?}"
    );
}
#[test]
fn declared_tensor_count_must_match_the_merged_set() {
    let file = fixture();
    let mut split = shards(&file, 2);
    for part in &mut split {
        part.metadata.push((
            "split.tensors.count".into(),
            gguf::Meta::Number(file.tensors.len() as u32 + 1),
        ));
    }
    let err = expect_err(load_parts(&bytes(&split), LlamaLoadOptions::default()));
    assert!(
        matches!(
            err,
            LlamaLoadError::Shard {
                index: 0,
                reason: "split.tensors.count does not match the merged tensor set"
            }
        ),
        "{err:?}"
    );

    let mut split = shards(&file, 2);
    for part in &mut split {
        part.metadata.push((
            "split.tensors.count".into(),
            gguf::Meta::Number(file.tensors.len() as u32),
        ));
    }
    load_parts(&bytes(&split), LlamaLoadOptions::default()).unwrap();
}
#[test]
fn a_corrupt_shard_is_reported_with_its_part_index() {
    let file = fixture();
    let mut split = bytes(&shards(&file, 2));
    let last = split[1].len();
    split[1].truncate(last - 4);
    let err = expect_err(load_parts(&split, LlamaLoadOptions::default()));
    assert!(
        matches!(err, LlamaLoadError::ShardDirectory { index: 1, .. }),
        "{err:?}"
    );
}
#[test]
fn one_aggregate_budget_applies_to_the_whole_shard_set() {
    let file = fixture();
    let single = load_llama_f32(
        &mut Cursor::new(file.bytes().0),
        &LlamaLoadOptions::default(),
    )
    .unwrap();
    let retained = single.weights.retained_payload_bytes();
    let split = bytes(&shards(&file, 3));

    let exact = LlamaLoadOptions {
        max_weight_bytes: retained,
        ..Default::default()
    };
    load_parts(&split, exact).unwrap();

    let short = || LlamaLoadOptions {
        max_weight_bytes: retained - 1,
        ..Default::default()
    };
    assert!(matches!(
        load_parts(&split, short()),
        Err(LlamaLoadError::BudgetExceeded)
    ));
    // The equivalent single-file model is rejected at exactly the same budget.
    assert!(matches!(
        load_llama_f32(&mut Cursor::new(file.bytes().0), &short()),
        Err(LlamaLoadError::BudgetExceeded)
    ));
}

fn identity(bytes: &[u8]) -> rci_runtime::registry::ShardIdentity {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    digest.update(bytes);
    rci_runtime::registry::ShardIdentity::new(
        bytes.len() as u64,
        format!("{:x}", digest.finalize()),
    )
    .unwrap()
}

fn shard_identities(parts: &[Vec<u8>]) -> rci_runtime::registry::ShardSetIdentity {
    rci_runtime::registry::ShardSetIdentity::new(parts.iter().map(|p| identity(p))).unwrap()
}

fn load_verified(
    parts: &[Vec<u8>],
    identity: &rci_runtime::registry::ShardSetIdentity,
) -> Result<LoadedLlama, rci_runtime::registry::RegistryError> {
    let mut readers: Vec<Cursor<Vec<u8>>> = parts.iter().cloned().map(Cursor::new).collect();
    rci_runtime::registry::load_sharded_architecture(
        &mut readers,
        rci_runtime::registry::ArchitectureId::Llama,
        identity,
        &rci_runtime::registry::RegistryLoadOptions::default(),
    )
}

#[test]
fn verified_shard_sets_match_the_single_file_model() {
    let file = fixture();
    let single = load_llama_f32(
        &mut Cursor::new(file.bytes().0),
        &LlamaLoadOptions::default(),
    )
    .unwrap();
    let expected = logits(single);
    let parts = bytes(&shards(&file, 2));
    let loaded = load_verified(&parts, &shard_identities(&parts)).unwrap();
    assert_eq!(logits(loaded), expected);
}

#[test]
fn shard_identity_rejects_count_length_and_digest_mismatches() {
    use rci_runtime::registry::{RegistryError, ShardIdentity, ShardSetIdentity};
    let file = fixture();
    let parts = bytes(&shards(&file, 2));

    // One part supplied, two expected.
    let only = ShardSetIdentity::new([identity(&parts[0])]).unwrap();
    assert!(matches!(
        load_verified(&parts, &only),
        Err(RegistryError::ShardCountMismatch {
            expected: 1,
            actual: 2
        })
    ));

    // Wrong length on part 1 is reported before any hashing.
    let short = ShardSetIdentity::new([
        identity(&parts[0]),
        ShardIdentity::new(
            parts[1].len() as u64 - 1,
            identity(&parts[1]).sha256().to_owned(),
        )
        .unwrap(),
    ])
    .unwrap();
    assert!(matches!(
        load_verified(&parts, &short),
        Err(RegistryError::ShardLengthMismatch { part: 1, .. })
    ));

    // A same-length part with a different digest is rejected as part 1.
    let wrong = ShardSetIdentity::new([
        identity(&parts[0]),
        ShardIdentity::new(parts[1].len() as u64, "0".repeat(64)).unwrap(),
    ])
    .unwrap();
    assert!(matches!(
        load_verified(&parts, &wrong),
        Err(RegistryError::ShardDigestMismatch { part: 1, .. })
    ));

    // A single flipped payload byte after identity capture is caught, and the
    // set is never parsed.
    let captured = shard_identities(&parts);
    let mut tampered = parts.clone();
    let last = tampered[1].len() - 1;
    tampered[1][last] ^= 0x01;
    assert!(matches!(
        load_verified(&tampered, &captured),
        Err(RegistryError::ShardDigestMismatch { part: 1, .. })
    ));

    // The untouched set still verifies and loads.
    load_verified(&parts, &captured).unwrap();
}

#[test]
fn shard_identity_values_are_validated() {
    use rci_runtime::registry::{RegistryError, ShardIdentity, ShardSetIdentity};
    assert!(matches!(
        ShardIdentity::new(0, "0".repeat(64)),
        Err(RegistryError::InvalidShardIdentity(_))
    ));
    assert!(matches!(
        ShardIdentity::new(1, "0".repeat(63)),
        Err(RegistryError::InvalidShardIdentity(_))
    ));
    assert!(matches!(
        ShardIdentity::new(1, "A".repeat(64)),
        Err(RegistryError::InvalidShardIdentity(_))
    ));
    assert!(matches!(
        ShardSetIdentity::new([]),
        Err(RegistryError::InvalidShardIdentity(_))
    ));
    let one = ShardSetIdentity::new([ShardIdentity::new(1, "0".repeat(64)).unwrap()]).unwrap();
    assert_eq!(one.part_count(), 1);
    assert_eq!(one.parts().len(), 1);
}
