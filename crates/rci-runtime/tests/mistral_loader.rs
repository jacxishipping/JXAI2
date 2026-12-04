#[path = "support/gguf.rs"]
#[allow(dead_code)]
mod gguf;
#[path = "../examples/support/transformer.rs"]
#[allow(dead_code)]
mod transformer;
use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    decoder::{AttentionBackend, DecoderWeight, DecoderWeights, IncrementalDecoder},
    llama::{LlamaLoadOptions, load_llama},
    mistral::{MistralLoadOptions, load_mistral_swa, load_mistral_swa_f32},
};
use rci_tensor::OwnedTensor;
use std::io::{Cursor, Read, Seek, SeekFrom};
const BUDGET: u64 = 16 * 1024 * 1024;
fn options(window: u32) -> MistralLoadOptions {
    MistralLoadOptions {
        dense: LlamaLoadOptions {
            max_weight_bytes: BUDGET,
            ..Default::default()
        },
        sliding_window: window,
    }
}
fn encode(file: &mut gguf::File, kind: u32) {
    for t in &mut file.tensors {
        if t.dims.len() != 2 {
            continue;
        }
        let mut bytes = Vec::new();
        match kind {
            30 => {
                for x in &t.values {
                    bytes.extend(((x.to_bits() >> 16) as u16).to_le_bytes());
                }
            }
            8 => {
                for block in t.values.chunks_exact(32) {
                    bytes.extend(0x2400u16.to_le_bytes());
                    bytes.extend(block.iter().map(|v| (v * 64.).round() as i8 as u8));
                }
            }
            2 => {
                for block in t.values.chunks_exact(32) {
                    bytes.extend(0x2800u16.to_le_bytes());
                    for i in 0..16 {
                        let code =
                            |j: usize| ((block[j] * 32.).round() as i8).clamp(-8, 7) as i16 + 8;
                        bytes.push((code(i) | (code(i + 16) << 4)) as u8);
                    }
                }
            }
            _ => panic!("format"),
        }
        t.kind = kind;
        t.raw = Some(bytes);
    }
}
#[test]
fn all_retained_formats_chunks_and_cache_backends_match_full_windowed_graph() {
    let ids = vec![1, 4, 2, 0, 6, 1, 3, 5, 2, 4, 0, 6, 1, 2, 5, 3, 4];
    for kind in [0, 2, 8, 30] {
        for window in [1, 3, 17, 64] {
            let mut f = transformer::fixture_with_window(8, 4, 4, 64, 2, ids.clone(), Some(window))
                .unwrap();
            if kind == 2 {
                for input in &mut f.inputs {
                    if input.metadata().shape().rank() == 2 {
                        for v in input.as_mut_slice() {
                            *v = (*v * 32.).round().clamp(-8., 7.) / 32.;
                        }
                    }
                }
            }
            let expected = f
                .plan
                .execute_with_tokens(&f.inputs, &f.tokens, &KernelRegistry::new())
                .unwrap()
                .output(1)
                .unwrap()
                .as_slice()
                .to_vec();
            let mut file = gguf::File::from_weights(8, 4, 4, 64, 2, &f.inputs);
            file.metadata.push((
                "llama.attention.sliding_window".into(),
                gguf::Meta::Number(window),
            ));
            if kind != 0 {
                encode(&mut file, kind);
            }
            assert!(
                load_llama(
                    &mut Cursor::new(file.bytes().0),
                    &LlamaLoadOptions::default()
                )
                .is_err()
            );
            let loaded =
                load_mistral_swa(&mut Cursor::new(file.bytes().0), &options(window)).unwrap();
            assert_eq!(loaded.weights.sliding_window(), Some(window));
            let shared = std::sync::Arc::new(loaded.weights);
            for backend in 0..3 {
                for chunk in [1, 4, 17] {
                    let mut state = match backend {
                        0 => IncrementalDecoder::new_shared_with_attention(
                            shared.clone(),
                            BUDGET,
                            AttentionBackend::Reference,
                        ),
                        1 => IncrementalDecoder::new_shared_with_attention(
                            shared.clone(),
                            BUDGET,
                            AttentionBackend::Online,
                        ),
                        _ => IncrementalDecoder::new_shared_with_blocks(shared.clone(), BUDGET, 3),
                    }
                    .unwrap();
                    let mut actual = Vec::new();
                    for part in ids.chunks(chunk) {
                        actual.extend_from_slice(state.step(part).unwrap().logits.as_slice());
                    }
                    for (&a, &b) in actual.iter().zip(&expected) {
                        assert!(
                            (a - b).abs() < 3e-5 * (1. + b.abs()),
                            "kind={kind} window={window} chunk={chunk}: {a} != {b}"
                        );
                    }
                    assert_eq!(state.len(), ids.len());
                    state.reset().unwrap();
                    assert!(state.is_empty());
                }
            }
        }
    }
}
struct Guard {
    input: Cursor<Vec<u8>>,
    payload: u64,
}
impl Read for Guard {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        assert!(
            self.input.position() < self.payload || out.is_empty(),
            "invalid preflight reached payload"
        );
        self.input.read(out)
    }
}
impl Seek for Guard {
    fn seek(&mut self, p: SeekFrom) -> std::io::Result<u64> {
        self.input.seek(p)
    }
}
#[test]
fn explicit_window_preflight_rejects_zero_mismatch_unsupported_arch_and_features() {
    let f = transformer::fixture(4, 2, 4, 9, 2, vec![1]).unwrap();
    for (key, value, window) in [
        ("llama.attention.sliding_window", gguf::Meta::Number(0), 3),
        ("llama.attention.sliding_window", gguf::Meta::Number(4), 3),
        (
            "llama.attention.sliding_window",
            gguf::Meta::Text("3".into()),
            3,
        ),
        (
            "llama.attention.sliding_window_pattern",
            gguf::Meta::Number(2),
            3,
        ),
        ("general.architecture", gguf::Meta::Text("qwen2".into()), 3),
        (
            "llama.rope.scaling.type",
            gguf::Meta::Text("yarn".into()),
            3,
        ),
    ] {
        let mut file = gguf::File::from_weights(4, 2, 4, 9, 2, &f.inputs);
        file.metadata.retain(|(k, _)| k != key);
        file.metadata.push((key.into(), value));
        let (bytes, payload) = file.bytes();
        assert!(
            load_mistral_swa(
                &mut Guard {
                    input: Cursor::new(bytes),
                    payload: payload as u64
                },
                &options(window)
            )
            .is_err()
        );
    }
    let file = gguf::File::from_weights(4, 2, 4, 9, 2, &f.inputs);
    let (bytes, payload) = file.bytes();
    assert!(
        load_mistral_swa(
            &mut Guard {
                input: Cursor::new(bytes),
                payload: payload as u64
            },
            &options(0)
        )
        .is_err()
    );
    // The old converted checkpoint may omit the field, but the caller must
    // still explicitly provide its authoritative, positive model window.
    let loaded = load_mistral_swa_f32(&mut Cursor::new(file.bytes().0), &options(3)).unwrap();
    assert_eq!(loaded.weights.sliding_window(), Some(3));
    let mut opts = options(3);
    opts.dense.max_weight_bytes = 1;
    let (bytes, payload) = file.bytes();
    assert!(
        load_mistral_swa(
            &mut Guard {
                input: Cursor::new(bytes),
                payload: payload as u64
            },
            &opts
        )
        .is_err()
    );
}
#[test]
fn owned_window_policy_is_explicit_and_tied_compressed_output_remains_supported() {
    let f = transformer::fixture(8, 4, 4, 64, 2, vec![1, 4]).unwrap();
    let mut file = gguf::File::from_weights(8, 4, 4, 64, 2, &f.inputs);
    encode(&mut file, 30);
    file.tensors.retain(|t| t.name != "output.weight");
    let loaded = load_mistral_swa(&mut Cursor::new(file.bytes().0), &options(2)).unwrap();
    assert_eq!(loaded.weights.sliding_window(), Some(2));
    assert!(load_mistral_swa_f32(&mut Cursor::new(file.bytes().0), &options(2)).is_err());
    let mut state = IncrementalDecoder::new(loaded.weights, BUDGET).unwrap();
    assert!(
        state
            .step(&[1, 4, 2, 3])
            .unwrap()
            .logits
            .as_slice()
            .iter()
            .all(|v| v.is_finite())
    );
    let loaded = load_mistral_swa_f32(
        &mut Cursor::new(
            gguf::File::from_weights(8, 4, 4, 64, 2, &f.inputs)
                .bytes()
                .0,
        ),
        &options(2),
    )
    .unwrap();
    let config = loaded.weights.config();
    let make = || {
        f.inputs
            .iter()
            .map(|x| {
                DecoderWeight::F32(
                    OwnedTensor::from_vec(
                        x.metadata().shape().clone(),
                        x.as_slice().to_vec(),
                        BUDGET,
                    )
                    .unwrap(),
                )
            })
            .collect()
    };
    let weights = DecoderWeights::from_mixed(config, make(), BUDGET).unwrap();
    assert_eq!(weights.sliding_window(), None);
    assert!(weights.with_sliding_window(0).is_err());
}
