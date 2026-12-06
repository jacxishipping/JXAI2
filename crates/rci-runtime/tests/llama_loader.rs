#[path = "support/gguf.rs"]
mod gguf;
#[path = "../examples/support/transformer.rs"]
mod transformer;
use rci_kernels::registry::KernelRegistry;
use rci_runtime::{
    decoder::IncrementalDecoder,
    llama::{LlamaLoadError, LlamaLoadOptions, load_llama_f32},
};
use std::io::{Cursor, Read, Seek, SeekFrom};
const BUDGET: u64 = 8 * 1024 * 1024;
fn fixture() -> gguf::File {
    let f = transformer::fixture(4, 2, 4, 9, 2, vec![1, 4, 2]).unwrap();
    gguf::File::from_weights(4, 2, 4, 9, 2, &f.inputs)
}
fn load(file: &gguf::File) -> Result<rci_runtime::llama::LoadedLlama, LlamaLoadError> {
    load_llama_f32(
        &mut Cursor::new(file.bytes().0),
        &LlamaLoadOptions::default(),
    )
}
#[test]
fn gguf_transposition_and_rotary_conversion_preserve_full_and_chunked_logits() {
    for (heads, kv) in [(1, 1), (2, 2), (4, 2), (4, 1)] {
        for d in [2, 4, 8] {
            let ids = [1, 4, 2, 0, 6];
            let f = transformer::fixture(heads, kv, d, 9, 2, ids.to_vec()).unwrap();
            let expected = f
                .plan
                .execute_with_tokens(&f.inputs, &f.tokens, &KernelRegistry::new())
                .unwrap()
                .output(1)
                .unwrap()
                .as_slice()
                .to_vec();
            let file = gguf::File::from_weights(heads, kv, d, 9, 2, &f.inputs);
            let loaded = load(&file).unwrap();
            assert_eq!(loaded.token_pieces.len(), 7);
            assert_eq!(loaded.bos_token, Some(1));
            assert_eq!(loaded.eos_token, Some(2));
            let mut state = IncrementalDecoder::new(loaded.weights, BUDGET).unwrap();
            let mut actual = state.step(&ids[..2]).unwrap().logits.as_slice().to_vec();
            actual.extend_from_slice(state.step(&ids[2..]).unwrap().logits.as_slice());
            for (a, b) in actual.iter().zip(&expected) {
                assert!((a - b).abs() < 3e-5 * (1. + b.abs()), "{a} != {b}");
            }
        }
    }
}
#[test]
fn tied_output_and_default_head_count_are_supported() {
    let f = transformer::fixture(2, 2, 4, 9, 1, vec![1, 4, 2]).unwrap();
    let mut file = gguf::File::from_weights(2, 2, 4, 9, 1, &f.inputs);
    let embedding = file.tensors[0].clone();
    let last = file.tensors.last_mut().unwrap();
    last.values = embedding.values;
    last.dims = embedding.dims;
    let explicit = load(&file).unwrap();
    file.tensors.pop();
    file.metadata
        .retain(|(k, _)| k != "llama.attention.head_count_kv");
    let tied = load(&file).unwrap();
    let a = IncrementalDecoder::new(explicit.weights, BUDGET)
        .unwrap()
        .step(&[1, 4, 2])
        .unwrap();
    let b = IncrementalDecoder::new(tied.weights, BUDGET)
        .unwrap()
        .step(&[1, 4, 2])
        .unwrap();
    assert_eq!(a.logits.as_slice(), b.logits.as_slice());
}
struct Observed {
    input: Cursor<Vec<u8>>,
    payload: u64,
    read_payload: bool,
}
impl Read for Observed {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.input.position() >= self.payload && !out.is_empty() {
            self.read_payload = true;
        }
        self.input.read(out)
    }
}
impl Seek for Observed {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.input.seek(pos)
    }
}
fn preflight_rejects(file: &gguf::File, options: &LlamaLoadOptions) {
    let (bytes, payload) = file.bytes();
    let mut reader = Observed {
        input: Cursor::new(bytes),
        payload: payload as u64,
        read_payload: false,
    };
    assert!(load_llama_f32(&mut reader, options).is_err());
    assert!(!reader.read_payload);
}
#[test]
fn invalid_metadata_rejects_before_any_payload_read() {
    for (key, value) in [
        ("general.architecture", gguf::Meta::Text("qwen2".into())),
        ("llama.rope.scaling.type", gguf::Meta::Text("yarn".into())),
        ("llama.rope.scale_linear", gguf::Meta::Float(2.)),
        (
            "llama.tensor_data_layout",
            gguf::Meta::Text("Meta AI original pth".into()),
        ),
        ("llama.expert_count", gguf::Meta::Number(8)),
        ("llama.attention.head_count", gguf::Meta::Number(3)),
        ("llama.rope.dimension_count", gguf::Meta::Number(2)),
        ("llama.vocab_size", gguf::Meta::Number(8)),
        ("tokenizer.ggml.bos_token_id", gguf::Meta::Number(7)),
        (
            "llama.attention.layer_norm_rms_epsilon",
            gguf::Meta::Float(f32::NAN),
        ),
    ] {
        let mut file = fixture();
        file.metadata.retain(|(k, _)| k != key);
        file.metadata.push((key.into(), value));
        preflight_rejects(&file, &LlamaLoadOptions::default());
    }
    let mut file = fixture();
    file.metadata.retain(|(k, _)| k != "tokenizer.ggml.tokens");
    preflight_rejects(&file, &LlamaLoadOptions::default());
}
#[test]
fn all_tensor_mappings_types_and_budgets_are_checked_before_payload() {
    for variant in 0..5 {
        let mut file = fixture();
        match variant {
            0 => {
                file.tensors[3].dims.swap(0, 1);
            }
            1 => {
                // F16 is supported; type 3 remains explicitly unsupported.
                file.tensors[2].kind = 3;
            }
            2 => {
                file.tensors[2].name = "blk.0.attn_q.bias".into();
            }
            3 => {
                file.tensors.remove(2);
            }
            _ => {
                let mut t = file.tensors[1].clone();
                t.name = "unexpected.weight".into();
                file.tensors.push(t);
            }
        }
        preflight_rejects(&file, &LlamaLoadOptions::default());
    }
    preflight_rejects(
        &fixture(),
        &LlamaLoadOptions {
            max_weight_bytes: 1,
            ..Default::default()
        },
    );
    preflight_rejects(
        &fixture(),
        &LlamaLoadOptions {
            context_limit: Some(33),
            ..Default::default()
        },
    );
}
#[test]
fn nonfinite_weights_and_exact_budget_boundary() {
    let file = fixture();
    let loaded = load(&file).unwrap();
    let bytes = loaded.weights.retained_payload_bytes();
    let options = LlamaLoadOptions {
        max_weight_bytes: bytes,
        context_limit: Some(8),
        ..Default::default()
    };
    let loaded = load_llama_f32(&mut Cursor::new(file.bytes().0), &options).unwrap();
    assert_eq!(loaded.weights.config().context, 8);
    preflight_rejects(
        &file,
        &LlamaLoadOptions {
            max_weight_bytes: bytes - 1,
            ..Default::default()
        },
    );
    let mut file = file;
    file.tensors.last_mut().unwrap().values[0] = f32::INFINITY;
    assert!(matches!(load(&file), Err(LlamaLoadError::Tensor(_))));
}

#[test]
fn weight_read_failure_is_structured_and_exposes_no_partial_model() {
    struct Failing {
        input: Cursor<Vec<u8>>,
        payload: u64,
    }
    impl Read for Failing {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            if self.input.position() >= self.payload {
                return Err(std::io::Error::other("injected payload failure"));
            }
            self.input.read(out)
        }
    }
    impl Seek for Failing {
        fn seek(&mut self, from: SeekFrom) -> std::io::Result<u64> {
            self.input.seek(from)
        }
    }
    let (bytes, payload) = fixture().bytes();
    let mut input = Failing {
        input: Cursor::new(bytes),
        payload: payload as u64,
    };
    assert!(matches!(
        load_llama_f32(&mut input, &LlamaLoadOptions::default()),
        Err(LlamaLoadError::Io(_))
    ));
    assert!(load(&fixture()).is_ok());
}

#[test]
fn q4_q8_gguf_matrices_stay_compressed_and_match_expanded_weights_including_tied_output() {
    use rci_quant::QuantFormat;
    use rci_runtime::llama::load_llama;
    for format in [QuantFormat::Q4_0, QuantFormat::Q8_0] {
        for tied in [false, true] {
            for mixed in [false, true] {
                let f = transformer::fixture(8, 4, 4, 64, 2, vec![1]).unwrap();
                let mut file = gguf::File::from_weights(8, 4, 4, 64, 2, &f.inputs);
                if tied {
                    file.tensors.pop();
                }
                let mut expanded = gguf::File {
                    metadata: file.metadata.clone(),
                    tensors: file.tensors.clone(),
                };
                for (index, (tensor, reference)) in file
                    .tensors
                    .iter_mut()
                    .zip(&mut expanded.tensors)
                    .enumerate()
                {
                    if tensor.dims.len() == 1 || (mixed && index % 3 == 2) {
                        continue;
                    }
                    let blocks = tensor.values.len() / 32;
                    let mut raw = Vec::new();
                    let mut decoded = Vec::new();
                    for block in 0..blocks {
                        raw.extend(0x2400u16.to_le_bytes());
                        match format {
                            QuantFormat::F16
                            | QuantFormat::BF16
                            | QuantFormat::Q2K
                            | QuantFormat::Q3K
                            | QuantFormat::Q4K
                            | QuantFormat::Q5K
                            | QuantFormat::Q6K => unreachable!("Q4/Q8 fixture"),
                            QuantFormat::Q4_0 => {
                                let codes: Vec<u8> = (0..16)
                                    .map(|k| ((block * 7 + index * 3 + k * 11) % 256) as u8)
                                    .collect();
                                raw.extend_from_slice(&codes);
                                decoded.extend(
                                    codes.iter().map(|b| (i32::from(b & 15) - 8) as f32 / 64.),
                                );
                                decoded.extend(
                                    codes.iter().map(|b| (i32::from(b >> 4) - 8) as f32 / 64.),
                                );
                            }
                            QuantFormat::Q8_0 => {
                                for k in 0..32 {
                                    let code = ((block * 7 + index * 3 + k * 11) % 31) as i8 - 15;
                                    raw.push(code as u8);
                                    decoded.push(f32::from(code) / 64.);
                                }
                            }
                        }
                    }
                    reference.values = decoded;
                    tensor.kind = format.gguf_type_id();
                    tensor.raw = Some(raw);
                }
                let (bytes, _) = file.bytes();
                let loaded =
                    load_llama(&mut Cursor::new(&bytes), &LlamaLoadOptions::default()).unwrap();
                let expected = load(&expanded).unwrap();
                assert!(
                    loaded.weights.retained_payload_bytes()
                        < expected.weights.retained_payload_bytes()
                );
                assert!(
                    load_llama_f32(&mut Cursor::new(&bytes), &LlamaLoadOptions::default()).is_err()
                );
                let mut actual = IncrementalDecoder::new(loaded.weights, BUDGET).unwrap();
                let mut expected = IncrementalDecoder::new(expected.weights, BUDGET).unwrap();
                for ids in [&[1, 4][..], &[2, 0, 6][..]] {
                    let a = actual.step(ids).unwrap();
                    let b = expected.step(ids).unwrap();
                    assert!(!a.quantized_reports.is_empty());
                    assert_eq!(a.logits.as_slice(), b.logits.as_slice());
                }
            }
        }
    }
}
/// Super-block byte offsets of the finite FP16 scale/min fields, per format.
fn k_quant_scale_offsets(format: rci_quant::QuantFormat) -> &'static [usize] {
    use rci_quant::QuantFormat;
    match format {
        QuantFormat::Q2K => &[80, 82],
        QuantFormat::Q3K => &[108],
        QuantFormat::Q4K | QuantFormat::Q5K => &[0, 2],
        QuantFormat::Q6K => &[208],
        _ => unreachable!("K-quant fixture"),
    }
}

/// Build a dense model whose two-dimensional projections are stored as K-quants
/// plus an F32 twin holding exactly the decoded values. Projections whose
/// contiguous dimension is not a whole number of 256-value super-blocks (the
/// tiny vocabulary embedding and output rows) stay F32.
fn k_quant_fixture(format: rci_quant::QuantFormat) -> (gguf::File, gguf::File) {
    use rci_quant::QuantMatrix;
    // Two 128-wide heads give a 256-wide model: every attention and FFN
    // projection has a contiguous dimension of exactly one super-block.
    let f = transformer::fixture(2, 1, 128, 256, 1, vec![1]).unwrap();
    let mut file = gguf::File::from_weights(2, 1, 128, 256, 1, &f.inputs);
    let mut expanded = gguf::File {
        metadata: file.metadata.clone(),
        tensors: file.tensors.clone(),
    };
    let scale: u16 = if k_quant_scale_offsets(format).len() == 2 {
        0x3400
    } else {
        0x3800
    };
    let mut converted = 0;
    for (index, (tensor, reference)) in file
        .tensors
        .iter_mut()
        .zip(&mut expanded.tensors)
        .enumerate()
    {
        if tensor.dims.len() == 1 || tensor.dims[0] % 256 != 0 {
            continue;
        }
        let mut raw = Vec::new();
        let blocks = tensor.values.len() / 256;
        for block in 0..blocks {
            let mut bytes = vec![0u8; format.block_bytes()];
            for (offset, byte) in bytes.iter_mut().enumerate() {
                *byte = ((block * 17 + index * 5 + offset * 7) % 251) as u8;
            }
            for &offset in k_quant_scale_offsets(format) {
                bytes[offset..offset + 2].copy_from_slice(&scale.to_le_bytes());
            }
            raw.extend(bytes);
        }
        let matrix = QuantMatrix::new(format, blocks, 256, &raw).unwrap();
        let mut decoded = vec![0f32; tensor.values.len()];
        for row in 0..blocks {
            matrix
                .decode_row(row, &mut decoded[row * 256..(row + 1) * 256])
                .unwrap();
        }
        reference.values = decoded;
        tensor.kind = format.gguf_type_id();
        tensor.raw = Some(raw);
        converted += 1;
    }
    assert!(
        converted >= 3,
        "fixture converted only {converted} matrices"
    );
    (file, expanded)
}

#[test]
fn k_quant_gguf_matrices_execute_and_match_expanded_fp32_weights() {
    use rci_quant::QuantFormat;
    use rci_runtime::llama::load_llama;
    for format in [
        QuantFormat::Q2K,
        QuantFormat::Q3K,
        QuantFormat::Q4K,
        QuantFormat::Q5K,
        QuantFormat::Q6K,
    ] {
        let (file, expanded) = k_quant_fixture(format);
        let (bytes, _) = file.bytes();
        let loaded = load_llama(&mut Cursor::new(&bytes), &LlamaLoadOptions::default()).unwrap();
        let expected = load(&expanded).unwrap();
        assert!(
            loaded.weights.retained_payload_bytes() < expected.weights.retained_payload_bytes(),
            "{format:?} did not retain compressed bytes"
        );
        assert!(load_llama_f32(&mut Cursor::new(&bytes), &LlamaLoadOptions::default()).is_err());
        let mut actual = IncrementalDecoder::new(loaded.weights, BUDGET).unwrap();
        let mut expected = IncrementalDecoder::new(expected.weights, BUDGET).unwrap();
        for ids in [&[1, 4][..], &[2, 0, 6][..]] {
            let a = actual.step(ids).unwrap();
            let b = expected.step(ids).unwrap();
            assert!(!a.quantized_reports.is_empty());
            assert_eq!(a.logits.as_slice(), b.logits.as_slice(), "{format:?}");
        }
    }
}

#[test]
fn k_quant_malformed_rows_and_nonfinite_superblock_scales_reject() {
    use rci_quant::{QuantError, QuantFormat};
    use rci_runtime::llama::load_llama;
    fn first_quantized(file: &gguf::File) -> usize {
        file.tensors
            .iter()
            .position(|t| t.raw.is_some())
            .expect("quantized fixture tensor")
    }
    let (mut file, _) = k_quant_fixture(QuantFormat::Q4K);
    // A narrower row cannot be split into whole super-blocks; the directory
    // parser rejects it before any payload read.
    let index = first_quantized(&file);
    file.tensors[index].dims[0] = 128;
    assert!(
        load_llama(
            &mut Cursor::new(file.bytes().0),
            &LlamaLoadOptions::default()
        )
        .is_err()
    );
    let (mut file, _) = k_quant_fixture(QuantFormat::Q4K);
    let index = first_quantized(&file);
    let raw = file.tensors[index].raw.as_mut().unwrap();
    raw[2..4].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert!(matches!(
        load_llama(
            &mut Cursor::new(file.bytes().0),
            &LlamaLoadOptions::default()
        ),
        Err(LlamaLoadError::Quant(QuantError::NonFiniteScale { .. }))
    ));
    let (mut file, _) = k_quant_fixture(QuantFormat::Q2K);
    let index = first_quantized(&file);
    let raw = file.tensors[index].raw.as_mut().unwrap();
    raw[82..84].copy_from_slice(&0xfc00u16.to_le_bytes());
    assert!(matches!(
        load_llama(
            &mut Cursor::new(file.bytes().0),
            &LlamaLoadOptions::default()
        ),
        Err(LlamaLoadError::Quant(QuantError::NonFiniteScale { .. }))
    ));
}

#[test]
fn compressed_loader_rejects_bad_norms_and_budgets_before_payload_and_nonfinite_scales_on_read() {
    use rci_runtime::llama::load_llama;
    let f = transformer::fixture(8, 4, 4, 64, 2, vec![1]).unwrap();
    let make = || {
        let mut file = gguf::File::from_weights(8, 4, 4, 64, 2, &f.inputs);
        let embedding = &mut file.tensors[0];
        embedding.kind = 2;
        embedding.raw = Some(vec![0; embedding.values.len() / 32 * 18]);
        file
    };
    for bad_norm in [false, true] {
        let mut file = make();
        let options = if bad_norm {
            file.tensors[1].kind = 2;
            file.tensors[1].raw = Some(vec![0; 18]);
            LlamaLoadOptions::default()
        } else {
            LlamaLoadOptions {
                max_weight_bytes: 1,
                ..Default::default()
            }
        };
        let (bytes, payload) = file.bytes();
        let mut reader = Observed {
            input: Cursor::new(bytes),
            payload: payload as u64,
            read_payload: false,
        };
        assert!(load_llama(&mut reader, &options).is_err());
        assert!(!reader.read_payload);
    }
    let mut file = make();
    let raw = file.tensors[0].raw.as_mut().unwrap();
    let last = raw.len() - 18;
    raw[last..last + 2].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert!(matches!(
        load_llama(
            &mut Cursor::new(file.bytes().0),
            &LlamaLoadOptions::default()
        ),
        Err(LlamaLoadError::Quant(_))
    ));
}

fn bf16_fixture(tied: bool, mixed: bool) -> (gguf::File, gguf::File) {
    // Odd FFN width exercises BF16 rows that cannot be Q4/Q8 blocks.
    let f = transformer::fixture(2, 1, 4, 11, 2, vec![1]).unwrap();
    let mut file = gguf::File::from_weights(2, 1, 4, 11, 2, &f.inputs);
    if tied {
        file.tensors.pop();
    }
    let mut expanded = gguf::File {
        metadata: file.metadata.clone(),
        tensors: file.tensors.clone(),
    };
    for (index, (tensor, reference)) in file
        .tensors
        .iter_mut()
        .zip(&mut expanded.tensors)
        .enumerate()
    {
        if tensor.dims.len() != 2 || (mixed && index % 3 == 2) {
            continue;
        }
        let mut raw = Vec::new();
        for value in &mut reference.values {
            // Independent truncation fixture: these chosen finite weights need no
            // rounding contract. Runtime only widens stored encodings.
            let bits = (value.to_bits() >> 16) as u16;
            raw.extend(bits.to_le_bytes());
            *value = f32::from_bits(u32::from(bits) << 16);
        }
        tensor.kind = 30;
        tensor.raw = Some(raw);
    }
    (file, expanded)
}
#[test]
fn bf16_gguf_retains_two_byte_matrices_and_matches_expanded_full_and_chunked_logits() {
    use rci_runtime::llama::load_llama;
    for tied in [false, true] {
        for mixed in [false, true] {
            let (file, expanded) = bf16_fixture(tied, mixed);
            let bytes = file.bytes().0;
            let loaded =
                load_llama(&mut Cursor::new(&bytes), &LlamaLoadOptions::default()).unwrap();
            let expected_bytes: u64 = file
                .tensors
                .iter()
                .map(|t| t.raw.as_ref().map_or(t.values.len() * 4, Vec::len) as u64)
                .sum::<u64>()
                + if tied {
                    file.tensors[0]
                        .raw
                        .as_ref()
                        .map_or(file.tensors[0].values.len() * 4, Vec::len)
                        as u64
                } else {
                    0
                };
            assert_eq!(loaded.weights.retained_payload_bytes(), expected_bytes);
            let expected = load(&expanded).unwrap();
            assert!(expected_bytes < expected.weights.retained_payload_bytes());
            assert!(
                load_llama_f32(&mut Cursor::new(&bytes), &LlamaLoadOptions::default()).is_err()
            );
            let mut actual = IncrementalDecoder::new(loaded.weights, BUDGET).unwrap();
            let mut reference = IncrementalDecoder::new(expected.weights, BUDGET).unwrap();
            for ids in [&[1, 4][..], &[2, 0, 6][..]] {
                let a = actual.step(ids).unwrap();
                let b = reference.step(ids).unwrap();
                assert!(!a.quantized_reports.is_empty());
                assert_eq!(a.logits.as_slice(), b.logits.as_slice());
            }
            let options = LlamaLoadOptions {
                max_weight_bytes: expected_bytes,
                ..Default::default()
            };
            assert!(load_llama(&mut Cursor::new(&bytes), &options).is_ok());
            let options = LlamaLoadOptions {
                max_weight_bytes: expected_bytes - 1,
                ..Default::default()
            };
            let (_, payload) = file.bytes();
            let mut reader = Observed {
                input: Cursor::new(bytes),
                payload: payload as u64,
                read_payload: false,
            };
            assert!(matches!(
                load_llama(&mut reader, &options),
                Err(LlamaLoadError::BudgetExceeded)
            ));
            assert!(!reader.read_payload);
        }
    }
}
#[test]
fn bf16_invalid_weights_norms_and_truncated_payload_are_rejected() {
    use rci_quant::QuantError;
    use rci_runtime::llama::load_llama;
    for bits in [0x7f80u16, 0xff80, 0x7fc1, 0xff81] {
        let (mut file, _) = bf16_fixture(false, false);
        let raw = file.tensors[0].raw.as_mut().unwrap();
        let offset = raw.len() - 2;
        raw[offset..].copy_from_slice(&bits.to_le_bytes());
        assert!(matches!(
            load_llama(
                &mut Cursor::new(file.bytes().0),
                &LlamaLoadOptions::default()
            ),
            Err(LlamaLoadError::Quant(QuantError::NonFiniteWeight { .. }))
        ));
    }
    let (mut file, _) = bf16_fixture(false, false);
    file.tensors[1].kind = 30;
    file.tensors[1].raw = Some(vec![0; file.tensors[1].values.len() * 2]);
    let (bytes, payload) = file.bytes();
    let mut reader = Observed {
        input: Cursor::new(bytes),
        payload: payload as u64,
        read_payload: false,
    };
    assert!(matches!(
        load_llama(&mut reader, &LlamaLoadOptions::default()),
        Err(LlamaLoadError::Unsupported(_))
    ));
    assert!(!reader.read_payload);
    let (file, _) = bf16_fixture(false, false);
    let mut bytes = file.bytes().0;
    bytes.pop();
    assert!(load_llama(&mut Cursor::new(bytes), &LlamaLoadOptions::default()).is_err());
}

/// Independent f32-to-f16 encoder used only to build synthetic fixtures.
/// Round-to-nearest-even on the magnitude, exact sign restoration, and a hard
/// panic if the chosen value would overflow the finite f16 range.
fn f32_to_f16(value: f32) -> (u16, f32) {
    assert!(value.is_finite());
    let sign = if value.is_sign_negative() {
        0x8000u16
    } else {
        0
    };
    let magnitude = value.abs();
    if magnitude == 0.0 {
        return (sign, value);
    }
    let bits = magnitude.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 127;
    assert!(exponent <= 15, "fixture value {value} exceeds finite f16");
    let half = if exponent < -14 {
        let m = (f64::from(magnitude) / 5.960_464_477_539_063e-8).round() as u16;
        sign | m.min(0x03ff)
    } else {
        let mut half = sign | (((exponent + 15) as u16) << 10) | ((bits >> 13) & 0x03ff) as u16;
        let remainder = bits & 0x1fff;
        if remainder > 0x1000 || (remainder == 0x1000 && half & 1 == 1) {
            half += 1;
        }
        half
    };
    (half, rci_quant::f16_to_f32(half))
}

fn f16_fixture(tied: bool, mixed: bool) -> (gguf::File, gguf::File) {
    // Odd FFN width exercises F16 rows that cannot be Q4/Q8 blocks.
    let f = transformer::fixture(2, 1, 4, 11, 2, vec![1]).unwrap();
    let mut file = gguf::File::from_weights(2, 1, 4, 11, 2, &f.inputs);
    if tied {
        file.tensors.pop();
    }
    let mut expanded = gguf::File {
        metadata: file.metadata.clone(),
        tensors: file.tensors.clone(),
    };
    for (index, (tensor, reference)) in file
        .tensors
        .iter_mut()
        .zip(&mut expanded.tensors)
        .enumerate()
    {
        if tensor.dims.len() != 2 || (mixed && index % 3 == 2) {
            continue;
        }
        let mut raw = Vec::new();
        for value in &mut reference.values {
            let (bits, widened) = f32_to_f16(*value);
            raw.extend(bits.to_le_bytes());
            *value = widened;
        }
        tensor.kind = 1;
        tensor.raw = Some(raw);
    }
    (file, expanded)
}

#[test]
fn f16_gguf_loads_all_matrices_and_matches_expanded_logits_exactly() {
    use rci_runtime::llama::load_llama;
    for tied in [false, true] {
        for mixed in [false, true] {
            let (file, expanded) = f16_fixture(tied, mixed);
            let bytes = file.bytes().0;
            let loaded =
                load_llama(&mut Cursor::new(&bytes), &LlamaLoadOptions::default()).unwrap();
            let expected_bytes: u64 = file
                .tensors
                .iter()
                .map(|t| t.raw.as_ref().map_or(t.values.len() * 4, Vec::len) as u64)
                .sum::<u64>()
                + if tied {
                    file.tensors[0]
                        .raw
                        .as_ref()
                        .map_or(file.tensors[0].values.len() * 4, Vec::len)
                        as u64
                } else {
                    0
                };
            assert_eq!(loaded.weights.retained_payload_bytes(), expected_bytes);
            let expected = load(&expanded).unwrap();
            assert!(expected_bytes < expected.weights.retained_payload_bytes());
            // The strict F32 entry point must keep rejecting F16 payloads.
            assert!(
                load_llama_f32(&mut Cursor::new(&bytes), &LlamaLoadOptions::default()).is_err()
            );
            let mut actual = IncrementalDecoder::new(loaded.weights, BUDGET).unwrap();
            let mut reference = IncrementalDecoder::new(expected.weights, BUDGET).unwrap();
            for ids in [&[1, 4][..], &[2, 0, 6][..]] {
                let a = actual.step(ids).unwrap();
                let b = reference.step(ids).unwrap();
                assert!(!a.quantized_reports.is_empty());
                // Exact widening means identical arithmetic, not a tolerance.
                assert_eq!(a.logits.as_slice(), b.logits.as_slice());
            }
            let options = LlamaLoadOptions {
                max_weight_bytes: expected_bytes,
                ..Default::default()
            };
            assert!(load_llama(&mut Cursor::new(&bytes), &options).is_ok());
            let options = LlamaLoadOptions {
                max_weight_bytes: expected_bytes - 1,
                ..Default::default()
            };
            let (_, payload) = file.bytes();
            let mut reader = Observed {
                input: Cursor::new(bytes),
                payload: payload as u64,
                read_payload: false,
            };
            assert!(matches!(
                load_llama(&mut reader, &options),
                Err(LlamaLoadError::BudgetExceeded)
            ));
            assert!(!reader.read_payload);
        }
    }
}

#[test]
fn f16_invalid_values_and_truncated_payloads_are_rejected() {
    use rci_quant::QuantError;
    use rci_runtime::llama::load_llama;
    for bits in [0x7c00u16, 0xfc00, 0x7e00, 0xfe01] {
        let (mut file, _) = f16_fixture(false, false);
        let raw = file.tensors[0].raw.as_mut().unwrap();
        let offset = raw.len() - 2;
        raw[offset..].copy_from_slice(&bits.to_le_bytes());
        assert!(matches!(
            load_llama(
                &mut Cursor::new(file.bytes().0),
                &LlamaLoadOptions::default()
            ),
            Err(LlamaLoadError::Quant(QuantError::NonFiniteWeight { .. }))
        ));
    }
    // A rank-one F16 tensor is still a vector; vectors must remain F32 exactly as
    // for Q4_0/Q8_0/BF16, and the rejection happens before payload reads.
    let (mut file, _) = f16_fixture(false, false);
    let width = file.tensors[1].values.len();
    file.tensors[1].kind = 1;
    file.tensors[1].raw = Some(vec![0; width * 2]);
    let (bytes, payload) = file.bytes();
    let mut reader = Observed {
        input: Cursor::new(bytes),
        payload: payload as u64,
        read_payload: false,
    };
    assert!(matches!(
        load_llama(&mut reader, &LlamaLoadOptions::default()),
        Err(LlamaLoadError::Unsupported(_))
    ));
    assert!(!reader.read_payload);
    let (file, _) = f16_fixture(false, false);
    let mut bytes = file.bytes().0;
    bytes.pop();
    assert!(load_llama(&mut Cursor::new(bytes), &LlamaLoadOptions::default()).is_err());
}
