#[path = "support/gguf.rs"]
#[allow(dead_code)]
mod gguf;
#[path = "../examples/support/transformer.rs"]
#[allow(dead_code)]
mod transformer;
use rci_kernels::registry::KernelRegistry;
use rci_quant::{OwnedQuantMatrix, QuantFormat, QuantMatrix};
use rci_runtime::{
    CausalConfig, ExecutionPlan, Node, Operator, PlanLimits, RopeConfig, RopeLayout, TensorId,
    TokenInput, TokenInputId,
    decoder::{
        BiasOperation, DecoderConfig, DecoderError, DecoderWeight, DecoderWeights,
        IncrementalDecoder,
    },
    llama::{LlamaLoadError, load_llama},
    qwen2::{Qwen2LoadOptions, load_qwen2, load_qwen2_f32},
};
use rci_tensor::{OwnedTensor, TensorShape};
use std::io::{Cursor, Read, Seek, SeekFrom};
const BUDGET: u64 = 16 * 1024 * 1024;
fn cfg() -> DecoderConfig {
    DecoderConfig {
        vocabulary: 7,
        heads: 8,
        kv_heads: 4,
        head_width: 4,
        hidden_width: 64,
        layers: 2,
        context: 32,
        epsilon: 1e-5,
        rope: RopeConfig::new(4, 10000., 1., 32, RopeLayout::SplitHalf).unwrap(),
    }
}
fn tensor(dims: &[usize], data: Vec<f32>) -> OwnedTensor<f32> {
    OwnedTensor::from_vec(TensorShape::new(dims).unwrap(), data, BUDGET).unwrap()
}
fn copy(t: &OwnedTensor<f32>) -> OwnedTensor<f32> {
    tensor(t.metadata().shape().dimensions(), t.as_slice().to_vec())
}
fn base() -> Vec<OwnedTensor<f32>> {
    transformer::fixture(8, 4, 4, 64, 2, vec![1])
        .unwrap()
        .inputs
}
fn biases() -> Vec<[OwnedTensor<f32>; 3]> {
    (0..2)
        .map(|layer| {
            std::array::from_fn(|p| {
                let n = if p == 0 { 32 } else { 16 };
                tensor(
                    &[n],
                    (0..n)
                        .map(|i| ((i * 3 + layer * 7 + p * 11) % 19) as f32 / 16. - 0.5)
                        .collect(),
                )
            })
        })
        .collect()
}
fn output_bias() -> OwnedTensor<f32> {
    tensor(&[7], (0..7).map(|i| (i as f32 - 3.) / 8.).collect())
}
// Independent full-sequence graph oracle: materialized broadcast inputs and the
// existing AddRows kernel, rather than IncrementalDecoder's in-place bias path.
fn reference(
    main: &[OwnedTensor<f32>],
    biases: &[[OwnedTensor<f32>; 3]],
    output: Option<&OwnedTensor<f32>>,
    ids: &[u32],
) -> Vec<f32> {
    let mut inputs: Vec<_> = main.iter().map(copy).collect();
    let mut bias_ids = Vec::new();
    for triple in biases {
        bias_ids.push(std::array::from_fn::<_, 3, _>(|p| {
            let id = TensorId(inputs.len());
            inputs.push(tensor(
                &[ids.len(), triple[p].as_slice().len()],
                triple[p].as_slice().repeat(ids.len()),
            ));
            id
        }));
    }
    let output_id = output.map(|t| {
        let id = TensorId(inputs.len());
        inputs.push(tensor(&[ids.len(), 7], t.as_slice().repeat(ids.len())));
        id
    });
    let shapes: Vec<_> = inputs
        .iter()
        .map(|t| t.metadata().shape().clone())
        .collect();
    let mut nodes = Vec::new();
    let mut emit = |operator, input: &[TensorId]| {
        let id = TensorId(shapes.len() + nodes.len());
        nodes.push(Node {
            operator,
            inputs: input.to_vec(),
        });
        id
    };
    let mut residual = emit(
        Operator::Embedding {
            tokens: TokenInputId(0),
        },
        &[TensorId(0)],
    );
    for layer in 0..2 {
        let w = 1 + 9 * layer;
        let norm = emit(
            Operator::RmsNormRows { epsilon: 1e-5 },
            &[residual, TensorId(w)],
        );
        let mut qkv: [TensorId; 3] =
            std::array::from_fn(|p| emit(Operator::Gemm, &[norm, TensorId(w + 1 + p)]));
        if let Some(b) = bias_ids.get(layer) {
            for p in 0..3 {
                qkv[p] = emit(Operator::AddRows, &[qkv[p], b[p]]);
            }
        }
        for (p, value) in qkv.iter_mut().enumerate() {
            *value = emit(
                Operator::SplitHeads {
                    heads: if p == 0 { 8 } else { 4 },
                    head_width: 4,
                },
                &[*value],
            );
            if p < 2 {
                *value = emit(
                    Operator::Rope {
                        config: cfg().rope,
                        start_position: 0,
                    },
                    &[*value],
                );
            }
        }
        let attended = emit(
            Operator::CausalAttention {
                config: CausalConfig::new(0.5, 0, 0, 32).unwrap(),
            },
            &qkv,
        );
        let merged = emit(Operator::MergeHeads, &[attended]);
        let projected = emit(Operator::Gemm, &[merged, TensorId(w + 4)]);
        let after_attention = emit(Operator::AddRows, &[residual, projected]);
        let norm = emit(
            Operator::RmsNormRows { epsilon: 1e-5 },
            &[after_attention, TensorId(w + 5)],
        );
        let gate = emit(Operator::Gemm, &[norm, TensorId(w + 6)]);
        let up = emit(Operator::Gemm, &[norm, TensorId(w + 7)]);
        let gated = emit(Operator::SwiGluRows, &[gate, up]);
        let down = emit(Operator::Gemm, &[gated, TensorId(w + 8)]);
        residual = emit(Operator::AddRows, &[after_attention, down]);
    }
    let norm = emit(
        Operator::RmsNormRows { epsilon: 1e-5 },
        &[residual, TensorId(19)],
    );
    let mut logits = emit(Operator::Gemm, &[norm, TensorId(20)]);
    if let Some(b) = output_id {
        logits = emit(Operator::AddRows, &[logits, b]);
    }
    let plan = ExecutionPlan::new_with_tokens(
        &shapes,
        &[ids.len()],
        nodes,
        vec![logits],
        PlanLimits::default(),
    )
    .unwrap();
    plan.execute_with_tokens(
        &inputs,
        &[TokenInput::from_vec(ids.to_vec(), 128).unwrap()],
        &KernelRegistry::new(),
    )
    .unwrap()
    .output(0)
    .unwrap()
    .as_slice()
    .to_vec()
}
fn retained(format: Option<QuantFormat>) -> (Vec<DecoderWeight>, Vec<OwnedTensor<f32>>) {
    let mut actual = Vec::new();
    let mut expanded = Vec::new();
    for (index, original) in base().into_iter().enumerate() {
        let shape = original.metadata().shape().dimensions();
        if shape.len() == 1 || format.is_none() {
            expanded.push(copy(&original));
            actual.push(DecoderWeight::F32(original));
            continue;
        }
        let format = format.unwrap();
        let (rows, cols) = if index == 0 {
            (shape[0], shape[1])
        } else {
            (shape[1], shape[0])
        };
        let values: Vec<f32> = (0..rows)
            .flat_map(|row| {
                (0..cols).map({
                    let original = &original;
                    move |col| {
                        original.as_slice()[if index == 0 {
                            row * cols + col
                        } else {
                            col * rows + row
                        }]
                    }
                })
            })
            .collect();
        let mut raw = Vec::new();
        match format {
            QuantFormat::F16
            | QuantFormat::Q2K
            | QuantFormat::Q3K
            | QuantFormat::Q4K
            | QuantFormat::Q5K
            | QuantFormat::Q6K => unreachable!("retained-format fixture below"),
            QuantFormat::BF16 => {
                for value in values {
                    raw.extend(((value.to_bits() >> 16) as u16).to_le_bytes());
                }
            }
            QuantFormat::Q8_0 => {
                for block in values.chunks_exact(32) {
                    raw.extend(0x2400u16.to_le_bytes());
                    raw.extend(block.iter().map(|v| (v * 64.).round() as i8 as u8));
                }
            }
            QuantFormat::Q4_0 => {
                for block in values.chunks_exact(32) {
                    raw.extend(0x2800u16.to_le_bytes());
                    for j in 0..16 {
                        let code =
                            |i: usize| ((block[i] * 32.).round() as i8).clamp(-8, 7) as i16 + 8;
                        raw.push((code(j) | (code(j + 16) << 4)) as u8);
                    }
                }
            }
        }
        let q = QuantMatrix::new(format, rows, cols, &raw).unwrap();
        let mut decoded = vec![0.; rows * cols];
        let mut row = vec![0.; cols];
        for r in 0..rows {
            q.decode_row(r, &mut row).unwrap();
            for (col, &v) in row.iter().enumerate() {
                decoded[if index == 0 {
                    r * cols + col
                } else {
                    col * rows + r
                }] = v;
            }
        }
        expanded.push(tensor(shape, decoded));
        actual.push(DecoderWeight::Quantized(
            OwnedQuantMatrix::from_vec(format, rows, cols, raw, BUDGET).unwrap(),
        ));
    }
    (actual, expanded)
}
#[test]
fn qkv_and_output_biases_match_independent_graph_for_every_retained_format_and_cache() {
    let ids = [1, 4, 2, 0, 6];
    for format in [
        None,
        Some(QuantFormat::BF16),
        Some(QuantFormat::Q8_0),
        Some(QuantFormat::Q4_0),
    ] {
        let (main, expanded) = retained(format);
        let qkv = biases();
        let output = output_bias();
        let expected = reference(&expanded, &qkv, Some(&output), &ids);
        let weights = std::sync::Arc::new(
            DecoderWeights::from_mixed_with_biases(cfg(), main, qkv, Some(output), BUDGET).unwrap(),
        );
        for blocked in [false, true] {
            for partitions in [vec![5], vec![1; 5], vec![2, 3]] {
                let mut decoder = if blocked {
                    IncrementalDecoder::new_shared_with_blocks(weights.clone(), BUDGET, 3)
                } else {
                    IncrementalDecoder::new_shared(weights.clone(), BUDGET)
                }
                .unwrap();
                let mut actual = Vec::new();
                let mut offset = 0;
                for n in partitions {
                    let step = decoder.step(&ids[offset..offset + n]).unwrap();
                    assert_eq!(step.bias_reports.len(), 7);
                    assert_eq!(step.bias_reports[0].operation, BiasOperation::Query);
                    assert_eq!(step.bias_reports[0].width, 32);
                    assert_eq!(step.bias_reports[1].width, 16);
                    assert_eq!(step.bias_reports[6].operation, BiasOperation::Output);
                    assert!(step.bias_reports.iter().all(|r| r.tokens == n));
                    actual.extend_from_slice(step.logits.as_slice());
                    offset += n;
                }
                for (a, b) in actual.iter().zip(&expected) {
                    assert!(
                        (a - b).abs() < 3e-5 * (1. + b.abs()),
                        "{format:?}: {a} != {b}"
                    );
                }
                assert!(decoder.step(&[7]).is_err());
                assert_eq!(decoder.len(), 5);
                decoder.reset().unwrap();
                assert_eq!(decoder.len(), 0);
            }
        }
    }
}
#[test]
fn output_only_bias_and_zero_qkv_bias_are_supported_without_changing_legacy_constructors() {
    let weights = DecoderWeights::new(cfg(), base(), BUDGET).unwrap();
    let plain = IncrementalDecoder::new(weights, BUDGET)
        .unwrap()
        .step(&[1, 4])
        .unwrap();
    assert!(plain.bias_reports.is_empty());
    let weights = DecoderWeights::from_mixed_with_biases(
        cfg(),
        base().into_iter().map(DecoderWeight::F32).collect(),
        Vec::new(),
        Some(output_bias()),
        BUDGET,
    )
    .unwrap();
    let actual = IncrementalDecoder::new(weights, BUDGET)
        .unwrap()
        .step(&[1, 4])
        .unwrap();
    for (index, (a, b)) in actual
        .logits
        .as_slice()
        .iter()
        .zip(plain.logits.as_slice())
        .enumerate()
    {
        assert_eq!(*a, *b + output_bias().as_slice()[index % 7]);
    }
    assert_eq!(actual.bias_reports.len(), 1);
    let zero: Vec<_> = (0..2)
        .map(|_| {
            [
                tensor(&[32], vec![0.; 32]),
                tensor(&[16], vec![0.; 16]),
                tensor(&[16], vec![0.; 16]),
            ]
        })
        .collect();
    let weights = DecoderWeights::from_mixed_with_biases(
        cfg(),
        base().into_iter().map(DecoderWeight::F32).collect(),
        zero,
        None,
        BUDGET,
    )
    .unwrap();
    let actual = IncrementalDecoder::new(weights, BUDGET)
        .unwrap()
        .step(&[1, 4])
        .unwrap();
    assert_eq!(actual.logits.as_slice(), plain.logits.as_slice());
    assert_eq!(actual.bias_reports.len(), 6);
}
#[test]
fn bias_shapes_finiteness_layer_counts_and_actual_capacity_budgets_reject() {
    for variant in 0..5 {
        let mut b = biases();
        let mut output = Some(output_bias());
        match variant {
            0 => {
                b.pop();
            }
            1 => b[1][1] = tensor(&[32], vec![0.; 32]),
            2 => b[1][2].as_mut_slice()[15] = f32::NAN,
            3 => output = Some(tensor(&[6], vec![0.; 6])),
            _ => output.as_mut().unwrap().as_mut_slice()[6] = f32::INFINITY,
        };
        assert!(matches!(
            DecoderWeights::from_mixed_with_biases(
                cfg(),
                base().into_iter().map(DecoderWeight::F32).collect(),
                b,
                output,
                BUDGET
            ),
            Err(DecoderError::InvalidWeights { .. })
        ));
    }
    let main = DecoderWeights::new(cfg(), base(), BUDGET)
        .unwrap()
        .retained_payload_bytes();
    let mut b = biases();
    let mut spare = Vec::with_capacity(132);
    spare.resize(32, 0.);
    b[0][0] = tensor(&[32], spare);
    let added: u64 = b.iter().flatten().map(OwnedTensor::allocation_bytes).sum();
    assert!(added > 2 * (32 + 16 + 16) * 4);
    assert!(matches!(
        DecoderWeights::from_mixed_with_biases(
            cfg(),
            base().into_iter().map(DecoderWeight::F32).collect(),
            b,
            None,
            main + added - 1
        ),
        Err(DecoderError::BudgetExceeded)
    ));
}
fn file() -> gguf::File {
    let mut file = gguf::File::from_weights(8, 4, 4, 64, 2, &base());
    for (key, value) in &mut file.metadata {
        if key == "general.architecture" {
            *value = gguf::Meta::Text("qwen2".into());
        }
        if let Some(suffix) = key.strip_prefix("llama.") {
            *key = format!("qwen2.{suffix}");
        }
    }
    file.metadata
        .retain(|(k, _)| k != "qwen2.rope.dimension_count");
    // Undo this Llama serializer's Q/K interleaving. Qwen GGUF stores original
    // split-half Q/K rows, including each head's corresponding bias channels.
    for t in &mut file.tensors {
        if t.name.ends_with("attn_q.weight") || t.name.ends_with("attn_k.weight") {
            let cols = t.dims[0] as usize;
            let original = t.values.clone();
            for row in 0..t.dims[1] as usize {
                let from = row / 4 * 4 + (row % 2) * 2 + (row % 4) / 2;
                t.values[row * cols..(row + 1) * cols]
                    .copy_from_slice(&original[from * cols..(from + 1) * cols]);
            }
        }
    }
    for (layer, triple) in biases().iter().enumerate() {
        for (name, t) in ["q", "k", "v"].into_iter().zip(triple) {
            file.tensors.push(gguf::Tensor {
                name: format!("blk.{layer}.attn_{name}.bias"),
                dims: vec![t.as_slice().len() as u64],
                kind: 0,
                values: t.as_slice().to_vec(),
                raw: None,
            });
        }
    }
    file.tensors.push(gguf::Tensor {
        name: "output.bias".into(),
        dims: vec![7],
        kind: 0,
        values: output_bias().as_slice().to_vec(),
        raw: None,
    });
    file
}
#[test]
fn qwen2_gguf_biases_and_split_half_layout_match_graph_and_keep_llama_entry_strict() {
    let file = file();
    let bytes = file.bytes().0;
    let loaded = load_qwen2(&mut Cursor::new(&bytes), &Qwen2LoadOptions::default()).unwrap();
    assert!(load_llama(&mut Cursor::new(&bytes), &Qwen2LoadOptions::default()).is_err());
    let expected = reference(&base(), &biases(), Some(&output_bias()), &[1, 4, 2, 0, 6]);
    let payload = loaded.weights.retained_payload_bytes();
    let mut decoder = IncrementalDecoder::new(loaded.weights, BUDGET).unwrap();
    let mut actual = decoder.step(&[1, 4]).unwrap().logits.as_slice().to_vec();
    actual.extend_from_slice(decoder.step(&[2, 0, 6]).unwrap().logits.as_slice());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < 3e-5 * (1. + b.abs()), "{a} != {b}");
    }
    assert!(
        load_qwen2_f32(
            &mut Cursor::new(&bytes),
            &Qwen2LoadOptions {
                max_weight_bytes: payload,
                ..Default::default()
            }
        )
        .is_ok()
    );
    let (data, payload_start) = file.bytes();
    let mut reader = Observed {
        data: Cursor::new(data),
        payload: payload_start as u64,
        read_payload: false,
    };
    assert!(matches!(
        load_qwen2(
            &mut reader,
            &Qwen2LoadOptions {
                max_weight_bytes: payload - 1,
                ..Default::default()
            }
        ),
        Err(LlamaLoadError::BudgetExceeded)
    ));
    assert!(!reader.read_payload);
}
struct Observed {
    data: Cursor<Vec<u8>>,
    payload: u64,
    read_payload: bool,
}
impl Read for Observed {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        if self.data.position() >= self.payload && !out.is_empty() {
            self.read_payload = true;
        }
        self.data.read(out)
    }
}
impl Seek for Observed {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.data.seek(pos)
    }
}
#[test]
fn missing_misshaped_unsupported_and_nonfinite_qwen_biases_fail_closed() {
    for variant in 0..7 {
        let mut file = file();
        let index = file
            .tensors
            .iter()
            .position(|t| t.name == "blk.1.attn_k.bias")
            .unwrap();
        match variant {
            0 => {
                file.tensors.remove(index);
            }
            1 => file.tensors[index].dims = vec![8, 2],
            2 => {
                file.tensors[index].kind = 30;
                file.tensors[index].raw = Some(vec![0; 32]);
            }
            3 => file.metadata.push((
                "qwen2.attention.sliding_window".into(),
                gguf::Meta::Number(16),
            )),
            4 => file.metadata.push((
                "qwen2.rope.scaling.type".into(),
                gguf::Meta::Text("yarn".into()),
            )),
            5 => {
                file.tensors[index].values[15] = f32::NAN;
            }
            _ => {
                let mut t = file.tensors[index].clone();
                t.name = "blk.0.attn_qkv.weight".into();
                file.tensors.push(t);
            }
        }
        let (bytes, payload) = file.bytes();
        let mut reader = Observed {
            data: Cursor::new(bytes),
            payload: payload as u64,
            read_payload: false,
        };
        assert!(
            load_qwen2(&mut reader, &Qwen2LoadOptions::default()).is_err(),
            "variant {variant}"
        );
        assert_eq!(reader.read_payload, variant == 5, "variant {variant}");
    }
}

#[test]
fn tied_bf16_qwen_matrices_keep_biases_f32_and_match_expanded_checkpoint() {
    for tied in [false, true] {
        let mut file = file();
        if tied {
            file.tensors.retain(|t| t.name != "output.weight");
        }
        let mut expanded = gguf::File {
            metadata: file.metadata.clone(),
            tensors: file.tensors.clone(),
        };
        for (stored, reference) in file.tensors.iter_mut().zip(&mut expanded.tensors) {
            if stored.dims.len() != 2 {
                continue;
            }
            let mut raw = Vec::new();
            for value in &mut reference.values {
                let bits = (value.to_bits() >> 16) as u16;
                raw.extend(bits.to_le_bytes());
                *value = f32::from_bits(u32::from(bits) << 16);
            }
            stored.raw = Some(raw);
            stored.kind = 30;
        }
        let bytes = file.bytes().0;
        assert!(load_qwen2_f32(&mut Cursor::new(&bytes), &Qwen2LoadOptions::default()).is_err());
        let actual = load_qwen2(&mut Cursor::new(&bytes), &Qwen2LoadOptions::default()).unwrap();
        let reference = load_qwen2_f32(
            &mut Cursor::new(expanded.bytes().0),
            &Qwen2LoadOptions::default(),
        )
        .unwrap();
        assert!(
            actual.weights.retained_payload_bytes() < reference.weights.retained_payload_bytes()
        );
        let mut actual = IncrementalDecoder::new_with_blocks(actual.weights, BUDGET, 3).unwrap();
        let mut reference = IncrementalDecoder::new(reference.weights, BUDGET).unwrap();
        for ids in [&[1, 4][..], &[2, 0, 6][..]] {
            let a = actual.step(ids).unwrap();
            let b = reference.step(ids).unwrap();
            for (a, b) in a.logits.as_slice().iter().zip(b.logits.as_slice()) {
                assert!((a - b).abs() < 3e-5 * (1. + b.abs()));
            }
        }
    }
}
#[test]
fn nonfinite_after_output_bias_does_not_commit_staged_keys_or_values() {
    for blocked in [false, true] {
        let config = DecoderConfig {
            vocabulary: 2,
            heads: 1,
            kv_heads: 1,
            head_width: 2,
            hidden_width: 2,
            layers: 1,
            context: 4,
            epsilon: 1e-5,
            rope: RopeConfig::new(2, 10000., 1., 4, RopeLayout::SplitHalf).unwrap(),
        };
        let mut main = vec![tensor(&[2, 2], vec![-1., 0., 1., 0.])];
        main.extend([
            tensor(&[2], vec![1.; 2]),
            tensor(&[2, 2], vec![0.; 4]),
            tensor(&[2, 2], vec![0.; 4]),
            tensor(&[2, 2], vec![0.; 4]),
            tensor(&[2, 2], vec![0.; 4]),
            tensor(&[2], vec![1.; 2]),
            tensor(&[2, 2], vec![0.; 4]),
            tensor(&[2, 2], vec![0.; 4]),
            tensor(&[2, 2], vec![0.; 4]),
            tensor(&[2], vec![1.; 2]),
            tensor(&[2, 2], vec![1e38, 1e38, 0., 0.]),
        ]);
        let biases = vec![[
            tensor(&[2], vec![0.25, -0.5]),
            tensor(&[2], vec![0.5, 0.25]),
            tensor(&[2], vec![0.125, -0.25]),
        ]];
        let weights = DecoderWeights::from_mixed_with_biases(
            config,
            main.into_iter().map(DecoderWeight::F32).collect(),
            biases,
            Some(tensor(&[2], vec![f32::MAX; 2])),
            BUDGET,
        )
        .unwrap();
        let mut state = if blocked {
            IncrementalDecoder::new_with_blocks(weights, BUDGET, 2)
        } else {
            IncrementalDecoder::new(weights, BUDGET)
        }
        .unwrap();
        state.step(&[0]).unwrap();
        let stats = state.block_cache_stats().unwrap();
        assert!(matches!(
            state.step(&[1]),
            Err(DecoderError::NonFiniteLogits)
        ));
        assert_eq!(state.len(), 1);
        assert_eq!(state.block_cache_stats().unwrap(), stats);
        state.step(&[0]).unwrap();
        assert_eq!(state.len(), 2);
    }
}
