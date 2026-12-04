//! Independent dense f64, full-sequence Gemma 3 oracle (no runtime operators).
#[path = "support/gguf.rs"]
#[allow(dead_code)]
mod gguf;
use gguf::{File, Meta, Tensor};
use rci_runtime::{
    decoder::{AttentionBackend, GemmaOperation, IncrementalDecoder},
    gemma3::{Gemma3LoadOptions, load_gemma3, load_gemma3_f32},
    llama::load_llama,
};
use std::io::{Cursor, Read, Seek, SeekFrom};
use std::sync::Arc;
const BUDGET: u64 = 16 << 20;
fn fixture(width: usize, heads: usize, d: usize, hidden: usize, layers: usize) -> File {
    let mut metadata = vec![
        ("general.architecture".into(), Meta::Text("gemma3".into())),
        ("tokenizer.ggml.tokens".into(), Meta::Tokens(7)),
        ("tokenizer.ggml.bos_token_id".into(), Meta::Number(1)),
        ("tokenizer.ggml.eos_token_id".into(), Meta::Number(2)),
        (
            "gemma3.attention.layer_norm_rms_epsilon".into(),
            Meta::Float(1e-5),
        ),
        ("gemma3.rope.freq_base".into(), Meta::Float(1000.)),
        ("gemma3.rope.freq_base_swa".into(), Meta::Float(17.)),
    ];
    for (k, n) in [
        ("embedding_length", width),
        ("attention.head_count", heads),
        ("attention.head_count_kv", 1),
        ("attention.key_length", d),
        ("attention.value_length", d),
        ("block_count", layers),
        ("feed_forward_length", hidden),
        ("context_length", 32),
        ("attention.sliding_window", 3),
        ("attention.sliding_window_pattern", 2),
    ] {
        metadata.push((format!("gemma3.{k}"), Meta::Number(n as u32)));
    }
    let mut tensors = Vec::new();
    let mut add = |name: String, dims: Vec<u64>| {
        let norm = dims.len() == 1;
        let salt = tensors.len() * 13;
        let values = (0..dims.iter().product::<u64>() as usize)
            .map(|i| {
                if norm {
                    0.75 + ((i + salt) % 11) as f32 / 32.
                } else {
                    (((i * 7 + i / 13 * 11 + salt) % 16) as f32 - 8.) / 32.
                }
            })
            .collect();
        tensors.push(Tensor {
            name,
            dims,
            values,
            kind: 0,
            raw: None,
        });
    };
    add("token_embd.weight".into(), vec![width as u64, 7]);
    for layer in 0..layers {
        for (n, dims) in [
            ("attn_norm", vec![width]),
            ("attn_q", vec![width, heads * d]),
            ("attn_k", vec![width, d]),
            ("attn_v", vec![width, d]),
            ("attn_output", vec![heads * d, width]),
            ("ffn_norm", vec![width]),
            ("ffn_gate", vec![width, hidden]),
            ("ffn_up", vec![width, hidden]),
            ("ffn_down", vec![hidden, width]),
            ("attn_q_norm", vec![d]),
            ("attn_k_norm", vec![d]),
            ("post_attention_norm", vec![width]),
            ("post_ffw_norm", vec![width]),
        ] {
            add(
                format!("blk.{layer}.{n}.weight"),
                dims.into_iter().map(|n| n as u64).collect(),
            );
        }
    }
    add("output_norm.weight".into(), vec![width as u64]);
    // Tied output deliberately absent: the loader must transpose/copy correctly.
    File { metadata, tensors }
}
fn encode(file: &mut File, format: u32) {
    for t in &mut file.tensors {
        if t.dims.len() != 2 {
            continue;
        }
        let mut bytes = Vec::new();
        match format {
            30 => {
                for v in &mut t.values {
                    *v = f32::from_bits(v.to_bits() & 0xffff0000);
                    bytes.extend(((v.to_bits() >> 16) as u16).to_le_bytes());
                }
            }
            2 | 8 => {
                for block in t.values.chunks_exact(32) {
                    if format == 8 {
                        bytes.extend(0x2800u16.to_le_bytes()); // scale 1/32
                        bytes.extend(block.iter().map(|v| (v * 32.) as i8 as u8));
                    } else {
                        bytes.extend(0x2800u16.to_le_bytes());
                        for i in 0..16 {
                            bytes.push(
                                ((block[i] * 32.) as i8 + 8) as u8
                                    | ((((block[i + 16] * 32.) as i8 + 8) as u8) << 4),
                            );
                        }
                    }
                }
            }
            _ => panic!("format"),
        }
        t.raw = Some(bytes);
        t.kind = format;
    }
}
fn scalar(file: &File, key: &str) -> usize {
    match &file.metadata.iter().find(|(k, _)| k == key).unwrap().1 {
        Meta::Number(n) => *n as usize,
        _ => panic!("integer"),
    }
}
fn values(file: &File, name: &str) -> Vec<f64> {
    file.tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap()
        .values
        .iter()
        .map(|&x| x as f64)
        .collect()
}
fn linear(x: &[Vec<f64>], w: &[f64], output: usize) -> Vec<Vec<f64>> {
    let input = x[0].len();
    x.iter()
        .map(|row| {
            (0..output)
                .map(|o| (0..input).map(|i| row[i] * w[o * input + i]).sum())
                .collect()
        })
        .collect()
}
fn rms(x: &[f64], w: &[f64]) -> Vec<f64> {
    let inverse = 1. / (x.iter().map(|x| x * x).sum::<f64>() / x.len() as f64 + 1e-5).sqrt();
    x.iter().zip(w).map(|(x, w)| x * inverse * w).collect()
}
fn norm(x: &[Vec<f64>], w: &[f64]) -> Vec<Vec<f64>> {
    x.iter().map(|r| rms(r, w)).collect()
}
fn plus(a: &[Vec<f64>], b: &[Vec<f64>]) -> Vec<Vec<f64>> {
    a.iter()
        .zip(b)
        .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a + b).collect())
        .collect()
}
fn oracle(file: &File, ids: &[u32], window: usize, interval: usize, local_base: f64) -> Vec<f64> {
    let width = scalar(file, "gemma3.embedding_length");
    let heads = scalar(file, "gemma3.attention.head_count");
    let d = scalar(file, "gemma3.attention.key_length");
    let hidden = scalar(file, "gemma3.feed_forward_length");
    let embedding = values(file, "token_embd.weight");
    let mut x: Vec<Vec<f64>> = ids
        .iter()
        .map(|&id| {
            embedding[id as usize * width..(id as usize + 1) * width]
                .iter()
                .map(|v| v * (width as f64).sqrt())
                .collect()
        })
        .collect();
    for l in 0..scalar(file, "gemma3.block_count") {
        let w = |name| values(file, &format!("blk.{l}.{name}.weight"));
        let normalized = norm(&x, &w("attn_norm"));
        let mut q = linear(&normalized, &w("attn_q"), heads * d);
        let mut k = linear(&normalized, &w("attn_k"), d);
        let v = linear(&normalized, &w("attn_v"), d);
        let local = (l + 1) % interval != 0;
        for (matrix, head_count, weights) in [
            (&mut q, heads, w("attn_q_norm")),
            (&mut k, 1, w("attn_k_norm")),
        ] {
            for (pos, row) in matrix.iter_mut().enumerate() {
                for h in 0..head_count {
                    let n = rms(&row[h * d..(h + 1) * d], &weights);
                    for i in 0..d / 2 {
                        let angle = pos as f64
                            * (if local { local_base } else { 1000. })
                                .powf(-2. * i as f64 / d as f64);
                        row[h * d + i] = n[i] * angle.cos() - n[i + d / 2] * angle.sin();
                        row[h * d + i + d / 2] = n[i + d / 2] * angle.cos() + n[i] * angle.sin();
                    }
                }
            }
        }
        let mut attended = vec![vec![0.; heads * d]; ids.len()];
        for t in 0..ids.len() {
            for h in 0..heads {
                let first = if local {
                    (t + 1).saturating_sub(window)
                } else {
                    0
                };
                let scores: Vec<f64> = (first..=t)
                    .map(|j| {
                        (0..d).map(|i| q[t][h * d + i] * k[j][i]).sum::<f64>() / (d as f64).sqrt()
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|v| (v - max).exp()).collect();
                let sum: f64 = exps.iter().sum();
                for i in 0..d {
                    attended[t][h * d + i] = exps
                        .iter()
                        .enumerate()
                        .map(|(j, e)| e / sum * v[first + j][i])
                        .sum();
                }
            }
        }
        let projection = norm(
            &linear(&attended, &w("attn_output"), width),
            &w("post_attention_norm"),
        );
        let residual = plus(&x, &projection);
        let n = norm(&residual, &w("ffn_norm"));
        let gate = linear(&n, &w("ffn_gate"), hidden);
        let up = linear(&n, &w("ffn_up"), hidden);
        let gated: Vec<Vec<f64>> = gate
            .iter()
            .zip(up)
            .map(|(g, u)| {
                g.iter()
                    .zip(u)
                    .map(|(&g, u)| {
                        0.5 * g
                            * (1.
                                + (std::f64::consts::FRAC_2_PI.sqrt() * (g + 0.044715 * g * g * g))
                                    .tanh())
                            * u
                    })
                    .collect()
            })
            .collect();
        let down = norm(&linear(&gated, &w("ffn_down"), width), &w("post_ffw_norm"));
        x = plus(&residual, &down);
    }
    linear(
        &norm(&x, &values(file, "output_norm.weight")),
        &embedding,
        7,
    )
    .into_iter()
    .flatten()
    .collect()
}
#[test]
fn rectangular_hybrid_gemma_matches_independent_f64_for_all_formats_chunks_and_caches() {
    let ids = [1, 4, 0, 6, 2, 5, 3, 1, 6];
    for format in [0, 2, 8, 30] {
        let mut file = if format == 0 {
            fixture(6, 2, 4, 10, 3)
        } else {
            fixture(32, 2, 32, 64, 3)
        };
        if format != 0 {
            encode(&mut file, format);
        }
        let expected = oracle(&file, &ids, 3, 2, 17.);
        for control in [
            oracle(&file, &ids, 32, 2, 17.),
            oracle(&file, &ids, 3, 1, 17.),
            oracle(&file, &ids, 3, 2, 1000.),
        ] {
            assert!(
                expected
                    .iter()
                    .zip(control)
                    .any(|(a, b)| (a - b).abs() > 1e-4),
                "ineffective negative control {format}"
            );
        }
        let options = Gemma3LoadOptions {
            max_weight_bytes: BUDGET,
            ..Default::default()
        };
        assert!(load_llama(&mut Cursor::new(file.bytes().0), &options).is_err());
        if format != 0 {
            assert!(load_gemma3_f32(&mut Cursor::new(file.bytes().0), &options).is_err());
        }
        let loaded = load_gemma3(&mut Cursor::new(file.bytes().0), &options).unwrap();
        let width = scalar(&file, "gemma3.embedding_length");
        assert_eq!(loaded.weights.embedding_width(), width);
        assert_ne!(
            width,
            loaded.weights.config().heads * loaded.weights.config().head_width
        );
        let profile = loaded.weights.gemma3_config().unwrap();
        assert_eq!(profile.sliding_window, 3);
        assert_eq!(profile.full_attention_interval, 2);
        let weights = Arc::new(loaded.weights);
        for backend in 0..3 {
            for chunk in [1, 2, 4, 9] {
                let mut decoder = match backend {
                    0 => IncrementalDecoder::new_shared_with_attention(
                        weights.clone(),
                        BUDGET,
                        AttentionBackend::Reference,
                    ),
                    1 => IncrementalDecoder::new_shared_with_attention(
                        weights.clone(),
                        BUDGET,
                        AttentionBackend::Online,
                    ),
                    _ => IncrementalDecoder::new_shared_with_blocks(weights.clone(), BUDGET, 2),
                }
                .unwrap();
                let mut actual = Vec::new();
                for part in ids.chunks(chunk) {
                    let result = decoder.step(part).unwrap();
                    assert_eq!(result.gemma_reports.len(), 4);
                    assert_eq!(
                        result.gemma_reports[0].operation,
                        GemmaOperation::EmbeddingScale
                    );
                    assert!(result.bias_reports.is_empty());
                    actual.extend_from_slice(result.logits.as_slice());
                }
                assert_eq!(actual.len(), expected.len());
                for (&a, &b) in actual.iter().zip(&expected) {
                    assert!(
                        (a as f64 - b).abs() < 2e-4 * (1. + b.abs()),
                        "format={format} backend={backend} chunk={chunk} {a} != {b}"
                    );
                }
                assert_eq!(decoder.len(), ids.len());
                let bad = decoder.step(&[7]);
                assert!(bad.is_err());
                assert_eq!(decoder.len(), ids.len());
                for l in 0..3 {
                    assert_eq!(decoder.layer_cache_len(l), Some(ids.len()));
                }
                decoder.reset().unwrap();
                assert!(decoder.is_empty());
                let first = decoder.step(&ids[..1]).unwrap();
                assert_eq!(first.logits.as_slice(), &actual[..7]);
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
            "rejected file reached payload"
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
fn malformed_gemma_metadata_tensor_types_and_budgets_reject_before_payload() {
    for (key, value) in [
        ("general.architecture", Meta::Text("gemma2".into())),
        ("gemma3.attention.sliding_window", Meta::Number(0)),
        ("gemma3.block_count", Meta::Number(62)),
        ("gemma3.attention.key_length", Meta::Number(0)),
        ("gemma3.attention.value_length", Meta::Number(8)),
        ("gemma3.attention.sliding_window_pattern", Meta::Number(0)),
        ("gemma3.rope.freq_base_swa", Meta::Float(f32::NAN)),
        ("gemma3.rope.freq_base_swa", Meta::Float(1.)),
        ("gemma3.rope.scaling.type", Meta::Text("linear".into())),
        ("gemma3.final_logit_softcapping", Meta::Float(30.)),
        ("gemma3.unknown", Meta::Number(1)),
    ] {
        let mut f = fixture(6, 2, 4, 10, 3);
        f.metadata.retain(|(k, _)| k != key);
        f.metadata.push((key.into(), value));
        let (bytes, payload) = f.bytes();
        assert!(
            load_gemma3(
                &mut Guard {
                    input: Cursor::new(bytes),
                    payload: payload as u64
                },
                &Gemma3LoadOptions::default()
            )
            .is_err(),
            "{key}"
        );
    }
    for variant in 0..7 {
        let mut f = fixture(6, 2, 4, 10, 3);
        let mut options = Gemma3LoadOptions::default();
        match variant {
            0 => {
                f.tensors.pop();
            }
            1 => f.tensors[1].dims[0] += 1,
            2 => f.tensors.push(Tensor {
                name: "blk.0.attn_q.bias".into(),
                dims: vec![8],
                kind: 0,
                values: vec![0.; 8],
                raw: None,
            }),
            3 => f.tensors[1].kind = 30,
            4 => options.max_weight_bytes = 1,
            5 => options.context_limit = Some(33),
            _ => f
                .metadata
                .retain(|(k, _)| k != "gemma3.attention.sliding_window"),
        }
        let (bytes, payload) = f.bytes();
        assert!(
            load_gemma3(
                &mut Guard {
                    input: Cursor::new(bytes),
                    payload: payload as u64
                },
                &options
            )
            .is_err(),
            "variant {variant}"
        );
    }
}
#[test]
fn gguf_gemma_defaults_and_actual_capacity_are_explicit_and_bounded() {
    let mut f = fixture(6, 2, 4, 10, 3);
    f.metadata.retain(|(k, _)| {
        !matches!(
            k.as_str(),
            "gemma3.rope.freq_base_swa" | "gemma3.attention.sliding_window_pattern"
        )
    });
    let loaded =
        load_gemma3_f32(&mut Cursor::new(f.bytes().0), &Gemma3LoadOptions::default()).unwrap();
    let profile = loaded.weights.gemma3_config().unwrap();
    assert_eq!(profile.local_rope.base(), 10000.);
    assert_eq!(profile.full_attention_interval, 6);
    assert_eq!(loaded.weights.sliding_window(), None);
    let expected: u64 = f
        .tensors
        .iter()
        .map(|t| t.values.len() as u64 * 4)
        .sum::<u64>()
        + 7 * 6 * 4;
    assert_eq!(loaded.weights.retained_payload_bytes(), expected);
    assert!(loaded.weights.with_sliding_window(2).is_err());
    let exact = Gemma3LoadOptions {
        max_weight_bytes: expected,
        ..Default::default()
    };
    assert!(load_gemma3(&mut Cursor::new(f.bytes().0), &exact).is_ok());
    let too_small = Gemma3LoadOptions {
        max_weight_bytes: expected - 1,
        ..Default::default()
    };
    assert!(load_gemma3(&mut Cursor::new(f.bytes().0), &too_small).is_err());
    f.tensors[0].values[0] = f32::NAN;
    assert!(load_gemma3(&mut Cursor::new(f.bytes().0), &Gemma3LoadOptions::default()).is_err());
}
