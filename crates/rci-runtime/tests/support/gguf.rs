//! Independent little-endian GGUF serializer used only by loader tests.
use rci_tensor::OwnedTensor;
#[derive(Clone)]
pub enum Meta {
    Text(String),
    Number(u32),
    Float(f32),
    Tokens(usize),
}
#[derive(Clone)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub kind: u32,
    pub values: Vec<f32>,
    pub raw: Option<Vec<u8>>,
}
pub struct File {
    pub metadata: Vec<(String, Meta)>,
    pub tensors: Vec<Tensor>,
}
fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}
impl File {
    pub fn from_weights(
        heads: usize,
        kv: usize,
        d: usize,
        hidden: usize,
        layers: usize,
        weights: &[OwnedTensor<f32>],
    ) -> Self {
        let mut metadata = vec![
            ("general.architecture".into(), Meta::Text("llama".into())),
            ("tokenizer.ggml.tokens".into(), Meta::Tokens(7)),
            ("tokenizer.ggml.bos_token_id".into(), Meta::Number(1)),
            ("tokenizer.ggml.eos_token_id".into(), Meta::Number(2)),
            (
                "llama.attention.layer_norm_rms_epsilon".into(),
                Meta::Float(1e-5),
            ),
        ];
        for (key, n) in [
            ("context_length", 32),
            ("embedding_length", heads * d),
            ("feed_forward_length", hidden),
            ("block_count", layers),
            ("attention.head_count", heads),
            ("attention.head_count_kv", kv),
            ("rope.dimension_count", d),
        ] {
            metadata.push((format!("llama.{key}"), Meta::Number(n as u32)));
        }
        let mut names = vec!["token_embd.weight".to_owned()];
        for layer in 0..layers {
            for name in [
                "attn_norm",
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "ffn_norm",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            ] {
                names.push(format!("blk.{layer}.{name}.weight"));
            }
        }
        names.extend(["output_norm.weight".to_owned(), "output.weight".to_owned()]);
        let tensors = names
            .into_iter()
            .zip(weights)
            .enumerate()
            .map(|(index, (name, w))| {
                let shape = w.metadata().shape().dimensions();
                let projection = shape.len() == 2 && index != 0;
                let qk = index > 0 && index <= layers * 9 && matches!((index - 1) % 9, 1 | 2);
                let mut values = Vec::new();
                if projection {
                    for col in 0..shape[1] {
                        // Transform synthetic split-half Q/K outputs to GGUF's
                        // adjacent rotary pairs, then store output-major rows.
                        let source = if qk {
                            col / d * d + (col % d) / 2 + (col % 2) * (d / 2)
                        } else {
                            col
                        };
                        for row in 0..shape[0] {
                            values.push(w.as_slice()[row * shape[1] + source]);
                        }
                    }
                } else {
                    values.extend_from_slice(w.as_slice());
                }
                let dims = if projection {
                    shape.iter().map(|&n| n as u64).collect()
                } else {
                    shape.iter().rev().map(|&n| n as u64).collect()
                };
                Tensor {
                    name,
                    dims,
                    kind: 0,
                    values,
                    raw: None,
                }
            })
            .collect();
        Self { metadata, tensors }
    }
    pub fn bytes(&self) -> (Vec<u8>, usize) {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            string(&mut out, key);
            match value {
                Meta::Text(s) => {
                    out.extend(8u32.to_le_bytes());
                    string(&mut out, s);
                }
                Meta::Number(n) => {
                    out.extend(4u32.to_le_bytes());
                    out.extend(n.to_le_bytes());
                }
                Meta::Float(n) => {
                    out.extend(6u32.to_le_bytes());
                    out.extend(n.to_le_bytes());
                }
                Meta::Tokens(n) => {
                    out.extend(9u32.to_le_bytes());
                    out.extend(8u32.to_le_bytes());
                    out.extend((*n as u64).to_le_bytes());
                    for i in 0..*n {
                        string(&mut out, &format!("piece{i}"));
                    }
                }
            }
        }
        let mut payload = Vec::new();
        for tensor in &self.tensors {
            while payload.len() % 32 != 0 {
                payload.push(0);
            }
            string(&mut out, &tensor.name);
            out.extend((tensor.dims.len() as u32).to_le_bytes());
            for n in &tensor.dims {
                out.extend(n.to_le_bytes());
            }
            out.extend(tensor.kind.to_le_bytes());
            out.extend((payload.len() as u64).to_le_bytes());
            if let Some(raw) = &tensor.raw {
                payload.extend(raw);
            } else {
                for n in &tensor.values {
                    payload.extend(n.to_le_bytes());
                }
            }
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let start = out.len();
        out.extend(payload);
        (out, start)
    }
}
