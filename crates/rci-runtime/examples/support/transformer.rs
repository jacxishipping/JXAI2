//! Deterministic synthetic decoder. Weight layout is explicit [input,output];
//! there is no model/checkpoint adapter, sampling loop or persistent KV cache.
use rci_runtime::{
    CausalConfig, ExecutionPlan, Node, Operator, PlanLimits, RopeConfig, RopeLayout, RuntimeError,
    TensorId, TokenInput, TokenInputId,
};
use rci_tensor::{OwnedTensor, TensorShape};
pub const VOCABULARY: usize = 7;
pub struct Fixture {
    pub plan: ExecutionPlan,
    pub inputs: Vec<OwnedTensor<f32>>,
    pub tokens: Vec<TokenInput>,
}
pub fn fixture(
    heads: usize,
    kv_heads: usize,
    head_width: usize,
    hidden: usize,
    layers: usize,
    ids: Vec<u32>,
) -> Result<Fixture, RuntimeError> {
    fixture_with_window(heads, kv_heads, head_width, hidden, layers, ids, None)
}
/// Full-sequence graph fixture with an optional explicit sliding mask.
pub fn fixture_with_window(
    heads: usize,
    kv_heads: usize,
    head_width: usize,
    hidden: usize,
    layers: usize,
    ids: Vec<u32>,
    window: Option<u32>,
) -> Result<Fixture, RuntimeError> {
    if heads == 0
        || kv_heads == 0
        || heads % kv_heads != 0
        || head_width == 0
        || head_width % 2 != 0
        || hidden == 0
        || layers == 0
        || ids.len() > 32
    {
        return Err(RuntimeError::InvalidNode {
            node: 0,
            reason: "invalid synthetic decoder dimensions",
        });
    }
    let width = heads
        .checked_mul(head_width)
        .ok_or(RuntimeError::LimitExceeded("decoder width"))?;
    let kv_width = kv_heads
        .checked_mul(head_width)
        .ok_or(RuntimeError::LimitExceeded("decoder KV width"))?;
    // Bound fixture construction separately from runtime plan admission. Width
    // and hidden size reach 256 so a fixture can hold whole K-quant super-block
    // rows (256 values) in loader tests.
    if layers > 8 || width > 256 || hidden > 256 {
        return Err(RuntimeError::LimitExceeded("synthetic fixture dimensions"));
    }
    let mut shapes = vec![TensorShape::new(&[VOCABULARY, width])?];
    for _ in 0..layers {
        for dims in [
            vec![width],
            vec![width, width],
            vec![width, kv_width],
            vec![width, kv_width],
            vec![width, width],
            vec![width],
            vec![width, hidden],
            vec![width, hidden],
            vec![hidden, width],
        ] {
            shapes.push(TensorShape::new(&dims)?);
        }
    }
    shapes.push(TensorShape::new(&[width])?);
    shapes.push(TensorShape::new(&[width, VOCABULARY])?);
    let mut inputs = Vec::new();
    for (id, shape) in shapes.iter().enumerate() {
        let values = (0..shape.elements())
            .map(|i| {
                if shape.rank() == 1 {
                    1. + (i % 3) as f32 / 16.
                } else {
                    (((i * 7 + id * 11) % 29) as f32 - 14.) / 64.
                }
            })
            .collect();
        inputs.push(OwnedTensor::from_vec(shape.clone(), values, 1024 * 1024)?);
    }
    let mut nodes = Vec::new();
    let mut emit = |operator: Operator, args: &[TensorId]| {
        let id = TensorId(shapes.len() + nodes.len());
        nodes.push(Node {
            operator,
            inputs: args.to_vec(),
        });
        id
    };
    let embedding = emit(
        Operator::Embedding {
            tokens: TokenInputId(0),
        },
        &[TensorId(0)],
    );
    let mut residual = embedding;
    let rope = RopeConfig::new(head_width, 10000., 1., 32, RopeLayout::SplitHalf)
        .map_err(|source| RuntimeError::Kernel { node: 0, source })?;
    let config =
        CausalConfig::new(1. / (head_width as f32).sqrt(), 0, 0, 32).map_err(|source| {
            RuntimeError::Kernel {
                node: 0,
                source: source.into(),
            }
        })?;
    let config = if let Some(window) = window {
        config
            .with_sliding_window(window)
            .map_err(|source| RuntimeError::Kernel {
                node: 0,
                source: source.into(),
            })?
    } else {
        config
    };
    for layer in 0..layers {
        let w = 1 + 9 * layer;
        let norm = emit(
            Operator::RmsNormRows { epsilon: 1e-5 },
            &[residual, TensorId(w)],
        );
        let q = emit(Operator::Gemm, &[norm, TensorId(w + 1)]);
        let k = emit(Operator::Gemm, &[norm, TensorId(w + 2)]);
        let v = emit(Operator::Gemm, &[norm, TensorId(w + 3)]);
        let q = emit(Operator::SplitHeads { heads, head_width }, &[q]);
        let k = emit(
            Operator::SplitHeads {
                heads: kv_heads,
                head_width,
            },
            &[k],
        );
        let v = emit(
            Operator::SplitHeads {
                heads: kv_heads,
                head_width,
            },
            &[v],
        );
        let q = emit(
            Operator::Rope {
                config: rope,
                start_position: 0,
            },
            &[q],
        );
        let k = emit(
            Operator::Rope {
                config: rope,
                start_position: 0,
            },
            &[k],
        );
        let attended = emit(Operator::CausalAttention { config }, &[q, k, v]);
        let merged = emit(Operator::MergeHeads, &[attended]);
        let projected = emit(Operator::Gemm, &[merged, TensorId(w + 4)]);
        let attention_residual = emit(Operator::AddRows, &[residual, projected]);
        let norm = emit(
            Operator::RmsNormRows { epsilon: 1e-5 },
            &[attention_residual, TensorId(w + 5)],
        );
        let gate = emit(Operator::Gemm, &[norm, TensorId(w + 6)]);
        let up = emit(Operator::Gemm, &[norm, TensorId(w + 7)]);
        let gated = emit(Operator::SwiGluRows, &[gate, up]);
        let down = emit(Operator::Gemm, &[gated, TensorId(w + 8)]);
        residual = emit(Operator::AddRows, &[attention_residual, down]);
    }
    let normalized = emit(
        Operator::RmsNormRows { epsilon: 1e-5 },
        &[residual, TensorId(1 + layers * 9)],
    );
    let logits = emit(Operator::Gemm, &[normalized, TensorId(2 + layers * 9)]);
    let plan = ExecutionPlan::new_with_tokens(
        &shapes,
        &[ids.len()],
        nodes,
        vec![residual, logits, embedding],
        PlanLimits::default(),
    )?;
    Ok(Fixture {
        plan,
        inputs,
        tokens: vec![TokenInput::from_vec(ids, 128)?],
    })
}
