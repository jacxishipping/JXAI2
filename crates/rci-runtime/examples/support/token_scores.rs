//! Synthetic token scoring through embedding, projection, activations and softmax.
//! This fixture has no transformer attention or checkpoint compatibility.
use rci_runtime::{
    ExecutionPlan, Node, Operator, PlanLimits, RuntimeError, TensorId, TokenInput, TokenInputId,
};
use rci_tensor::{OwnedTensor, TensorShape};

pub struct Fixture {
    pub plan: ExecutionPlan,
    pub inputs: Vec<OwnedTensor<f32>>,
    pub tokens: Vec<TokenInput>,
}
pub fn fixture(width: usize, ids: Vec<u32>) -> Result<Fixture, RuntimeError> {
    let shapes = [
        TensorShape::new(&[5, width])?,
        TensorShape::new(&[width])?,
        TensorShape::new(&[width])?,
    ];
    let mut inputs = Vec::new();
    for (id, shape) in shapes.iter().enumerate() {
        let values = (0..shape.elements())
            .map(|i| ((i * 7 + id * 3) % 19) as f32 / 8. - 1.)
            .collect();
        inputs.push(OwnedTensor::from_vec(shape.clone(), values, 1024 * 1024)?);
    }
    let node = |operator, inputs: &[usize]| Node {
        operator,
        inputs: inputs.iter().map(|&id| TensorId(id)).collect(),
    };
    let plan = ExecutionPlan::new_with_tokens(
        &shapes,
        &[ids.len()],
        vec![
            node(
                Operator::Embedding {
                    tokens: TokenInputId(0),
                },
                &[0],
            ),
            node(Operator::Gemv, &[3, 1]),
            node(Operator::Gemv, &[3, 2]),
            node(Operator::Silu, &[4]),
            node(Operator::SwiGlu, &[4, 5]),
            node(Operator::Softmax, &[7]),
        ],
        vec![
            TensorId(3),
            TensorId(6),
            TensorId(7),
            TensorId(8),
            TensorId(8),
        ],
        PlanLimits::default(),
    )?;
    Ok(Fixture {
        plan,
        inputs,
        tokens: vec![TokenInput::from_vec(ids, 1024 * 1024)?],
    })
}
