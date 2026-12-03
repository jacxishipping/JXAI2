//! Deterministic synthetic fixture, not a model architecture implementation.
use rci_runtime::{ExecutionPlan, Node, Operator, PlanLimits, RuntimeError, TensorId};
use rci_tensor::{OwnedTensor, TensorShape};

pub struct Fixture {
    pub plan: ExecutionPlan,
    pub inputs: Vec<OwnedTensor<f32>>,
}
/// Two shared projection matrices, a down projection and normalization weight.
/// Each layer computes norm -> two projections -> product -> down -> residual.
/// Multiplicative gating deliberately has no SiLU/activation or attention.
pub fn fixture(width: usize, hidden: usize, layers: usize) -> Result<Fixture, RuntimeError> {
    let dims = [
        &[width][..],
        &[width],
        &[hidden, width],
        &[hidden, width],
        &[width, hidden],
    ];
    let shapes: Vec<_> = dims
        .iter()
        .map(|d| TensorShape::new(d))
        .collect::<Result<_, _>>()?;
    let mut inputs = Vec::new();
    for (id, shape) in shapes.iter().enumerate() {
        let data = (0..shape.elements())
            .map(|i| {
                if id == 1 {
                    1. + (i % 3) as f32 / 16.
                } else {
                    (((i * 7 + id * 3) % 17) as f32 - 8.) / 32.
                }
            })
            .collect();
        inputs.push(OwnedTensor::from_vec(shape.clone(), data, 1024 * 1024)?);
    }
    let mut nodes = Vec::new();
    let mut residual = TensorId(0);
    for _ in 0..layers {
        let norm = TensorId(inputs.len() + nodes.len());
        nodes.push(Node {
            operator: Operator::RmsNorm { epsilon: 1e-5 },
            inputs: vec![residual, TensorId(1)],
        });
        let gate = TensorId(inputs.len() + nodes.len());
        nodes.push(Node {
            operator: Operator::Gemv,
            inputs: vec![TensorId(2), norm],
        });
        let up = TensorId(inputs.len() + nodes.len());
        nodes.push(Node {
            operator: Operator::Gemv,
            inputs: vec![TensorId(3), norm],
        });
        let product = TensorId(inputs.len() + nodes.len());
        nodes.push(Node {
            operator: Operator::Multiply,
            inputs: vec![gate, up],
        });
        let down = TensorId(inputs.len() + nodes.len());
        nodes.push(Node {
            operator: Operator::Gemv,
            inputs: vec![TensorId(4), product],
        });
        let next = TensorId(inputs.len() + nodes.len());
        nodes.push(Node {
            operator: Operator::Add,
            inputs: vec![residual, down],
        });
        residual = next;
    }
    let energy = TensorId(inputs.len() + nodes.len());
    nodes.push(Node {
        operator: Operator::Dot,
        inputs: vec![residual, residual],
    });
    let plan = ExecutionPlan::new(
        &shapes,
        nodes,
        vec![TensorId(0), residual, energy],
        PlanLimits::default(),
    )?;
    Ok(Fixture { plan, inputs })
}
