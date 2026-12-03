use rci_kernels::registry::KernelRegistry;
use rci_runtime::{ExecutionPlan, Node, Operator, PlanLimits, TensorId};
use rci_tensor::{OwnedTensor, TensorShape};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let matrix_shape = TensorShape::new(&[2, 2])?;
    let vector_shape = TensorShape::new(&[2])?;
    let plan = ExecutionPlan::new(
        &[matrix_shape.clone(), vector_shape.clone()],
        vec![
            Node {
                operator: Operator::Gemv,
                inputs: vec![TensorId(0), TensorId(1)],
            },
            Node {
                operator: Operator::Scale { factor: 2. },
                inputs: vec![TensorId(1)],
            },
            Node {
                operator: Operator::Add,
                inputs: vec![TensorId(2), TensorId(3)],
            },
            Node {
                operator: Operator::Dot,
                inputs: vec![TensorId(4), TensorId(4)],
            },
        ],
        vec![TensorId(4), TensorId(5)],
        PlanLimits::default(),
    )?;
    let inputs = [
        OwnedTensor::from_vec(matrix_shape, vec![1f32, 2., 3., 4.], 16)?,
        OwnedTensor::from_vec(vector_shape, vec![2f32, 1.], 8)?,
    ];
    let result = plan.execute(&inputs, &KernelRegistry::new())?;
    println!("residual: {:?}", result.output(0).unwrap().as_slice());
    println!("squared norm: {:?}", result.output(1).unwrap().as_slice());
    println!(
        "retained payload bytes: {}",
        result.retained_payload_bytes()
    );
    for (node, report) in result.reports().iter().enumerate() {
        println!("node {node}: {}", report.selected.id);
    }
    Ok(())
}
