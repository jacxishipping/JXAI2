use rci_kernels::registry::KernelRegistry;
use rci_runtime::{CausalConfig, ExecutionPlan, Node, Operator, PlanLimits, TensorId};
use rci_tensor::{OwnedTensor, TensorShape};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let shapes = [[3, 4, 1], [3, 2, 1], [3, 2, 1]]
        .map(|d| TensorShape::new(&d))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let inputs = vec![
        OwnedTensor::from_vec(shapes[0].clone(), vec![0f32; 12], 48)?,
        OwnedTensor::from_vec(shapes[1].clone(), vec![0f32; 6], 24)?,
        OwnedTensor::from_vec(shapes[2].clone(), vec![2f32, 10., 4., 20., 9., 30.], 24)?,
    ];
    let plan = ExecutionPlan::new(
        &shapes,
        vec![Node {
            operator: Operator::CausalAttention {
                config: CausalConfig::new(1., 0, 0, 3)?,
            },
            inputs: vec![TensorId(0), TensorId(1), TensorId(2)],
        }],
        vec![TensorId(3)],
        PlanLimits {
            max_payload_bytes: 168,
            ..PlanLimits::default()
        },
    )?;
    let registry = KernelRegistry::new();
    let mut session = plan.create_session(&registry);
    session.run(inputs)?;
    println!(
        "Synthetic GQA output: {:?}",
        session.output(0).unwrap().as_slice()
    );
    println!(
        "Planned scratch: {} bytes; retained payload: {} bytes",
        plan.memory_plan().workspace_bytes(),
        session.retained_payload_bytes()
    );
    println!("Executed: {}", session.reports()[0].selected.id);
    session.reset();
    assert_eq!(session.retained_payload_bytes(), 0);
    Ok(())
}
