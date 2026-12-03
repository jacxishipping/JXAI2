//! Emit compiled kernels, detected capabilities and an executed dot-product report.
use rci_kernels::registry::{KernelRegistry, Request};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView};
use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let registry = KernelRegistry::new();
    let metadata = TensorMetadata::contiguous(DType::F32, TensorShape::new(&[3])?)?;
    let a = TensorView::new(&[1., 2., 3.], metadata)?;
    let result = registry.run(Request::Dot { a: &a, b: &a })?;
    let report = serde_json::json!({
        "hardware":registry.hardware_info(),
        "compiled_kernels":registry.descriptors().collect::<Vec<_>>(),
        "execution":result.report,
        "scalar_value":result.scalar_value,
    });
    let mut out = std::io::stdout().lock();
    serde_json::to_writer_pretty(&mut out, &report)?;
    writeln!(out)?;
    Ok(())
}
