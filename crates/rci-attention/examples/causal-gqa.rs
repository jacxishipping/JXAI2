use rci_attention::{CausalConfig, causal};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
fn meta(dims: &[usize]) -> Result<TensorMetadata, rci_tensor::TensorError> {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(dims)?)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let q = TensorView::new(&[0.; 12], meta(&[3, 4, 1])?)?;
    let k = TensorView::new(&[0.; 6], meta(&[3, 2, 1])?)?;
    let v = TensorView::new(&[2., 10., 4., 20., 9., 30.], meta(&[3, 2, 1])?)?;
    let config = CausalConfig::new(1., 0, 0, 3)?;
    let mut data = [0.; 12];
    let metadata = meta(&[3, 4, 1])?;
    let required = config.workspace_elements(
        q.metadata().shape(),
        k.metadata().shape(),
        v.metadata().shape(),
        metadata.shape(),
    )?;
    let mut scratch = vec![0.; required];
    causal(
        &q,
        &k,
        &v,
        config,
        &mut scratch,
        &mut TensorViewMut::new(&mut data, metadata)?,
    )?;
    println!("Synthetic causal GQA output: {data:?}");
    println!(
        "Caller scratch: {} bytes",
        required * std::mem::size_of::<f64>()
    );
    Ok(())
}
