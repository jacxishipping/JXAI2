use rci_tensor::{OwnedTensor, TensorError, TensorShape};
fn shape(d: &[usize]) -> TensorShape {
    TensorShape::new(d).unwrap()
}

#[test]
fn owning_views_preserve_shape_and_observe_mutation() {
    let mut tensor = OwnedTensor::from_vec(shape(&[2, 2]), vec![1f32, 2., 3., 4.], 16).unwrap();
    assert_eq!(tensor.allocation_bytes(), 16);
    *tensor.view_mut().get_mut(&[1, 0]).unwrap() = 9.;
    assert_eq!(tensor.view().get(&[1, 0]), Some(&9.));
    tensor.as_mut_slice()[0] = 5.;
    assert_eq!(tensor.metadata().shape().dimensions(), &[2, 2]);
    assert_eq!(tensor.as_slice(), &[5., 2., 9., 4.]);
}
#[test]
fn exact_length_and_retained_capacity_are_checked() {
    assert!(matches!(
        OwnedTensor::from_vec(shape(&[2]), vec![1f32], 100),
        Err(TensorError::ElementCountMismatch {
            expected: 2,
            actual: 1
        })
    ));
    assert!(OwnedTensor::from_vec(shape(&[1]), vec![1f32, 2.], 100).is_err());
    let mut padded = Vec::with_capacity(64);
    padded.push(1f32);
    assert!(matches!(
        OwnedTensor::from_vec(shape(&[1]), padded, 4),
        Err(TensorError::AllocationLimit { .. })
    ));
    assert!(matches!(
        OwnedTensor::<f32>::filled(shape(&[2]), 0., 7),
        Err(TensorError::AllocationLimit { .. })
    ));
}
#[test]
fn scalar_empty_and_native_element_types_are_supported() {
    let scalar = OwnedTensor::filled(shape(&[]), 7f64, 8).unwrap();
    assert_eq!(scalar.view().get(&[]), Some(&7.));
    let empty = OwnedTensor::filled(shape(&[usize::MAX, 0]), 1i32, 0).unwrap();
    assert!(empty.as_slice().is_empty());
    assert_eq!(empty.allocation_bytes(), 0);
    let bytes = OwnedTensor::from_vec(shape(&[2]), vec![-1i8, 2], 2).unwrap();
    assert_eq!(bytes.view().get(&[0]), Some(&-1));
}
#[test]
fn byte_overflow_fails_before_payload_allocation() {
    assert!(matches!(
        OwnedTensor::<f32>::filled(shape(&[usize::MAX]), 0., u64::MAX),
        Err(TensorError::ArithmeticOverflow)
    ));
}
