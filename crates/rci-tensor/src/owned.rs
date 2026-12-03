use crate::{TensorElement, TensorError, TensorMetadata, TensorShape, TensorView, TensorViewMut};

/// Contiguous owning native scalar storage. The payload budget counts retained
/// Vec capacity; metadata and allocator overhead are excluded. Alignment is the
/// native element alignment, with any stronger alignment observed by views.
///
/// ```compile_fail
/// use rci_tensor::{OwnedTensor, TensorShape};
/// let mut tensor = OwnedTensor::filled(TensorShape::new(&[1]).unwrap(), 0f32, 4).unwrap();
/// let view = tensor.view();
/// tensor.as_mut_slice()[0] = 1.; // immutable view is still borrowed
/// assert_eq!(view.get(&[0]), Some(&0.));
/// ```
#[derive(Debug)]
pub struct OwnedTensor<T: TensorElement> {
    data: Vec<T>,
    metadata: TensorMetadata,
    allocation_bytes: u64,
}
impl<T: TensorElement> OwnedTensor<T> {
    pub fn from_vec(shape: TensorShape, data: Vec<T>, max_bytes: u64) -> Result<Self, TensorError> {
        if data.len() != shape.elements() {
            return Err(TensorError::ElementCountMismatch {
                expected: shape.elements(),
                actual: data.len(),
            });
        }
        let metadata = TensorMetadata::contiguous(T::DTYPE, shape)?;
        let allocation_bytes = u64::try_from(
            data.capacity()
                .checked_mul(std::mem::size_of::<T>())
                .ok_or(TensorError::ArithmeticOverflow)?,
        )
        .map_err(|_| TensorError::ArithmeticOverflow)?;
        check_limit(allocation_bytes, max_bytes)?;
        Ok(Self {
            data,
            metadata,
            allocation_bytes,
        })
    }
    pub fn filled(shape: TensorShape, value: T, max_bytes: u64) -> Result<Self, TensorError>
    where
        T: Clone,
    {
        let metadata = TensorMetadata::contiguous(T::DTYPE, shape)?;
        check_limit(
            u64::try_from(metadata.logical_byte_len())
                .map_err(|_| TensorError::ArithmeticOverflow)?,
            max_bytes,
        )?;
        let mut data = Vec::new();
        data.try_reserve_exact(metadata.shape().elements())
            .map_err(|_| TensorError::AllocationFailed)?;
        let capacity_bytes = u64::try_from(
            data.capacity()
                .checked_mul(std::mem::size_of::<T>())
                .ok_or(TensorError::ArithmeticOverflow)?,
        )
        .map_err(|_| TensorError::ArithmeticOverflow)?;
        check_limit(capacity_bytes, max_bytes)?;
        data.resize(metadata.shape().elements(), value);
        Ok(Self {
            data,
            metadata,
            allocation_bytes: capacity_bytes,
        })
    }
    pub fn metadata(&self) -> &TensorMetadata {
        &self.metadata
    }
    pub fn allocation_bytes(&self) -> u64 {
        self.allocation_bytes
    }
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }
    /// Element writes cannot change the validated shape or storage length.
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data
    }
    pub fn view(&self) -> TensorView<'_, T> {
        TensorView::new(&self.data, self.metadata.clone()).expect("owning tensor invariants")
    }
    pub fn view_mut(&mut self) -> TensorViewMut<'_, T> {
        TensorViewMut::new(&mut self.data, self.metadata.clone()).expect("owning tensor invariants")
    }
}
fn check_limit(required: u64, limit: u64) -> Result<(), TensorError> {
    if required > limit {
        return Err(TensorError::AllocationLimit { required, limit });
    }
    Ok(())
}
