use crate::{DType, Layout, TensorError, TensorMetadata};

mod sealed {
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for i8 {}
    impl Sealed for u8 {}
    impl Sealed for i32 {}
}

/// Supported native scalar types. Sealed to prevent incorrect dtype/size claims.
pub trait TensorElement: sealed::Sealed {
    const DTYPE: DType;
}
impl TensorElement for f32 {
    const DTYPE: DType = DType::F32;
}
impl TensorElement for f64 {
    const DTYPE: DType = DType::F64;
}
impl TensorElement for i8 {
    const DTYPE: DType = DType::I8;
}
impl TensorElement for u8 {
    const DTYPE: DType = DType::U8;
}
impl TensorElement for i32 {
    const DTYPE: DType = DType::I32;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Alignment(usize);

impl Alignment {
    pub fn new(bytes: usize) -> Result<Self, TensorError> {
        if !bytes.is_power_of_two() {
            return Err(TensorError::InvalidAlignment(bytes));
        }
        Ok(Self(bytes))
    }
    pub fn bytes(self) -> usize {
        self.0
    }

    fn of_slice<T>(data: &[T]) -> Self {
        let address = data.as_ptr() as usize;
        Self(1usize.checked_shl(address.trailing_zeros()).unwrap_or(1))
    }
}

fn validate<T: TensorElement>(
    data: &[T],
    metadata: &TensorMetadata,
    required: Alignment,
) -> Result<Alignment, TensorError> {
    if metadata.dtype() != T::DTYPE {
        return Err(TensorError::DTypeMismatch {
            expected: metadata.dtype(),
            actual: T::DTYPE,
        });
    }
    let actual_bytes = data
        .len()
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(TensorError::ArithmeticOverflow)?;
    if actual_bytes < metadata.storage_byte_len() {
        return Err(TensorError::StorageTooSmall {
            required_bytes: metadata.storage_byte_len(),
            actual_bytes,
        });
    }
    let actual = Alignment::of_slice(data);
    if actual.0 < required.0 {
        return Err(TensorError::Misaligned {
            required: required.0,
            actual: actual.0,
        });
    }
    Ok(actual)
}

#[derive(Debug, Clone)]
pub struct TensorView<'a, T: TensorElement> {
    data: &'a [T],
    metadata: TensorMetadata,
    alignment: Alignment,
}

impl<'a, T: TensorElement> TensorView<'a, T> {
    pub fn new(data: &'a [T], metadata: TensorMetadata) -> Result<Self, TensorError> {
        Self::with_alignment(data, metadata, Alignment(std::mem::align_of::<T>()))
    }
    /// Additional alignment is checked against the actual starting address.
    pub fn with_alignment(
        data: &'a [T],
        metadata: TensorMetadata,
        required: Alignment,
    ) -> Result<Self, TensorError> {
        let alignment = validate(data, &metadata, required)?;
        Ok(Self {
            data,
            metadata,
            alignment,
        })
    }
    pub fn metadata(&self) -> &TensorMetadata {
        &self.metadata
    }
    pub fn alignment(&self) -> Alignment {
        self.alignment
    }
    pub fn get(&self, indices: &[usize]) -> Option<&'a T> {
        self.data.get(self.metadata.element_offset(indices)?)
    }
    /// Only logical contiguous elements; excludes unused trailing storage.
    pub fn as_contiguous_slice(&self) -> Option<&'a [T]> {
        (self.metadata.layout() == Layout::Contiguous)
            .then(|| &self.data[..self.metadata.shape().elements()])
    }
}

/// Exclusively borrowed storage with conservatively validated nonoverlap.
/// Broadcast axes with more than one element cannot be mutable views.
#[derive(Debug)]
pub struct TensorViewMut<'a, T: TensorElement> {
    data: &'a mut [T],
    metadata: TensorMetadata,
    alignment: Alignment,
}

impl<'a, T: TensorElement> TensorViewMut<'a, T> {
    pub fn new(data: &'a mut [T], metadata: TensorMetadata) -> Result<Self, TensorError> {
        Self::with_alignment(data, metadata, Alignment(std::mem::align_of::<T>()))
    }
    pub fn with_alignment(
        data: &'a mut [T],
        metadata: TensorMetadata,
        required: Alignment,
    ) -> Result<Self, TensorError> {
        let alignment = validate(data, &metadata, required)?;
        if !metadata.supports_mutable_view() {
            return Err(TensorError::UnsupportedMutableLayout);
        }
        Ok(Self {
            data,
            metadata,
            alignment,
        })
    }
    pub fn metadata(&self) -> &TensorMetadata {
        &self.metadata
    }
    pub fn alignment(&self) -> Alignment {
        self.alignment
    }
    pub fn get(&self, indices: &[usize]) -> Option<&T> {
        self.data.get(self.metadata.element_offset(indices)?)
    }
    pub fn get_mut(&mut self, indices: &[usize]) -> Option<&mut T> {
        self.data.get_mut(self.metadata.element_offset(indices)?)
    }
    pub fn as_contiguous_slice_mut(&mut self) -> Option<&mut [T]> {
        if self.metadata.layout() != Layout::Contiguous {
            return None;
        }
        Some(&mut self.data[..self.metadata.shape().elements()])
    }
    /// Borrow a read-only view for no longer than the current borrow.
    pub fn as_view(&self) -> TensorView<'_, T> {
        TensorView {
            data: self.data,
            metadata: self.metadata.clone(),
            alignment: self.alignment,
        }
    }
}
