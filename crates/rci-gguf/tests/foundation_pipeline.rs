//! Cross-crate foundation fixture; this is not an architecture/model loader.
#![deny(unsafe_code)]

use rci_gguf::{GgufInfo, ParseLimits, TensorInfo, TensorType};
use rci_kernels::registry::{KernelRegistry, Request};
use rci_memory::OwnedFile;
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
use std::io::{Cursor, Write};

fn string(bytes: &mut Vec<u8>, value: &str) {
    bytes.extend((value.len() as u64).to_le_bytes());
    bytes.extend(value.as_bytes());
}
fn fixture() -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(2u64.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    for (name, dims, offset) in [("a", vec![3u64, 2], 0u64), ("x", vec![3], 32)] {
        string(&mut bytes, name);
        bytes.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            bytes.extend(d.to_le_bytes());
        }
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
    }
    bytes.resize(bytes.len().div_ceil(32) * 32, 0);
    let start = bytes.len();
    for n in [1f32, 2., 3., 4., 5., 6.] {
        bytes.extend(n.to_le_bytes());
    }
    bytes.resize(start + 32, 0);
    for n in [1f32, 2., 3.] {
        bytes.extend(n.to_le_bytes());
    }
    bytes
}
fn decode(storage: &OwnedFile, tensor: &TensorInfo) -> Vec<f32> {
    assert_eq!(tensor.tensor_type, TensorType::F32);
    let start = usize::try_from(tensor.file_offset).unwrap();
    let end = usize::try_from(tensor.file_offset.checked_add(tensor.byte_len).unwrap()).unwrap();
    storage
        .range(start..end)
        .unwrap()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn metadata(dims: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(dims).unwrap()).unwrap()
}

#[test]
fn owned_gguf_ranges_become_validated_views_and_execute_gemv() {
    let bytes = fixture();
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&bytes).unwrap();
    assert!(OwnedFile::read(&mut file, bytes.len() as u64 - 1).is_err());
    let storage = OwnedFile::read(&mut file, bytes.len() as u64).unwrap();
    // The consumed directory and payload come from the same owned snapshot.
    let info = GgufInfo::read(
        &mut Cursor::new(storage.as_bytes()),
        &ParseLimits::default(),
    )
    .unwrap();
    let a = decode(&storage, &info.tensors[0]);
    let x = decode(&storage, &info.tensors[1]);
    // GGUF dimensions are fastest first; contiguous Rust views are slowest first.
    let dims: Vec<usize> = info.tensors[0]
        .dimensions
        .iter()
        .rev()
        .map(|&n| usize::try_from(n).unwrap())
        .collect();
    assert!(TensorView::new(&a[..5], metadata(&dims)).is_err());
    let a = TensorView::new(&a, metadata(&dims)).unwrap();
    let x = TensorView::new(&x, metadata(&[3])).unwrap();
    let mut result = [f32::NAN; 2];
    let report = KernelRegistry::scalar()
        .run(Request::Gemv {
            a: &a,
            x: &x,
            out: &mut TensorViewMut::new(&mut result, metadata(&[2])).unwrap(),
        })
        .unwrap();
    assert_eq!(result, [14., 32.]);
    assert_eq!(report.report.selected.id, "scalar.f32.gemv");
    assert!(
        GgufInfo::read(
            &mut Cursor::new(&bytes[..bytes.len() - 1]),
            &ParseLimits::default()
        )
        .is_err()
    );
}
