use crate::{MemoryError, enforce_limit};
use memmap2::{Mmap, MmapOptions};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;

fn file_length(file: &File, limit: u64) -> Result<usize, MemoryError> {
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(MemoryError::NotRegularFile);
    }
    enforce_limit(metadata.len(), limit)?;
    usize::try_from(metadata.len()).map_err(|_| MemoryError::ArithmeticOverflow)
}

/// Owned file bytes: safe even if the source is later changed or deleted.
/// Concurrent changes during the read can still yield inconsistent content.
#[derive(Debug)]
pub struct OwnedFile {
    bytes: Vec<u8>,
}
impl OwnedFile {
    /// Reads from byte zero, with bounded allocation and growth detection.
    pub fn read(file: &mut File, max_bytes: u64) -> Result<Self, MemoryError> {
        let len = file_length(file, max_bytes)?;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(len)
            .map_err(|_| MemoryError::AllocationFailed)?;
        bytes.resize(len, 0);
        file.seek(SeekFrom::Start(0))?;
        file.read_exact(&mut bytes)?;
        let mut extra = [0u8; 1];
        if file.read(&mut extra)? != 0 {
            return Err(MemoryError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "file grew during read",
            )));
        }
        Ok(Self { bytes })
    }
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
    pub fn range(&self, range: Range<usize>) -> Result<&[u8], MemoryError> {
        self.bytes.get(range).ok_or(MemoryError::InvalidRange)
    }
}

/// Read-only file mapping. Construction requires immutable backing storage.
/// Empty files use an empty slice without issuing a zero-length mmap.
#[derive(Debug)]
pub struct MappedFile {
    mapping: Option<Mmap>,
}
impl MappedFile {
    /// Map an entire regular file, optionally requesting OS prefault/read-ahead.
    /// `preload` is a best-effort MAP_POPULATE hint on Linux, not locked RAM.
    ///
    /// # Safety
    /// The caller must ensure the backing file cannot be modified or truncated
    /// by any process, handle or writable mapping from before this call until
    /// this object and all its borrows are dropped. A read-only handle or private
    /// mapping alone does not enforce this. The underlying object must remain
    /// suitable for ordinary read-only memory mapping throughout that lifetime.
    pub unsafe fn map(file: &File, max_bytes: u64, preload: bool) -> Result<Self, MemoryError> {
        let len = file_length(file, max_bytes)?;
        if len == 0 {
            return Ok(Self { mapping: None });
        }
        let mut options = MmapOptions::new();
        options.len(len);
        if preload {
            options.populate();
        }
        // SAFETY: The caller guarantees immutable, nontruncated regular-file
        // backing for the entire map lifetime. Length was checked against file
        // metadata and the resource limit. memmap2 owns/unmaps the mapping and
        // provides valid bounds and page alignment. Only shared byte slices are
        // exposed: no mutable alias, typed alignment assumption or optional CPU
        // feature is involved. Cross-thread reads require the same immutable
        // backing contract, which the caller must maintain until all borrows end.
        let mapping = unsafe { options.map(file)? };
        Ok(Self {
            mapping: Some(mapping),
        })
    }
    pub fn as_bytes(&self) -> &[u8] {
        self.mapping.as_deref().unwrap_or(&[])
    }
    pub fn range(&self, range: Range<usize>) -> Result<&[u8], MemoryError> {
        self.as_bytes().get(range).ok_or(MemoryError::InvalidRange)
    }
}
