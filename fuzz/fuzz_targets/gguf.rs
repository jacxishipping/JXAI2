#![no_main]
#![deny(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use rci_gguf::{GgufInfo, ParseLimits};
use std::io::{Cursor, Read, Seek, SeekFrom};

// A successful parse must remain directory-only even with a reader that fails
// any payload access. Seek still exposes the real file length.
struct DirectoryOnly<'a> {
    cursor: Cursor<&'a [u8]>,
    end: u64,
}
impl Read for DirectoryOnly<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let available = self.end.saturating_sub(self.cursor.position());
        assert!(buf.len() as u64 <= available, "parser read tensor payload");
        self.cursor.read(buf)
    }
}
impl Seek for DirectoryOnly<'_> {
    fn seek(&mut self, position: SeekFrom) -> std::io::Result<u64> {
        self.cursor.seek(position)
    }
}

fuzz_target!(|data: &[u8]| {
    // Match the documented campaign cap even when the harness is invoked with
    // an accidental larger -max_len. This is directory fuzzing, not weights.
    if data.len() > 65_536 {
        return;
    }
    let tight = ParseLimits {
        max_metadata_entries: 64,
        max_tensors: 64,
        max_string_bytes: 4096,
        max_total_string_bytes: 16_384,
        max_values: 2048,
        max_array_elements: 1024,
        max_array_depth: 8,
        max_directory_bytes: 65_536,
    };
    for limits in [&tight, &ParseLimits::default()] {
        let Ok(info) = GgufInfo::read(&mut Cursor::new(data), limits) else {
            continue;
        };
        assert!(matches!(info.version, 2 | 3));
        assert_eq!(info.file_len, data.len() as u64);
        assert!(info.alignment > 0 && info.alignment % 8 == 0);
        // Metadata-only files may end before the aligned payload origin.
        assert!(info.tensors.is_empty() || info.data_offset <= info.file_len);
        assert_eq!(info.data_offset % u64::from(info.alignment), 0);
        assert!(info.metadata.len() as u64 <= limits.max_metadata_entries);
        assert!(info.tensors.len() as u64 <= limits.max_tensors);
        let mut ranges = Vec::new();
        for tensor in &info.tensors {
            assert!((1..=4).contains(&tensor.dimensions.len()));
            assert!(tensor.dimensions.iter().all(|&n| n > 0));
            assert_eq!(tensor.relative_offset % u64::from(info.alignment), 0);
            assert_eq!(
                info.data_offset.checked_add(tensor.relative_offset),
                Some(tensor.file_offset)
            );
            assert!(tensor.file_offset >= info.data_offset);
            let end = tensor.file_offset.checked_add(tensor.byte_len).unwrap();
            assert!(end <= info.file_len);
            let elements = tensor
                .dimensions
                .iter()
                .try_fold(1u64, |p, &n| p.checked_mul(n))
                .unwrap();
            let dtype = tensor.tensor_type;
            assert_eq!(tensor.dimensions[0] % dtype.block_elements(), 0);
            assert_eq!(
                elements
                    .checked_div(dtype.block_elements())
                    .unwrap()
                    .checked_mul(dtype.block_bytes()),
                Some(tensor.byte_len)
            );
            ranges.push((tensor.file_offset, end));
        }
        ranges.sort_unstable();
        assert!(ranges.windows(2).all(|r| r[0].1 <= r[1].0));
        let second = GgufInfo::read(
            &mut DirectoryOnly {
                cursor: Cursor::new(data),
                end: info.data_offset,
            },
            limits,
        )
        .expect("directory-only reparse must succeed");
        assert_eq!(second.tensors.len(), info.tensors.len());
        assert_eq!(second.metadata, info.metadata);
    }
});
