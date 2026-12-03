#![deny(unsafe_code)]

use rci_memory::{
    AlignedWorkspace, Arena, MappedFile, MemoryError, MemoryEstimate, MemoryMetrics, MemoryPlan,
    OwnedFile,
};
use std::io::{Seek, SeekFrom, Write};

#[test]
#[allow(unsafe_code)]
fn mappings_match_file_bytes_with_and_without_preload() {
    let data: Vec<u8> = (0..20_000).map(|i| (i % 251) as u8).collect();
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&data).unwrap();
    for preload in [false, true] {
        // SAFETY: This test owns the only file handle and performs no writes or
        // truncation from construction through mapping drop. Data is initialized,
        // bounds are checked by the wrapper, only shared byte reads occur, and
        // no typed alignment, CPU feature or cross-thread mutation is involved.
        let mapped = unsafe { MappedFile::map(&file, data.len() as u64, preload) }.unwrap();
        assert_eq!(mapped.as_bytes(), data);
        assert_eq!(mapped.range(17..4123).unwrap(), &data[17..4123]);
        assert!(matches!(
            mapped.range(0..data.len() + 1),
            Err(MemoryError::InvalidRange)
        ));
        let reversed = std::ops::Range { start: 10, end: 9 };
        assert!(matches!(
            mapped.range(reversed),
            Err(MemoryError::InvalidRange)
        ));
    }
    // SAFETY: No backing-file mutations occur until this mapping has dropped;
    // this test owns its sole file handle. Other invariants match the case above.
    let limited = unsafe { MappedFile::map(&file, 1, false) };
    assert!(matches!(limited, Err(MemoryError::LimitExceeded { .. })));
}

#[test]
#[allow(unsafe_code)]
fn empty_mapping_is_valid_and_survives_handle_close() {
    let file = tempfile::tempfile().unwrap();
    // SAFETY: Sole private file handle, no mutation throughout object lifetime;
    // the empty case exposes no dereferenceable storage and no optional ISA.
    let empty = unsafe { MappedFile::map(&file, 0, true) }.unwrap();
    drop(file);
    assert!(empty.as_bytes().is_empty());
    assert_eq!(empty.range(0..0).unwrap(), &[]);
    assert!(empty.range(0..1).is_err());
}

#[test]
#[allow(unsafe_code)]
fn nonempty_mapping_owns_its_lifetime_independently_of_handle() {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"model bytes").unwrap();
    // SAFETY: The private file has no other handles or mappings; no writes or
    // truncation occur while mapped. Closing the file does not invalidate mmap.
    // Bounds/alignment are handled by memmap2; no mutable alias, ISA or threads.
    let mapped = unsafe { MappedFile::map(&file, 100, false) }.unwrap();
    drop(file);
    assert_eq!(mapped.as_bytes(), b"model bytes");
}

#[test]
fn owned_reads_are_bounded_start_at_zero_and_detach_from_source() {
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(b"abcdef").unwrap();
    file.seek(SeekFrom::Start(3)).unwrap();
    let owned = OwnedFile::read(&mut file, 6).unwrap();
    assert_eq!(owned.as_bytes(), b"abcdef");
    assert_eq!(owned.range(2..5).unwrap(), b"cde");
    assert!(owned.range(0..7).is_err());
    assert!(matches!(
        OwnedFile::read(&mut file, 5),
        Err(MemoryError::LimitExceeded {
            required: 6,
            limit: 5
        })
    ));
    file.set_len(0).unwrap();
    file.write_all(b"changed").unwrap();
    assert_eq!(owned.as_bytes(), b"abcdef");
    let mut empty = tempfile::tempfile().unwrap();
    assert!(
        OwnedFile::read(&mut empty, 0)
            .unwrap()
            .as_bytes()
            .is_empty()
    );
}

#[test]
fn non_regular_files_are_rejected() {
    #[cfg(target_os = "linux")]
    {
        let mut file = std::fs::File::open("/dev/null").unwrap();
        assert!(matches!(
            OwnedFile::read(&mut file, 1024),
            Err(MemoryError::NotRegularFile)
        ));
    }
}

#[test]
fn workspaces_are_zeroed_aligned_and_preserve_contents_on_move() {
    for alignment in [1, 2, 4, 16, 64, 4096] {
        for bytes in [0, 1, 63, 65, 8193] {
            let mut workspace = AlignedWorkspace::new(bytes, alignment, 20_000).unwrap();
            assert_eq!((workspace.as_bytes().as_ptr() as usize) % alignment, 0);
            assert_eq!(workspace.len(), bytes);
            assert_eq!(workspace.is_empty(), bytes == 0);
            assert_eq!(workspace.alignment(), alignment);
            assert_eq!(workspace.backing_bytes(), bytes + alignment - 1);
            assert!(workspace.as_bytes().iter().all(|&b| b == 0));
            workspace.as_bytes_mut().fill(7);
            let moved = workspace;
            assert!(moved.as_bytes().iter().all(|&b| b == 7));
            assert_eq!((moved.as_bytes().as_ptr() as usize) % alignment, 0);
        }
    }
}

#[test]
fn workspace_limits_include_padding_and_invalid_sizes_fail() {
    assert!(AlignedWorkspace::new(64, 64, 127).is_ok());
    assert!(matches!(
        AlignedWorkspace::new(64, 64, 126),
        Err(MemoryError::LimitExceeded {
            required: 127,
            limit: 126
        })
    ));
    for alignment in [0, 3, 12, usize::MAX] {
        assert!(matches!(
            AlignedWorkspace::new(0, alignment, 1024),
            Err(MemoryError::InvalidAlignment(_))
        ));
    }
    assert!(matches!(
        AlignedWorkspace::new(usize::MAX, 64, u64::MAX),
        Err(MemoryError::ArithmeticOverflow)
    ));
    // This passes the byte budget but cannot be represented as a Rust allocation.
    assert!(matches!(
        AlignedWorkspace::new(usize::MAX, 1, u64::MAX),
        Err(MemoryError::AllocationFailed)
    ));
}

#[test]
fn arena_returns_disjoint_live_allocations_and_preserves_failure_state() {
    let mut workspace = AlignedWorkspace::new(512, 64, 575).unwrap();
    {
        let mut arena = workspace.arena();
        let first = arena.allocate(3, 1).unwrap();
        let second = arena.allocate(17, 64).unwrap();
        let third = arena.allocate(9, 16).unwrap();
        assert_eq!((second.as_ptr() as usize) % 64, 0);
        assert_eq!((third.as_ptr() as usize) % 16, 0);
        first.fill(1);
        second.fill(2);
        third.fill(3);
        assert_eq!(first, &[1; 3]);
        assert_eq!(second, &[2; 17]);
        assert_eq!(third, &[3; 9]);
        let used = arena.used_bytes();
        assert_eq!(used, 105);
        assert_eq!(used + arena.remaining_bytes(), 512);
        assert!(arena.allocate(513, 1).is_err());
        assert_eq!(arena.used_bytes(), used);
        assert!(arena.allocate(1, 3).is_err());
        assert_eq!(arena.used_bytes(), used);
        let rest = arena.allocate(arena.remaining_bytes(), 1).unwrap();
        rest.fill(4);
        assert_eq!(arena.remaining_bytes(), 0);
        assert!(arena.allocate(1, 1).is_err());
    }
    assert_eq!(&workspace.as_bytes()[..3], &[1; 3]);
    // Reusing the workspace requires all earlier slices to be out of scope.
    let mut fresh = workspace.arena();
    assert_eq!(fresh.used_bytes(), 0);
    fresh.allocate(512, 1).unwrap().fill(0);
}

#[test]
fn arena_aligns_arbitrary_subslices_and_handles_empty_allocations() {
    let mut bytes = [0u8; 128];
    let mut arena = Arena::new(&mut bytes[1..]);
    let allocation = arena.allocate(8, 16).unwrap();
    assert_eq!(allocation.as_ptr() as usize % 16, 0);
    let used = arena.used_bytes();
    assert!((8..24).contains(&used));
    assert!(arena.allocate(0, 1).unwrap().is_empty());
    assert_eq!(arena.used_bytes(), used);
    assert!(arena.allocate(usize::MAX, 64).is_err());
    assert_eq!(arena.used_bytes(), used);
    let mut empty = Arena::new(&mut []);
    assert!(empty.allocate(0, 1).unwrap().is_empty());
    assert!(empty.allocate(1, 1).is_err());
}

#[test]
fn estimates_round_margins_up_and_respect_both_budgets() {
    let estimate = MemoryEstimate::new(
        MemoryPlan {
            weights: 100,
            workspace: 20,
            kv_cache: 30,
            activations: 40,
            overhead: 11,
        },
        1000,
    )
    .unwrap();
    assert_eq!(estimate.base_bytes(), 201);
    assert_eq!(estimate.safety_margin_bytes(), 21);
    assert_eq!(estimate.required_bytes(), 222);
    assert_eq!(
        estimate.admit(Some(300), Some(222)).unwrap().budget_bytes,
        222
    );
    assert!(estimate.admit(Some(221), Some(1000)).is_err());
    assert!(estimate.admit(Some(1000), Some(221)).is_err());
    assert!(estimate.admit(Some(222), None).is_ok());
    assert!(estimate.admit(None, Some(222)).is_ok());
    assert!(matches!(
        estimate.admit(None, None),
        Err(MemoryError::UnknownBudget)
    ));
    assert!(matches!(
        estimate.admit(None, Some(0)),
        Err(MemoryError::LimitExceeded { .. })
    ));
}

#[test]
fn estimates_reject_overflow_and_invalid_margins() {
    assert!(matches!(
        MemoryEstimate::new(MemoryPlan::default(), 10001),
        Err(MemoryError::InvalidSafetyMargin)
    ));
    assert!(matches!(
        MemoryEstimate::new(
            MemoryPlan {
                weights: u64::MAX,
                workspace: 1,
                ..MemoryPlan::default()
            },
            0
        ),
        Err(MemoryError::ArithmeticOverflow)
    ));
    assert!(matches!(
        MemoryEstimate::new(
            MemoryPlan {
                weights: u64::MAX,
                ..MemoryPlan::default()
            },
            1
        ),
        Err(MemoryError::ArithmeticOverflow)
    ));
    let zero = MemoryEstimate::new(MemoryPlan::default(), 10_000).unwrap();
    assert_eq!(zero.required_bytes(), 0);
    assert!(zero.admit(Some(0), None).is_ok());
    let largest = MemoryEstimate::new(
        MemoryPlan {
            weights: u64::MAX,
            ..MemoryPlan::default()
        },
        0,
    )
    .unwrap();
    assert_eq!(largest.required_bytes(), u64::MAX);
    let doubled = MemoryEstimate::new(
        MemoryPlan {
            weights: 123,
            ..MemoryPlan::default()
        },
        10_000,
    )
    .unwrap();
    assert_eq!(doubled.required_bytes(), 246);
}

#[test]
fn metrics_capture_is_best_effort() {
    let metrics = MemoryMetrics::capture();
    #[cfg(target_os = "linux")]
    {
        // Procfs may be restricted; do not fabricate a measurement when missing.
        if let Some(resident) = metrics.resident_bytes {
            assert!(resident > 0);
        }
    }
    let _ = metrics;
}
