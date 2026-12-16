use super::*;
use crate::runtime::{PartitionBinding, SlabSpec};

fn slab(owned: Vec<(u64, u64)>, row_bytes: u64) -> Logical<u64> {
    let len_bytes = owned.last().unwrap().1;
    let mut residency = residency::Residency::new(owned.clone());
    residency.host_written(0, len_bytes).unwrap();
    Logical {
        handles: (0..owned.len() as u64).map(Some).collect::<Vec<_>>().into(),
        len_bytes,
        layout: Layout::Slab(SlabSpec {
            row_bytes,
            align_rows: 1,
            halo_bytes: 0,
        }),
        owned,
        residency,
    }
}

#[test]
fn slab_origins_patch_wide_workgroup_shares_without_allocating_logical_bytes() {
    const ROW: u64 = (1 << 31) + 1;
    let layout = Layout::Slab(SlabSpec {
        row_bytes: ROW,
        align_rows: 1,
        halo_bytes: 0,
    });
    let placement = SpanningRuntime::place(4 * ROW, &layout, 4).unwrap();
    // Each share fits its one-row budget; a full replica does not.
    assert!(placement.extent.iter().all(|&(lo, hi)| hi - lo == ROW));
    let buffers = BTreeMap::from([(7, slab(placement.owned, ROW))]);
    let planner = Preflight {
        children: 4,
        memory: SpanMemory::Private,
        class: DeviceClass::Cpu,
        planner_job: crate::cluster_plan::JobId::new([0; 16]),
        buffers: &buffers,
    };
    let args = [
        Arg::Buffer {
            id: 7,
            offset_bytes: 0,
            span_bytes: 4 * ROW,
        },
        Arg::Bytes(&[0; 24]),
    ];
    let range = InlineWord {
        argument: 1,
        offset_bytes: 0,
    };
    let origin = InlineWord {
        argument: 1,
        offset_bytes: 8,
    };
    let binding = SlabBinding {
        argument: 0,
        origin_argument: origin,
        element_bytes: 1,
        local_stride: (1 << 32) + 9,
        read_window: Some(SlabReadWindow::LocalHalo {
            bytes_per_unit: ROW,
            before_bytes: 0,
            after_bytes: 0,
            align_units: 1,
        }),
    };
    let shares = [(0, 1), (1, 2), (2, 3), (3, 4)];
    let plan = planner
        .split_slabs(&args, range, &[], &[binding], &shares)
        .unwrap();
    for (child, &(first, end)) in shares.iter().enumerate() {
        let mut patched = BTreeMap::new();
        patch_window_words(
            &args,
            range,
            &lane_range_bytes(first, end).unwrap(),
            &plan.per_child_origins[child],
            &mut patched,
        )
        .unwrap();
        let block = &patched[&1];
        assert_eq!(
            u64::from_le_bytes(block[8..16].try_into().unwrap()),
            first * ROW
        );
        assert_eq!(
            u64::from_le_bytes(block[16..24].try_into().unwrap()),
            binding.local_stride
        );
        assert!(plan.halo_transfers.is_empty());
    }
    let mut invalid = binding;
    invalid.read_window = Some(SlabReadWindow::LocalHalo {
        bytes_per_unit: ROW,
        before_bytes: 0,
        after_bytes: u64::MAX,
        align_units: 1,
    });
    let only_last = [(0, 0), (1, 1), (2, 2), (3, 4)];
    let error = planner
        .split_slabs(&args, range, &[], &[invalid], &only_last)
        .err()
        .unwrap();
    assert!(error.has_arg("refusal", "slab_read_window_overflow"));
}

#[test]
fn private_slab_origins_preserve_both_high_and_low_words() {
    let origins = [0, 1 << 31, (1 << 32) + 8];
    let owned = origins
        .into_iter()
        .zip([origins[1], origins[2], origins[2] + 4])
        .collect();
    let buffers = BTreeMap::from([(7, slab(owned, 1))]);
    let planner = Preflight {
        children: 3,
        memory: SpanMemory::Private,
        class: DeviceClass::Cpu,
        planner_job: crate::cluster_plan::JobId::new([0; 16]),
        buffers: &buffers,
    };
    let args = [
        Arg::Buffer {
            id: 7,
            offset_bytes: 0,
            span_bytes: origins[2] + 4,
        },
        Arg::Bytes(&[0; 24]),
    ];
    let origin = InlineWord {
        argument: 1,
        offset_bytes: 8,
    };
    // Exercise the private preflight's origin transport separately from its
    // 32-bit lane window. The allocation handles stand in for owned extents.
    let binding = PartitionBinding {
        argument: 0,
        origin_argument: Some(origin),
        element_bytes: 1,
        elements: origins[2] + 4,
        read_offsets: None,
        written: true,
    };
    let plan = planner
        .private_lane_origins(&args, std::slice::from_ref(&binding), 3)
        .unwrap();
    for (words, expected) in plan.iter().zip(origins) {
        assert_eq!(
            u64::from_le_bytes(words[&origin][..8].try_into().unwrap()),
            expected
        );
    }
    let invalid = PartitionBinding {
        element_bytes: 3,
        ..binding
    };
    assert!(
        planner
            .private_lane_origins(&args, &[invalid], 3)
            .unwrap_err()
            .has_arg("refusal", "private_slab_origin_unaligned")
    );
}

#[test]
fn tiled_slab_reads_require_aligned_actual_lane_shares() {
    let buffers = BTreeMap::from([(7, slab(vec![(0, 32), (32, 64)], 1))]);
    let planner = Preflight {
        children: 2,
        memory: SpanMemory::Private,
        class: DeviceClass::Cpu,
        planner_job: crate::cluster_plan::JobId::new([0; 16]),
        buffers: &buffers,
    };
    let args = [
        Arg::Buffer {
            id: 7,
            offset_bytes: 0,
            span_bytes: 64,
        },
        Arg::Bytes(&[0; 24]),
    ];
    let range = InlineWord {
        argument: 1,
        offset_bytes: 0,
    };
    let mut binding = SlabBinding {
        argument: 0,
        origin_argument: InlineWord {
            argument: 1,
            offset_bytes: 8,
        },
        element_bytes: 1,
        local_stride: 0,
        read_window: Some(SlabReadWindow::LocalHalo {
            bytes_per_unit: 1,
            before_bytes: 0,
            after_bytes: 0,
            align_units: 32,
        }),
    };
    planner
        .split_slabs(&args, range, &[], &[binding], &[(0, 32), (32, 64)])
        .unwrap();
    for shares in [[(0, 31), (31, 64)], [(0, 32), (32, 63)]] {
        let error = planner
            .split_slabs(&args, range, &[], &[binding], &shares)
            .err()
            .unwrap();
        assert!(error.has_arg("refusal", "slab_read_unaligned_share"));
    }
    binding.read_window = Some(SlabReadWindow::LocalHalo {
        bytes_per_unit: 1,
        before_bytes: 0,
        after_bytes: 0,
        align_units: 0,
    });
    let error = planner
        .split_slabs(&args, range, &[], &[binding], &[(0, 32), (32, 64)])
        .err()
        .unwrap();
    assert!(error.has_arg("refusal", "slab_read_unaligned_share"));
}
