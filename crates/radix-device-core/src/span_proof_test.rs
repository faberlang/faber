//! Bounded exploration of the production residency ledger against byte-level
//! semantics, including overlapping extents and failed version increments.
use super::residency::Residency;
use std::collections::{BTreeSet, VecDeque};

#[test]
fn residency_transitions_match_byte_model() {
    for extent in [
        vec![(0, 3), (0, 3)],
        vec![(0, 2), (1, 3)],
        vec![(0, 1), (1, 3)],
        vec![(0, 3), (3, 3)],
    ] {
        let mut bytes = [[false; 3]; 2];
        for p in 0..2 {
            for i in extent[p].0..extent[p].1 {
                bytes[p][i as usize] = true;
            }
        }
        let initial = (Residency::new(extent.clone()), bytes);
        let mut queue = VecDeque::from([initial]);
        let mut seen = BTreeSet::new();
        while let Some((state, bytes)) = queue.pop_front() {
            if !seen.insert(format!("{:?}|{}", state.valid, state.version)) {
                continue;
            }
            assert_eq!(state.valid.len(), extent.len());
            for child in 0..2 {
                for lo in 0..=3_u64 {
                    for hi in lo..=3 {
                        for op in 0..3 {
                            // A copy can only follow a successful transfer from current bytes.
                            if op == 1 && !(lo..hi).all(|i| bytes[1 - child][i as usize]) {
                                continue;
                            }
                            if op != 1 && state.version == 3 {
                                continue;
                            }
                            let mut next = state.clone();
                            let mut expected = bytes;
                            match op {
                                0 => next.written(child, lo, hi - lo).unwrap(),
                                1 => next.copied(child, lo, hi - lo),
                                2 => next.host_written(lo, hi - lo).unwrap(),
                                _ => unreachable!(),
                            }
                            assert_eq!(next.version, state.version + u64::from(op != 1));
                            for p in 0..2 {
                                for i in lo..hi {
                                    let in_extent = extent[p].0 <= i && i < extent[p].1;
                                    if op == 0 {
                                        expected[p][i as usize] = p == child && in_extent;
                                    }
                                    if op == 1 && p == child && in_extent {
                                        expected[p][i as usize] = true;
                                    }
                                    if op == 2 && in_extent {
                                        expected[p][i as usize] = true;
                                    }
                                }
                                for i in 0..3 {
                                    assert_eq!(
                                        next.valid[p].covers(i, i + 1),
                                        expected[p][i as usize]
                                    );
                                }
                            }
                            queue.push_back((next, expected));
                        }
                    }
                }
            }
            // A complete host write can restore every allocated extent from
            // any non-exhausted state, regardless of the preceding interleaving.
            let mut coherent = state.clone();
            coherent.host_written(0, 3).unwrap();
            for (partition, &(lo, hi)) in extent.iter().enumerate() {
                assert!(coherent.valid[partition].covers(lo, hi));
            }
            let mut unchanged = state.clone();
            unchanged.version = u64::MAX;
            let before = unchanged.clone();
            assert!(unchanged.written(0, 0, 3).is_none());
            assert_eq!(unchanged, before);
            assert!(unchanged.host_written(0, 3).is_none());
            assert_eq!(unchanged, before);
            assert!(unchanged.bump_version().is_none());
            assert_eq!(unchanged, before);
        }
        assert!(seen.len() > 1);
    }
}

#[test]
fn shared_split_ranges_cover_the_domain_and_reject_overflow() {
    use super::{SharedSplit, lane_range_bytes, lane_shares};
    use crate::runtime::InlineWord;
    let word = InlineWord {
        argument: 0,
        offset_bytes: 0,
    };
    for units in 0..=6 {
        for partitions in 1..=4 {
            for width in 1..=3 {
                let split = SharedSplit::Workgroups {
                    range_arg: word,
                    units,
                    workgroups_per_unit: width,
                };
                let lane_split = SharedSplit::Lanes {
                    range_arg: word,
                    lanes: units,
                };
                let mut cursor = 0;
                for (child, &(lo, hi)) in lane_shares(units, partitions).iter().enumerate() {
                    let child = child as u64;
                    assert_eq!(
                        lane_split.partition_range(child, partitions).unwrap(),
                        (lo, hi)
                    );
                    let (start, end) = split.partition_range(child, partitions).unwrap();
                    assert_eq!((start, end), (lo * width, hi * width));
                    assert_eq!(start, cursor);
                    assert!(end >= start);
                    let encoded = lane_range_bytes(start, end).unwrap();
                    assert_eq!(
                        u32::from_le_bytes(encoded[..4].try_into().unwrap()) as u64,
                        start
                    );
                    assert_eq!(
                        u32::from_le_bytes(encoded[4..].try_into().unwrap()) as u64,
                        end
                    );
                    cursor = end;
                }
                assert_eq!(cursor, units * width);
                assert_eq!(split.nonempty_partitions(partitions), units.min(partitions));
            }
        }
    }
    let overflow = SharedSplit::Workgroups {
        range_arg: word,
        units: 2,
        workgroups_per_unit: u64::MAX,
    };
    assert!(overflow.partition_range(0, 1).is_err());
    assert!(overflow.partition_range(0, 0).is_err());
    assert!(lane_range_bytes(0, u64::from(u32::MAX) + 1).is_err());
}

impl super::preflight::AllocationId for u64 {
    fn allocation_id(&self) -> u64 {
        *self
    }
}

#[test]
fn split_preflight_refuses_stale_owners_in_every_reachable_residency() {
    use super::{Logical, SpanMemory, preflight::Preflight};
    use crate::backend::DeviceClass;
    use crate::cluster_plan::JobId;
    use crate::runtime::{Arg, InlineWord, Layout, SlabBinding, SlabReadWindow, SlabSpec};
    use std::collections::BTreeMap;

    let mut queue = VecDeque::from([Residency::new(vec![(0, 2), (2, 4)])]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{:?}|{}", state.valid, state.version)) {
            continue;
        }
        let current = state.valid[0].covers(0, 2) && state.valid[1].covers(2, 4);
        let logical = Logical {
            handles: vec![Some(100_u64), Some(101_u64)].into(),
            len_bytes: 4,
            layout: Layout::Slab(SlabSpec {
                row_bytes: 1,
                align_rows: 1,
                halo_bytes: 0,
            }),
            residency: state.clone(),
            owned: vec![(0, 2), (2, 4)],
        };
        let buffers = BTreeMap::from([(7, logical)]);
        let planner = Preflight {
            children: 2,
            memory: SpanMemory::Private,
            class: DeviceClass::Cpu,
            planner_job: JobId::new([0; 16]),
            buffers: &buffers,
        };
        let bytes = [0_u8; 8];
        let args = [
            Arg::Buffer {
                id: 7,
                offset_bytes: 0,
                span_bytes: 4,
            },
            Arg::Bytes(&bytes),
            Arg::Bytes(&[0; 16]),
        ];
        let range = InlineWord {
            argument: 1,
            offset_bytes: 0,
        };
        let binding = SlabBinding {
            argument: 0,
            origin_argument: InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
            element_bytes: 1,
            local_stride: 0,
            read_window: Some(SlabReadWindow::ExplicitGather {
                offset_bytes: 0,
                len_bytes: 4,
            }),
        };
        let result = planner.split_slabs(&args, range, &[], &[binding], &[(0, 2), (2, 4)]);
        if current {
            let plan = result.expect("current owners can source a gather");
            assert_eq!(plan.explicit_gathers, vec![(0, 0, 7, 4), (1, 0, 7, 4)]);
            assert!(plan.halo_transfers.is_empty());
            assert!(plan.per_child_local_buffers.iter().all(BTreeMap::is_empty));
        } else {
            let error = match result {
                Ok(_) => panic!("stale owner admitted"),
                Err(error) => error,
            };
            assert!(error.has_arg("refusal", "slab_stale_source"));
        }
        assert_eq!(buffers[&7].residency, state);
        if state.version < 2 {
            for child in 0..2 {
                for lo in 0..4 {
                    for hi in lo..=4 {
                        let mut next = state.clone();
                        next.written(child, lo, hi - lo).unwrap();
                        queue.push_back(next);
                    }
                }
            }
            let mut next = state.clone();
            next.host_written(0, 4).unwrap();
            queue.push_back(next);
        }
    }
    assert!(seen.len() > 5);
}

#[test]
fn halo_preflight_plans_exactly_the_missing_current_owner_bytes() {
    use super::{Logical, SpanMemory, preflight::Preflight};
    use crate::backend::DeviceClass;
    use crate::cluster_plan::JobId;
    use crate::runtime::{Arg, InlineWord, Layout, SlabBinding, SlabReadWindow, SlabSpec};
    use std::collections::BTreeMap;

    let owned = [(0, 2), (2, 4)];
    let mut queue = VecDeque::from([Residency::new(vec![(0, 4), (0, 4)])]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{:?}|{}", state.valid, state.version)) {
            continue;
        }
        for (child, &(lo, hi)) in owned.iter().enumerate() {
            assert!(state.valid[child].covers(lo, hi));
        }
        let buffers = BTreeMap::from([(
            7,
            Logical {
                handles: vec![Some(100_u64), Some(101_u64)].into(),
                len_bytes: 4,
                layout: Layout::Slab(SlabSpec {
                    row_bytes: 1,
                    align_rows: 1,
                    halo_bytes: 2,
                }),
                residency: state.clone(),
                owned: owned.to_vec(),
            },
        )]);
        let planner = Preflight {
            children: 2,
            memory: SpanMemory::Private,
            class: DeviceClass::Cpu,
            planner_job: JobId::new([0; 16]),
            buffers: &buffers,
        };
        let bytes = [0_u8; 8];
        let args = [
            Arg::Buffer {
                id: 7,
                offset_bytes: 0,
                span_bytes: 4,
            },
            Arg::Bytes(&bytes),
            Arg::Bytes(&[0; 16]),
        ];
        let range = InlineWord {
            argument: 1,
            offset_bytes: 0,
        };
        let binding = SlabBinding {
            argument: 0,
            origin_argument: InlineWord {
                argument: 2,
                offset_bytes: 0,
            },
            element_bytes: 1,
            local_stride: 0,
            read_window: Some(SlabReadWindow::LocalHalo {
                bytes_per_unit: 1,
                before_bytes: 1,
                after_bytes: 1,
                align_units: 1,
            }),
        };
        let plan = planner
            .split_slabs(&args, range, &[], &[binding], &owned)
            .expect("current owners");
        assert!(plan.explicit_gathers.is_empty());
        let mut actual = BTreeSet::new();
        for transfer in &plan.halo_transfers {
            assert_eq!(transfer.buffer, 7);
            assert_ne!(transfer.from, transfer.to);
            assert_eq!(transfer.source_offset, transfer.global_offset);
            assert_eq!(transfer.destination_offset, transfer.global_offset);
            for byte in transfer.global_offset..transfer.global_offset + transfer.len {
                assert!(owned[transfer.from].0 <= byte && byte < owned[transfer.from].1);
                assert!(state.valid[transfer.from].covers(byte, byte + 1));
                assert!(actual.insert((transfer.to, byte)));
            }
        }
        let mut expected = BTreeSet::new();
        for (child, (lo, hi)) in [(0, 3), (1, 4)].into_iter().enumerate() {
            for byte in lo..hi {
                if !state.valid[child].covers(byte, byte + 1) {
                    expected.insert((child, byte));
                }
            }
        }
        assert_eq!(actual, expected);
        let mut after = state.clone();
        for transfer in &plan.halo_transfers {
            after.copied(transfer.to, transfer.global_offset, transfer.len);
        }
        for (child, (lo, hi)) in [(0, 3), (1, 4)].into_iter().enumerate() {
            assert!(after.valid[child].covers(lo, hi));
        }
        if state.version < 2 {
            for child in 0..2 {
                for lo in owned[child].0..=owned[child].1 {
                    for hi in lo..=owned[child].1 {
                        let mut next = state.clone();
                        next.written(child, lo, hi - lo).unwrap();
                        queue.push_back(next);
                    }
                }
            }
        }
        for to in 0..2 {
            let (lo, hi) = owned[1 - to];
            let mut next = state.clone();
            next.copied(to, lo, hi - lo);
            queue.push_back(next);
        }
    }
    assert!(seen.len() > 5);
}

#[test]
fn private_lane_preflight_matches_reachable_halo_residency() {
    use super::{Logical, PrivateLaneLaunch, SpanMemory, preflight::Preflight};
    use crate::backend::DeviceClass;
    use crate::cluster_plan::JobId;
    use crate::runtime::{
        Arg, InlineWord, LaunchGeometry, Layout, PartitionBinding, SlabSpec, UnitExtent, UnitWrite,
    };
    use std::collections::BTreeMap;

    let owned = [(0, 2), (2, 4)];
    let mut queue = VecDeque::from([Residency::new(vec![(0, 4), (0, 4)])]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{:?}|{}", state.valid, state.version)) {
            continue;
        }
        let buffers = BTreeMap::from([(
            7,
            Logical {
                handles: vec![Some(100_u64), Some(101_u64)].into(),
                len_bytes: 4,
                layout: Layout::Slab(SlabSpec {
                    row_bytes: 1,
                    align_rows: 1,
                    halo_bytes: 2,
                }),
                residency: state.clone(),
                owned: owned.to_vec(),
            },
        )]);
        let planner = Preflight {
            children: 2,
            memory: SpanMemory::Private,
            class: DeviceClass::Cpu,
            planner_job: JobId::new([0; 16]),
            buffers: &buffers,
        };
        let bytes = [0_u8; 8];
        let args = [
            Arg::Buffer {
                id: 7,
                offset_bytes: 0,
                span_bytes: 4,
            },
            Arg::Bytes(&bytes),
        ];
        let bindings = [PartitionBinding {
            argument: 0,
            origin_argument: None,
            element_bytes: 1,
            elements: 4,
            read_offsets: Some((-1, 1)),
            written: true,
        }];
        let writes = [UnitWrite {
            argument: 0,
            base_bytes: 0,
            bytes_per_unit: 1,
            extent: UnitExtent::Whole,
        }];
        let launch = PrivateLaneLaunch {
            args: &args,
            geometry: LaunchGeometry::new([1, 1, 1], [4, 1, 1]),
            lane_range_arg: InlineWord {
                argument: 1,
                offset_bytes: 0,
            },
            lanes: 4,
            bindings: &bindings,
            fault_binding: None,
            own_writes: &writes,
            min_nonzero_u32: &[],
        };
        let plan = planner
            .private_lanes(launch)
            .expect("current owner halo plan");
        assert_eq!(plan.shares, owned);
        let mut actual = BTreeSet::new();
        for transfer in &plan.transfers {
            assert_eq!(transfer.buffer, 7);
            assert_ne!(transfer.from, transfer.to);
            for byte in transfer.global_offset..transfer.global_offset + transfer.len {
                assert!(state.valid[transfer.from].covers(byte, byte + 1));
                assert!(actual.insert((transfer.to, byte)));
            }
        }
        let mut expected = BTreeSet::new();
        for (child, byte) in [(0, 2), (1, 1)] {
            if !state.valid[child].covers(byte, byte + 1) {
                expected.insert((child, byte));
            }
        }
        assert_eq!(actual, expected);
        let mut after = state.clone();
        for transfer in &plan.transfers {
            after.copied(transfer.to, transfer.global_offset, transfer.len);
        }
        assert!(after.valid[0].covers(0, 3));
        assert!(after.valid[1].covers(1, 4));
        if state.version < 2 {
            for child in 0..2 {
                for lo in owned[child].0..=owned[child].1 {
                    for hi in lo..=owned[child].1 {
                        let mut next = state.clone();
                        next.written(child, lo, hi - lo).unwrap();
                        queue.push_back(next);
                    }
                }
            }
        }
        for to in 0..2 {
            let (lo, hi) = owned[1 - to];
            let mut next = state.clone();
            next.copied(to, lo, hi - lo);
            queue.push_back(next);
        }
    }
    assert!(seen.len() > 5);
}

#[test]
fn interrupted_host_scatter_retains_only_the_successful_prefix() {
    for stop in 0..=2 {
        let mut ledger = Residency::new(vec![(0, 3), (1, 4)]);
        ledger.written(0, 1, 2).unwrap();
        let old = ledger.clone();
        ledger.bump_version().unwrap();
        for child in 0..stop {
            let (lo, hi) = ledger.extent[child];
            ledger.copied(child, lo, hi - lo);
        }
        assert_eq!(ledger.version, old.version + 1);
        for child in 0..2 {
            for byte in 0..4 {
                let (lo, hi) = ledger.extent[child];
                let expected = old.valid[child].covers(byte, byte + 1)
                    || (child < stop && lo <= byte && byte < hi);
                assert_eq!(ledger.valid[child].covers(byte, byte + 1), expected);
            }
        }
    }
}

#[test]
fn lifecycle_first_fatal_transition_bfs() {
    use super::lifecycle::Lifecycle;
    let mut queue = VecDeque::from([(Lifecycle::<u8>::new(), None)]);
    let mut seen = BTreeSet::new();
    while let Some((state, first)) = queue.pop_front() {
        if !seen.insert((format!("{state:?}"), first)) {
            continue;
        }
        assert_eq!(state.fatal().copied(), first);
        for error in 0..3 {
            for recoverable in [false, true] {
                let mut next = state.clone();
                let (reported, notify) = next.child_error(error, recoverable, |e| e + 10);
                let expected = if recoverable {
                    error
                } else {
                    first.unwrap_or(error + 10)
                };
                assert_eq!(reported, expected);
                assert_eq!(notify, !recoverable && first.is_none());
                let next_first = if recoverable { first } else { Some(expected) };
                assert_eq!(next.fatal().copied(), next_first);
                queue.push_back((next, next_first));
            }
        }
    }
    assert_eq!(seen.len(), 4);
}

#[test]
fn deferred_faults_bfs_preserves_failed_combines_and_overwrites() {
    use super::faults;
    use std::collections::BTreeMap;
    // Two disjoint words and two buffers, so every operation has an
    // independent finite byte-level oracle. A failed combine must leave the
    // selected records retryable; a successful one consumes only its hits.
    let mut queue = VecDeque::from([(BTreeMap::new(), 0_u8)]);
    let mut seen = BTreeSet::new();
    while let Some((ledger, bits)) = queue.pop_front() {
        if !seen.insert((bits, format!("{ledger:?}"))) {
            continue;
        }
        for b in 0..2_u64 {
            for w in 0..2_u64 {
                let found = faults::prepare(&ledger, b, w * 2, 1);
                assert_eq!(
                    found.hits().len(),
                    usize::from(bits & (1 << (b * 2 + w)) != 0)
                );
            }
        }
        for buffer in 0..2_u64 {
            for word in 0..2_u64 {
                let bit = 1 << (buffer * 2 + word);
                let offset = word * 2;
                if bits & bit == 0 {
                    let mut next = ledger.clone();
                    faults::defer(&mut next, &[(buffer, offset, 1)], false, "entry");
                    queue.push_back((next, bits | bit));
                }
                let plan = faults::prepare(&ledger, buffer, offset, 1);
                assert_eq!(plan.hits().len(), usize::from(bits & bit != 0));
                assert_eq!(plan.runs(), plan.hits());
                let mut failed = ledger.clone();
                plan.finish(&mut failed, false);
                let mut next = ledger.clone();
                faults::prepare(&ledger, buffer, offset, 1).finish(&mut next, true);
                // Ordering may change, but the selected and unselected records
                // must all remain visible after failure.
                for b in 0..2_u64 {
                    for w in 0..2_u64 {
                        let found = faults::prepare(&failed, b, w * 2, 1);
                        assert_eq!(
                            found.hits().len(),
                            usize::from(bits & (1 << (b * 2 + w)) != 0)
                        );
                    }
                }
                queue.push_back((failed, bits));
                queue.push_back((next, bits & !bit));
                let mut overwritten = ledger.clone();
                faults::overwrite(&mut overwritten, buffer, offset, 1);
                queue.push_back((overwritten, bits & !bit));
            }
        }
    }
    assert!(seen.len() >= 16);
}

#[test]
fn deferred_fault_runs_merge_only_matching_record_kinds() {
    use super::faults;
    use std::collections::BTreeMap;
    let mut ledger = BTreeMap::new();
    faults::defer(&mut ledger, &[(1, 0, 2)], false, "first");
    faults::defer(&mut ledger, &[(1, 2, 2)], false, "second");
    faults::defer(&mut ledger, &[(1, 4, 2)], true, "third");
    let plan = faults::prepare(&ledger, 1, 0, 6);
    assert_eq!(plan.hits().len(), 2);
    assert_eq!(plan.runs().len(), 2);
    assert_eq!(
        (
            plan.runs()[0].offset,
            plan.runs()[0].len,
            plan.runs()[0].entry.as_str()
        ),
        (0, 4, "first")
    );
    assert!(plan.runs()[1].records);
    plan.finish(&mut ledger, false);
    faults::overwrite(&mut ledger, 1, 1, 4);
    assert_eq!(ledger[&1].len(), 2); // partial writes discard neither range
}

#[test]
fn buffer_handle_release_bfs_preserves_owned_handles() {
    use super::lifecycle::Handles;
    for initial in [vec![], vec![Some(0), None, Some(2)]] {
        let expected: Vec<_> = initial.iter().map(Option::is_some).collect();
        let mut queue = VecDeque::from([(Handles::from(initial), expected)]);
        let mut seen = BTreeSet::new();
        while let Some((handles, expected)) = queue.pop_front() {
            if !seen.insert(format!("{handles:?}|{expected:?}")) {
                continue;
            }
            assert_eq!(
                handles
                    .as_slice()
                    .iter()
                    .map(Option::is_some)
                    .collect::<Vec<_>>(),
                expected
            );
            assert_eq!(
                handles.all_released(),
                expected.iter().all(|present| !present)
            );
            // Success and errors that consume a handle both clear the slot;
            // an error before freeing it must preserve the slot for retry.
            for child in 0..=expected.len() {
                for still_owned in [false, true] {
                    let mut next = handles.clone();
                    next.finish_release(child, still_owned);
                    let mut model = expected.clone();
                    if !still_owned && child < model.len() {
                        model[child] = false;
                    }
                    assert_eq!(
                        next.as_slice()
                            .iter()
                            .map(Option::is_some)
                            .collect::<Vec<_>>(),
                        model
                    );
                    queue.push_back((next, model));
                }
            }
        }
        assert!(!seen.is_empty());
    }
}

#[test]
fn coupled_fault_launch_and_release_transitions_bfs() {
    use super::{
        Logical,
        lifecycle::{
            BufferReleaseFrame, BufferReleaseNext, ModuleReleaseFrame, ModuleReleaseNext,
            ReleaseError, SpanState,
        },
    };
    use crate::runtime::{LaunchId, Layout};

    // This bounded environment composes the production ledgers at the same
    // success/failure boundaries used by the driver. Device operations are
    // nondeterministic outcomes, not a model of physical device execution.
    #[derive(Clone, Debug)]
    struct State {
        machine: SpanState<Logical<u8>, Vec<super::PendingFault>, u8, u8, u8, u8, u8, LaunchId>,
        live: bool,
        dirty: bool,
    }
    let mut machine = SpanState::new();
    assert_eq!(
        machine.publish_buffer(|| Logical {
            handles: vec![Some(0), Some(1)].into(),
            len_bytes: 1,
            layout: Layout::replica(),
            residency: Residency::new(vec![(0, 1), (0, 1)]),
            owned: vec![(0, 1), (0, 1)],
        }),
        Some(1)
    );
    assert_eq!(machine.publish_module(7, vec![0, 1]), Some(2));
    let initial = State {
        machine,
        live: true,
        dirty: false,
    };
    let mut queue = VecDeque::from([initial]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) {
            continue;
        }
        assert_eq!(state.live, state.machine.buffers.entries.contains_key(&1));
        assert!(state.live || state.machine.buffers.faults.is_empty());
        if let Some(logical) = state.machine.buffers.entries.get(&1) {
            assert!(logical.residency.valid[0].covers(0, 1));
            assert_eq!(logical.residency.valid[1].covers(0, 1), !state.dirty);
        }
        for id in state.machine.launches.pending.values() {
            assert!(id.get() < state.machine.launches.next);
        }
        // A stale or future ID is not allowed to burn the next candidate.
        let mut illegal = state.machine.launches.clone();
        illegal.consume(LaunchId::new(illegal.next + 1));
        assert_eq!(illegal.next, state.machine.launches.next);

        if state.live && state.machine.lifecycle.fatal().is_none() {
            if state.machine.modules.child_live(2, 0).is_some()
                && state.machine.buffers.entries[&1]
                    .handles
                    .as_slice()
                    .iter()
                    .all(Option::is_some)
                && state.machine.launches.next <= 2
                && state.machine.buffers.faults.is_empty()
            {
                let mut next = state.clone();
                let id = next.machine.launches.candidate().unwrap();
                next.machine
                    .launches
                    .record(LaunchId::new(id.get() + 10), id);
                next.machine.launches.consume(id);
                next.machine
                    .buffers
                    .entries
                    .get_mut(&1)
                    .unwrap()
                    .residency
                    .written(0, 0, 1)
                    .unwrap();
                next.dirty = true;
                next.machine
                    .buffers
                    .defer_faults(&[(1, 0, 1)], false, "entry");
                queue.push_back(next);
                // A child can fail before encoding, after a prefix, or with
                // only a reported ID. Failed launches do not update residency
                // or defer faults, but can burn an ID and poison the span.
                for encoded in [false, true] {
                    for reported in [false, true] {
                        for recoverable in [false, true] {
                            let mut failed = state.clone();
                            let id = failed.machine.launches.candidate().unwrap();
                            let child = LaunchId::new(id.get() + 10);
                            let ids = failed.machine.launches.failed_shared(
                                id,
                                encoded.then_some(child),
                                reported.then_some(child).into_iter().collect(),
                            );
                            assert_eq!(ids, if reported { vec![id] } else { vec![] });
                            assert_eq!(
                                failed.machine.launches.next,
                                id.get() + u64::from(encoded || reported)
                            );
                            assert_eq!(failed.machine.buffers.faults, state.machine.buffers.faults);
                            assert_eq!(failed.dirty, state.dirty);
                            let (_, newly_fatal) =
                                failed
                                    .machine
                                    .lifecycle
                                    .child_error(1, recoverable, |e| e + 10);
                            assert_eq!(newly_fatal, !recoverable);
                            queue.push_back(failed);
                        }
                    }
                }
            }
            // Synchronization reports the first error, but draining all
            // children may still discover and retain a later fatal error.
            for policy in [
                super::lifecycle::SyncPolicy::StopOnError,
                super::lifecycle::SyncPolicy::DrainAll,
            ] {
                for outcomes in 0..9 {
                    let mut next = state.clone();
                    let mut frame = super::lifecycle::ChildSyncFrame::new(2, policy);
                    let mut expected_first = None;
                    let mut expected_fatal = None;
                    loop {
                        match frame.next() {
                            super::lifecycle::ChildSyncNext::Request { child, pending } => {
                                let outcome = (outcomes / 3usize.pow(child as u32)) % 3;
                                let result = if outcome == 0 {
                                    Ok(())
                                } else {
                                    let recoverable = outcome == 1;
                                    let error = 6 + child as u8;
                                    let (attributed, _) = next.machine.lifecycle.child_error(
                                        error,
                                        recoverable,
                                        |e| e + 10,
                                    );
                                    expected_first.get_or_insert(attributed);
                                    if !recoverable {
                                        expected_fatal.get_or_insert(error + 10);
                                    }
                                    Err(attributed)
                                };
                                frame = pending.resolved(result);
                            }
                            super::lifecycle::ChildSyncNext::Complete(result) => {
                                assert_eq!(result, expected_first.map_or(Ok(()), Err));
                                assert_eq!(next.machine.lifecycle.fatal().copied(), expected_fatal);
                                break;
                            }
                        }
                    }
                    queue.push_back(next);
                }
            }
            if state.dirty
                && state.machine.buffers.entries[&1]
                    .handles
                    .as_slice()
                    .iter()
                    .all(Option::is_some)
            {
                // A fetch is planned without mutation. The destination becomes
                // current only after the driver copy succeeds.
                let read = crate::range_set::RangeSet::of(0, 1);
                let planned = state.machine.buffers.entries[&1]
                    .residency
                    .missing_from_replicas(&read)
                    .unwrap();
                assert_eq!(planned, read);
                for success in [false, true] {
                    let mut next = state.clone();
                    if success {
                        next.machine
                            .buffers
                            .entries
                            .get_mut(&1)
                            .unwrap()
                            .residency
                            .copied(1, 0, 1);
                        next.dirty = false;
                    } else {
                        next.machine.lifecycle.child_error(5, false, |e| e + 10);
                    }
                    assert_eq!(next.machine.buffers.faults, state.machine.buffers.faults);
                    queue.push_back(next);
                }
            }
            // Host slab scatter advances the version before effects and only
            // marks successful writes current; a failed prefix never gathers
            // or clears deferred fault records.
            if state.machine.buffers.entries[&1].residency.version < 2 {
                for failure in [0, 1, 2] {
                    for recoverable in [true, false] {
                        let mut next = state.clone();
                        let residency =
                            &mut next.machine.buffers.entries.get_mut(&1).unwrap().residency;
                        residency.bump_version().unwrap();
                        let mut scatter = super::residency::SlabScatter::new(0, 1, 2);
                        let mut failed = false;
                        loop {
                            match scatter.next(&residency.extent) {
                                super::residency::ScatterNext::Write {
                                    child,
                                    from,
                                    to,
                                    local,
                                    pending,
                                } => {
                                    assert_eq!((from, to, local), (0, 1, 0));
                                    if child == failure {
                                        failed = true;
                                        break;
                                    }
                                    scatter = pending.written(Some(residency));
                                    if child == 1 {
                                        next.dirty = false;
                                    }
                                }
                                super::residency::ScatterNext::Complete { pieces } => {
                                    assert_eq!(pieces, 2);
                                    break;
                                }
                            }
                        }
                        assert_eq!(next.machine.buffers.faults, state.machine.buffers.faults);
                        if failed {
                            let (_, newly_fatal) =
                                next.machine
                                    .lifecycle
                                    .child_error(3, recoverable, |e| e + 10);
                            assert_eq!(newly_fatal, !recoverable);
                        }
                        queue.push_back(next);
                    }
                }
            }
            if !state.machine.buffers.faults.is_empty() {
                for failure in [None, Some(true), Some(false)] {
                    let mut next = state.clone();
                    let plan = next.machine.buffers.prepare_faults(1, 0, 1);
                    assert!(!plan.is_empty());
                    next.machine.buffers.finish_faults(plan, failure.is_none());
                    if let Some(recoverable) = failure {
                        let (error, newly_fatal) =
                            next.machine
                                .lifecycle
                                .child_error(1, recoverable, |e| e + 10);
                        assert_eq!(error, if recoverable { 1 } else { 11 });
                        assert_eq!(newly_fatal, !recoverable);
                        assert!(!next.machine.buffers.faults.is_empty());
                    } else {
                        assert!(next.machine.buffers.faults.is_empty());
                    }
                    queue.push_back(next);
                }
            }
        }
        if state.machine.modules.contains(2) {
            // Module release evicts its cache entry before effects; retry keeps
            // children whose failed release did not consume their handles.
            for first in 0..4 {
                for second in 0..4 {
                    let mut next = state.clone();
                    next.machine.begin_module_teardown(&2);
                    let pending = next.machine.modules.begin_release(2).unwrap();
                    let expected_error = pending.iter().find_map(|(child, _)| {
                        let outcome = [first, second][*child];
                        match outcome {
                            0 => None,
                            1 | 2 => Some(ReleaseError::Child {
                                child: *child,
                                error: 4 + *child as u8,
                            }),
                            3 => Some(ReleaseError::Unattributed(4 + *child as u8)),
                            _ => unreachable!(),
                        }
                    });
                    let expected_slots: Vec<_> = pending
                        .iter()
                        .filter_map(|(child, _)| {
                            matches!([first, second][*child], 1 | 3).then_some(*child)
                        })
                        .collect();
                    let mut frame = ModuleReleaseFrame::new(pending);
                    let error = loop {
                        match frame.next() {
                            ModuleReleaseNext::Request {
                                child,
                                module,
                                pending,
                            } => {
                                assert_eq!(module, child as u8);
                                let outcome = [first, second][child];
                                frame = if outcome == 3 {
                                    pending.identity_failed(4 + child as u8)
                                } else {
                                    let result = if outcome == 0 {
                                        Ok(())
                                    } else {
                                        Err(4 + child as u8)
                                    };
                                    pending.released(
                                        &mut next.machine.modules,
                                        2,
                                        result,
                                        outcome == 1,
                                    )
                                };
                            }
                            ModuleReleaseNext::Complete(error) => break error,
                        }
                    };
                    assert_eq!(error, expected_error);
                    assert_eq!(next.machine.modules.lookup_cached(&7), None);
                    assert_eq!(next.machine.modules.child_live(2, 0), None);
                    let remaining = next.machine.modules.begin_release(2).unwrap_or_default();
                    assert_eq!(
                        remaining
                            .iter()
                            .map(|(child, _)| *child)
                            .collect::<Vec<_>>(),
                        expected_slots
                    );
                    match error {
                        Some(ReleaseError::Child { error, .. }) => {
                            next.machine.lifecycle.child_error(error, false, |e| e + 10);
                        }
                        None | Some(ReleaseError::Unattributed(_)) => {}
                    }
                    queue.push_back(next);
                }
            }
        }

        if state.live {
            // Each child may succeed, fail before freeing, or fail after
            // freeing. The real release loop tries every child even on error.
            for a in 0..3 {
                for b in 0..3 {
                    for recoverable in [false, true] {
                        let mut next = state.clone();
                        let mut expected_first = None;
                        let handles =
                            &mut next.machine.buffers.entries.get_mut(&1).unwrap().handles;
                        let mut frame = BufferReleaseFrame::new();
                        let errors = loop {
                            match frame.next(handles) {
                                BufferReleaseNext::Request {
                                    child,
                                    handle: _,
                                    pending,
                                } => {
                                    let outcome = [a, b][child];
                                    let result = if outcome == 0 {
                                        Ok(())
                                    } else {
                                        let error = 2 + child as u8;
                                        expected_first.get_or_insert((child, error));
                                        Err(error)
                                    };
                                    frame = pending.finished(handles, result, outcome == 1);
                                }
                                BufferReleaseNext::Complete(error) => break error,
                            }
                        };
                        if next
                            .machine
                            .buffers
                            .finish_release(1, |logical| logical.handles.all_released())
                        {
                            next.live = false;
                        }
                        assert_eq!(next.machine.buffers.entries.contains_key(&1), next.live);
                        match errors {
                            Some(ReleaseError::Child { child, error }) => {
                                assert_eq!(Some((child, error)), expected_first);
                                let prior = next.machine.lifecycle.fatal().copied();
                                let (returned, newly_fatal) =
                                    next.machine
                                        .lifecycle
                                        .child_error(error, recoverable, |e| e + 10);
                                assert_eq!(
                                    returned,
                                    if recoverable {
                                        error
                                    } else {
                                        prior.unwrap_or(error + 10)
                                    }
                                );
                                assert_eq!(newly_fatal, !recoverable && prior.is_none());
                            }
                            None => assert_eq!(expected_first, None),
                            Some(ReleaseError::Unattributed(_)) => unreachable!(),
                        }
                        if next.live {
                            assert_eq!(next.machine.buffers.faults, state.machine.buffers.faults);
                        }
                        queue.push_back(next);
                    }
                }
            }
        }
    }
    assert!(seen.len() > 20);
}

impl super::operation::OperationKind for u8 {
    fn preserves_completion(&self) -> bool {
        *self == 1
    }
}

#[test]
fn private_operations_and_completion_tokens_bfs() {
    use super::operation::{Operations, Take};
    // Model has independently represented pending facts and completion token.
    type Pending = Option<(u8, &'static str, u8)>;
    type Completion = Option<(u8, &'static str)>;
    let mut queue = VecDeque::from([(
        Operations::<u8, u8>::new(),
        None::<(u8, &'static str, u8)>,
        None::<(u8, &'static str)>,
    )]);
    let mut seen = BTreeSet::new();
    while let Some((state, pending, completion)) = queue.pop_front() {
        if !seen.insert(format!("{state:?}|{pending:?}|{completion:?}")) {
            continue;
        }
        assert_eq!(
            state.completion().map(|(m, e)| (*m, e.as_str())),
            completion
        );
        for module in 0..2_u8 {
            for entry in ["a", "b"] {
                for op in 0..2_u8 {
                    let mut next = state.clone();
                    let before = next.clone();
                    let result = next.configure(module, entry, op);
                    let (model_pending, model_completion): (Pending, Completion) =
                        if pending.is_some() {
                            assert!(result.is_err());
                            assert_eq!(next, before);
                            (pending, completion)
                        } else {
                            assert!(result.is_ok());
                            (
                                Some((module, entry, op)),
                                if op == 1 { completion } else { None },
                            )
                        };
                    queue.push_back((next, model_pending, model_completion));
                }
                let mut next = state.clone();
                let observed = next.take(&module, entry);
                let (expected, model_completion) = match pending {
                    None => (Take::Unconfigured, None),
                    Some((m, e, op)) if m == module && e == entry => (Take::Ready(op), completion),
                    Some((_, e, _)) => (
                        Take::Stale {
                            configured_entry: e.to_owned(),
                        },
                        None,
                    ),
                };
                assert_eq!(observed, expected);
                queue.push_back((next, None, model_completion));
                let mut next = state.clone();
                next.complete(module, entry);
                queue.push_back((next, pending, Some((module, entry))));
                let mut next = state.clone();
                assert_eq!(
                    next.consume_completion(&module, entry),
                    completion == Some((module, entry))
                );
                queue.push_back((next, pending, None));
            }
            let mut next = state.clone();
            next.invalidate_module(&module);
            queue.push_back((next, pending, completion.filter(|(m, _)| *m != module)));
        }
    }
    assert!(seen.len() >= 40);
}

#[test]
fn peer_event_dependencies_bfs_keep_failed_copies_ordered() {
    use super::peer_ledger::PeerLedger;
    let mut queue = VecDeque::from([(PeerLedger::<u8>::new(), 0_u8, [0_u8; 2])]);
    let mut seen = BTreeSet::new();
    while let Some((ledger, producers, dependencies)) = queue.pop_front() {
        if !seen.insert(format!("{ledger:?}|{producers}|{dependencies:?}")) {
            continue;
        }
        for source in 0..2 {
            assert_eq!(
                ledger.contains_producer(source),
                producers & (1 << source) != 0
            );
            if ledger.contains_producer(source) {
                assert_eq!(ledger.producer(source), 10 + source as u8);
                let mut duplicate = ledger.clone();
                duplicate.record_producer(source, 99);
                assert_eq!(
                    duplicate, ledger,
                    "a second record cannot replace an owned event"
                );
                for destination in 0..2 {
                    let mut next = ledger.clone();
                    // The copy may subsequently fail; either way the
                    // dependency was recorded before invoking the driver.
                    next.attempt_copy(source, destination);
                    let mut model = dependencies;
                    model[destination] |= 1 << source;
                    queue.push_back((next, producers, model));
                }
            } else {
                let mut next = ledger.clone();
                next.record_producer(source, 10 + source as u8);
                queue.push_back((next, producers | (1 << source), dependencies));
            }
        }
        // Finishing consumes every destination's dependency set before
        // releasing any source event; repeated finish is empty.
        let mut done = ledger.clone();
        let fed = done.take_dependencies();
        for (destination, &bits) in dependencies.iter().enumerate() {
            for source in 0..2 {
                assert_eq!(
                    fed.get(&destination)
                        .is_some_and(|set| set.contains(&source)),
                    bits & (1 << source) != 0
                );
                assert!(bits & (1 << source) == 0 || producers & (1 << source) != 0);
            }
        }
        let released = done.take_producers();
        for source in 0..2 {
            assert_eq!(
                released.get(&source).copied(),
                (producers & (1 << source) != 0).then_some(10 + source as u8)
            );
        }
        assert!(done.take_dependencies().is_empty());
        assert!(done.take_producers().is_empty());
        queue.push_back((done, 0, [0; 2]));
    }
    assert!(seen.len() > 10);
}

#[test]
fn allocation_frame_bfs_publishes_only_complete_children_and_rolls_back_prefix() {
    use super::lifecycle::{AllocationFrame, AllocationNext, AllocationRollbackNext};
    for slab in [false, true] {
        for extents in [vec![], vec![(0, 0), (0, 2), (2, 2)], vec![(0, 1), (1, 2)]] {
            let mut queue = VecDeque::from([(AllocationFrame::new(&extents, slab), Vec::new())]);
            let mut seen = BTreeSet::new();
            while let Some((frame, mut expected)) = queue.pop_front() {
                if !seen.insert(format!("{frame:?}|{expected:?}")) {
                    continue;
                }
                let action = frame.next();
                while expected.len() < extents.len()
                    && slab
                    && extents[expected.len()].0 == extents[expected.len()].1
                {
                    expected.push(None);
                }
                match action {
                    AllocationNext::Complete(handles) => {
                        assert_eq!(expected.len(), extents.len());
                        assert_eq!(handles.as_slice(), expected);
                    }
                    AllocationNext::Request {
                        child,
                        len,
                        pending,
                    } => {
                        assert_eq!(child, expected.len());
                        assert_eq!(len, extents[child].1 - extents[child].0);
                        let model: Vec<_> = expected
                            .iter()
                            .copied()
                            .enumerate()
                            .filter_map(|(i, h)| h.map(|h| (i, h)))
                            .collect();
                        for failure in 0..=model.len() {
                            let mut rollback = pending.clone().rollback();
                            let mut released = Vec::new();
                            loop {
                                match rollback.next() {
                                    AllocationRollbackNext::Request {
                                        child,
                                        handle,
                                        pending,
                                    } => {
                                        assert_eq!((child, handle), model[released.len()]);
                                        if released.len() == failure {
                                            break;
                                        }
                                        released.push((child, handle));
                                        rollback = pending.released();
                                    }
                                    AllocationRollbackNext::Complete => {
                                        assert_eq!(released, model);
                                        break;
                                    }
                                }
                            }
                            assert_eq!(released, model[..failure]);
                        }
                        // Refusal rolls back precisely the acquired prefix; success
                        // is the only transition that advances publication.
                        for handle in [child, child + extents.len()] {
                            let next = pending.clone().acquired(handle);
                            let mut model = expected.clone();
                            model.push(Some(handle));
                            queue.push_back((next, model));
                        }
                    }
                }
            }
            assert!(!seen.is_empty());
        }
    }
}

#[test]
fn shared_resource_ids_bfs_never_reuses_released_buffer_or_module_ids() {
    use super::lifecycle::{ResourceIds, SpanState};

    #[derive(Clone, Debug)]
    struct State {
        resources: SpanState<(), (), u8, u8, u8, u8, u8, u8>,
        issued: BTreeSet<u64>,
    }
    let initial = State {
        resources: SpanState::new(),
        issued: BTreeSet::new(),
    };
    let mut queue = VecDeque::from([initial]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) {
            continue;
        }
        for id in state.resources.buffers.entries.keys() {
            assert!(state.issued.contains(id));
            assert!(!state.resources.modules.contains(*id));
        }
        for id in state.resources.modules.entries().keys() {
            assert!(state.issued.contains(id));
        }
        if state.issued.len() < 3 {
            for module in [false, true] {
                let mut next = state.clone();
                let id = if module {
                    next.resources
                        .publish_module((next.issued.len() + 1) as u8, vec![0])
                } else {
                    next.resources.publish_buffer(|| ())
                }
                .unwrap();
                assert!(next.issued.insert(id));
                queue.push_back(next);
            }
        }
        for id in state.resources.buffers.entries.keys() {
            let mut next = state.clone();
            next.resources.buffers.entries.remove(id);
            queue.push_back(next);
        }
        for id in state.resources.modules.entries().keys() {
            let mut next = state.clone();
            assert!(next.resources.modules.begin_release(*id).is_some());
            next.resources.modules.mark_child_released(*id, 0);
            queue.push_back(next);
        }
    }
    assert!(seen.len() > 20);
    let mut ids = ResourceIds::starting_at(u64::MAX - 1);
    assert_eq!(ids.mint(), Some(u64::MAX - 1));
    let exhausted = ids.clone();
    assert_eq!(ids.mint(), None);
    assert_eq!(ids, exhausted);

    let mut resources: SpanState<u8, (), u8, u8, u8, u8, u8, u8> =
        SpanState::starting_at(u64::MAX - 1);
    assert_eq!(resources.publish_module(4, vec![5]), Some(u64::MAX - 1));
    let made = std::cell::Cell::new(false);
    assert_eq!(
        resources.publish_buffer(|| {
            made.set(true);
            1
        }),
        None
    );
    assert!(!made.get());
    assert!(resources.buffers.entries.is_empty());
    assert_eq!(resources.modules.lookup_cached(&4), Some(u64::MAX - 1));
    assert_eq!(resources.publish_module(6, vec![7]), None);
    assert_eq!(resources.modules.lookup_cached(&6), None);
}

#[test]
fn buffer_table_bfs_couples_faults_to_their_own_live_handles() {
    use super::lifecycle::{BufferTable, Handles};
    use std::collections::BTreeMap;

    #[derive(Clone, Debug)]
    struct State {
        table: BufferTable<Handles<u8>, Vec<super::PendingFault>>,
        handles: BTreeMap<u64, [bool; 2]>,
        pending: BTreeSet<u64>,
    }
    let initial = State {
        table: BufferTable {
            entries: (0..2)
                .map(|id| (id, vec![Some(0), Some(1)].into()))
                .collect(),
            faults: BTreeMap::new(),
        },
        handles: BTreeMap::from([(0, [true, true]), (1, [true, true])]),
        pending: BTreeSet::new(),
    };
    let mut queue = VecDeque::from([initial]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) {
            continue;
        }
        assert_eq!(state.table.entries.len(), state.handles.len());
        assert_eq!(
            state.table.faults.keys().copied().collect::<BTreeSet<_>>(),
            state.pending
        );
        for (&id, expected) in &state.handles {
            let actual = state.table.entries[&id].as_slice();
            assert_eq!([actual[0].is_some(), actual[1].is_some()], *expected);
        }
        assert!(
            state
                .pending
                .iter()
                .all(|id| state.handles.contains_key(id))
        );
        let mut illegal = state.table.clone();
        assert!(!illegal.finish_release(99, |handles| handles.all_released()));
        assert_eq!(illegal, state.table);

        for (&id, handles) in &state.handles {
            if !state.pending.contains(&id) {
                let mut next = state.clone();
                next.table.defer_faults(&[(id, 0, 4)], false, "entry");
                next.pending.insert(id);
                queue.push_back(next);
            } else {
                for succeeded in [false, true] {
                    let mut next = state.clone();
                    let plan = next.table.prepare_faults(id, 0, 4);
                    assert!(!plan.is_empty());
                    next.table.finish_faults(plan, succeeded);
                    if succeeded {
                        next.pending.remove(&id);
                    }
                    queue.push_back(next);
                }
                let mut next = state.clone();
                next.table.overwrite_faults(id, 0, 4);
                next.pending.remove(&id);
                queue.push_back(next);
            }
            for child in 0..2 {
                if !handles[child] {
                    continue;
                }
                for still_owned in [false, true] {
                    let mut next = state.clone();
                    next.table
                        .entries
                        .get_mut(&id)
                        .unwrap()
                        .finish_release(child, still_owned);
                    if !still_owned {
                        next.handles.get_mut(&id).unwrap()[child] = false;
                    }
                    let retired = next
                        .table
                        .finish_release(id, |handles| handles.all_released());
                    if retired {
                        assert_eq!(next.handles.remove(&id), Some([false, false]));
                        next.pending.remove(&id);
                    }
                    queue.push_back(next);
                }
            }
        }
    }
    assert_eq!(seen.len(), 49);
}

#[test]
fn release_error_bfs_preserves_first_error_and_attribution() {
    use super::lifecycle::{ReleaseError, ReleaseErrors};
    let mut queue = VecDeque::from([(ReleaseErrors::new(), None, 0)]);
    let mut seen = BTreeSet::new();
    while let Some((errors, expected, depth)) = queue.pop_front() {
        if !seen.insert(format!("{errors:?}|{expected:?}|{depth}")) {
            continue;
        }
        assert_eq!(errors.clone().finish(), expected);
        if depth == 3 {
            continue;
        }
        for outcome in [
            None,
            Some(ReleaseError::Unattributed(3)),
            Some(ReleaseError::Child {
                child: depth,
                error: 7,
            }),
        ] {
            let mut next = errors.clone();
            let mut model = expected.clone();
            if let Some(error) = outcome {
                next.record(error.clone());
                if model.is_none() {
                    model = Some(error);
                }
            }
            queue.push_back((next, model, depth + 1));
        }
    }
    assert!(seen.len() > 10);
}

#[test]
fn module_teardown_bfs_invalidates_only_its_completion_even_on_scratch_failure() {
    use super::lifecycle::SpanState;
    #[derive(Clone, Debug)]
    struct State {
        resources: SpanState<(), (), u8, u8, u8, u8, u8, u8>,
        completion: Option<u8>,
    }
    let mut resources = SpanState::new();
    assert_eq!(resources.publish_module(1, vec![1]), Some(1));
    assert_eq!(resources.publish_module(2, vec![2]), Some(2));
    resources.scratch.insert(1, 10);
    resources.scratch.insert(2, 20);
    let mut queue = VecDeque::from([State {
        resources,
        completion: None,
    }]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) {
            continue;
        }
        assert_eq!(
            state.resources.operations.completion().map(|(id, _)| *id),
            state.completion
        );
        for id in [1u8, 2] {
            if state.resources.modules.child_live(id as u64, 0).is_some() {
                let mut next = state.clone();
                next.resources.operations.complete(id, "entry");
                next.completion = Some(id);
                queue.push_back(next);
            }
            for status_ok in [false, true] {
                for partial_ok in [false, true] {
                    let mut next = state.clone();
                    next.resources.begin_module_teardown(&id);
                    if next.completion == Some(id) {
                        next.completion = None;
                    }
                    let had_scratch = next.resources.scratch.contains_key(&(id as u64));
                    if had_scratch {
                        next.resources
                            .finish_scratch_teardown(id as u64, status_ok, partial_ok);
                        assert_eq!(
                            next.resources.scratch.contains_key(&(id as u64)),
                            !(status_ok && partial_ok)
                        );
                    }
                    if !had_scratch || (status_ok && partial_ok) {
                        if let Some(pending) = next.resources.modules.begin_release(id as u64) {
                            for (child, _) in pending {
                                next.resources.modules.mark_child_released(id as u64, child);
                            }
                        }
                    } else {
                        assert_eq!(
                            next.resources.modules.contains(id as u64),
                            state.resources.modules.contains(id as u64)
                        );
                    }
                    queue.push_back(next);
                }
            }
        }
    }
    assert_eq!(seen.len(), 8);
}

#[test]
fn compilation_frame_bfs_publishes_only_complete_ordered_results() {
    use super::lifecycle::{CompilationFrame, CompilationNext};
    for count in 0..=3 {
        let mut queue = VecDeque::from([(CompilationFrame::new(count), Vec::new())]);
        let mut seen = BTreeSet::new();
        while let Some((frame, expected)) = queue.pop_front() {
            if !seen.insert(format!("{frame:?}|{expected:?}")) {
                continue;
            }
            match frame.next() {
                CompilationNext::Request { child, pending } => {
                    assert_eq!(child, expected.len());
                    assert!(child < count);
                    for module in [child, child + count] {
                        let mut next = expected.clone();
                        next.push(module);
                        queue.push_back((pending.clone().compiled(module), next));
                    }
                    // Dropping a pending request models an error: no complete
                    // frame, and therefore no publication, can be obtained.
                }
                CompilationNext::Complete(modules) => {
                    assert_eq!(modules, expected);
                    assert_eq!(modules.len(), count);
                }
            }
        }
        assert!(!seen.is_empty());
    }
}

#[test]
fn link_probe_bfs_only_publishes_a_complete_ordered_matrix() {
    use super::peer_ledger::{LinkProbe, LinkProbeNext};
    for endpoints in [
        vec![],
        vec![Some(0), None, Some(2)],
        vec![Some(0), Some(1), Some(2)],
    ] {
        let n = endpoints.len();
        let pairs: Vec<_> = (0..n)
            .flat_map(|from| (0..n).map(move |to| (from, to)))
            .filter(|&(from, to)| {
                from != to && endpoints[from].is_some() && endpoints[to].is_some()
            })
            .collect();
        let mut queue =
            VecDeque::from([(LinkProbe::new(endpoints.clone(), 0), vec![vec![0; n]; n], 0)]);
        let mut seen = BTreeSet::new();
        while let Some((frame, matrix, index)) = queue.pop_front() {
            if !seen.insert(format!("{frame:?}|{matrix:?}|{index}")) {
                continue;
            }
            match frame.next() {
                LinkProbeNext::Request {
                    from,
                    to,
                    source,
                    pending,
                } => {
                    assert_eq!((from, to), pairs[index]);
                    assert_eq!(source, endpoints[from].unwrap());
                    for class in [0, 1, 2] {
                        let mut next = matrix.clone();
                        next[from][to] = class;
                        queue.push_back((pending.clone().resolved(class), next, index + 1));
                    }
                }
                LinkProbeNext::Complete(links) => {
                    assert_eq!(index, pairs.len());
                    assert_eq!(links, matrix);
                }
            }
        }
        assert!(!seen.is_empty());
    }
}

#[test]
fn compilation_publication_and_release_bfs() {
    use super::lifecycle::{CompilationFrame, CompilationNext, SpanState};
    #[derive(Clone, Debug)]
    struct State {
        machine: SpanState<(), (), u8, u8, u8, u8, u8, u8>,
        frame: Option<CompilationFrame<u8>>,
        published: Vec<u64>,
        attempts: u8,
    }
    let mut queue = VecDeque::from([State {
        machine: SpanState::new(),
        frame: None,
        published: vec![],
        attempts: 0,
    }]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) {
            continue;
        }
        if let Some(id) = state.machine.modules.lookup_cached(&1) {
            assert!(state.published.contains(&id));
            assert_eq!(state.machine.modules.child_live(id, 0), Some(10));
            assert_eq!(state.machine.modules.child_live(id, 1), Some(11));
        }
        if state.frame.is_none()
            && state.attempts < 2
            && state.machine.modules.lookup_cached(&1).is_none()
        {
            let mut next = state.clone();
            next.attempts += 1;
            next.frame = Some(CompilationFrame::new(2));
            queue.push_back(next);
        }
        if let Some(frame) = state.frame.clone() {
            match frame.next() {
                CompilationNext::Request { child, pending } => {
                    let mut success = state.clone();
                    success.frame = Some(pending.compiled(10 + child as u8));
                    queue.push_back(success);
                    let mut failed = state.clone();
                    failed.frame = None;
                    assert!(failed.machine.modules.lookup_cached(&1).is_none());
                    queue.push_back(failed);
                }
                CompilationNext::Complete(children) => {
                    let mut next = state.clone();
                    next.frame = None;
                    let id = next.machine.publish_module(1, children).unwrap();
                    assert!(!next.published.contains(&id));
                    next.published.push(id);
                    queue.push_back(next);
                }
            }
        }
        for &id in &state.published {
            let mut next = state.clone();
            if let Some(pending) = next.machine.modules.begin_release(id) {
                assert_ne!(next.machine.modules.lookup_cached(&1), Some(id));
                assert_eq!(next.machine.modules.child_live(id, 0), None);
                queue.push_back(next.clone());
                for (child, _) in pending {
                    let mut released = next.clone();
                    released.machine.modules.mark_child_released(id, child);
                    queue.push_back(released);
                }
            }
        }
    }
    assert!(seen.len() > 30);
}

#[test]
fn buffer_release_attempts_and_retirement_bfs() {
    use super::lifecycle::{
        BufferReleaseFrame, BufferReleaseNext, BufferTable, Handles, ReleaseError,
    };
    use std::collections::{BTreeSet, VecDeque};

    let mut initial = BufferTable::new();
    initial
        .entries
        .insert(1, Handles::from(vec![Some(0u8), Some(1), Some(2)]));
    initial.faults.insert(1, 9u8);
    let mut queue = VecDeque::from([initial]);
    let mut seen = BTreeSet::new();
    while let Some(table) = queue.pop_front() {
        if !seen.insert(format!("{table:?}")) {
            continue;
        }
        assert_eq!(
            table.entries.contains_key(&1),
            table.faults.contains_key(&1)
        );
        if !table.entries.contains_key(&1) {
            continue;
        }
        // Every live child independently succeeds, fails but consumes its
        // handle, or fails while retaining it for a later retry.
        for outcomes in 0..27 {
            let mut next = table.clone();
            let handles = next.entries.get_mut(&1).unwrap();
            let mut frame = BufferReleaseFrame::new();
            let mut first_error = None;
            let mut attempted = Vec::new();
            loop {
                match frame.next(handles) {
                    BufferReleaseNext::Request {
                        child,
                        handle,
                        pending,
                    } => {
                        assert_eq!(handle as usize, child);
                        attempted.push(child);
                        let outcome = (outcomes / 3usize.pow(child as u32)) % 3;
                        let result = if outcome == 0 { Ok(()) } else { Err(child) };
                        if outcome != 0 && first_error.is_none() {
                            first_error = Some(child);
                        }
                        frame = pending.finished(handles, result, outcome == 2);
                    }
                    BufferReleaseNext::Complete(error) => {
                        assert_eq!(
                            error,
                            first_error.map(|child| ReleaseError::Child {
                                child,
                                error: child
                            })
                        );
                        break;
                    }
                }
            }
            assert_eq!(attempted, handles_before(&table.entries[&1]));
            let all_released = handles.all_released();
            assert_eq!(next.finish_release(1, |h| h.all_released()), all_released);
            assert_eq!(next.entries.contains_key(&1), !all_released);
            assert_eq!(next.faults.contains_key(&1), !all_released);
            queue.push_back(next);
        }
    }
    assert_eq!(seen.len(), 8);

    fn handles_before(before: &Handles<u8>) -> Vec<usize> {
        before
            .as_slice()
            .iter()
            .enumerate()
            .filter_map(|(i, h)| h.as_ref().map(|_| i))
            .collect()
    }
}

#[test]
fn child_sync_policies_explore_every_error_prefix() {
    use super::lifecycle::{ChildSyncFrame, ChildSyncNext, SyncPolicy};
    for count in 0..=4 {
        for mask in 0..1usize << count {
            for policy in [SyncPolicy::StopOnError, SyncPolicy::DrainAll] {
                let mut frame = ChildSyncFrame::new(count, policy);
                let mut attempted = Vec::new();
                let first_error = (0..count).find(|child| mask & (1 << child) != 0);
                loop {
                    match frame.next() {
                        ChildSyncNext::Request { child, pending } => {
                            attempted.push(child);
                            frame = pending.resolved(if mask & (1 << child) == 0 {
                                Ok(())
                            } else {
                                Err(child)
                            });
                        }
                        ChildSyncNext::Complete(result) => {
                            assert_eq!(result, first_error.map_or(Ok(()), Err));
                            break;
                        }
                    }
                }
                let expected = match (policy, first_error) {
                    (SyncPolicy::StopOnError, Some(child)) => child + 1,
                    (SyncPolicy::StopOnError, None) | (SyncPolicy::DrainAll, _) => count,
                };
                assert_eq!(attempted, (0..expected).collect::<Vec<_>>());
            }
        }
    }
}

#[test]
fn slab_scatter_prefix_tracks_only_successful_physical_writes() {
    use super::residency::{Residency, ScatterNext, SlabScatter};
    use crate::range_set::RangeSet;

    let extents = vec![(0, 3), (2, 5), (5, 6)];
    for offset in 0..=6 {
        for end in offset..=6 {
            let expected: Vec<_> = extents
                .iter()
                .enumerate()
                .filter_map(|(child, &(lo, hi))| {
                    let from = offset.max(lo);
                    let to = end.min(hi);
                    (from < to).then_some((child, from, to, from - lo))
                })
                .collect();
            for failure in 0..=expected.len() {
                let mut residency = Residency::new(extents.clone());
                residency.valid = vec![RangeSet::default(); extents.len()];
                residency.bump_version().unwrap();
                let mut frame = SlabScatter::new(offset, end, extents.len());
                let mut completed = Vec::new();
                loop {
                    match frame.next(&residency.extent) {
                        ScatterNext::Write {
                            child,
                            from,
                            to,
                            local,
                            pending,
                        } => {
                            assert_eq!((child, from, to, local), expected[completed.len()]);
                            if completed.len() == failure {
                                break;
                            }
                            completed.push((child, from, to, local));
                            frame = pending.written(Some(&mut residency));
                        }
                        ScatterNext::Complete { pieces } => {
                            assert_eq!(completed, expected);
                            assert_eq!(
                                pieces,
                                expected.iter().map(|(_, from, to, _)| to - from).sum()
                            );
                            break;
                        }
                    }
                }
                assert_eq!(residency.version, 1);
                for (child, ranges) in residency.valid.iter().enumerate() {
                    let model = completed
                        .iter()
                        .find(|(i, _, _, _)| *i == child)
                        .map_or_else(RangeSet::default, |(_, from, to, _)| {
                            RangeSet::of(*from, *to)
                        });
                    assert_eq!(*ranges, model);
                }
            }
        }
    }
}

#[test]
fn slab_read_plan_rejects_first_stale_owner_before_any_read() {
    use super::residency::Residency;
    use crate::range_set::RangeSet;
    let extents = vec![(0, 3), (1, 5), (3, 6)];
    let owned = [(0, 2), (2, 4), (4, 6)];
    for mask in 0..8 {
        for start in 0..=6 {
            for end in start..=6 {
                let mut residency = Residency::new(extents.clone());
                for child in 0..3 {
                    if mask & (1 << child) == 0 {
                        residency.valid[child] = RangeSet::default();
                    }
                }
                let original = residency.clone();
                let mut expected = Vec::new();
                let mut stale = None;
                for (child, &(lo, hi)) in owned.iter().enumerate() {
                    let from = start.max(lo);
                    let to = end.min(hi);
                    if from < to {
                        if mask & (1 << child) == 0 {
                            stale = Some(child);
                            break;
                        }
                        expected.push((child, from - extents[child].0, to - from));
                    }
                }
                assert_eq!(
                    residency.slab_read_plan(&owned, start, end, 3),
                    stale.map_or(Ok(expected), Err)
                );
                assert_eq!(residency, original);
            }
        }
    }
}

#[test]
fn missing_replica_plan_checks_extent_then_source_and_unions_gaps() {
    use super::residency::{FetchRefusal, Residency};
    use crate::range_set::RangeSet;
    fn ranges(bits: u8) -> RangeSet {
        let mut ranges = RangeSet::default();
        for bit in 0..3 {
            if bits & (1 << bit) != 0 {
                ranges.insert(bit, bit + 1);
            }
        }
        ranges
    }
    for source in 0..8u8 {
        for first in 0..8u8 {
            for second in 0..8u8 {
                for read in 0..8u8 {
                    for short in [false, true] {
                        let mut residency =
                            Residency::new(vec![(0, 3), (0, 3), (0, if short { 2 } else { 3 })]);
                        residency.valid = vec![
                            ranges(source),
                            ranges(first),
                            ranges(second & if short { 3 } else { 7 }),
                        ];
                        let original = residency.clone();
                        let read_ranges = ranges(read);
                        let missing = read & (!(first & second)) & 7;
                        let expected = if short && read & 4 != 0 {
                            Err(FetchRefusal::BeyondExtent(2))
                        } else if missing & !source != 0 {
                            Err(FetchRefusal::SourceStale)
                        } else {
                            Ok(ranges(missing))
                        };
                        assert_eq!(residency.missing_from_replicas(&read_ranges), expected);
                        assert_eq!(residency, original);
                    }
                }
            }
        }
    }
}

#[test]
fn allocation_publication_and_release_are_coupled_bfs() {
    use super::lifecycle::{
        AllocationFrame, AllocationNext, AllocationRollbackNext, Handles, SpanState,
    };
    #[derive(Clone, Debug)]
    struct State {
        machine: SpanState<Handles<u8>, u8, u8, u8, u8, u8, u8, u8>,
        frame: Option<AllocationFrame<'static, u8>>,
        attempts: u8,
        issued: Vec<u64>,
    }
    const EXTENTS: &[(u64, u64)] = &[(0, 1), (1, 1), (1, 2)];
    let mut queue = VecDeque::from([State {
        machine: SpanState::new(),
        frame: None,
        attempts: 0,
        issued: vec![],
    }]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) {
            continue;
        }
        for (&id, handles) in &state.machine.buffers.entries {
            assert!(state.issued.contains(&id));
            assert_eq!(handles.as_slice(), &[Some(0), None, Some(2)]);
        }
        if state.frame.is_none() && state.attempts < 2 {
            let mut next = state.clone();
            next.attempts += 1;
            next.frame = Some(AllocationFrame::new(EXTENTS, true));
            queue.push_back(next);
        }
        if let Some(frame) = state.frame.clone() {
            match frame.next() {
                AllocationNext::Request {
                    child,
                    len,
                    pending,
                } => {
                    assert_eq!(len, 1);
                    let mut acquired = state.clone();
                    acquired.frame = Some(pending.clone().acquired(child as u8));
                    queue.push_back(acquired);
                    // An allocation refusal leaves the resource table and ID
                    // sequence untouched, including when rollback itself fails.
                    let mut rollback = pending.rollback();
                    loop {
                        match rollback.next() {
                            AllocationRollbackNext::Request { pending, .. } => {
                                let mut failed = state.clone();
                                failed.frame = None;
                                queue.push_back(failed);
                                rollback = pending.released();
                            }
                            AllocationRollbackNext::Complete => break,
                        }
                    }
                    let mut refused = state.clone();
                    refused.frame = None;
                    queue.push_back(refused);
                }
                AllocationNext::Complete(handles) => {
                    let mut next = state.clone();
                    next.frame = None;
                    let id = next.machine.publish_buffer(|| handles).unwrap();
                    assert_eq!(id, next.issued.len() as u64 + 1);
                    assert!(!next.issued.contains(&id));
                    next.issued.push(id);
                    queue.push_back(next);
                }
            }
        }
        for &id in &state.issued {
            let mut next = state.clone();
            if next.machine.buffers.finish_release(id, |_| true) {
                queue.push_back(next);
            }
        }
    }
    assert!(seen.len() > 10);
}

#[test]
fn private_open_bfs_publishes_only_complete_ordinal_sequences() {
    use super::lifecycle::{OpenFrame, OpenNext};
    for count in 1..=3 {
        let initial: OpenFrame<u32, usize> = OpenFrame::new(count);
        let mut queue = VecDeque::from([(initial, Vec::new(), 1usize, None)]);
        let mut seen = BTreeSet::new();
        while let Some((frame, expected, children, discovered)) = queue.pop_front() {
            if !seen.insert(format!("{frame:?}|{expected:?}|{children}|{discovered:?}")) {
                continue;
            }
            assert_eq!(children, expected.len().max(1));
            match frame.next() {
                OpenNext::Create { child, pending } => {
                    assert_eq!(child, expected.len());
                    assert!(child > 0 && child < count);
                    queue.push_back((pending.created(child), expected, children, None));
                }
                OpenNext::DiscoverFirst { pending } => {
                    assert!(expected.is_empty());
                    for ordinal in [0, 10] {
                        queue.push_back((
                            pending.clone().discovered(ordinal),
                            expected.clone(),
                            children,
                            Some(ordinal),
                        ));
                    }
                }
                OpenNext::DiscoverNew {
                    child,
                    runtime,
                    pending,
                } => {
                    assert_eq!(child, expected.len());
                    assert_eq!(runtime, child);
                    for ordinal in [child as u32, child as u32 + 10] {
                        queue.push_back((
                            pending.clone().discovered(runtime, ordinal),
                            expected.clone(),
                            children,
                            Some(ordinal),
                        ));
                    }
                }
                OpenNext::OpenFirst { pending } => {
                    assert!(expected.is_empty());
                    let mut next = expected;
                    next.push(discovered.unwrap());
                    queue.push_back((pending.opened(), next, children, None));
                }
                OpenNext::OpenNew {
                    child,
                    runtime,
                    pending,
                } => {
                    assert_eq!(child, expected.len());
                    assert_eq!(runtime, child);
                    let mut next = expected;
                    next.push(discovered.unwrap());
                    queue.push_back((pending.opened(), next, children + 1, None));
                }
                OpenNext::Complete(ordinals) => {
                    assert_eq!(ordinals, expected);
                    assert_eq!(ordinals.len(), count);
                    assert_eq!(children, count);
                }
            }
        }
        assert!(seen.len() > count * 2);
    }
}

#[test]
fn replica_write_requires_the_complete_successful_prefix() {
    use super::lifecycle::{ReplicaWriteFrame, ReplicaWriteNext};
    for missing in 0..=3 {
        let handles: Vec<_> = (0..3).map(|i| (i != missing).then_some(i)).collect();
        for fail in 0..=3 {
            let mut frame = ReplicaWriteFrame::new(handles.clone(), 0, 1);
            let mut written = Vec::new();
            loop {
                match frame.next() {
                    ReplicaWriteNext::Request {
                        child,
                        handle,
                        pending,
                    } => {
                        assert_eq!(child, written.len());
                        assert_eq!(handle, handles[child]);
                        if handle.is_none() || child == fail {
                            break;
                        }
                        written.push(child);
                        frame = pending.written();
                    }
                    ReplicaWriteNext::Complete(_) => {
                        assert_eq!(written, vec![0, 1, 2]);
                        assert_eq!(missing, 3);
                        assert_eq!(fail, 3);
                        break;
                    }
                }
            }
            assert_eq!(written.len(), missing.min(fail));
        }
    }
}

#[test]
fn replica_write_and_release_lifecycle_bfs() {
    use super::Logical;
    use super::launch::{ReplicatedLaunch, ReplicatedNext};
    use super::lifecycle::{
        BufferReleaseFrame, BufferReleaseNext, Handles, ReplicaWriteFrame, ReplicaWriteNext,
        SpanState,
    };
    use crate::runtime::{Layout, SpanEntryStats, SpanStats};
    use std::collections::BTreeMap;

    #[derive(Clone, Debug)]
    struct State {
        machine: SpanState<Logical<u8>, (), u8, u8, u8, u8, u8, u8>,
        write: Option<ReplicaWriteFrame<u8>>,
        launch: Option<ReplicatedLaunch>,
        launch_attempts: u8,
        entries: BTreeMap<String, SpanEntryStats>,
        stats: SpanStats,
        attempts: u8,
        committed: u64,
        physical: [u8; 2],
    }
    let mut machine = SpanState::new();
    let id = machine
        .publish_buffer(|| Logical {
            handles: vec![Some(0), Some(1)].into(),
            len_bytes: 1,
            layout: Layout::replica(),
            residency: Residency::new(vec![(0, 1), (0, 1)]),
            owned: vec![(0, 1), (0, 1)],
        })
        .unwrap();
    let mut queue = VecDeque::from([State {
        machine,
        write: None,
        launch: None,
        launch_attempts: 0,
        entries: BTreeMap::new(),
        stats: SpanStats::default(),
        attempts: 0,
        committed: 0,
        physical: [0; 2],
    }]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) {
            continue;
        }
        assert_eq!(
            state.machine.launches.next,
            state.stats.replicated_launches + 1
        );
        assert!(state.write.is_none() || state.launch.is_none());
        if let Some(buffer) = state.machine.buffers.entries.get(&id) {
            assert_eq!(buffer.residency.version, state.committed);
            assert_eq!(buffer.handles.as_slice().len(), 2);
        } else {
            assert!(state.write.is_none());
            assert!(state.launch.is_none());
            assert!(!state.machine.buffers.faults.contains_key(&id));
        }
        if state.write.is_none() && state.launch.is_none() && state.attempts < 2 {
            if let Some(buffer) = state.machine.buffers.entries.get(&id) {
                let mut next = state.clone();
                next.attempts += 1;
                next.write = Some(ReplicaWriteFrame::new(
                    buffer.handles.as_slice().to_vec(),
                    0,
                    1,
                ));
                queue.push_back(next);
            }
        }
        if state.write.is_none()
            && state.launch.is_none()
            && state.launch_attempts < 1
            && state
                .machine
                .buffers
                .entries
                .get(&id)
                .is_some_and(|b| b.handles.as_slice().iter().all(Option::is_some))
        {
            let mut next = state.clone();
            next.launch_attempts += 1;
            next.launch = Some(ReplicatedLaunch::new(
                next.machine.launches.candidate().unwrap(),
                2,
            ));
            queue.push_back(next);
        }
        if let Some(frame) = state.launch.clone() {
            match frame.next() {
                ReplicatedNext::Request { pending, .. } => {
                    let mut failed = state.clone();
                    failed.launch = None;
                    queue.push_back(failed);
                    let mut success = state.clone();
                    success.launch = Some(pending.encoded());
                    queue.push_back(success);
                }
                ReplicatedNext::Complete(completed) => {
                    let mut next = state.clone();
                    next.launch = None;
                    completed
                        .commit(
                            &mut next.machine.launches,
                            &mut next.entries,
                            &mut next.stats,
                            "k",
                        )
                        .unwrap();
                    queue.push_back(next);
                }
            }
        }
        if let Some(frame) = state.write.clone() {
            match frame.next() {
                ReplicaWriteNext::Request {
                    child,
                    handle,
                    pending,
                } => {
                    // Refusals do not commit residency, including a missing handle.
                    let mut failed = state.clone();
                    failed.write = None;
                    queue.push_back(failed);
                    if handle.is_some() {
                        let mut next = state.clone();
                        next.physical[child] = next.attempts;
                        next.write = Some(pending.written());
                        queue.push_back(next);
                    }
                }
                ReplicaWriteNext::Complete(completed) => {
                    assert_eq!(state.physical, [state.attempts; 2]);
                    let mut next = state.clone();
                    next.write = None;
                    completed
                        .commit(&mut next.machine.buffers.entries.get_mut(&id).unwrap().residency)
                        .unwrap();
                    next.committed += 1;
                    queue.push_back(next);
                }
            }
        } else if state.launch.is_none()
            && let Some(buffer) = state.machine.buffers.entries.get(&id)
        {
            // Every combination of consumed and retained release errors is
            // explored through the same release frame used by the runtime.
            for retained in 0..4 {
                let mut next = state.clone();
                let mut handles: Handles<u8> = buffer.handles.clone();
                let mut frame = BufferReleaseFrame::new();
                loop {
                    match frame.next(&handles) {
                        BufferReleaseNext::Request { child, pending, .. } => {
                            let still_owned = retained & (1 << child) != 0;
                            frame = pending.finished(
                                &mut handles,
                                Err::<(), u8>(child as u8),
                                still_owned,
                            );
                        }
                        BufferReleaseNext::Complete(_) => break,
                    }
                }
                next.machine.buffers.entries.get_mut(&id).unwrap().handles = handles;
                next.machine
                    .buffers
                    .finish_release(id, |b| b.handles.all_released());
                queue.push_back(next);
            }
        }
    }
    assert!(seen.len() > 30);
}

#[test]
fn completed_replica_write_refuses_exhausted_residency_without_mutation() {
    use super::lifecycle::{ReplicaWriteFrame, ReplicaWriteNext};
    let mut frame = ReplicaWriteFrame::new(vec![Some(0), Some(1)], 0, 1);
    let completed = loop {
        match frame.next() {
            ReplicaWriteNext::Request { pending, .. } => frame = pending.written(),
            ReplicaWriteNext::Complete(completed) => break completed,
        }
    };
    let mut residency = Residency::new(vec![(0, 1), (0, 1)]);
    residency.version = u64::MAX;
    let before = residency.clone();
    assert!(completed.commit(&mut residency).is_none());
    assert_eq!(residency, before);
}

#[test]
fn replicated_launch_accounting_bfs() {
    use super::launch::{LaunchLedger, ReplicatedLaunch, ReplicatedNext};
    use crate::runtime::{LaunchId, SpanEntryStats, SpanStats};
    use std::collections::BTreeMap;
    #[derive(Clone, Debug)]
    struct State {
        ledger: LaunchLedger<LaunchId>,
        entries: BTreeMap<String, SpanEntryStats>,
        stats: SpanStats,
        frame: Option<ReplicatedLaunch>,
        attempts: usize,
        completed: u64,
    }
    let mut queue = VecDeque::from([State {
        ledger: LaunchLedger::new(),
        entries: BTreeMap::new(),
        stats: SpanStats::default(),
        frame: None,
        attempts: 0,
        completed: 0,
    }]);
    let mut seen = BTreeSet::new();
    while let Some(state) = queue.pop_front() {
        if !seen.insert(format!("{state:?}")) {
            continue;
        }
        assert_eq!(state.ledger.next, state.completed + 1);
        assert_eq!(state.stats.replicated_launches, state.completed);
        assert_eq!(
            state.entries.get("k").map_or(0, |e| e.replicated_launches),
            state.completed
        );
        if state.frame.is_none() && state.attempts < 3 {
            let mut next = state.clone();
            next.attempts += 1;
            next.frame = Some(ReplicatedLaunch::new(next.ledger.candidate().unwrap(), 2));
            queue.push_back(next);
        }
        if let Some(frame) = state.frame.clone() {
            match frame.next() {
                ReplicatedNext::Request { child, pending } => {
                    assert!(child < 2);
                    let mut success = state.clone();
                    success.frame = Some(pending.encoded());
                    queue.push_back(success);
                    // Preparation or driver failure leaves the logical ID and
                    // accounting unchanged even after an encoded prefix.
                    let mut failed = state.clone();
                    failed.frame = None;
                    queue.push_back(failed);
                }
                ReplicatedNext::Complete(completed) => {
                    let mut next = state.clone();
                    next.frame = None;
                    let id = completed
                        .commit(&mut next.ledger, &mut next.entries, &mut next.stats, "k")
                        .unwrap();
                    assert_eq!(id.get(), state.completed + 1);
                    next.completed += 1;
                    queue.push_back(next);
                }
            }
        }
    }
    assert!(seen.len() > 10);
}

#[test]
fn range_move_plans_exhaust_all_three_child_link_assignments() {
    use super::peer_ledger::RangeMovePlan;
    // Two ranges with the same source must not share their host read; the
    // third checks that a different source uses the directed link matrix.
    let ranges = [(0usize, 11u8), (2, 12), (0, 13)];
    let refs: Vec<_> = ranges.iter().collect();
    for mask in 0u16..(1 << 9) {
        let plan = RangeMovePlan::new(
            &refs,
            3,
            |r| r.0,
            |from, to| mask & (1 << (from * 3 + to)) != 0,
            |peer| *peer,
        );
        let mut host = Vec::new();
        let mut peer = Vec::new();
        for range in &ranges {
            let mut destinations = Vec::new();
            for to in 0..3 {
                if to == range.0 {
                    continue;
                }
                if mask & (1 << (range.0 * 3 + to)) == 0 {
                    destinations.push(to);
                } else {
                    peer.push((range.0, to, range.1));
                }
            }
            if !destinations.is_empty() {
                host.push((range.1, destinations));
            }
        }
        assert_eq!(
            plan.host
                .iter()
                .map(|(r, to)| (r.1, to.clone()))
                .collect::<Vec<_>>(),
            host
        );
        assert_eq!(
            plan.peer
                .iter()
                .map(|(from, to, r, _)| (*from, *to, r.1))
                .collect::<Vec<_>>(),
            peer
        );
    }
}

#[test]
fn peer_cleanup_exhausts_record_and_wait_failures() {
    use super::peer_ledger::{CleanupNext, PeerCleanup, PeerLedger};
    let mut ledger = PeerLedger::new();
    ledger.record_producer(0, 10);
    ledger.record_producer(1, 11);
    // Attempted copies are dependencies even if their driver call failed.
    ledger.attempt_copy(0, 2);
    ledger.attempt_copy(1, 2);
    ledger.attempt_copy(0, 3);
    let dependencies = ledger.take_dependencies();
    let producers = ledger.take_producers();
    for failures in 0u8..32 {
        let mut frame = PeerCleanup::new(dependencies.clone(), producers.clone());
        let mut actual = Vec::new();
        loop {
            match frame.next() {
                CleanupNext::Record { to, pending } => {
                    actual.push(('r', to, 0));
                    let failed = failures & (1 << (to - 2)) != 0;
                    frame = pending.recorded((!failed).then_some(20 + to));
                }
                CleanupNext::Wait {
                    from,
                    event,
                    pending,
                } => {
                    actual.push(('w', from, event));
                    let bit = match (from, event) {
                        (0, 22) => 2,
                        (1, 22) => 3,
                        (0, 23) => 4,
                        _ => panic!("unexpected dependency"),
                    };
                    frame = pending.waited(failures & (1 << bit) == 0);
                }
                CleanupNext::Sync { to, pending } => {
                    actual.push(('s', to, 0));
                    frame = pending.synced();
                }
                CleanupNext::Release {
                    child,
                    event,
                    pending,
                } => {
                    actual.push(('f', child, event));
                    frame = pending.released();
                }
                CleanupNext::Complete => break,
            }
        }
        let mut expected = Vec::new();
        for (to, sources) in &dependencies {
            expected.push(('r', *to, 0));
            let record_failed = failures & (1 << (to - 2)) != 0;
            if record_failed {
                expected.push(('s', *to, 0));
                continue;
            }
            let mut wait_failed = false;
            for from in sources {
                expected.push(('w', *from, 20 + to));
                let bit = if *to == 3 { 4 } else { 2 + from };
                wait_failed |= failures & (1 << bit) != 0;
            }
            if wait_failed {
                expected.push(('s', *to, 0));
            }
            expected.push(('f', *to, 20 + to));
        }
        expected.extend(producers.iter().map(|(&child, &event)| ('f', child, event)));
        assert_eq!(actual, expected, "failure mask {failures}");
    }
}

#[test]
fn slab_gather_requires_all_ordered_reads_before_publication() {
    use super::residency::{GatherNext, SlabGather};
    let chunks = vec![(0, 1, 2), (2, 0, 1), (3, 2, 2)];
    for fail in 0..=chunks.len() {
        let mut gather = SlabGather::new(chunks.clone(), 5);
        let mut index = 0;
        loop {
            match gather.next() {
                GatherNext::Read {
                    child,
                    local,
                    len,
                    pending,
                } => {
                    assert_eq!((child, local, len), chunks[index]);
                    if index == fail {
                        break;
                    }
                    let bytes = vec![child as u8; len as usize];
                    gather = pending.read(&bytes);
                    index += 1;
                }
                GatherNext::Complete(bytes) => {
                    assert_eq!(fail, chunks.len());
                    assert_eq!(bytes, [0, 0, 2, 3, 3]);
                    break;
                }
            }
        }
        assert_eq!(index, fail);
    }
    assert!(
        matches!(SlabGather::new(vec![], 0).next(), GatherNext::Complete(bytes) if bytes.is_empty())
    );
}

#[test]
fn replicated_launch_rejects_a_stale_completion() {
    use super::launch::{LaunchLedger, ReplicatedLaunch, ReplicatedNext};
    use crate::runtime::{LaunchId, SpanStats};
    use std::collections::BTreeMap;
    let mut ledger = LaunchLedger::<LaunchId>::new();
    let candidate = ledger.candidate().unwrap();
    let ReplicatedNext::Complete(completed) = ReplicatedLaunch::new(candidate, 0).next() else {
        panic!("empty launch must be complete");
    };
    ledger.consume(candidate);
    let mut entries = BTreeMap::new();
    let mut stats = SpanStats::default();
    assert!(
        completed
            .commit(&mut ledger, &mut entries, &mut stats, "k")
            .is_none()
    );
    assert_eq!(ledger.next, 2);
    assert!(entries.is_empty());
    assert_eq!(stats.replicated_launches, 0);
}

#[test]
fn residency_sorted_slab_written_and_replica_written_batch_match_naive_semantics() {
    // Part 1: 16 sorted overlapping slab extents (each owns 8 bytes + 4-byte halos).
    let count = 16usize;
    let total = (count as u64) * 8;
    let slab_extents: Vec<(u64, u64)> = (0..count)
        .map(|p| {
            let lo = (p as u64) * 8;
            let hi = lo + 8;
            (lo.saturating_sub(4), (hi + 4).min(total))
        })
        .collect();
    let mut slab = Residency::new(slab_extents.clone());
    let mut expected: Vec<Vec<bool>> = slab_extents
        .iter()
        .map(|&(lo, hi)| (0..total).map(|b| lo <= b && b < hi).collect())
        .collect();

    for writer in 0..count {
        let lo = (writer as u64) * 8;
        slab.written(writer, lo, 8).unwrap();
        for (p, &(ext_lo, ext_hi)) in slab_extents.iter().enumerate() {
            for b in lo..(lo + 8) {
                expected[p][b as usize] = p == writer && ext_lo <= b && b < ext_hi;
            }
        }
    }
    for p in 0..count {
        for b in 0..total {
            assert_eq!(
                slab.valid[p].covers(b, b + 1),
                expected[p][b as usize],
                "slab residency mismatch at partition {p} byte {b}"
            );
        }
    }

    // Part 2: 16 replica partitions updated via `written_batch` match sequential `written`.
    let replica_extents = vec![(0, total); count];
    let mut batched = Residency::new(replica_extents.clone());
    let mut sequential = Residency::new(replica_extents);
    let writes: Vec<(usize, u64, u64)> = (0..count).map(|p| (p, (p as u64) * 8, 8)).collect();
    batched.written_batch(&writes).unwrap();
    for &(writer, offset, len) in &writes {
        sequential.written(writer, offset, len).unwrap();
    }
    assert_eq!(batched.version, sequential.version);
    assert_eq!(batched.valid, sequential.valid);
}

#[test]
fn split_slab_halo_preflight_binary_searches_sorted_owners_for_64_partitions() {
    use super::{Logical, SpanMemory, preflight::Preflight};
    use crate::backend::DeviceClass;
    use crate::cluster_plan::JobId;
    use crate::runtime::{Arg, InlineWord, Layout, SlabBinding, SlabReadWindow, SlabSpec};
    use std::collections::BTreeMap;

    let count = 64usize;
    let total = (count as u64) * 16;
    let owned: Vec<(u64, u64)> = (0..count)
        .map(|p| ((p as u64) * 16, ((p + 1) as u64) * 16))
        .collect();
    let extent: Vec<(u64, u64)> = owned
        .iter()
        .map(|&(lo, hi)| (lo.saturating_sub(4), (hi + 4).min(total)))
        .collect();
    let mut residency = Residency::new(extent);
    for (p, &(lo, hi)) in owned.iter().enumerate() {
        residency.written(p, lo, hi - lo).unwrap();
    }
    let handles: Vec<Option<u64>> = (0..count).map(|p| Some(1000 + p as u64)).collect();
    let buffers = BTreeMap::from([(
        1,
        Logical {
            handles: handles.into(),
            len_bytes: total,
            layout: Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 1,
                halo_bytes: 4,
            }),
            residency,
            owned: owned.clone(),
        },
    )]);
    let planner = Preflight {
        children: count,
        memory: SpanMemory::Private,
        class: DeviceClass::Cpu,
        planner_job: JobId::new([0; 16]),
        buffers: &buffers,
    };
    let shares: Vec<(u64, u64)> = (0..count)
        .map(|p| ((p as u64) * 4, ((p + 1) as u64) * 4))
        .collect();
    let range_bytes = [0_u8; 8];
    let origin_bytes = [0_u8; 16];
    let args = [
        Arg::Buffer {
            id: 1,
            offset_bytes: 0,
            span_bytes: total,
        },
        Arg::Bytes(&range_bytes),
        Arg::Bytes(&origin_bytes),
    ];
    let binding = SlabBinding {
        argument: 0,
        origin_argument: InlineWord {
            argument: 2,
            offset_bytes: 0,
        },
        element_bytes: 4,
        local_stride: 0,
        read_window: Some(SlabReadWindow::LocalHalo {
            bytes_per_unit: 4,
            before_bytes: 4,
            after_bytes: 4,
            align_units: 1,
        }),
    };
    let plan = planner
        .split_slabs(
            &args,
            InlineWord {
                argument: 1,
                offset_bytes: 0,
            },
            &[],
            &[binding],
            &shares,
        )
        .expect("64-partition halo plan");
    // Interior partitions each need 2 neighbor transfers (left + right); endpoints need 1 each.
    assert_eq!(plan.halo_transfers.len(), 2 * (count - 1));
    for transfer in &plan.halo_transfers {
        assert_eq!(transfer.len, 4);
        assert_eq!(transfer.from.abs_diff(transfer.to), 1);
    }
}
